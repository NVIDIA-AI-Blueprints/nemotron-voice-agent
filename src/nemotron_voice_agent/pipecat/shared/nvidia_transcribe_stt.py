# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Local copy proposed to Pipecat. Replace with its import after a release includes it.

"""HTTP segmented STT for NVIDIA Nemotron 3.5 Transcribe NIM.

The NIM is HTTP only. Riva gRPC and realtime WebSocket APIs do not apply.
It transcribes whole segments without partial results. Use pure VAD turn ends
with SpeechTimeoutUserTurnStopStrategy. Smart-turn's 0.2 s VAD stop splits
pauses into separate requests and can reduce transcription accuracy.

Use official NIM prompt templates. In a multi-turn-mode check, free-text
prompts answered 32–37 of 100 questions instead of transcribing them.
Official templates answered 0 of 100 questions.

NIM guide: https://docs.nvidia.com/nim/speech/latest/asr/deploy-asr-models/index.html
Model card: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B
"""

import asyncio
import base64
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field
from typing import cast

from loguru import logger
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionContentPartParam
from pipecat.frames.frames import ErrorFrame, Frame, TranscriptionFrame, VADUserStoppedSpeakingFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.services.whisper.base_stt import language_to_whisper_language
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given

from nemotron_voice_agent.pipecat.runtime.gateways.realtime.input import (
    ASR_SEGMENT_END,
    RealtimeInputClearFrame,
    RealtimeInputGeneration,
    input_clock,
    stale_input,
)

# Measured speech-end p99 is 2.29 s with a 0.5 s VAD stop.
# Only affects speech resuming before the final transcript, which ends the wait.
NVIDIA_TRANSCRIBE_TTFS_P99: float = 2.5


@dataclass
class NvidiaTranscribeSTTSettings(STTSettings):
    """Runtime-updatable settings for NvidiaTranscribeSTTService.

    Parameters:
        prompt: Optional transcription instruction sent next to the audio.
            None sends audio only. Use the official NIM prompt templates.
    """

    prompt: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class NvidiaTranscribeSTTService(SegmentedSTTService):
    """Transcribe whole VAD segments with NVIDIA Nemotron 3.5 Transcribe NIM.

    This HTTP-only service returns final transcripts without partial results.
    Configure pure VAD turn ends with ``SpeechTimeoutUserTurnStopStrategy``.
    """

    Settings = NvidiaTranscribeSTTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 10.0,
        settings: Settings | None = None,
        ttfs_p99_latency: float | None = NVIDIA_TRANSCRIBE_TTFS_P99,
        **kwargs,
    ):
        """Initialize the Transcribe NIM service.

        Args:
            base_url: Self-hosted NIM URL including ``/v1``.
            api_key: Optional authentication key for the deployment.
            timeout: HTTP request timeout in seconds.
            settings: Runtime-updatable model, language and prompt settings.
            ttfs_p99_latency: P99 speech-end-to-final-transcript latency in seconds.
            **kwargs: Additional arguments passed to SegmentedSTTService.
        """
        default_settings = self.Settings(
            model="nvidia-nemotron-3p5-transcribe",
            language=None,
            prompt=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            settings=default_settings,
            ttfs_p99_latency=ttfs_p99_latency,
            **kwargs,
        )
        self._client = AsyncOpenAI(
            api_key=api_key or "not-needed",
            base_url=base_url,
            max_retries=2,
            timeout=timeout,
        )
        self._realtime_input: RealtimeInputGeneration | None = None
        self._segment_generation = 0
        self._segment_ends: dict[int, int] = {}

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Clear pending PCM and abort the previous segmented ASR request on Realtime clear."""
        if stale_input(frame):
            return
        if self._realtime_input is None:
            self._realtime_input = input_clock(frame)
        if isinstance(frame, RealtimeInputClearFrame):
            self._speech_buffer.stop()
            self._segment_ends.clear()
            if self._segment_task is not None:
                await self._cancel_segment_task()
                self._segment_queue = asyncio.Queue()
                self._segment_task = self.create_task(self._segment_task_handler())
            self._segment_generation = frame.input_generation.current
        elif self._realtime_input is not None and isinstance(frame, VADUserStoppedSpeakingFrame):
            end_id = frame.broadcast_sibling_id if direction == FrameDirection.UPSTREAM else frame.id
            if end_id is not None:
                self._segment_ends[self._segment_count] = end_id
                if len(self._segment_ends) > 64:
                    self._segment_ends.pop(next(iter(self._segment_ends)))
        await super().process_frame(frame, direction)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        """Suppress a delayed response from the dequeued segment after its input is cleared."""
        if self._realtime_input is not None and isinstance(frame, TranscriptionFrame):
            if self._segment_generation != self._realtime_input.current:
                return
            self._realtime_input.stamp(frame, self._segment_generation)
            if (end_id := self._segment_ends.pop(self._transcribing_segment, None)) is not None:
                frame.metadata[ASR_SEGMENT_END] = end_id
        await super().push_frame(frame, direction)

    def can_generate_metrics(self) -> bool:
        """Whether this service supports processing metrics.

        Returns:
            True, as this service supports processing metrics.
        """
        return True

    def language_to_service_language(self, language: Language) -> str | None:
        """Convert a Pipecat language to its base ISO code.

        Args:
            language: Pipecat language value.

        Returns:
            The base ISO language code.
        """
        return language_to_whisper_language(language)

    async def cleanup(self):
        """Release the service and its HTTP client."""
        try:
            await super().cleanup()
        finally:
            await self._client.close()

    @staticmethod
    def contextual_prompt(terms: Sequence[str], domain: str = "general") -> str:
        """Return the official contextual template for English audio only.

        Args:
            terms: Expected words or phrases. Keep lists to about 20 terms.
            domain: Subject area of the audio.

        Returns:
            The official contextual transcription prompt.
        """
        return (
            f"This audio belongs to the {domain} field and may contain the following words or phrases: "
            f"{', '.join(terms)}. Transcribe the English audio into text, "
            "ensuring all punctuation marks are included."
        )

    @traced_stt
    async def _handle_transcription(
        self,
        transcript: str,
        is_final: bool,
        language: Language | None = None,
    ):
        """Handle a transcription result with tracing."""
        pass

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        """Transcribe one WAV segment, yielding a final transcript or an error.

        Args:
            audio: Audio segment in WAV format.

        Yields:
            A TranscriptionFrame, or an ErrorFrame if the request fails.
        """
        try:
            language = cast("Language | None", assert_given(self._settings.language))
            content: list[ChatCompletionContentPartParam] = [
                {
                    "type": "input_audio",
                    "input_audio": {
                        "data": base64.b64encode(audio).decode("ascii"),
                        "format": "wav",
                    },
                }
            ]
            if self._settings.prompt:
                content.append({"type": "text", "text": assert_given(self._settings.prompt)})

            await self.start_processing_metrics()
            try:
                response = await self._client.chat.completions.create(
                    model=cast(str, self._settings.model),
                    messages=[{"role": "user", "content": content}],
                    stream=False,
                    extra_body={"language": language} if language else None,
                )
            finally:
                await self.stop_processing_metrics()

            text = (response.choices[0].message.content or "").strip()
            if not text:
                logger.debug(f"{self}: Received empty transcription from NIM")
                return

            await self._handle_transcription(text, True, language)
            yield TranscriptionFrame(
                text,
                self._user_id,
                time_now_iso8601(),
                language,
                result=response,
            )
        except Exception as e:
            logger.error(f"{self} exception: {e}")
            yield ErrorFrame(error=f"{self} error: {e}")
