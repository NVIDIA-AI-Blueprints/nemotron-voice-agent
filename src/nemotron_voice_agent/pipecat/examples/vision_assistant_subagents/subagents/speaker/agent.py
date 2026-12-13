# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""User-facing Speaker agent for the Vision Assistant Subagents pipeline.

User speech arrives as a Nemotron streaming ASR transcript. For each heard turn,
the Speaker emits a single JSON action envelope, streams the ``response`` field
directly to TTS once ``turn_action`` is declared, and dispatches any delegated
subagent work (Thinker, Media Analyzer, or high-resolution webcam capture).
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from loguru import logger
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta
from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMInvocationParams
from pipecat.bus.messages import BusCancelMessage
from pipecat.frames.frames import ErrorFrame, Frame, LLMContextUserTurnFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator, LLMUserAggregatorParams
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.nvidia.llm import NvidiaLLMService, NvidiaLLMSettings
from pipecat.turns.user_start.external_user_turn_start_strategy import ExternalUserTurnStartStrategy
from pipecat.turns.user_stop.external_user_turn_stop_strategy import ExternalUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.speaker.action_envelope import (
    ACTION_FALLBACK_RESPONSE,
    MISSING_UPLOAD_RESPONSE,
    TURN_ACTIONS,
    clean_spoken_response_artifacts,
    lean_contract,
    normalize_action_envelope,
    normalize_turn_action,
)
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.vlm_client import with_thinking
from nemotron_voice_agent.pipecat.runtime.utils import parse_env_float, parse_env_int
from nemotron_voice_agent.pipecat.shared.json_parsing import extract_json_object
from nemotron_voice_agent.pipecat.shared.json_stream import JsonStringFieldStreamer


@dataclass(frozen=True)
class SpeakerTurnPrompts:
    """Per-turn instructions loaded from ``prompts.yaml``."""

    envelope_contract: str
    visual_reminder: str

    def __post_init__(self) -> None:
        """Every instruction must come from the prompt catalog."""
        missing = [name for name, value in vars(self).items() if not value.strip()]
        if missing:
            raise ValueError(f"SpeakerAgent prompts missing from prompts.yaml: {missing}")


def _text_chunk(text: str, model: str) -> ChatCompletionChunk:
    """Build a completion chunk carrying ``text`` for fallback replies."""
    return ChatCompletionChunk(
        id="speaker-vision",
        object="chat.completion.chunk",
        created=int(time.time()),
        model=model,
        choices=[Choice(index=0, delta=ChoiceDelta(role="assistant", content=text), finish_reason="stop")],
    )


class SubagentsSpeakerVisionService(NvidiaLLMService):
    """Speaker LLM service that streams spoken replies and dispatches subagent actions."""

    def __init__(
        self,
        *,
        turn_prompts: SpeakerTurnPrompts,
        media_analysis_prompt_handler: Callable[[str, str, str, str], Awaitable[None]] | None = None,
        uploaded_attachment_available: Callable[[], bool] | None = None,
        attachment_pending: Callable[[], bool] | None = None,
        thinking_handler: Callable[[str, str], Awaitable[None]] | None = None,
        highres_capture_handler: Callable[[str], Awaitable[None]] | None = None,
        visual_status_provider: Callable[[], str] | None = None,
        camera_on_provider: Callable[[], bool] | None = None,
        user_turn_handler: Callable[[str], Awaitable[None]] | None = None,
        **kwargs,
    ) -> None:
        """Wire the subagent dispatch callbacks and live-view providers."""
        super().__init__(**kwargs)
        self._prompts = turn_prompts
        self._media_analysis_prompt_handler = media_analysis_prompt_handler
        self._uploaded_attachment_available = uploaded_attachment_available
        self._attachment_pending = attachment_pending
        self._thinking_handler = thinking_handler
        self._highres_capture_handler = highres_capture_handler
        self._visual_status_provider = visual_status_provider
        self._camera_on_provider = camera_on_provider
        self._user_turn_handler = user_turn_handler
        self._heard_turn = ""
        self._turn_instruction = ""
        self._envelope_turn = False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Record each heard user turn before the context frame that answers it arrives."""
        if isinstance(frame, LLMContextUserTurnFrame) and not frame.speculation:
            self._heard_turn = frame.text.strip()
            if self._heard_turn and self._user_turn_handler is not None:
                try:
                    await self._user_turn_handler(self._heard_turn)
                except Exception as exc:
                    logger.warning(f"Speaker user-turn handler failed: {exc}")
        await super().process_frame(frame, direction)

    def build_chat_completion_params(self, params_from_context: OpenAILLMInvocationParams) -> dict:
        """Append this turn's instruction and request JSON output on heard turns."""
        params = super().build_chat_completion_params(params_from_context)
        if self._turn_instruction:
            messages = list(params.get("messages") or [])
            messages.append({"role": "user", "content": self._turn_instruction})
            params["messages"] = messages
        if self._envelope_turn:
            params["response_format"] = {"type": "json_object"}
        return params

    async def get_chat_completions(self, context: LLMContext) -> AsyncIterator[ChatCompletionChunk]:
        """Run one Speaker completion, wrapping heard turns in the JSON action envelope."""
        transcript, self._heard_turn = self._heard_turn, ""
        self._envelope_turn = bool(transcript)
        self._turn_instruction = self._instruction() if self._envelope_turn else ""
        try:
            stream = await super().get_chat_completions(context)
        finally:
            self._turn_instruction = ""
        if self._envelope_turn:
            return self._stream_action_envelope(stream, transcript)
        return stream

    def _instruction(self) -> str:
        """Build the per-turn instruction: live view when camera is on, plus the action contract."""
        contract = self._prompts.envelope_contract
        answer = contract if self._upload_pending() else lean_contract(contract)
        live_view = self._live_view() if self._camera_on() else ""
        if not live_view:
            return answer
        return f"{self._prompts.visual_reminder.format(live_view=live_view)}\n\n{answer}"

    def _camera_on(self) -> bool:
        if self._camera_on_provider is None:
            return True
        try:
            return bool(self._camera_on_provider())
        except Exception as exc:
            logger.debug(f"Speaker camera state unavailable: {exc}")
            return True

    def _live_view(self) -> str:
        if self._visual_status_provider is None:
            return ""
        try:
            return self._visual_status_provider().strip()
        except Exception as exc:
            logger.debug(f"Speaker live view unavailable: {exc}")
            return ""

    def _upload_pending(self) -> bool:
        check = self._attachment_pending or self._uploaded_attachment_available
        return bool(check()) if check is not None else False

    def _upload_available(self) -> bool:
        return self._uploaded_attachment_available is not None and bool(self._uploaded_attachment_available())

    async def _stream_action_envelope(
        self, stream: AsyncIterator[ChatCompletionChunk], transcript: str
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Stream ``response`` once ``turn_action`` is declared, then dispatch the action."""
        action_field = JsonStringFieldStreamer("turn_action")
        response_field = JsonStringFieldStreamer("response")
        action_text = ""
        buffered_response = ""
        raw_content = ""
        spoke = False
        async for chunk in stream:
            delta = chunk.choices[0].delta if chunk.choices else None
            content = delta.content if delta is not None else None
            if not content:
                yield chunk
                continue
            raw_content += content
            if not action_field.done:
                action_text += action_field.feed(content)
            response_delta = response_field.feed(content)
            resolved_action = normalize_turn_action(action_text)
            declared = (
                action_field.done
                and resolved_action in TURN_ACTIONS
                and not (resolved_action == "analyze_attachment" and not self._upload_available())
            )
            if not declared:
                if response_delta:
                    buffered_response += response_delta
                delta.content = None
            else:
                emit = buffered_response + response_delta
                buffered_response = ""
                delta.content = emit or None
            spoke = spoke or bool(delta.content)
            yield chunk

        logger.debug(f"Speaker envelope: {raw_content}")
        raw_payload = extract_json_object(raw_content)
        response = clean_spoken_response_artifacts(str(raw_payload.get("response", "")))
        payload, recovery = normalize_action_envelope(raw_payload, transcript=transcript, response=response)
        action = normalize_turn_action(payload.get("turn_action"))
        if payload.get("_action_fallback"):
            logger.warning(f"Speaker envelope unusable ({recovery}); handing the turn to the Thinker")
            action, response = "think", ACTION_FALLBACK_RESPONSE
        elif action == "analyze_attachment" and not self._upload_available():
            action, response = "clarify", MISSING_UPLOAD_RESPONSE
        logger.info(
            f"Speaker turn: action={action}, transcript_chars={len(transcript)}, "
            f"response_chars={len(response.strip())}, camera_on={self._camera_on()}"
        )
        if not spoke and response:
            yield _text_chunk(response, self._settings.model or "")
        await self._dispatch(action, transcript, payload)

    async def _dispatch(self, action: str, transcript: str, payload: dict[str, Any]) -> None:
        """Hand delegated work to its subagent; spoken-only actions start none."""
        try:
            if action == "think" and self._thinking_handler is not None:
                await self._thinking_handler(transcript, "")
            elif action == "analyze_attachment" and self._media_analysis_prompt_handler is not None:
                await self._media_analysis_prompt_handler(
                    transcript,
                    str(payload.get("media_analysis_prompt") or transcript),
                    str(payload.get("media_analysis_action") or "new"),
                    "uploaded_attachment",
                )
            elif action == "capture_highres" and self._highres_capture_handler is not None:
                await self._highres_capture_handler(str(payload.get("highres_query") or transcript))
        except Exception as exc:
            logger.warning(f"Speaker could not start {action}: {exc}")
            await self.push_error_frame(ErrorFrame(error=f"Could not start {action}. Please try again.", fatal=False))


class SpeakerVisionAgent(PipelineWorker):
    """Main conversational agent: a user aggregator over the transport's turns, then the Speaker LLM."""

    AGENT_NAME = "vision_speaker"

    def __init__(
        self,
        name: str | None = None,
        *,
        context: LLMContext,
        api_key: str,
        base_url: str,
        model_id: str,
        turn_prompts: SpeakerTurnPrompts,
        extra_params: dict[str, Any] | None = None,
        media_analysis_prompt_handler: Callable[[str, str, str, str], Awaitable[None]] | None = None,
        uploaded_attachment_available: Callable[[], bool] | None = None,
        attachment_pending: Callable[[], bool] | None = None,
        thinking_handler: Callable[[str, str], Awaitable[None]] | None = None,
        highres_capture_handler: Callable[[str], Awaitable[None]] | None = None,
        visual_status_provider: Callable[[], str] | None = None,
        camera_on_provider: Callable[[], bool] | None = None,
        user_turn_handler: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        """Initialize the bus-bridged Speaker agent with reasoning disabled for low latency."""
        speaker_llm = SubagentsSpeakerVisionService(
            api_key=api_key,
            base_url=base_url,
            settings=NvidiaLLMSettings(
                model=model_id,
                max_tokens=parse_env_int("SPEAKER_MAX_TOKENS", 2048, min_value=64),
                temperature=parse_env_float("SPEAKER_TEMPERATURE", 0.7, min_value=0.0),
                top_p=parse_env_float("SPEAKER_TOP_P", 0.95, min_value=0.0),
                extra=with_thinking(extra_params, False),
            ),
            turn_prompts=turn_prompts,
            media_analysis_prompt_handler=media_analysis_prompt_handler,
            uploaded_attachment_available=uploaded_attachment_available,
            attachment_pending=attachment_pending,
            thinking_handler=thinking_handler,
            highres_capture_handler=highres_capture_handler,
            visual_status_provider=visual_status_provider,
            camera_on_provider=camera_on_provider,
            user_turn_handler=user_turn_handler,
        )
        user_aggregator = LLMUserAggregator(
            context,
            params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(
                    start=[ExternalUserTurnStartStrategy()],
                    stop=[ExternalUserTurnStopStrategy(timeout=0.0)],
                )
            ),
        )
        super().__init__(
            Pipeline([user_aggregator, speaker_llm]),
            name=name or self.AGENT_NAME,
            active=True,
            bridged=(),
            enable_rtvi=False,
            processor_unusable_policy=ProcessorUnusablePolicy.END,
            setup_timeout_secs=120.0,
        )
        self._runner_cancel_requested = False

        @self.event_handler("on_pipeline_error")
        async def on_pipeline_error(_worker, frame) -> None:
            processor = frame.processor
            if processor and not processor.is_usable and not self._runner_cancel_requested:
                self._runner_cancel_requested = True
                await self.send_bus_message(
                    BusCancelMessage(
                        source=self.name,
                        reason=f"{processor} can no longer do its job",
                    )
                )
