# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The one build of the frontend: the same pipeline for the repository UI bot and for a live session."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from pipecat.frames.frames import LLMMessagesAppendFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMContextAggregatorPair,
    LLMUserAggregator,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.processors.frameworks.rtvi import RTVIProcessor
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.turns.empty_user_turn import EmptyUserTurnConfig

from nemotron_voice_agent.pipecat.examples.frontend_backend_live.media.preroll import SpeechPreroll
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.media.services import speech_mode
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.media.silent_lines import (
    PlaybackText,
    SentenceAudioPositions,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.voice import Voice

if TYPE_CHECKING:
    from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregatorParams
    from pipecat.processors.frameworks.rtvi.models import SendTextData

    from nemotron_voice_agent.core.delegation_contract import DelegationPort
    from nemotron_voice_agent.core.fbl_decision_models import TextDecisionEndpoint
    from nemotron_voice_agent.core.fbl_display import DisplaySink
    from nemotron_voice_agent.core.fbl_prompts import FixedLines, PromptSet
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.config_manager.schema import LiveConfig
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.talker import TalkerChat

# A turn with no words brings no run of its own: a run still due is asked for again after this idle time.
IDLE_RUN_SECONDS = 0.5
_TEXT_APPLIED = "frontend_rtvi_text_applied"
_TEXT_APPLIED_TIMEOUT_SECONDS = 5.0


class _TextRTVI(RTVIProcessor):
    """Hold background speech until Pipecat adds an immediate text turn to context."""

    def __init__(self, voice: Voice, user: LLMUserAggregator):
        super().__init__()
        self._voice = voice
        self._text = ContextVar[asyncio.Event | None]("rtvi_text", default=None)

        @self.event_handler("on_before_push_frame")
        async def mark_append(_, frame):
            if isinstance(frame, LLMMessagesAppendFrame) and (applied := self._text.get()) is not None:
                frame.metadata[_TEXT_APPLIED] = applied
                frame.interruptible = False

        @user.event_handler("on_after_process_frame")
        async def applied_text(_, frame):
            if (applied := frame.metadata.pop(_TEXT_APPLIED, None)) is not None:
                applied.set()

    async def _handle_send_text(self, data: SendTextData, message_id: str, user_id: str | None = None):
        if data.options is not None and not data.options.run_immediately:
            await super()._handle_send_text(data, message_id, user_id)
            return
        applied = asyncio.Event()
        marker = self._text.set(applied)
        try:
            with self._voice.awaiting_caller_input():
                await super()._handle_send_text(data, message_id, user_id)
                try:
                    async with asyncio.timeout(_TEXT_APPLIED_TIMEOUT_SECONDS):
                        await applied.wait()
                except TimeoutError:
                    raise TimeoutError("Could not confirm delivery of the text turn") from None
        finally:
            self._text.reset(marker)


@dataclass(frozen=True)
class FrontendEdges:
    """The host's part of the pipeline: its transport, what reads the call after the output, and its worker settings."""

    inputs: Sequence[FrameProcessor]
    outputs: Sequence[FrameProcessor]
    worker: Mapping[str, Any]
    after: Sequence[FrameProcessor] = ()

    def around(self, middle: Sequence[FrameProcessor], played: Sequence[FrameProcessor]) -> list[FrameProcessor]:
        """Return the processors: ``middle`` between the input and the output, then ``played`` and ``after``."""
        return [*self.inputs, *middle, *self.outputs, *played, *self.after]


@dataclass(frozen=True)
class FrontendSpec:
    """What a host hands the build from its own source: the call's settings, services, seed and delegation."""

    config: LiveConfig
    talker: TalkerChat
    prompts: PromptSet
    lines: FixedLines
    seed: list[dict]
    stt: FrameProcessor
    tts: FrameProcessor
    user_params: LLMUserAggregatorParams
    delegation: DelegationPort
    item_text: Callable[[dict], str]
    display: Callable[[PipelineWorker], DisplaySink] | None = None
    preset_routing: str = ""
    text_decision: TextDecisionEndpoint | None = None


@dataclass(frozen=True)
class Frontend:
    """The built frontend: the pipeline's worker and its processors in order, the voice, and the talker's context."""

    worker: PipelineWorker
    processors: list[FrameProcessor]
    voice: Voice
    context: LLMContext
    user_aggregator: LLMUserAggregator
    assistant_aggregator: LLMAssistantAggregator


def build_frontend(spec: FrontendSpec, edges: FrontendEdges) -> Frontend:
    """Build one call's frontend between ``edges``: its pipeline's worker and its voice; nothing has started yet."""
    mode = speech_mode(spec.tts)
    voice = Voice(
        config=spec.config,
        prompts=spec.prompts,
        lines=spec.lines,
        empty_turn_note=spec.prompts.empty_turn_note,
        delegation=spec.delegation,
        item_text=spec.item_text,
        preset_routing=spec.preset_routing,
        text_decision=spec.text_decision,
    )
    context = LLMContext(voice.seed(spec.seed))
    empty_turn = EmptyUserTurnConfig(interrupted_prompt=spec.prompts.empty_turn_note, idle_prompt=None)
    user_params = replace(spec.user_params, empty_user_turn=empty_turn, user_idle_timeout=IDLE_RUN_SECONDS)
    user, assistant = LLMContextAggregatorPair(context, user_params=user_params)
    voice.bind(spec.talker, context)
    middle = [spec.stt, user, spec.talker, spec.tts, *mode.text_hold(), SpeechPreroll(spec.config.tts_preroll_ms)]
    if any(isinstance(output, BaseOutputTransport) for output in edges.outputs):
        middle.append(SentenceAudioPositions())
    processors = [*edges.around(middle, [PlaybackText(voice.spoken)]), assistant]
    worker_options = dict(edges.worker)
    if worker_options.get("enable_rtvi") is not False and "rtvi_processor" not in worker_options:
        worker_options["rtvi_processor"] = _TextRTVI(voice, user)
    worker = PipelineWorker(
        Pipeline(processors),
        **worker_options,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
        setup_timeout_secs=120.0,
    )
    if spec.display is not None:
        voice.show(spec.display(worker))
    voice.attach(user, assistant, worker)
    return Frontend(worker, processors, voice, context, user, assistant)
