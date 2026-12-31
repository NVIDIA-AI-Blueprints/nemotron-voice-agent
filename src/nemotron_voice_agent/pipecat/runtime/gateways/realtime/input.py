# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Identify Pipecat input frames that belong to a cleared audio stream."""

from contextvars import ContextVar
from dataclasses import dataclass

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADState
from pipecat.audio.vad.vad_controller import VADController
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    LLMContextFrame,
    LLMRunFrame,
    SystemFrame,
    TranscriptionFrame,
    UserSpeakingFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    UserTurnResponseCancelFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator, UserTurnStoppedMessage
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.turns.user_stop.base_user_turn_stop_strategy import UserTurnStoppedParams
from pipecat.turns.user_turn_controller import UserTurnController
from pipecat.turns.user_turn_processor import UserTurnProcessor

from nemotron_voice_agent.pipecat.runtime.gateways.realtime.protocol import REALTIME_RESPONSE_OWNER

_INPUT_GENERATION = "nva_realtime_input_generation"
ASR_SEGMENT_END = "nva_realtime_asr_segment_end"
_SPEECH_BOUNDARIES = (
    UserSpeakingFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)


@dataclass(slots=True)
class RealtimeInputGeneration:
    """A generation clock shared only by frames from one connection."""

    current: int = 0
    semantic_turn_results: bool = False
    model_transcribes_committed_audio: bool = False

    def stamp(self, frame: Frame, generation: int | None = None) -> Frame:
        """Keep a frame tied to the received stream even if its processing is delayed."""
        frame.metadata[_INPUT_GENERATION] = (self, self.current if generation is None else generation)
        return frame


@dataclass
class RealtimeInputClearFrame(SystemFrame):
    """Clear a cascaded Pipecat input path without interrupting assistant output."""

    input_generation: RealtimeInputGeneration


@dataclass
class RealtimeSemanticASRResultFrame(SystemFrame):
    """Carry the native streaming ASR transcript, including an empty turn result."""

    turn_stop_id: int
    transcript: str


@dataclass(slots=True)
class _SpeechStop:
    id: int
    generation: int
    published: bool = False


def semantic_stop_id(frame: UserStoppedSpeakingFrame) -> int:
    """Identify a semantic turn stop across its two broadcast frames."""
    return min(frame.id, frame.broadcast_sibling_id or frame.id)


def stale_input(frame: Frame) -> bool:
    """Return whether an input frame crossed a clear after it was received."""
    return (stamp := frame.metadata.get(_INPUT_GENERATION)) is not None and stamp[0].current != stamp[1]


def input_clock(frame: Frame) -> RealtimeInputGeneration | None:
    """Get the session clock associated with decoded audio."""
    stamp = frame.metadata.get(_INPUT_GENERATION)
    return stamp[0] if stamp is not None else None


def bind_manual_response(aggregator: LLMUserAggregator) -> None:
    """Transfer a client response ID from the native run frame to its inference context."""
    requested_response: ContextVar[str | None] = ContextVar("realtime_requested_response", default=None)

    @aggregator.event_handler("on_before_process_frame")
    async def _read_requested_response(_aggregator, frame: Frame) -> None:
        requested_response.set(frame.metadata.get(REALTIME_RESPONSE_OWNER) if isinstance(frame, LLMRunFrame) else None)

    @aggregator.event_handler("on_before_push_frame")
    async def _stamp_requested_response(_aggregator, frame: Frame) -> None:
        if isinstance(frame, LLMContextFrame) and (response_id := requested_response.get()) is not None:
            frame.metadata[REALTIME_RESPONSE_OWNER] = response_id
            requested_response.set(None)


def bind_split_user_input(vad: VADProcessor, user_turn: UserTurnProcessor, clock: RealtimeInputGeneration) -> None:
    """Reset the speech path when VAD and turn detection run before a worker bus."""
    frame_generation: ContextVar[int | None] = ContextVar("realtime_split_input_generation", default=None)
    resetting = False
    turn = user_turn._user_turn_controller
    native_stop = user_turn._on_user_turn_stopped
    turn.remove_event_handler("on_user_turn_stopped", native_stop)

    @turn.event_handler("on_user_turn_stopped")
    async def _finish_current_turn(controller, strategy, params) -> None:
        generation = frame_generation.get()
        if not resetting and (generation is None or generation == clock.current):
            await native_stop(controller, strategy, params)

    async def _before_input(processor, frame: Frame) -> None:
        nonlocal resetting
        stamp = frame.metadata.get(_INPUT_GENERATION)
        frame_generation.set(stamp[1] if stamp is not None else clock.current)
        if stale_input(frame):
            if isinstance(frame, InputAudioRawFrame):
                frame.audio = b""
            return
        if not isinstance(frame, RealtimeInputClearFrame):
            return
        if processor is vad:
            _reset_vad_input(vad._vad_controller)
            return
        resetting = True
        try:
            await turn.stop()
            await _discard_turn(user_turn, turn)
            await turn.start()
        finally:
            resetting = False

    async def _stamp_boundary(_processor, frame: Frame) -> None:
        if isinstance(frame, _SPEECH_BOUNDARIES) and _INPUT_GENERATION not in frame.metadata:
            clock.stamp(frame, frame_generation.get())

    for processor in (vad, user_turn):
        processor.add_event_handler("on_before_process_frame", _before_input)
        processor.add_event_handler("on_before_push_frame", _stamp_boundary)


def bind_user_input(aggregator: LLMUserAggregator, clock: RealtimeInputGeneration, *, streaming_asr: bool) -> None:
    """Bind clear and streaming transcript ownership to the native user aggregator.

    Pipecat runs each turn callback in the context of that turn's processor task.
    Keep the stop and input generation scoped to that context.
    """
    bind_manual_response(aggregator)
    generation = clock.current
    clock.semantic_turn_results = streaming_asr
    current_stop: ContextVar[_SpeechStop | None] = ContextVar("realtime_speech_stop", default=None)
    frame_generation = ContextVar("realtime_user_frame_generation", default=generation)
    turn = aggregator._user_turn_controller
    native_stop = aggregator._on_user_turn_stopped
    turn.remove_event_handler("on_user_turn_stopped", native_stop)

    @turn.event_handler("on_user_turn_stopped")
    async def _finish_current_turn(controller, strategy, params) -> None:
        if frame_generation.get() == clock.current:
            await native_stop(controller, strategy, params)

    @aggregator.event_handler("on_before_process_frame")
    async def _before_input(_aggregator, frame: Frame) -> None:
        nonlocal generation
        if isinstance(frame, RealtimeInputClearFrame) and not stale_input(frame):
            generation = clock.current
            frame_generation.set(generation)
            current_stop.set(None)
            await _reset_user_input(aggregator)
        else:
            stamp = frame.metadata.get(_INPUT_GENERATION)
            frame_generation.set(generation if stamp is None else stamp[1])
            if stale_input(frame):
                if isinstance(frame, InputAudioRawFrame):
                    frame.audio = b""
                elif isinstance(frame, TranscriptionFrame):
                    frame.text = ""
                    frame.finalized = False

    @aggregator.event_handler("on_before_push_frame")
    async def _stamp_speech_boundary(_aggregator, frame: Frame) -> None:
        if isinstance(frame, _SPEECH_BOUNDARIES):
            clock.stamp(frame, frame_generation.get())
        if streaming_asr and isinstance(frame, UserStoppedSpeakingFrame):
            stop_id = semantic_stop_id(frame)
            stop = current_stop.get()
            if stop is None or stop.id != stop_id:
                current_stop.set(_SpeechStop(stop_id, frame_generation.get()))

    if streaming_asr:

        @aggregator.event_handler("on_user_turn_stopped")
        async def _publish_turn(_aggregator, _strategy, message: UserTurnStoppedMessage) -> None:
            stop = current_stop.get()
            if stop is None or stop.generation != clock.current or stop.published:
                return
            stop.published = True
            result = RealtimeSemanticASRResultFrame(turn_stop_id=stop.id, transcript=message.content or "")
            await aggregator.push_frame(clock.stamp(result, stop.generation))


async def _reset_user_input(aggregator: LLMUserAggregator) -> None:
    """Reset pinned Pipecat 1.18 input state without ending the pipeline."""
    turn = aggregator._user_turn_controller
    await turn.stop()
    await aggregator.reset()
    aggregator._full_user_turn_aggregation = None
    aggregator._user_turn_answer_voided = False
    aggregator._user_turn_interrupted_bot = False
    aggregator._turn_perception = None
    controller = aggregator._vad_controller
    if controller is not None:
        _reset_vad_input(controller)
    await _discard_turn(aggregator, turn)
    await turn.start()


def _reset_vad_input(controller: VADController) -> None:
    analyzer = controller._vad_analyzer
    analyzer.set_params(analyzer.params)
    analyzer._vad_buffer = b""
    analyzer._volume_tracker.reset()
    analyzer._prev_volume = 0.0
    if isinstance(analyzer, SileroVADAnalyzer):
        analyzer._model.reset_states()
    controller._vad_state = VADState.QUIET
    controller._last_audio_time = 0.0
    controller._speech_activity_time = 0.0


async def _discard_turn(processor: FrameProcessor, turn: UserTurnController) -> None:
    if turn._user_turn_inference.value == "speculative":
        await processor.broadcast_frame(UserTurnResponseCancelFrame)
    turn._user_speaking = False
    await turn._trigger_user_turn_stop(
        None, UserTurnStoppedParams(enable_user_speaking_frames=False, confirms_speculation=True)
    )
