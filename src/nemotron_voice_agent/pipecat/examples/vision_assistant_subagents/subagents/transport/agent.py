# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transport owner subagent."""

from __future__ import annotations

import asyncio
from typing import Any

from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.bus import BusBridgeProcessor
from pipecat.bus.bus import WorkerBus
from pipecat.bus.messages import BusCancelMessage, BusJobResponseMessage
from pipecat.frames.frames import (
    ClientConnectedFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMRunFrame,
    LLMTextFrame,
    SpeechControlParamsFrame,
    TTSUpdateSettingsFrame,
    UserMuteStartedFrame,
    UserMuteStoppedFrame,
)
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pipecat.runner.types import RunnerArguments
from pipecat.services.nvidia.tts import NvidiaTTSService, NvidiaTTSSettings
from pipecat.services.stt_service import STTService
from pipecat.turns.user_mute.mute_until_first_bot_complete_user_mute_strategy import (
    MuteUntilFirstBotCompleteUserMuteStrategy,
)
from pipecat.turns.user_start import VADUserTurnStartStrategy
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_processor import UserTurnProcessor
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.time import time_now_iso8601

import nemotron_voice_agent.pipecat.runtime.examples_registry as examples_registry
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.media_dispatch_processor import (
    PostAckMediaDispatchProcessor,
)
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.media_analyzer import (
    MediaAnalyzerWorker,
)
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.thinker import ThinkerWorker
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.webcam import WebcamAgent
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.user_mute_processor import UserMuteProcessor
from nemotron_voice_agent.pipecat.runtime.attachment_store import (
    clear_session_attachments,
    create_capture_request,
    latest_attachment,
    register_attachment_listener,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.input import (
    RealtimeInputClearFrame,
    RealtimeInputGeneration,
    bind_split_user_input,
    stale_input,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.serializer import RealtimeFrameSerializer
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.transport import bind_realtime_synthesis
from nemotron_voice_agent.pipecat.runtime.session_uploads import UploadError, UploadReceiver
from nemotron_voice_agent.pipecat.runtime.tracing import IS_TRACING_ENABLED
from nemotron_voice_agent.pipecat.runtime.utils import (
    audio_turn_fallback,
    audio_turn_threshold,
    load_ipa_dictionary,
    normalize_lang_code,
    parse_env_float,
)
from nemotron_voice_agent.pipecat.runtime.webcam_frame_store import clear_session_webcam_frames
from nemotron_voice_agent.pipecat.shared.audio_decision import (
    AudioDecisionUpdate,
    EmotionTagFilter,
)
from nemotron_voice_agent.pipecat.shared.nemotron_speech_text_filter import nemotron_speech_text_transform
from nemotron_voice_agent.pipecat.shared.pipeline_utils import (
    build_pipeline_params,
    build_smart_turn_stop_strategies,
    latency_metric_group,
)
from nemotron_voice_agent.pipecat.shared.subagents import SubagentRegistry

from .media_analysis_controller import (
    MediaAnalysisController,
)
from .proactive_gesture_controller import (
    ProactiveGestureController,
)
from .speaker_context import (
    SpeakerContextManager,
)
from .subagent_state_board import (
    SubagentStateBoard,
)
from .thinking_controller import (
    ThinkingController,
)
from .webcam_controller import (
    WebcamController,
)

_ANALYZER_FOLLOWUP_TURN_DELAY_SECS = 2.6
_AUDIO_EMOTION_IGNORE = frozenset({"neutral"})


def _build_user_turn_processor(audio_turn_analyzer=None) -> UserTurnProcessor:
    """Build the user-turn processor using Audio Decisions when enabled, else Smart Turn."""
    if audio_turn_analyzer is not None:
        return UserTurnProcessor(
            user_turn_strategies=UserTurnStrategies(
                start=[VADUserTurnStartStrategy()],
                stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=audio_turn_analyzer, wait_for_transcript=True)],
            ),
            user_turn_stop_timeout=None,
        )
    return UserTurnProcessor(user_turn_strategies=UserTurnStrategies(stop=build_smart_turn_stop_strategies()))


class VisionTransportAgent(PipelineWorker):
    """Owns transport I/O and ASR, and bridges user turns to ``SpeakerVisionAgent``.

    A ``PipelineWorker`` whose pipeline runs Nemotron streaming ASR and turn
    detection, then a mid-pipeline ``BusBridgeProcessor`` in the LLM slot,
    teeing transcripts and turn frames onto the shared bus for
    ``SpeakerVisionAgent`` and injecting the speaker's frames
    back into the local pipeline. It also acts as the job requester
    (``request_job`` / ``on_job_response``) for the media-analyzer and
    webcam workers.
    """

    AGENT_NAME = "vision_transport"

    def __init__(
        self,
        name: str | None = None,
        *,
        bus: WorkerBus,
        transport,
        context: LLMContext,
        stt: STTService,
        api_key: str,
        tts_server: str,
        tts_ssl: bool,
        tts_voice: str,
        tts_synthesis_mode: str,
        tts_function_id: str,
        tts_model: str,
        tts_zero_shot_audio_prompt_file: str,
        runner_args: RunnerArguments,
        session_id: str,
        subagent_registry: SubagentRegistry,
        audio_turn_analyzer: Any = None,
        audio_turn_settings: dict[str, Any] | None = None,
        audio_emotion_min_confidence: float = 0.55,
        proactive_directives: dict[str, str] | None = None,
    ) -> None:
        """Initialize the transport owner and build its bridged pipeline.

        ``bus`` is the runner's ``WorkerBus``, used only to construct the
        mid-pipeline ``BusBridgeProcessor``; the worker itself receives its
        bus from the runner via ``add_workers()``.
        """
        resolved_name = name or self.AGENT_NAME
        self._transport = transport
        self._context = context
        self._stt = stt
        self._tts_server = tts_server
        self._tts_ssl = tts_ssl
        self._tts_voice = tts_voice
        self._tts_synthesis_mode = tts_synthesis_mode
        self._runner_args = runner_args
        self._session_id = session_id
        body = runner_args.body if isinstance(getattr(runner_args, "body", None), dict) else {}
        example = examples_registry.find(body.get("pipeline_mode", ""))
        self._uploads = UploadReceiver(session_id, example["capabilities"])
        self._proactive_directives = proactive_directives or {}
        self._unregister_attachment_listener = None
        self._pending_capture_query = ""
        self._awaiting_capture = False
        self._capture_task: asyncio.Task[None] | None = None
        self._assistant_speaking = False
        self._user_speaking = False
        self._user_turn_open = False
        self._user_turn_started_at: str | None = None
        self._audio_turn_analyzer = audio_turn_analyzer
        self._audio_turn_settings: dict[str, Any] = dict(audio_turn_settings or {})
        self._audio_emotion_min_confidence = audio_emotion_min_confidence
        self._latest_voice_emotion: tuple[str, float] | None = None

        tts_settings_kwargs: dict[str, Any] = {"voice": tts_voice}
        if tts_synthesis_mode:
            tts_settings_kwargs["synthesis_mode"] = tts_synthesis_mode
        tts_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "server": tts_server,
            "settings": NvidiaTTSSettings(**tts_settings_kwargs),
            "use_ssl": tts_ssl,
            "text_transforms": [("*", nemotron_speech_text_transform)],
            "custom_dictionary": load_ipa_dictionary(),
            "stop_frame_timeout_s": parse_env_float("TTS_STOP_FRAME_TIMEOUT_S", 30.0, min_value=5.0),
        }
        if tts_function_id or tts_model:
            tts_kwargs["model_function_map"] = {
                "function_id": tts_function_id,
                "model_name": tts_model,
            }
        if tts_zero_shot_audio_prompt_file:
            tts_kwargs["zero_shot_audio_prompt_file"] = tts_zero_shot_audio_prompt_file
        self._tts = NvidiaTTSService(**tts_kwargs)
        bind_realtime_synthesis(transport, self._tts)
        logger.info(
            f"Vision Assistant Subagents TTS: server={tts_server}, ssl={tts_ssl}, "
            f"voice={tts_voice}, model={tts_model or '(pipecat default)'}, "
            f"function_id={tts_function_id or '(pipecat default)'}, "
            f"synthesis_mode={tts_synthesis_mode or '(pipecat default)'}, "
            f"zero_shot_audio_prompt_file={tts_zero_shot_audio_prompt_file or '(none)'}"
        )

        self._speaker_context = SpeakerContextManager(context=self._context)
        self._subagent_board = SubagentStateBoard(
            registry=subagent_registry,
            speaker_context=self._speaker_context,
        )
        self._media_analysis = MediaAnalysisController(
            session_id=self._session_id,
            speaker_context=self._speaker_context,
            board=self._subagent_board,
            request_job=self.request_job,
            queue_frame=self.queue_frame,
            followup_delay_secs=_ANALYZER_FOLLOWUP_TURN_DELAY_SECS,
        )
        self._thinking = ThinkingController(
            context=self._context,
            request_job=self.request_job,
            queue_frame=self.queue_frame,
            followup_delay_secs=_ANALYZER_FOLLOWUP_TURN_DELAY_SECS,
            cancel_job=self.cancel_job_group,
            user_turn_open=lambda: self._user_turn_open,
        )
        self._webcam_controller = WebcamController(
            session_id=self._session_id,
            board=self._subagent_board,
            request_job=self.request_job,
            queue_frame=self.queue_frame,
            conversation_provider=self._recent_conversation,
        )
        self._gestures = ProactiveGestureController(
            queue_frame=self.queue_frame,
            greet=self.proactive_greet,
            barge_in=self.barge_in,
            resume_or_compliment=self.proactive_continue,
            acknowledge_feedback=self.proactive_acknowledge_feedback,
            is_assistant_speaking=lambda: self._assistant_speaking,
            is_user_speaking=lambda: self._user_speaking,
        )
        pipeline = self._build_pipeline(bus=bus, worker_name=resolved_name)
        super().__init__(
            pipeline,
            name=resolved_name,
            active=True,
            params=build_pipeline_params(enable_metrics=True, enable_usage_metrics=True),
            idle_timeout_secs=self._runner_args.pipeline_idle_timeout_secs,
            observers=self._build_observers(),
            enable_tracing=IS_TRACING_ENABLED,
            enable_rtvi=True,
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

        self._register_client_handlers()

    def _build_pipeline(self, *, bus: WorkerBus, worker_name: str) -> Pipeline:
        """Build the transport pipeline with a bus bridge in the LLM slot."""
        assistant_aggregator = LLMAssistantAggregator(self._context)
        self._user_turn_processor = _build_user_turn_processor(self._audio_turn_analyzer)
        serializer = getattr(self._transport, "_realtime_serializer", None)
        vad = VADProcessor(vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)))

        if isinstance(serializer, RealtimeFrameSerializer):
            user_mute = UserMuteProcessor(mute_while=lambda: not serializer.conversation.assistant_has_responded)
            bind_split_user_input(vad, self._user_turn_processor, serializer.input_generation)

            @self._user_turn_processor.event_handler("on_before_process_frame")
            async def _discard_vision_turn(_processor, frame) -> None:
                if isinstance(frame, RealtimeInputClearFrame) and not stale_input(frame):
                    self._user_speaking = False
                    self._user_turn_open = False
                    self._user_turn_started_at = None
        else:
            user_mute = UserMuteProcessor(strategies=[MuteUntilFirstBotCompleteUserMuteStrategy()])

        processors: list[Any] = [
            self._transport.input(),
            user_mute,
            vad,
            self._stt,
            self._user_turn_processor,
            BusBridgeProcessor(
                bus=bus,
                worker_name=worker_name,
                exclude_frames=(
                    ClientConnectedFrame,
                    LLMFullResponseStartFrame,
                    LLMTextFrame,
                    LLMFullResponseEndFrame,
                    RTVIServerMessageFrame,
                    SpeechControlParamsFrame,
                    UserMuteStartedFrame,
                    UserMuteStoppedFrame,
                ),
            ),
            PostAckMediaDispatchProcessor(handler=self),
        ]
        if self._audio_turn_analyzer is not None:
            processors.append(EmotionTagFilter())
        processors.extend([self._tts, self._transport.output(), assistant_aggregator])
        return Pipeline(processors)

    @property
    def realtime_input_generation(self) -> RealtimeInputGeneration | None:
        """Share this session's input boundary with the local Speaker worker."""
        serializer = getattr(self._transport, "_realtime_serializer", None)
        return serializer.input_generation if isinstance(serializer, RealtimeFrameSerializer) else None

    def record_voice_emotion(self, update: AudioDecisionUpdate) -> None:
        """Track the latest vocal emotion probabilities streamed by the audio decision model."""
        probs = update.answers.get("emotion")
        if not probs:
            return
        label, prob = max(probs.items(), key=lambda item: item[1])
        self._latest_voice_emotion = (label, prob)

    def consume_voice_emotion(self) -> str | None:
        """Pop the latest confident non-neutral voice emotion tag for the Speaker LLM."""
        latest, self._latest_voice_emotion = self._latest_voice_emotion, None
        if latest is None:
            return None
        label, prob = latest
        if label in _AUDIO_EMOTION_IGNORE or prob < self._audio_emotion_min_confidence:
            return None
        tag = f"[Voice emotion: {label}]"
        logger.info(f"VisionTransportAgent: passing {tag} (p={prob:.2f}) to Speaker")
        return tag

    def _build_latency_observer(self) -> UserBotLatencyObserver:
        """Build the latency observer that emits per-turn metric groups over RTVI."""
        latency_observer = UserBotLatencyObserver()
        latency_turn = 1
        latest_latency: float | None = None

        @latency_observer.event_handler("on_latency_measured")
        async def on_latency(observer, latency):
            nonlocal latest_latency
            latest_latency = latency
            logger.info(f"Vision Assistant Subagents User->Bot latency: {latency:.3f}s")

        @latency_observer.event_handler("on_latency_breakdown")
        async def on_latency_breakdown(observer, breakdown):
            nonlocal latency_turn, latest_latency
            if latest_latency is None:
                return
            group = latency_metric_group(latency_turn, latest_latency, breakdown)
            await self.queue_frame(RTVIServerMessageFrame(data=group))
            latency_turn += 1
            latest_latency = None
            events = breakdown.turn_contribution_lines()
            if events:
                logger.info(f"Vision Assistant Subagents latency breakdown: {' | '.join(events)}")

        return latency_observer

    def _build_observers(self) -> list:
        """Latency observer plus Realtime lifecycle observer when applicable."""
        from nemotron_voice_agent.pipecat.shared.pipeline_utils import with_realtime_observers

        return with_realtime_observers(
            self._build_latency_observer(),
            transport=self._transport,
        )

    def _register_client_handlers(self) -> None:
        """Register RTVI/Realtime client and transport event handlers on this worker."""
        from nemotron_voice_agent.pipecat.shared.pipeline_utils import runner_protocol

        body = self._runner_args.body if isinstance(getattr(self._runner_args, "body", None), dict) else {}
        welcome_enabled = examples_registry.welcome_message_enabled(body.get("pipeline_mode", ""))
        started = False
        client_ready = False
        pipeline_started = False

        async def _maybe_start_session(source: str) -> None:
            nonlocal started
            if started or not (client_ready and pipeline_started):
                return
            started = True
            logger.info(f"Vision Assistant Subagents client session start via {source}")
            self._start_attachment_state_listener()
            self._webcam_controller.start_summary_loop()
            if not welcome_enabled:
                logger.info("Welcome message disabled; waiting for the user to speak first")
                return
            self._context.add_message({"role": "user", "content": "Please introduce yourself to the user."})
            await self.queue_frame(LLMRunFrame())

        @self.event_handler("on_pipeline_started")
        async def on_pipeline_started(worker, frame):  # noqa: ARG001
            nonlocal pipeline_started
            pipeline_started = True
            await _maybe_start_session("client-ready+pipeline-started")

        if runner_protocol(self._runner_args) == "realtime":
            if not welcome_enabled:
                serializer = getattr(self._transport, "_realtime_serializer", None)
                conversation = getattr(serializer, "conversation", None)
                if conversation is not None:
                    conversation.open_client_text()

            @self._transport.event_handler("on_client_connected")
            async def on_realtime_connected(transport, client):  # noqa: ARG001
                nonlocal client_ready
                client_ready = True
                await _maybe_start_session("realtime-transport-connected+pipeline-started")

        else:

            @self.rtvi.event_handler("on_client_ready")
            async def on_client_connected(rtvi):  # noqa: ARG001
                nonlocal client_ready
                client_ready = True
                await _maybe_start_session("rtvi-client-ready+pipeline-started")

        @self._transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            logger.info("Vision Assistant Subagents client disconnected")
            self._webcam_controller.stop_summary_loop()
            self._stop_attachment_state_listener()
            self._uploads.abort_all()
            if self._capture_task is not None and not self._capture_task.done():
                self._capture_task.cancel()
            clear_session_attachments(self._session_id)
            clear_session_webcam_frames(self._session_id)
            await self.send_bus_message(BusCancelMessage(source=self.name, reason="client disconnected"))

        @self._user_turn_processor.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(processor, strategy):  # noqa: ARG001
            await self.queue_frame(
                RTVIServerMessageFrame(
                    data={
                        "type": "user-turn-finalized",
                        "timestamp": self._user_turn_started_at or time_now_iso8601(),
                        "transcript": None,
                        "user_id": "user",
                    }
                )
            )

        @self.rtvi.event_handler("on_client_message")
        async def on_client_message(rtvi, message):
            payload = message.data if isinstance(message.data, dict) else {}
            if message.type == "set-voice":
                await self._apply_set_voice(payload)
            elif message.type == "audio-turn-settings" and self._audio_turn_analyzer is not None:
                self._apply_audio_turn_settings(payload)
            elif message.type == "webcam-state":
                await self._webcam_controller.apply_webcam_state(payload)
            elif message.type == "webcam-chunk":
                await self._webcam_controller.set_window_seconds(payload)
            elif UploadReceiver.handles(message.type):
                await self._handle_upload_message(message.type, payload)

    def _apply_audio_turn_settings(self, payload: dict[str, Any]) -> None:
        """Apply live threshold / silence-fallback adjustments from the UI panel."""
        if self._audio_turn_analyzer is None:
            return
        fallback = audio_turn_fallback(payload.get("fallback_secs"))
        if fallback is not None:
            self._audio_turn_settings["fallback_secs"] = None if fallback == "off" else float(fallback)
            self._audio_turn_analyzer.set_silence_fallback(self._audio_turn_settings["fallback_secs"])
        threshold = audio_turn_threshold(payload.get("threshold"))
        if threshold is not None:
            self._audio_turn_settings["threshold"] = float(threshold)
            self._audio_turn_analyzer.set_threshold(float(threshold))
        logger.info(f"Vision Assistant Subagents audio turn settings: {self._audio_turn_settings}")

    async def _handle_upload_message(self, message_type: str, payload: dict) -> None:
        """Feed one upload message to the session's receiver and acknowledge it to the client."""
        upload_id = payload.get("upload_id", "")
        try:
            result = self._uploads.handle(message_type, payload)
            if result["status"] in ("chunk", "aborted"):
                return
            ack = {"type": "upload-ack", **result}
        except UploadError as exc:
            logger.warning(f"Rejected {message_type} (upload_id={upload_id!r}): {exc}")
            ack = {"type": "upload-error", "upload_id": upload_id, "error": str(exc)}
        await self.queue_frame(RTVIServerMessageFrame(data=ack))

    async def queue_media_analysis_prompt(
        self,
        transcript: str,
        prompt: str,
        action: str,
        selected_input_source: str,
    ) -> None:
        """Queue SpeakerVisionAgent's hidden analyzer prompt after its acknowledgement closes."""
        await self._media_analysis.queue_prompt(transcript, prompt, action, selected_input_source)

    def has_uploaded_attachment(self) -> bool:
        """Return whether this session currently has an uploaded attachment."""
        return self._media_analysis.has_uploaded_attachment()

    def is_attachment_pending(self) -> bool:
        """Whether a freshly uploaded attachment is waiting to be analyzed (webcam-first gate)."""
        return self._media_analysis.is_attachment_pending()

    async def start_pending_media_analysis(self) -> None:
        """Dispatch the LLM-selected analyzer after the ack turn has completed."""
        await self._media_analysis.start_pending()

    async def queue_thinking(self, transcript: str, reason: str) -> None:
        """Queue a reasoning-ON pass when the Speaker escalates; runs after its turn."""
        self._thinking.queue(transcript, reason=reason)

    async def start_pending_thinking(self) -> None:
        """Dispatch the queued reasoning pass after the Speaker's stall turn completes."""
        await self._thinking.start_pending()

    async def queue_highres_capture(self, query: str) -> None:
        """Ask the browser for a native-res snapshot the moment the Speaker requests one.

        Dispatched immediately, NOT gated on a spoken ack: the Speaker sometimes returns an
        empty ``response`` for the capture turn, and a speech-gated dispatch would then never
        fire (no ``BotStoppedSpeaking``), stranding the capture and freezing the flow. The
        browser snapshot is independent of TTS, so it is safe to request right away — any ack
        the model did produce plays concurrently, and the analyzer answer follows when the
        snapshot lands.
        """
        self._pending_capture_query = query.strip()
        if not self._pending_capture_query:
            return
        self._awaiting_capture = True
        request_id = create_capture_request(self._session_id)
        await self.queue_frame(
            RTVIServerMessageFrame(data={"type": "webcam-capture-request", "request_id": request_id})
        )
        logger.info(
            f"Requested a high-res webcam snapshot from the browser: query_chars={len(self._pending_capture_query)}"
        )

    def current_visual_status(self) -> str:
        """The live webcam status right now, for per-turn injection into the Speaker turn.

        Read synchronously by the Speaker service while it assembles each turn so the
        freshest live view sits next to the user's audio (the most salient position),
        not only in the older top-pinned board note.
        """
        return self._webcam_controller.current_visual_status()

    def is_camera_on(self) -> bool:
        """Return whether live webcam monitoring is currently enabled."""
        return self._webcam_controller.enabled

    def current_media_findings(self) -> str:
        """Return the latest pinned Media Analyzer findings text, or empty if none."""
        return self._subagent_board.get_findings(MediaAnalyzerWorker.AGENT_NAME)

    def _recent_conversation(self, max_turns: int = 6, max_chars: int = 600) -> str:
        """Render the last few user turns as plain text for the webcam analyzer.

        Assistant replies are omitted so a spoken visual claim cannot lock the webcam
        worker onto a stale object after it leaves the frame. Gesture directives are
        injected as user turns, so they are skipped for the same reason. Capped in
        turns and characters to keep the continuous webcam loop fast.
        """
        directives = {text.strip() for text in self._proactive_directives.values() if text.strip()}
        turns: list[str] = []
        for message in self._context.get_messages():
            if not isinstance(message, dict):
                continue
            if str(message.get("role") or "") != "user":
                continue
            content = message.get("content")
            if not isinstance(content, str):
                continue
            text = content.strip()
            if not text or text in directives:
                continue
            turns.append(f"User: {text}")
        rendered = "\n".join(turns[-max_turns:]).strip()
        return rendered[-max_chars:] if len(rendered) > max_chars else rendered

    async def barge_in(self) -> None:
        """Interrupt assistant audio in response to a visual stop sign (no new line spoken).

        The InterruptionFrame, queued at the pipeline head, flows through the bus bridge
        (cancelling the Speaker) and through TTS/output (stopping playback), exactly as a
        user voice barge-in would.
        """
        logger.info("Visual barge-in: stopping assistant speech on the user's stop signal")
        await self.queue_frame(InterruptionFrame())

    async def proactive_greet(self) -> None:
        """Greet the user back after a wave/greeting gesture."""
        await self._run_proactive_turn("proactive_greet")

    async def proactive_continue(self, resume: bool) -> None:
        """Respond to a thumbs-up: resume after a recent barge-in, else accept a compliment."""
        await self._run_proactive_turn("proactive_continue_resume" if resume else "proactive_continue_compliment")

    async def proactive_acknowledge_feedback(self) -> None:
        """Respond to a thumbs-down: the user is not impressed — take it as feedback, no retry."""
        await self._run_proactive_turn("proactive_feedback")

    async def _run_proactive_turn(self, directive_key: str) -> None:
        """Inject a gesture directive (from prompts.yaml) and run a Speaker turn."""
        directive = self._proactive_directives.get(directive_key, "").strip()
        if not directive:
            logger.warning(f"No proactive directive configured for {directive_key!r}; skipping")
            return
        self._context.add_message({"role": "user", "content": directive})
        await self.queue_frame(LLMRunFrame())

    async def on_user_voice_turn_started(self) -> None:
        """Track whether the user is currently speaking."""
        self._user_speaking = True
        self._user_turn_open = True
        self._user_turn_started_at = time_now_iso8601()

    async def on_user_voice_turn_stopped(self) -> None:
        """Track when the user turn reaches EOU."""
        self._user_speaking = False

    async def on_user_turn_heard(self, transcript: str) -> None:
        """Cancel in-flight thinking once the Speaker hears a new user turn."""
        self._user_turn_open = False
        if transcript.strip():
            await self._thinking.cancel_active("new user turn")

    async def on_user_interrupted_assistant(self) -> None:
        """Cancel pending post-ack media/thinking work when the ack was interrupted by speech.

        The high-res capture is intentionally NOT cleared here: it is dispatched the instant the
        Speaker requests it (not deferred to the ack), so by this point the snapshot is already
        in flight and clearing its query would only strand the landed image.
        """
        await self._media_analysis.clear_pending_on_interruption()
        self._thinking.clear_pending()

    async def on_assistant_speaking_started(self) -> None:
        """Track active assistant speech for gesture context (barge-in only while speaking)."""
        self._assistant_speaking = True
        self._user_turn_open = False

    async def on_assistant_speaking_stopped(self) -> None:
        """Track when assistant speech has stopped."""
        self._assistant_speaking = False

    async def on_job_response(self, message: BusJobResponseMessage) -> None:
        """Route analyzer job results back to SpeakerVisionAgent for the spoken answer."""
        await super().on_job_response(message)
        response = message.response or {}
        source = str(getattr(message, "source", "") or "")
        mode = str(response.get("mode") or "").strip()
        if source == WebcamAgent.AGENT_NAME:
            if mode == "summary":
                accepted = await self._webcam_controller.handle_summary_response(message.job_id, response)
                if accepted:
                    frame = response.get("frame") if isinstance(response.get("frame"), dict) else {}
                    await self._gestures.handle(response.get("visual_control") or {}, frame=frame)
            elif mode:
                logger.debug(f"Ignoring unsupported webcam task response mode: {mode}")
            return
        if source == ThinkerWorker.AGENT_NAME:
            await self._thinking.handle_job_response(message)
            return
        await self._media_analysis.handle_job_response(message)

    def _start_attachment_state_listener(self) -> None:
        """Start listening for stored media.

        Mark the board pending for a fresh user upload, or run a focused analysis
        when an agent-requested high-res capture lands.
        """
        if self._unregister_attachment_listener:
            return
        loop = asyncio.get_running_loop()
        self._unregister_attachment_listener = register_attachment_listener(
            self._session_id,
            lambda: loop.call_soon_threadsafe(self._on_attachment_stored),
        )

    def _on_attachment_stored(self) -> None:
        """Handle an attachment-store callback on the event loop.

        Route an agent-captured high-res snapshot to focused analysis; otherwise
        mark a user upload pending.
        """
        if self._awaiting_capture:
            latest = latest_attachment(self._session_id)
            if latest is not None and latest.source == "capture":
                self._awaiting_capture = False
                query = self._pending_capture_query
                self._pending_capture_query = ""
                if self._capture_task is not None and not self._capture_task.done():
                    self._capture_task.cancel()
                self._capture_task = asyncio.create_task(self._media_analysis.analyze_capture(latest.metadata(), query))
                return
        self._media_analysis.mark_attachment_pending()

    def _stop_attachment_state_listener(self) -> None:
        """Stop listening for attachment uploads for this session."""
        if self._unregister_attachment_listener:
            self._unregister_attachment_listener()
        self._unregister_attachment_listener = None

    async def _apply_set_voice(self, payload: dict[str, Any]) -> None:
        voice_id = payload.get("voice_id", "")
        language = payload.get("language", "")
        if not voice_id or self._tts is None:
            return
        settings_kwargs: dict[str, Any] = {"voice": voice_id}
        if language:
            settings_kwargs["language"] = normalize_lang_code(language)
        await self.queue_frame(
            TTSUpdateSettingsFrame(
                delta=NvidiaTTSSettings(**settings_kwargs),
                service=self._tts,
            )
        )
        logger.info(
            f"Vision Assistant Subagents voice switched -> {voice_id}, "
            f"language={settings_kwargs.get('language', '(unchanged)')}"
        )
