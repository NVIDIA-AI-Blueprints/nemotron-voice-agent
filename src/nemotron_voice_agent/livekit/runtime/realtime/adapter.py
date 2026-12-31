# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the cascaded Realtime stages in a headless LiveKit session."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable, AsyncIterator, Callable
from typing import TYPE_CHECKING, Any, cast

from livekit import rtc
from livekit.agents import NOT_GIVEN, Agent, AgentSession, APIConnectOptions, ModelSettings, llm, vad
from livekit.agents.voice.events import CloseEvent, UserStateChangedEvent
from loguru import logger

from nemotron_voice_agent.core.realtime.adapter import InputSink, ResponseRequest, ResponseSink
from nemotron_voice_agent.core.realtime.provider_stream import ProviderOutcome
from nemotron_voice_agent.core.realtime.response_outcome import has_speakable_text
from nemotron_voice_agent.core.registry import framework_section
from nemotron_voice_agent.livekit.shared.config import AgentConfig, load_config
from nemotron_voice_agent.livekit.shared.services import SwitchableTTS

from .asr import RealtimeNvidiaSpeechStream, RealtimeNvidiaSTT
from .media import AudioInput, AudioOutput
from .provider import ProviderRequest, provider_request
from .services import create_services
from .vad import RealtimeVAD

if TYPE_CHECKING:
    from livekit.agents.voice.audio_recognition import AudioRecognition

    from nemotron_voice_agent.core.realtime.settings import RealtimeSettings

_FAILURE_NOTIFY_TIMEOUT = 5


def create_adapter(*, detector_factory: Callable[[], RealtimeVAD] | None = None) -> LiveKitRealtimeAdapter:
    """Create one independent adapter for a Realtime connection."""
    return LiveKitRealtimeAdapter(detector_factory=detector_factory)


def _chat_context(messages: list[dict[str, Any]]) -> llm.ChatContext:
    """Project the gateway's Chat Completions history into LiveKit items."""
    context = llm.ChatContext()
    names: dict[str, str] = {}
    for index, message in enumerate(messages):
        role = message["role"]
        if role == "tool":
            call_id = message["tool_call_id"]
            context.insert(
                llm.FunctionCallOutput(
                    call_id=call_id,
                    name=names.get(call_id, ""),
                    output=message["content"],
                    is_error=False,
                    reply_required=False,
                )
            )
            continue

        group_id = f"response_{index}"
        if content := message.get("content"):
            context.add_message(role=cast(llm.ChatRole, role), content=content, id=group_id)

        for call in message.get("tool_calls") or ():
            function = call["function"]
            call_id = call["id"]
            names[call_id] = function["name"]
            context.insert(
                llm.FunctionCall(
                    name=function["name"],
                    call_id=call_id,
                    arguments=function["arguments"],
                    group_id=group_id,
                )
            )
    if not context.items:
        context.add_message(role="system", content="You are a helpful assistant.")
    return context


async def _execute_client_tool(_arguments: dict[str, Any]) -> None:
    raise RuntimeError("A Realtime function must run in the connected client")


class _RealtimeAgent(Agent):
    """Keep synthesis failures visible to the gateway that requested speech."""

    synthesis_error: Exception | None = None

    async def tts_node(self, text: AsyncIterable[str], model_settings: ModelSettings) -> AsyncIterator[rtc.AudioFrame]:
        """Send provider audio through the SDK and capture any synthesis failure."""
        try:
            async for frame in Agent.default.tts_node(self, text, model_settings):
                yield frame
        except Exception as exc:
            self.synthesis_error = exc


class LiveKitRealtimeAdapter:
    """Connect one gateway session to native LiveKit speech and chat stages."""

    def __init__(
        self, config: AgentConfig | None = None, *, detector_factory: Callable[[], RealtimeVAD] | None = None
    ) -> None:
        """Construct an idle adapter with optional service configuration."""
        self._config = config
        self._detector_factory = detector_factory
        self._settings: RealtimeSettings | None = None
        self._input_sink: InputSink | None = None
        self._session: AgentSession | None = None
        self._agent: _RealtimeAgent | None = None
        self._model: llm.LLM | None = None
        self._tts: SwitchableTTS | None = None
        self._input = AudioInput()
        self._output: AudioOutput | None = None
        self._input_generation = 0
        self._commit_lock = asyncio.Lock()
        self._commit_future: asyncio.Future[str] | None = None
        self._vad_tail: asyncio.Task | None = None
        self._vad_turn_open = False
        self._input_clear_generation: int | None = None
        self._generation: asyncio.Task | None = None
        self._failure_notice: asyncio.Task | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._started = False
        self._closed = False

    async def start(self, settings: RealtimeSettings, input_sink: InputSink) -> None:
        """Start Native Voice SDK audio input and output without joining a room."""
        if self._session is not None or self._closed:
            raise RuntimeError("LiveKit Realtime adapter already started or closed")
        if self._config is None:
            registry = framework_section("livekit")
            self._config = load_config(services=registry["frontend_services"])
        detector = self._detector_factory() if self._detector_factory is not None else None
        self._session, self._model, self._tts = create_services(self._config, detector=detector)
        self._input_sink = input_sink
        self._output = AudioOutput(settings.output_rate)
        self._session.input.audio = self._input
        self._session.output.audio = self._output
        self._session.on("user_state_changed", self._on_user_state)
        self._session.on("close", self._on_native_close)
        self._agent = _RealtimeAgent(instructions=settings.instructions)
        try:
            await self.update(settings)
            await self._session.start(self._agent, record=False)
            if self._failure_notice is not None:
                raise RuntimeError("LiveKit Realtime session closed during startup")
        except (Exception, asyncio.CancelledError):
            await self.close()
            raise
        self._started = True

    async def update(self, settings: RealtimeSettings) -> None:
        """Apply validated media and voice settings to subsequent operations."""
        previous = self._settings
        if self._config is not None and self._tts is not None:
            self._tts.set_voice(settings.voice or self._config.tts_voice)
        self._settings = settings
        if previous is not None and (
            previous.input_rate != settings.input_rate or previous.server_vad != settings.server_vad
        ):
            await self.clear_audio()

    async def feed_audio(self, pcm: bytes) -> None:
        """Submit an input packet at the negotiated PCM rate."""
        settings = self._settings
        if settings is None or self._closed:
            raise RuntimeError("LiveKit Realtime adapter is unavailable")
        await self._input.append(pcm, settings.input_rate)

    async def clear_audio(self) -> None:
        """Invalidate buffered packets and clear the native user turn."""
        if self._session is None or not self._started or self._closed:
            raise RuntimeError("LiveKit Realtime adapter is unavailable")
        self._input_generation += 1
        generation = self._input_generation
        self._input_clear_generation = generation
        self._vad_turn_open = False
        self._input.clear()
        if self._commit_future is not None:
            self._commit_future.cancel()
        try:
            async with self._commit_lock:
                if not self._started or self._closed:
                    raise RuntimeError("LiveKit Realtime adapter is unavailable")
                detector = self._session.vad
                if isinstance(detector, RealtimeVAD):
                    await detector.clear_audio()
                if not self._started or self._closed:
                    raise RuntimeError("LiveKit Realtime adapter is unavailable")
                if isinstance(recognizer := self._session.stt, RealtimeNvidiaSTT):
                    recognizer.clear_turn()
                self._session.clear_user_turn()
                self._reset_native_speech_state()
        finally:
            if self._input_clear_generation == generation:
                self._input_clear_generation = None

    def _reset_native_speech_state(self) -> None:
        """Release the SDK's speaking latch alongside the native detector reset."""
        session = self._session
        if session is None or session.user_state != "speaking":
            return
        activity = session._activity
        if activity is not None:
            recognition = activity._audio_recognition
            if recognition is not None:
                recognition._speaking = False
                recognition._active_vad_speech_started_at = None
            activity._user_silence_event.set()
        session._update_user_state("listening")

    async def commit_audio(self) -> str:
        """Wait for queued audio and commit it with no automatic model reply."""
        await self._input.drain()
        return await self._commit_native()

    async def _commit_native(self, *, generation: int | None = None) -> str:
        """Wait for the native transcript and retire its SDK task when the result is cancelled."""
        async with self._commit_lock:
            if self._session is None or not self._started or self._closed:
                raise RuntimeError("LiveKit Realtime adapter is unavailable")
            if generation is not None and generation != self._input_generation:
                return ""
            activity = self._session._activity
            recognition = activity._audio_recognition if activity is not None else None
            future = asyncio.ensure_future(self._session.commit_user_turn(skip_reply=True))
            native_commit = recognition._commit_user_turn_atask if recognition is not None else None
            self._commit_future = future
            try:
                if isinstance(recognizer := self._session.stt, RealtimeNvidiaSTT):
                    recognizer.settle_on_commit(future)
                self._reserve_native_asr_commit(recognition, future, self._input_generation)
                transcript = await future
            except asyncio.CancelledError as exc:
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise
                stale = generation is not None and generation != self._input_generation
                if stale and self._started and not self._closed:
                    return ""
                raise RuntimeError("LiveKit Realtime input commit was interrupted") from exc
            finally:
                self._commit_future = None
                if future.cancelled() and native_commit is not None:
                    native_commit.cancel()
                    await asyncio.gather(native_commit, return_exceptions=True)
            if not self._started or self._closed:
                raise RuntimeError("LiveKit Realtime adapter is unavailable")
            return transcript

    def _reserve_native_asr_commit(
        self, recognition: AudioRecognition | None, future: asyncio.Future[str], generation: int
    ) -> None:
        """Associate the native ASR flush and its full transcript with this commit."""
        pipeline = recognition._stt_pipeline if recognition is not None else None
        stream = pipeline._recognize_stream if pipeline is not None else None
        if not isinstance(stream, RealtimeNvidiaSpeechStream) or recognition is None:
            return

        def pending() -> bool:
            return (
                self._commit_future is future
                and not future.done()
                and self._started
                and not self._closed
                and generation == self._input_generation
                and recognition._stt_pipeline is pipeline
                and pipeline._recognize_stream is stream
            )

        stream.reserve_commit(pending)

    def _on_native_close(self, _event: CloseEvent) -> None:
        if self._closed or self._failure_notice is not None:
            return
        self._started = False
        self._stop_input()
        if self._generation is not None and self._generation is not asyncio.current_task():
            self._generation.cancel()
        if self._input_sink is not None:
            self._failure_notice = asyncio.create_task(self._report_failure(self._input_sink))

    async def _report_failure(self, sink: InputSink) -> None:
        try:
            async with asyncio.timeout(_FAILURE_NOTIFY_TIMEOUT):
                await sink.failed()
        except Exception as exc:
            logger.warning("LiveKit could not report a Realtime runtime failure: {}", type(exc).__name__)

    def _stop_input(self) -> None:
        self._input_generation += 1
        self._input.close()
        if self._commit_future is not None:
            self._commit_future.cancel()

    def _on_user_state(self, event: UserStateChangedEvent) -> None:
        settings = self._settings
        if (
            self._closed
            or not self._started
            or self._input_clear_generation is not None
            or settings is None
            or not settings.server_vad
        ):
            return
        started = event.new_state == "speaking"
        stopped = self._vad_turn_open and event.old_state == "speaking" and event.new_state == "listening"
        if not (started or stopped):
            return
        self._vad_turn_open = started
        detector = self._session.vad if self._session is not None else None
        boundary = detector.boundary if isinstance(detector, RealtimeVAD) else None
        event_type = vad.VADEventType.START_OF_SPEECH if started else vad.VADEventType.END_OF_SPEECH
        offset_ms = boundary[1] if boundary is not None and boundary[0] == event_type else None
        previous = self._vad_tail
        generation = self._input_generation
        self._vad_tail = asyncio.create_task(self._deliver_vad(previous, generation, started, offset_ms))

    async def _deliver_vad(
        self, previous: asyncio.Task | None, generation: int, started: bool, offset_ms: int | None
    ) -> None:
        try:
            if previous is not None:
                await previous
            if generation != self._input_generation or self._input_sink is None or self._closed:
                return
            if started:
                await self._input_sink.speech_started(offset_ms)
            else:
                await self._input_sink.speech_stopped(offset_ms)
                transcript = await self._commit_native(generation=generation)
                if generation == self._input_generation and not self._closed:
                    await self._input_sink.transcript(transcript)
        except Exception as exc:
            if self._started and not self._closed:
                logger.warning("LiveKit could not deliver a Realtime input turn: {}", type(exc).__name__)

    async def generate(self, request: ResponseRequest, sink: ResponseSink) -> None:
        """Stream the selected chat model and wait for any synthesized audio."""
        settings, session, output, agent = self._settings, self._session, self._output, self._agent
        if self._closed or not self._started or settings is None or session is None or output is None or agent is None:
            raise RuntimeError("LiveKit Realtime adapter is unavailable")
        if self._generation is not None:
            raise RuntimeError("A LiveKit Realtime response is already running")

        self._generation = asyncio.current_task()
        speech = None
        stream_error: Exception | None = None

        async def words() -> AsyncIterator[str]:
            nonlocal stream_error
            try:
                async for delta in self._stream_response(request, sink):
                    yield delta
            except Exception as exc:
                stream_error = exc

        try:
            if request.modality == "text":
                async for _ in self._stream_response(request, sink):
                    pass
                return

            output.bind(sink.audio, settings.output_rate)
            agent.synthesis_error = None
            speech = session.say(words(), allow_interruptions=False, add_to_chat_ctx=False)
            await speech.wait_for_playout()
            if output.error is not None or agent.synthesis_error is not None:
                sink.speech_failed()
            if error := (output.error or stream_error or agent.synthesis_error or speech.exception()):
                raise error
        except asyncio.CancelledError:
            if speech is not None:
                speech.interrupt(force=True)
                await speech.wait_for_playout()
            raise
        finally:
            output.unbind()
            self._generation = None

    async def _stream_response(self, request: ResponseRequest, sink: ResponseSink) -> AsyncIterator[str]:
        model, config = self._model, self._config
        if model is None or config is None:
            raise RuntimeError("LiveKit Realtime model is unavailable")
        tools = [
            llm.function_tool(_execute_client_tool, raw_schema={key: spec[key] for key in spec if key != "type"})
            for spec in request.tools
        ]
        tool_choice = cast(llm.ToolChoice, request.tool_choice) if tools else NOT_GIVEN
        temperature = request.temperature if request.temperature is not None else config.llm_options.get("temperature")
        max_tokens = request.max_output_tokens
        if max_tokens is None:
            max_tokens = config.llm_options.get("max_tokens")
        options = {
            "temperature": temperature,
            "max_completion_tokens": max_tokens,
        }
        outcome = ProviderOutcome()
        native_timeout = (
            max(outcome.deadlines.first_output, outcome.deadlines.output_idle, outcome.deadlines.terminal_drain) + 1
        )
        token = provider_request.set(
            ProviderRequest(
                outcome,
                frozenset(tool["name"] for tool in request.tools),
                request.tool_choice,
                request.parallel_tool_calls,
                temperature_overridden=request.temperature is not None,
                token_limit_overridden=request.max_output_tokens is not None,
                reasoning_summary=sink.reasoning_summary if request.reasoning_events else None,
            )
        )
        try:
            native_stream = model.chat(
                chat_ctx=_chat_context(request.messages),
                tools=tools,
                tool_choice=tool_choice,
                parallel_tool_calls=request.parallel_tool_calls
                if tools and request.parallel_tool_calls is not None
                else NOT_GIVEN,
                conn_options=APIConnectOptions(max_retry=0, timeout=native_timeout),
                extra_kwargs={key: value for key, value in options.items() if value is not None},
            )
        finally:
            provider_request.reset(token)
        audio_prefix: list[str] | None = [] if request.modality == "audio" else None
        try:
            async with native_stream as stream:
                async for chunk in stream:
                    if not (delta := chunk.delta):
                        continue
                    text = delta.content
                    if text and audio_prefix is not None:
                        audio_prefix.append(text)
                        if has_speakable_text(text):
                            text = "".join(audio_prefix)
                            audio_prefix = None
                        else:
                            text = ""
                    if text:
                        await sink.text(text)
                        yield text
                    for call in delta.tool_calls:
                        await sink.function_call(call.call_id, call.name, call.arguments)
        except Exception as exc:
            if outcome.failure is not None and outcome.failure is not exc:
                raise outcome.failure from exc
            raise
        if outcome.finish_reason is not None:
            sink.provider_finished(outcome.finish_reason)

    async def interrupt(self) -> None:
        """Stop the running response, including any pending LiveKit playback."""
        task = self._generation
        if task is not None and task is not asyncio.current_task():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if self._session is not None and self._started and not self._closed:
            await self._session.interrupt(force=True)

    async def close(self) -> None:
        """Join native shutdown even if a previous caller was cancelled."""
        if self._close_task is None:
            self._closed = True
            self._stop_input()
            self._close_task = asyncio.create_task(self._close_native())
        try:
            await asyncio.shield(self._close_task)
        finally:
            if self._failure_notice is not None and self._failure_notice is not asyncio.current_task():
                await self._failure_notice

    async def _close_native(self) -> None:
        """Stop speech, cancel VAD notifications, and close native services."""
        await self.interrupt()
        if self._vad_tail is not None:
            self._vad_tail.cancel()
            await asyncio.gather(self._vad_tail, return_exceptions=True)
        try:
            if self._session is not None:
                self._session.off("user_state_changed", self._on_user_state)
                self._session.off("close", self._on_native_close)
                await self._session.aclose()
        finally:
            recognizer = self._session.stt if self._session is not None else None
            services = [service for service in (recognizer, self._tts, self._model) if service is not None]
            results = await asyncio.gather(*(service.aclose() for service in services), return_exceptions=True)
            service_errors = []
            for service, result in zip(services, results, strict=True):
                if isinstance(result, BaseException):
                    service_errors.append(result)
                    logger.warning(
                        "LiveKit Realtime failed to close {} ({})", type(service).__name__, type(result).__name__
                    )
        if service_errors:
            raise service_errors[0]
