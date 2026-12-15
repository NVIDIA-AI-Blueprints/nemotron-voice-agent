# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared pipeline helpers used by all cascaded pipeline variants."""

import asyncio

from loguru import logger
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import Frame, InterruptionFrame
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.serializers.protobuf import ProtobufFrameSerializer
from pipecat.services.nvidia.llm import NvidiaLLMService
from pipecat.transports.base_transport import TransportParams
from pipecat.turns.user_mute import MuteUntilFirstBotCompleteUserMuteStrategy
from pipecat.turns.user_stop import (
    SpeechTimeoutUserTurnStopStrategy,
    TurnAnalyzerUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.context.llm_context_summarization import (
    DEFAULT_SUMMARIZATION_PROMPT,
    LLMContextSummarizationUtil,
)

from nemotron_voice_agent.pipecat.runtime.utils import parse_env_bool, parse_env_float, parse_env_int

# Smart Turn silence fallback default (seconds); override via SMART_TURN_STOP_SECS.
# Pipecat's stock default is 3.0s.
SMART_TURN_FALLBACK_SECS = 1.0

# Magpie TTS (nemo-speech) accepts sample_rate_hz in [8000, 22050] or 0 (auto).
# Use Magpie's native max for output. Pipecat's default out rate (24000) is rejected.
PIPELINE_AUDIO_IN_SAMPLE_RATE = 16000
PIPELINE_AUDIO_OUT_SAMPLE_RATE = 22050


def build_pipeline_params(**kwargs) -> PipelineParams:
    """Build PipelineParams with Magpie-safe audio sample rates."""
    kwargs.setdefault("audio_in_sample_rate", PIPELINE_AUDIO_IN_SAMPLE_RATE)
    kwargs.setdefault("audio_out_sample_rate", PIPELINE_AUDIO_OUT_SAMPLE_RATE)
    return PipelineParams(**kwargs)


def build_smart_turn_analyzer() -> LocalSmartTurnAnalyzerV3:
    """Return LocalSmartTurnAnalyzerV3 with the configurable silence fallback."""
    stop_secs = parse_env_float("SMART_TURN_STOP_SECS", SMART_TURN_FALLBACK_SECS, min_value=0.0)
    return LocalSmartTurnAnalyzerV3(params=SmartTurnParams(stop_secs=stop_secs))


def build_smart_turn_stop_strategies(*, wait_for_transcript: bool = True) -> list[TurnAnalyzerUserTurnStopStrategy]:
    """Return the shared Smart Turn stop strategy."""
    return [
        TurnAnalyzerUserTurnStopStrategy(
            turn_analyzer=build_smart_turn_analyzer(),
            wait_for_transcript=wait_for_transcript,
        )
    ]


def build_user_mute_strategies(welcome_enabled: bool) -> list[MuteUntilFirstBotCompleteUserMuteStrategy]:
    """Return the user-mute strategy, or none when there is no welcome message.

    ``MuteUntilFirstBotCompleteUserMuteStrategy`` keeps the user muted until the
    bot finishes its first turn. When the welcome message is off the bot waits
    for the user, so that first turn never happens and muting would deadlock —
    return an empty list instead.
    """
    if not welcome_enabled:
        return []
    return [MuteUntilFirstBotCompleteUserMuteStrategy()]


def runner_protocol(runner_args: RunnerArguments) -> str:
    """Return the wire protocol for this session (``rtvi`` or ``realtime``)."""
    body = runner_args.body if isinstance(getattr(runner_args, "body", None), dict) else {}
    protocol = str(body.get("protocol") or "").strip().lower()
    return protocol if protocol else "rtvi"


def with_realtime_observers(*observers, transport=None) -> list:
    """Append the Realtime lifecycle observer when the transport speaks Realtime.

    Example::

        observers=with_realtime_observers(latency_observer, transport=transport)
    """
    out = list(observers)
    if transport is None:
        return out
    from nemotron_voice_agent.pipecat.runtime.gateways.realtime.transport import realtime_lifecycle_observer

    realtime_obs = realtime_lifecycle_observer(transport)
    if realtime_obs is not None:
        out.append(realtime_obs)
    return out


class WebClientFrameSerializer(ProtobufFrameSerializer):
    """Protobuf serializer for ``@pipecat-ai/websocket-transport``, which decodes only audio and message frames.

    The client stops playback on RTVI interruption messages, so the raw
    ``InterruptionFrame`` would only fail to deserialize there.
    """

    async def serialize(self, frame: Frame) -> str | bytes | None:
        """Skip interruption frames; serialize the rest as usual."""
        if isinstance(frame, InterruptionFrame):
            return None
        return await super().serialize(frame)


def _ms_metric(key: str, label: str, secs: float) -> dict:
    return {"key": key, "label": label, "value": round(secs * 1000, 3), "unit": "ms"}


def turn_taking_latency_secs(breakdown) -> float | None:
    """Measure VAD stop to LLM request for any configured turn strategy."""
    endpointing = next(
        (item for item in breakdown.contributions if item.key == "endpointing_wait"),
        None,
    )
    llm_inference = next(
        (item for item in breakdown.contributions if item.key == "llm_inference"),
        None,
    )
    if endpointing is None or llm_inference is None:
        return None
    vad_stop_time = endpointing.start_time + endpointing.duration_secs
    latency = llm_inference.start_time - vad_stop_time
    return latency if latency >= 0 else None


def latency_metric_group(turn: int, latency_secs: float, breakdown) -> dict:
    """Build the ``metric-group`` server message the Metrics Board summarizes for one user→bot turn."""
    metrics = [_ms_metric("total_latency_ms", "Total Latency", latency_secs)]
    if breakdown.user_turn_secs is not None:
        metrics.append(_ms_metric("user_turn_ms", "User Turn", breakdown.user_turn_secs))
    if (turn_taking_latency := turn_taking_latency_secs(breakdown)) is not None:
        metrics.append(_ms_metric("turn_taking_latency_ms", "Turn Taking Latency", turn_taking_latency))
    for index, ttfb in enumerate(breakdown.ttfb):
        processor = ttfb.processor.replace("#", "_").replace(" ", "_")
        metrics.append(_ms_metric(f"ttfb_{index}_{processor}", f"{ttfb.processor} TTFB", ttfb.duration_secs))
    if text := breakdown.text_aggregation:
        metrics.append(_ms_metric("text_aggregation_ms", f"{text.processor} Text Aggregation", text.duration_secs))
    return {
        "type": "metric-group",
        "group_id": f"turn-{turn}",
        "group_label": f"Turn {turn}",
        "category": "latency",
        "source": "UserBotLatencyObserver",
        "metrics": metrics,
    }


def realtime_client_tools_enabled(transport) -> bool:
    """Return whether the Realtime client registered tools through ``session.tools``."""
    from nemotron_voice_agent.pipecat.runtime.gateways.realtime.client_tools import RealtimeClientTools

    return isinstance(getattr(transport, "_realtime_client_tools", None), RealtimeClientTools)


def add_realtime_client_tools(
    llm, transport, tools_schema: ToolsSchema | None, *, trusted_tool_names=()
) -> ToolsSchema | None:
    """Offer the Realtime client's ``session.tools`` to ``llm``.

    Client tools run on the Realtime client, so their handler waits for the
    client's ``function_call_output``. Returns ``tools_schema`` with the client
    tools added, or unchanged when the session registered none (always for RTVI).
    """
    if not realtime_client_tools_enabled(transport):
        return tools_schema
    from nemotron_voice_agent.pipecat.runtime.gateways.realtime.transport import realtime_client_tools

    client_tools = realtime_client_tools(transport)
    combined = client_tools.configure(llm, tools_schema, trusted_tool_names)
    logger.info(f"Registered Realtime client tools: {sorted(client_tools.names)}")
    return combined


def bind_realtime_client_tool_context(transport, context: LLMContext) -> None:
    """Give the Realtime client tools the LLM context that receives their outputs."""
    if not realtime_client_tools_enabled(transport):
        return
    from nemotron_voice_agent.pipecat.runtime.gateways.realtime.transport import realtime_client_tools

    realtime_client_tools(transport).bind_context(context)


def realtime_tool_result_processors(transport) -> list:
    """Return the processors that keep mixed server and client tool rounds client-driven."""
    if not realtime_client_tools_enabled(transport):
        return []
    from nemotron_voice_agent.pipecat.runtime.gateways.realtime.client_tools import RealtimeToolResultPolicy
    from nemotron_voice_agent.pipecat.runtime.gateways.realtime.transport import realtime_client_tools

    return [RealtimeToolResultPolicy(realtime_client_tools(transport))]


def register_session_start_handlers(
    *,
    transport,
    task,
    context,
    runner_args: RunnerArguments,
    intro_prompt: str = "Please introduce yourself to the user.",
    on_start=None,
    welcome_enabled: bool = True,
    intro=None,
) -> None:
    """Start the session using the correct signal for the wire protocol.

    RTVI/WebRTC uses ``on_client_ready``; Realtime uses ``on_client_connected``.
    Both share the same optional ``on_start`` + welcome intro path. When welcome is
    off, skip the intro and (on Realtime) open the client text gate.
    An ``intro`` coroutine function greets in place of ``intro_prompt`` and the LLM run.
    """
    from pipecat.frames.frames import LLMRunFrame

    started = False
    client_ready = False
    pipeline_started = False

    async def _maybe_start_session(source: str) -> None:
        nonlocal started
        if started or not (client_ready and pipeline_started):
            return
        started = True
        logger.info(f"Client session start via {source}")
        if on_start is not None:
            await on_start()
        if not welcome_enabled:
            logger.info("Welcome message disabled; waiting for the user to speak first")
            return
        if intro is not None:
            await intro()
            return
        context.add_message({"role": "user", "content": intro_prompt})
        await task.queue_frames([LLMRunFrame()])

    @task.event_handler("on_pipeline_started")
    async def _on_pipeline_started(worker, frame):  # noqa: ARG001
        nonlocal pipeline_started
        pipeline_started = True
        await _maybe_start_session("client-ready+pipeline-started")

    if runner_protocol(runner_args) == "realtime":
        if not welcome_enabled:
            serializer = getattr(transport, "_realtime_serializer", None)
            conversation = getattr(serializer, "conversation", None)
            if conversation is not None:
                conversation.open_client_text()

        @transport.event_handler("on_client_connected")
        async def _on_realtime_connected(transport_obj, client):  # noqa: ARG001
            nonlocal client_ready
            client_ready = True
            await _maybe_start_session("realtime-transport-connected+pipeline-started")

    else:

        @task.rtvi.event_handler("on_client_ready")
        async def _on_rtvi_ready(rtvi):  # noqa: ARG001
            nonlocal client_ready
            client_ready = True
            await _maybe_start_session("rtvi-client-ready+pipeline-started")


def build_user_aggregator_params(
    welcome_enabled: bool, *, vad_only: bool = False, vad_stop_secs: float = 0.5
) -> LLMUserAggregatorParams:
    """Return user-turn configuration, defaulting to Pipecat smart turn."""
    if not vad_only and not parse_env_bool("USE_SILERO_VAD_TURN_DETECTION", default=False):
        return LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
            user_mute_strategies=build_user_mute_strategies(welcome_enabled),
            user_turn_strategies=UserTurnStrategies(stop=build_smart_turn_stop_strategies()),
        )

    stop_secs = parse_env_float("SILERO_VAD_STOP_SECS", vad_stop_secs, min_value=0.0)
    return LLMUserAggregatorParams(
        vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=stop_secs)),
        user_mute_strategies=build_user_mute_strategies(welcome_enabled),
        user_turn_strategies=UserTurnStrategies(
            stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.0)],
        ),
    )


def build_context_messages(base_prompt: str, system_prompt: str = "") -> list[dict]:
    """Build initial context messages.

    Branch on whether the service defines a ``system_prompt`` (services.yaml):
      * Some models (e.g. reasoning-control variants) require the system role
        to carry only a control directive and put all instructions in the
        user message. When a non-empty ``system_prompt`` is configured, the
        prompt catalog content is placed in a separate ``user`` message.
      * Nano / Super have an empty ``system_prompt``.  Their chat template
        appends tool definitions into the system section alongside whatever
        system content is there, so keeping the assistant instructions in
        the system role is both consistent with the template and preserves
        tool-calling reliability.
    """
    if system_prompt:
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": base_prompt},
        ]
    return [{"role": "system", "content": base_prompt}]


def find_recent_turn_start(messages: list[dict], recent_turns: int) -> int:
    """Return the first message index for the last N user turns."""
    turns_seen = 0
    for index in range(len(messages) - 1, -1, -1):
        msg = messages[index]
        if isinstance(msg, dict) and msg.get("role") == "user":
            turns_seen += 1
            if turns_seen == recent_turns:
                return index
    return 0


async def generate_history_summary(
    *,
    llm: NvidiaLLMService,
    messages_to_summarize: list[dict],
    summary_system_prompt: str = "",
) -> str:
    """Generate a concise text summary for older chat messages."""
    transcript = LLMContextSummarizationUtil.format_messages_for_summary(messages_to_summarize)
    if not transcript.strip():
        raise ValueError("no transcript content available to summarize")

    summary_context = LLMContext(
        messages=[
            {
                "role": "user",
                "content": f"{DEFAULT_SUMMARIZATION_PROMPT}\n\nConversation history:\n{transcript}",
            }
        ]
    )
    summary_coro = llm.run_inference(
        summary_context,
        max_tokens=None,
        system_instruction=summary_system_prompt or None,
    )

    summary_text = await asyncio.wait_for(summary_coro, timeout=45)

    if not summary_text or not summary_text.strip():
        raise ValueError("LLM returned an empty summary")
    return summary_text.strip()


async def apply_pinned_prompt_summary(
    *,
    context: LLMContext,
    llm: NvidiaLLMService,
    preserve_prompt_messages: int,
    recent_turns: int,
    summary_system_prompt: str = "",
) -> None:
    """Summarize old chat turns while preserving the initial prompt messages."""
    if recent_turns < 1:
        return

    messages = list(context.get_messages())
    preserve_count = max(0, preserve_prompt_messages)
    recent_start = find_recent_turn_start(messages[preserve_count:], recent_turns)
    if recent_start <= 0:
        return

    pinned_messages = messages[:preserve_count]
    chat_messages = messages[preserve_count:]
    messages_to_summarize = chat_messages[:recent_start]
    recent_messages = chat_messages[recent_start:]

    if not messages_to_summarize:
        return

    try:
        summary_text = await generate_history_summary(
            llm=llm,
            messages_to_summarize=messages_to_summarize,
            summary_system_prompt=summary_system_prompt,
        )
    except Exception as exc:
        logger.warning(f"Chat history summarization failed; keeping existing context: {exc}")
        return

    if context.get_messages() != messages:
        logger.debug("Skipped applying chat history summary because context changed during summarization")
        return

    summary_message = {
        "role": "user",
        "content": f"Conversation summary of earlier turns: {summary_text}",
    }
    context.set_messages([*pinned_messages, summary_message, *recent_messages])
    logger.info(
        "Applied pinned prompt chat summary "
        f"(preserved={preserve_count}, summarized={len(messages_to_summarize)}, "
        f"recent={len(recent_messages)}, total={len(context.get_messages())})"
    )


async def create_transport(runner_args: RunnerArguments):
    """Create a transport from runner arguments (WebRTC, WebSocket, Realtime, or eval)."""
    from pipecat.runner.types import SmallWebRTCRunnerArguments, WebSocketRunnerArguments

    if isinstance(runner_args, SmallWebRTCRunnerArguments):
        from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

        return SmallWebRTCTransport(
            params=TransportParams(
                audio_in_enabled=True,
                audio_in_sample_rate=PIPELINE_AUDIO_IN_SAMPLE_RATE,
                audio_out_enabled=True,
                audio_out_sample_rate=PIPELINE_AUDIO_OUT_SAMPLE_RATE,
                audio_out_10ms_chunks=parse_env_int("AUDIO_OUT_10MS_CHUNKS", 5),
            ),
            webrtc_connection=runner_args.webrtc_connection,
        )

    if isinstance(runner_args, WebSocketRunnerArguments) and runner_protocol(runner_args) != "realtime":
        from pipecat.evals.transport import EvalTransportParams
        from pipecat.runner.utils import create_transport as create_runner_transport
        from pipecat.serializers.base_serializer import FrameSerializer
        from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams

        return await create_runner_transport(
            runner_args,
            {
                "websocket": lambda: FastAPIWebsocketParams(
                    audio_in_enabled=True,
                    audio_in_sample_rate=PIPELINE_AUDIO_IN_SAMPLE_RATE,
                    audio_out_enabled=True,
                    audio_out_sample_rate=PIPELINE_AUDIO_OUT_SAMPLE_RATE,
                    audio_out_10ms_chunks=parse_env_int("AUDIO_OUT_10MS_CHUNKS", 10),
                    add_wav_header=False,
                    serializer=WebClientFrameSerializer(params=FrameSerializer.InputParams(ignore_rtvi_messages=False)),
                ),
                "eval": lambda: EvalTransportParams(
                    audio_in_enabled=True,
                    audio_in_sample_rate=PIPELINE_AUDIO_IN_SAMPLE_RATE,
                    audio_out_enabled=True,
                    audio_out_sample_rate=PIPELINE_AUDIO_OUT_SAMPLE_RATE,
                    audio_out_10ms_chunks=parse_env_int("AUDIO_OUT_10MS_CHUNKS", 10),
                    add_wav_header=False,
                ),
            },
        )

    websocket = getattr(runner_args, "websocket", None)
    if websocket is None:
        raise TypeError(f"Unsupported runner args type: {type(runner_args)}")

    body = runner_args.body if isinstance(getattr(runner_args, "body", None), dict) else {}
    if runner_protocol(runner_args) == "realtime":
        from nemotron_voice_agent.pipecat.runtime.gateways.realtime.transport import create_realtime_transport

        return create_realtime_transport(
            websocket,
            session_view=body.get("realtime_session_view")
            if isinstance(body.get("realtime_session_view"), dict)
            else None,
            runtime_config=body,
        )

    from pipecat.serializers.base_serializer import FrameSerializer
    from pipecat.transports.websocket.fastapi import (
        FastAPIWebsocketParams,
        FastAPIWebsocketTransport,
    )

    return FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_in_sample_rate=PIPELINE_AUDIO_IN_SAMPLE_RATE,
            audio_out_enabled=True,
            audio_out_sample_rate=PIPELINE_AUDIO_OUT_SAMPLE_RATE,
            audio_out_10ms_chunks=parse_env_int("AUDIO_OUT_10MS_CHUNKS", 10),
            add_wav_header=False,
            serializer=WebClientFrameSerializer(params=FrameSerializer.InputParams(ignore_rtvi_messages=False)),
        ),
    )
