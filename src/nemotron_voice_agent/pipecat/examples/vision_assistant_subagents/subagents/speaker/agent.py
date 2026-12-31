# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""User-facing Speaker agent for the Vision Assistant Subagents pipeline.

User speech arrives as a Nemotron streaming ASR transcript. For each heard turn,
the ``text-decisions`` service selects the turn action (``respond``, ``think``,
``analyze_attachment``, ``capture_highres``, or ``clarify``), while the Speaker
LLM streams plain spoken text directly to TTS and dispatches any delegated
subagent work once the reply completes.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from loguru import logger
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta
from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMInvocationParams
from pipecat.bus.messages import BusCancelMessage
from pipecat.frames.frames import ErrorFrame, Frame, LLMContextFrame, LLMContextUserTurnFrame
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
    apply_decision_guardrails,
    normalize_turn_action,
    parse_fallback_envelope,
)
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.vlm_client import with_thinking
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.input import (
    RealtimeInputGeneration,
    bind_manual_response,
    bind_user_input,
)
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.llm import TurnAdmission
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.native_terminal import NativeRealtimeTerminal
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.protocol import REALTIME_RESPONSE_OWNER
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.session import apply_realtime_generation_settings
from nemotron_voice_agent.pipecat.runtime.utils import parse_env_float, parse_env_int
from nemotron_voice_agent.pipecat.shared.text_decision_client import TextDecisionClient


@dataclass(frozen=True)
class SpeakerDecisionConfig:
    """Configuration for offloading Speaker turn routing to the ``text-decisions`` slot."""

    client: TextDecisionClient
    turn_action_instructions: str
    turn_action_criteria: dict[str, str]
    media_action_instructions: str
    media_action_criteria: dict[str, str]
    action_directives: dict[str, str]
    live_camera_instructions: str = ""
    live_camera_criteria: dict[str, str] | None = None
    missing_upload_instructions: str = ""
    missing_upload_criteria: dict[str, str] | None = None
    camera_off_directive: str = ""
    recent_turns: int = 4
    min_confidence: float = 0.5


def _extract_message_text(message: dict[str, Any]) -> str:
    """Return plain text from an OpenAI-style chat message."""
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
        ]
        return " ".join(part.strip() for part in parts if part.strip()).strip()
    return ""


class SubagentsSpeakerVisionService(NvidiaLLMService):
    """Plain-text Speaker LLM service paired with ``text-decisions`` turn routing."""

    def __init__(
        self,
        *,
        admit_turn: TurnAdmission | None = None,
        media_analysis_prompt_handler: Callable[[str, str, str, str], Awaitable[None]] | None = None,
        uploaded_attachment_available: Callable[[], bool] | None = None,
        attachment_pending: Callable[[], bool] | None = None,
        thinking_handler: Callable[[str, str], Awaitable[None]] | None = None,
        highres_capture_handler: Callable[[str], Awaitable[None]] | None = None,
        visual_status_provider: Callable[[], str] | None = None,
        camera_on_provider: Callable[[], bool] | None = None,
        media_findings_provider: Callable[[], str] | None = None,
        user_turn_handler: Callable[[str], Awaitable[None]] | None = None,
        decision_config: SpeakerDecisionConfig | None = None,
        fallback_envelope_contract: str = "",
        fallback_missing_upload_response: str = "",
        voice_emotion_provider: Callable[[], str | None] | None = None,
        **kwargs,
    ) -> None:
        """Wire the subagent dispatch callbacks, live-view providers, and decision client."""
        super().__init__(**kwargs)
        self._admit_turn = admit_turn
        self._realtime_turn = NativeRealtimeTerminal() if admit_turn is not None else None
        if self._realtime_turn is not None:
            self.add_extension(self._realtime_turn)
        self._media_analysis_prompt_handler = media_analysis_prompt_handler
        self._uploaded_attachment_available = uploaded_attachment_available
        self._attachment_pending = attachment_pending
        self._thinking_handler = thinking_handler
        self._highres_capture_handler = highres_capture_handler
        self._visual_status_provider = visual_status_provider
        self._camera_on_provider = camera_on_provider
        self._media_findings_provider = media_findings_provider
        self._user_turn_handler = user_turn_handler
        self._decision_config = decision_config
        self._fallback_envelope_contract = fallback_envelope_contract
        self._fallback_missing_upload_response = fallback_missing_upload_response
        self._voice_emotion_provider = voice_emotion_provider
        self._heard_turn = ""
        self._turn_instruction = ""
        self._turn_live_view = ""
        self._turn_voice_emotion = ""
        self._turn_json_mode = False

    async def cleanup(self) -> None:
        """Close the text-decisions client when the pipeline shuts down."""
        await super().cleanup()
        if self._decision_config is not None:
            await self._decision_config.client.aclose()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Record each heard user turn before the context frame that answers it arrives."""
        if self._admit_turn is not None and self._realtime_turn is not None and isinstance(frame, LLMContextFrame):
            admitted, owner = await self._admit_turn(frame.speculation, frame.metadata.get(REALTIME_RESPONSE_OWNER))
            if admitted:
                with self._realtime_turn.track(owner):
                    await super().process_frame(frame, direction)
            return
        if isinstance(frame, LLMContextUserTurnFrame) and not frame.speculation:
            self._heard_turn = frame.text.strip()
            if self._heard_turn and self._user_turn_handler is not None:
                try:
                    await self._user_turn_handler(self._heard_turn)
                except Exception as exc:
                    logger.warning(f"Speaker user-turn handler failed: {exc}")
        await super().process_frame(frame, direction)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        """Carry Speaker response ownership across the worker bus."""
        if self._realtime_turn is not None:
            self._realtime_turn.tag(frame)
        await super().push_frame(frame, direction)

    def build_chat_completion_params(self, params_from_context: OpenAILLMInvocationParams) -> dict:
        """Attach fresh live-camera context, voice emotion, or action directives to the user turn."""
        params = super().build_chat_completion_params(params_from_context)
        if (
            not self._turn_live_view
            and not self._turn_voice_emotion
            and not self._turn_instruction
            and not self._turn_json_mode
        ):
            return params
        messages = [dict(m) for m in (params.get("messages") or [])]
        if messages and messages[-1].get("role") == "user":
            content = messages[-1].get("content")
            if isinstance(content, str):
                if self._turn_live_view:
                    content = f"{self._turn_live_view}\n\n{content}"
                if self._turn_voice_emotion:
                    content = f"{content} {self._turn_voice_emotion}"
                if self._turn_instruction:
                    content = f"{content}\n\n{self._turn_instruction}"
                messages[-1]["content"] = content
            elif isinstance(content, list):
                parts = list(content)
                if self._turn_live_view:
                    parts.insert(0, {"type": "text", "text": f"{self._turn_live_view}\n\n"})
                if self._turn_voice_emotion:
                    parts.append({"type": "text", "text": f" {self._turn_voice_emotion}"})
                if self._turn_instruction:
                    parts.append({"type": "text", "text": f"\n\n{self._turn_instruction}"})
                messages[-1]["content"] = parts
        elif self._turn_instruction:
            messages.append({"role": "user", "content": self._turn_instruction})
        params["messages"] = messages
        if self._turn_json_mode:
            params["response_format"] = {"type": "json_object"}
        return params

    async def get_chat_completions(self, context: LLMContext) -> AsyncIterator[ChatCompletionChunk]:
        """Route a heard turn via ``text-decisions`` (or JSON envelope fallback) and stream speech."""
        transcript, self._heard_turn = self._heard_turn, ""
        action, media_action, missing_upload, needs_live_camera = "respond", "none", False, False
        effective_transcript = self._merge_trailing_user_turn(context, transcript) if transcript else ""
        use_envelope_fallback = bool(
            effective_transcript and self._decision_config is None and self._fallback_envelope_contract
        )
        if effective_transcript:
            self._turn_voice_emotion = (
                self._voice_emotion_provider() or "" if self._voice_emotion_provider is not None else ""
            )
            if use_envelope_fallback:
                self._turn_json_mode = True
                self._turn_instruction = self._fallback_envelope_contract
                self._turn_live_view = self._format_live_view(directive_on_camera_off=False)
            else:
                action, media_action, missing_upload, needs_live_camera = await self._decide_turn(
                    context, effective_transcript
                )
                self._turn_instruction = self._directive_for_action(action, missing_upload=missing_upload)
                self._turn_live_view = self._format_live_view() if (action == "respond" and needs_live_camera) else ""
                if action == "capture_highres":
                    await self._dispatch(action, effective_transcript, media_action)
        else:
            self._turn_instruction = ""
            self._turn_live_view = ""
            self._turn_voice_emotion = ""
            self._turn_json_mode = False
        try:
            stream = await super().get_chat_completions(context)
        finally:
            self._turn_instruction = ""
            self._turn_live_view = ""
            self._turn_voice_emotion = ""
            self._turn_json_mode = False
        if self._realtime_turn is not None:
            stream = self._realtime_turn.observe(stream)
        if use_envelope_fallback:
            return self._stream_fallback_envelope(stream, effective_transcript)
        if effective_transcript:
            return self._stream_decided_turn(stream, action, effective_transcript, media_action)
        return stream

    def _format_live_view(self, *, directive_on_camera_off: bool = True) -> str:
        """Build the per-turn live camera note from the current camera state."""
        if self._camera_on():
            live_view = self._live_view()
            return f"[Live camera right now: {live_view}]" if live_view else ""
        if not directive_on_camera_off:
            return "[Live camera right now: Camera is OFF.]"
        if self._decision_config and self._decision_config.camera_off_directive:
            return self._decision_config.camera_off_directive
        return ""

    async def _decide_turn(self, context: LLMContext, transcript: str) -> tuple[str, str, bool, bool]:
        """Query the configured text-decisions service, defaulting to ``respond`` if unavailable."""
        cfg = self._decision_config
        camera_on = self._camera_on()
        if cfg is None:
            return "respond", "none", False, camera_on
        live_view = self._live_view() if camera_on else "Camera is OFF — no live view."
        upload_available = self._upload_available()
        upload_pending = self._upload_pending()
        findings = self._media_findings() if (upload_available and not upload_pending) else ""
        if upload_pending:
            upload_status = "PENDING (file uploaded, not yet analyzed)"
        elif upload_available:
            upload_status = "ANALYZED (file already analyzed)"
        else:
            upload_status = "NONE (no file has been uploaded)"

        state = {
            "latest_user_utterance": transcript,
            "recent_conversation": self._recent_history(context, cfg.recent_turns),
            "camera_on": camera_on,
            "live_webcam_view": live_view,
            "uploaded_attachment_status": upload_status,
            "uploaded_attachment_analysis": findings,
        }
        questions: dict[str, Any] = {
            "turn_action": {
                "type": "choice",
                "instructions": cfg.turn_action_instructions,
                "criteria": cfg.turn_action_criteria,
            },
            "media_analysis_action": {
                "type": "choice",
                "instructions": cfg.media_action_instructions,
                "criteria": cfg.media_action_criteria,
            },
        }
        if cfg.live_camera_instructions and cfg.live_camera_criteria:
            questions["needs_live_camera"] = {
                "type": "choice",
                "instructions": cfg.live_camera_instructions,
                "criteria": cfg.live_camera_criteria,
            }
        if not upload_available and cfg.missing_upload_instructions and cfg.missing_upload_criteria:
            questions["missing_upload"] = {
                "type": "choice",
                "instructions": cfg.missing_upload_instructions,
                "criteria": cfg.missing_upload_criteria,
            }
        result = await cfg.client.decide(state=state, questions=questions)
        if result is None:
            logger.warning("Text decision unavailable; defaulting turn_action to respond")
            return "respond", "none", False, camera_on
        raw_action = result.choice("turn_action", "respond")
        turn_conf = result.confidence("turn_action")
        if raw_action != "respond" and turn_conf is not None and turn_conf < cfg.min_confidence:
            logger.info(
                f"Speaker text-decision below threshold: raw_action={raw_action}, "
                f"conf={turn_conf:.2f} < threshold={cfg.min_confidence:.2f}; defaulting to respond"
            )
            raw_action = "respond"
        raw_media = result.choice("media_analysis_action", "none")
        needs_live_camera = (
            result.choice("needs_live_camera", "no") == "yes" if "needs_live_camera" in questions else camera_on
        )
        action, media_action, missing_upload = apply_decision_guardrails(
            raw_action,
            raw_media,
            camera_on=camera_on,
            upload_available=upload_available,
            upload_pending=upload_pending,
        )
        if normalize_turn_action(raw_action) == "capture_highres" and not camera_on:
            needs_live_camera = True
        if not upload_available and action == "clarify" and result.choice("missing_upload") == "yes":
            missing_upload = True
        logger.info(
            f"Speaker text-decision: action={action} (raw={raw_action}), media_action={media_action}, "
            f"needs_live_camera={needs_live_camera}, conf={result.confidence('turn_action')}, "
            f"latency_ms={result.latency_ms:.1f}, camera_on={camera_on}"
        )
        return action, media_action, missing_upload, needs_live_camera

    def _directive_for_action(self, action: str, *, missing_upload: bool) -> str:
        """Return the concise per-turn directive for a non-respond action."""
        cfg = self._decision_config
        if cfg is None or action == "respond":
            return ""
        if missing_upload:
            return cfg.action_directives.get("missing_upload", "")
        return cfg.action_directives.get(action, "")

    def _merge_trailing_user_turn(self, context: LLMContext, fallback: str) -> str:
        """Merge consecutive trailing user messages when VAD splits one utterance across turns."""
        non_system = [
            m for m in context.get_messages() if isinstance(m, dict) and m.get("role") in ("user", "assistant")
        ]
        trailing: list[str] = []
        for msg in reversed(non_system):
            if msg.get("role") != "user":
                break
            text = _extract_message_text(msg)
            if text:
                trailing.append(text)
        if not trailing:
            return fallback
        trailing.reverse()
        return " ".join(trailing)

    def _recent_history(self, context: LLMContext, max_turns: int) -> list[dict[str, str]]:
        """Extract recent user/assistant turns prior to the trailing user utterance(s)."""
        if max_turns <= 0:
            return []
        non_system = [
            m for m in context.get_messages() if isinstance(m, dict) and m.get("role") in ("user", "assistant")
        ]
        end = len(non_system)
        while end > 0 and non_system[end - 1].get("role") == "user":
            end -= 1
        prior = non_system[:end]
        history: list[dict[str, str]] = []
        for msg in prior[-max_turns:]:
            text = _extract_message_text(msg)
            if text:
                history.append({"role": str(msg["role"]), "content": text})
        return history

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

    def _media_findings(self) -> str:
        if self._media_findings_provider is None:
            return ""
        try:
            return self._media_findings_provider().strip()
        except Exception as exc:
            logger.debug(f"Speaker media findings unavailable: {exc}")
            return ""

    def _upload_pending(self) -> bool:
        check = self._attachment_pending or self._uploaded_attachment_available
        return bool(check()) if check is not None else False

    def _upload_available(self) -> bool:
        return self._uploaded_attachment_available is not None and bool(self._uploaded_attachment_available())

    async def _stream_decided_turn(
        self,
        stream: AsyncIterator[ChatCompletionChunk],
        action: str,
        transcript: str,
        media_action: str,
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Stream plain-text Speaker tokens immediately, then dispatch any delegated action."""
        response_chars = 0
        async for chunk in stream:
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta is not None and delta.content:
                response_chars += len(delta.content)
            yield chunk
        logger.info(
            f"Speaker turn (text-decisions): action={action}, transcript_chars={len(transcript)}, "
            f"response_chars={response_chars}, camera_on={self._camera_on()}"
        )
        if action != "capture_highres":
            await self._dispatch(action, transcript, media_action)

    async def _stream_fallback_envelope(
        self,
        stream: AsyncIterator[ChatCompletionChunk],
        transcript: str,
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Parse the fallback JSON envelope when ``text-decisions`` is unavailable."""
        raw_parts: list[str] = []
        template_chunk: ChatCompletionChunk | None = None
        async for chunk in stream:
            template_chunk = chunk
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta is not None and delta.content:
                raw_parts.append(delta.content)
        if self._realtime_turn is not None and self._realtime_turn.tool_dispatch_blocked:
            return
        raw_text = "".join(raw_parts)
        spoken, action, media_action, query = parse_fallback_envelope(
            raw_text,
            transcript=transcript,
            camera_on=self._camera_on(),
            upload_available=self._upload_available(),
            upload_pending=self._upload_pending(),
            missing_upload_response=self._fallback_missing_upload_response,
        )
        if action == "capture_highres":
            await self._dispatch(action, query, media_action)
        if spoken:
            yield ChatCompletionChunk(
                id=template_chunk.id if template_chunk else "fallback",
                object="chat.completion.chunk",
                created=template_chunk.created if template_chunk else 0,
                model=template_chunk.model if template_chunk else self._settings.model,
                choices=[Choice(index=0, delta=ChoiceDelta(role="assistant", content=spoken), finish_reason="stop")],
            )
        logger.info(
            f"Speaker turn (fallback-envelope): action={action}, transcript_chars={len(transcript)}, "
            f"response_chars={len(spoken)}, camera_on={self._camera_on()}"
        )
        if action != "capture_highres":
            await self._dispatch(action, query, media_action)

    async def _dispatch(self, action: str, transcript: str, media_action: str) -> None:
        """Hand delegated work to its subagent; spoken-only actions start none."""
        if self._realtime_turn is not None and self._realtime_turn.tool_dispatch_blocked:
            return
        try:
            if action == "think" and self._thinking_handler is not None:
                await self._thinking_handler(transcript, "")
            elif action == "analyze_attachment" and self._media_analysis_prompt_handler is not None:
                await self._media_analysis_prompt_handler(
                    transcript,
                    transcript,
                    media_action or "new",
                    "uploaded_attachment",
                )
            elif action == "capture_highres" and self._highres_capture_handler is not None:
                await self._highres_capture_handler(transcript)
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
        admit_turn: TurnAdmission | None = None,
        input_generation: RealtimeInputGeneration | None = None,
        api_key: str,
        base_url: str,
        model_id: str,
        extra_params: dict[str, Any] | None = None,
        realtime_session_view: dict[str, Any] | None = None,
        media_analysis_prompt_handler: Callable[[str, str, str, str], Awaitable[None]] | None = None,
        uploaded_attachment_available: Callable[[], bool] | None = None,
        attachment_pending: Callable[[], bool] | None = None,
        thinking_handler: Callable[[str, str], Awaitable[None]] | None = None,
        highres_capture_handler: Callable[[str], Awaitable[None]] | None = None,
        visual_status_provider: Callable[[], str] | None = None,
        camera_on_provider: Callable[[], bool] | None = None,
        media_findings_provider: Callable[[], str] | None = None,
        user_turn_handler: Callable[[str], Awaitable[None]] | None = None,
        decision_config: SpeakerDecisionConfig | None = None,
        fallback_envelope_contract: str = "",
        fallback_missing_upload_response: str = "",
        voice_emotion_provider: Callable[[], str | None] | None = None,
    ) -> None:
        """Initialize the bus-bridged Speaker agent with reasoning disabled for low latency."""
        settings = NvidiaLLMSettings(
            model=model_id,
            max_tokens=parse_env_int("SPEAKER_MAX_TOKENS", 2048, min_value=64),
            temperature=parse_env_float("SPEAKER_TEMPERATURE", 0.7, min_value=0.0),
            top_p=parse_env_float("SPEAKER_TOP_P", 0.95, min_value=0.0),
            extra=with_thinking(extra_params, False),
        )
        apply_realtime_generation_settings(settings, realtime_session_view)
        speaker_llm = SubagentsSpeakerVisionService(
            api_key=api_key,
            admit_turn=admit_turn,
            base_url=base_url,
            settings=settings,
            media_analysis_prompt_handler=media_analysis_prompt_handler,
            uploaded_attachment_available=uploaded_attachment_available,
            attachment_pending=attachment_pending,
            thinking_handler=thinking_handler,
            highres_capture_handler=highres_capture_handler,
            visual_status_provider=visual_status_provider,
            camera_on_provider=camera_on_provider,
            media_findings_provider=media_findings_provider,
            user_turn_handler=user_turn_handler,
            decision_config=decision_config,
            fallback_envelope_contract=fallback_envelope_contract,
            fallback_missing_upload_response=fallback_missing_upload_response,
            voice_emotion_provider=voice_emotion_provider,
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
        if input_generation is not None:
            bind_user_input(user_aggregator, input_generation, streaming_asr=False)
        elif admit_turn is not None:
            bind_manual_response(user_aggregator)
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
