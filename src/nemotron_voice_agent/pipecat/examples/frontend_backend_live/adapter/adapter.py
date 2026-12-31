# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The cascade frontend adapter: serves a live session with speech in, the talker, and speech out."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, Self

from loguru import logger

from nemotron_voice_agent.core.fbl_prompts import Prompts
from nemotron_voice_agent.core.fbl_requests import PromptPart
from nemotron_voice_agent.core.live.protocol import SessionConfig
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.adapter.pipeline_host import PipelineHost
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.adapter.readiness import EndpointReadiness
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.attachment import (
    export_attachment,
    restore_attachment,
    resume_presentation,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.config_manager.schema import LiveConfig, ModelEndpoint
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.decision_models import frontend_decision_models
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.frontend import FrontendSpec, build_frontend
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.media.services import (
    build_stt,
    build_tts,
    named_mode,
    speech_server,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.media.turns import SmartTurn
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.talker import (
    LLM_SERVICES,
    RESPONSE_FORMATS,
    JsonSchema,
    RoutingFormat,
    TalkerChat,
)
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.voice import Voice
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.voice import resolve_realtime_tts_voice
from nemotron_voice_agent.pipecat.shared.pipeline_utils import PIPELINE_AUDIO_IN_SAMPLE_RATE
from nemotron_voice_agent.pipecat.shared.prewarm import get_tts_config

if TYPE_CHECKING:
    from nemotron_voice_agent.core.delegation_contract import DelegationPort
    from nemotron_voice_agent.core.live.ports import MediaConnection, SessionPort
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.adapter.contract import (
        ServiceCatalog,
        ServiceReadiness,
    )
    from nemotron_voice_agent.pipecat.examples.frontend_backend_live.frontend import Frontend

LIVE_AUDIO_IN_RATE = PIPELINE_AUDIO_IN_SAMPLE_RATE


def own_instructions(config: SessionConfig) -> str | None:
    """Return the session's instructions, or ``None`` when they are unset or blank."""
    return config.instructions if (config.instructions or "").strip() else None


def seed_messages(config: SessionConfig, instructions: str) -> list[dict]:
    """Return the talker's starting context: its instructions, then the client's input history."""
    messages = [{"role": "system", "content": instructions}]
    for item in config.input:
        part = item["content"][0]
        messages.append({"role": item["role"], "content": part["text"]})
    return messages


def listed_voice(voice_id: str, tts: Mapping[str, Any]) -> str:
    """Return the voice to speak for the custom ``voice_id``, checked with ``resolve_realtime_tts_voice``.

    ``tts`` is the text-to-speech's catalog entry; when its voice list is empty, the entry's own voice, if any, wins.
    """
    server, function_id, model = speech_server(tts), str(tts.get("function_id") or ""), str(tts.get("model") or "")
    own = str(tts.get("voice_id") or "")
    # Listed with its own voice first, so the cached names are this model's even when the catalog's first TTS is not.
    if not get_tts_config(server, own, function_id, model).get("voices"):
        spoken = own or voice_id
        if voice_id != own:
            logger.warning(f"TTS voice catalog empty at {server}; cannot verify {voice_id!r}; using {spoken!r}")
        return spoken
    selection = {"tts_voice_id": voice_id, "tts_server": server, "tts_function_id": function_id, "tts_model": model}
    return resolve_realtime_tts_voice(selection, voice_was_set=True) or voice_id


@dataclass(frozen=True)
class CascadeAdapterSettings:
    """The validated ``frontend.cascade`` block and what its names pick: ``CascadeAdapter.Settings``."""

    live: LiveConfig
    talkers: Callable[[str], type[TalkerChat]]
    turn_end: SmartTurn
    response_formats: Callable[[str], RoutingFormat]
    message_text: Callable[[dict], str]

    @classmethod
    def parse(
        cls,
        block: Mapping[str, Any],
        *,
        pick: Callable[..., Any],
        message_text: Callable[[dict], str],
        prompts: Prompts,
    ) -> Self:
        """Validate the ``frontend.cascade`` block and pick each name it gives, so a bad value fails the root's read."""
        live = LiveConfig.model_validate(block)
        talkers = partial(pick, LLM_SERVICES, kind="talker_style")
        for style in live.talker_style.values():
            talkers(style)
        prompts.text("Talker", live.prompt)
        return cls(
            live=live,
            talkers=talkers,
            turn_end=SmartTurn(live.speech),
            response_formats=partial(pick, RESPONSE_FORMATS, kind="response_format"),
            message_text=message_text,
        )


class CascadeAdapter(PipelineHost):
    """Serves one live session with the cascade."""

    Settings: ClassVar[type[CascadeAdapterSettings]] = CascadeAdapterSettings

    def __init__(
        self,
        config: SessionConfig,
        transport: str,
        connection,
        *,
        live_config: LiveConfig,
        frontend_endpoint: ModelEndpoint,
        instructions: str,
        prompts: Prompts,
        stt,
        tts,
        item_text: Callable[[dict], str],
        user_params,
        talker: type[TalkerChat] = TalkerChat,
        response_format: RoutingFormat = RESPONSE_FORMATS[JsonSchema.name],
        preset_routing: str = "",
        self_hosted_recipe: str | None = None,
    ):
        """Hold everything the session needs; nothing runs until :meth:`start`."""
        super().__init__()
        self.config, self.live_config = config, live_config
        self.delegation: DelegationPort | None = None
        self.transport, self.connection, self.frontend_endpoint = transport, connection, frontend_endpoint
        self.instructions, self.stt, self.tts, self.user_params = instructions, stt, tts, user_params
        self.prompts, self.talker = prompts, talker
        self.item_text, self.response_format = item_text, response_format
        self.preset_routing = preset_routing
        self.self_hosted_recipe = self_hosted_recipe
        self.frontend: Frontend | None = None
        self.voice: Voice | None = None
        self._closed = False

    @classmethod
    def from_config(
        cls,
        session: SessionConfig,
        transport: str,
        connection: MediaConnection | None,
        settings: CascadeAdapterSettings,
        catalog: ServiceCatalog,
        prompts: Prompts,
    ) -> CascadeAdapter:
        """Build one session's adapter: its talker, instructions and speech services, with a custom voice checked."""
        live = settings.live
        voice, tts_entry = session.audio.output.voice, catalog.service("tts")
        overrides = {"tts_voice_id": listed_voice(voice["id"], tts_entry)} if isinstance(voice, dict) else {}
        endpoint = catalog.model(live.slot, overrides)
        custom_instructions = own_instructions(session)
        return cls(
            session,
            transport,
            connection,
            live_config=live,
            frontend_endpoint=endpoint,
            instructions=custom_instructions or prompts.text("Talker", live.prompt),
            preset_routing=prompts.preset_routing(live.prompt) if custom_instructions is None else "",
            prompts=prompts,
            stt=build_stt(overrides, catalog.service("asr")),
            tts=build_tts(overrides, tts_entry),
            item_text=settings.message_text,
            user_params=(
                None if live.decision_models.audio.enabled else settings.turn_end.user_params(welcome_enabled=False)
            ),
            talker=settings.talkers(live.style_of(endpoint.service_key)),
            response_format=settings.response_formats(endpoint.response_format),
            self_hosted_recipe=catalog.self_hosted_recipe,
        )

    @classmethod
    def describe(cls, settings: CascadeAdapterSettings, catalog: ServiceCatalog) -> dict:
        """Return the adapter's half of ``GET /v1/live/info``: its talker, and its speech settings and TTS mode."""
        live = settings.live
        endpoint = catalog.model(live.slot)
        tts_mode = named_mode(catalog.service("tts").get("synthesis_mode")).synthesis_mode
        return {
            "frontend": {
                "talker_style": live.style_of(endpoint.service_key),
                "slot": live.slot,
                "model": endpoint.model,
                "base_url": endpoint.base_url,
                "prompt": live.prompt,
            },
            "speech": {"tts_mode": tts_mode, **settings.turn_end.describe()},
        }

    @classmethod
    def readiness(cls, settings: CascadeAdapterSettings, catalog: ServiceCatalog) -> ServiceReadiness:
        """Return the readiness check of the speech-to-text, the text-to-speech and the talker's model."""
        slot = settings.live.slot
        return EndpointReadiness(
            {
                "asr": speech_server(catalog.service("asr")),
                "tts": speech_server(catalog.service("tts")),
                slot: catalog.model(slot).base_url,
            }
        )

    async def start(self, session: SessionPort, delegation: DelegationPort) -> None:
        """Build the frontend on the session's edges, start the voice, and return once the pipeline runs."""
        self.session, self.delegation = session, delegation
        live = self.live_config
        decisions = await frontend_decision_models(live.decision_models, self.self_hosted_recipe)
        if self._closed:
            return
        talker = self.talker.from_config(self.frontend_endpoint, live.reliability, self.response_format)
        if self.user_params is None:
            self.user_params = SmartTurn(live.speech).user_params(welcome_enabled=False, audio_decision=decisions.audio)
        spec = FrontendSpec(
            config=live,
            talker=talker,
            prompts=self.prompts.cascade,
            lines=self.prompts.lines,
            seed=seed_messages(self.config, self.instructions),
            stt=self.stt,
            tts=self.tts,
            user_params=self.user_params,
            text_decision=decisions.text,
            delegation=delegation,
            item_text=self.item_text,
            preset_routing=self.preset_routing,
        )
        edges = self.edges(
            transport=self.transport,
            connection=self.connection,
            audio_in_rate=LIVE_AUDIO_IN_RATE,
            stt=self.stt,
        )
        self.frontend = build_frontend(spec, edges)
        self.voice = self.frontend.voice
        self.voice.start()
        await self.run_pipeline(self.frontend.worker, self.frontend.processors)

    def context_tokens(self) -> int | None:
        """Return the frontend's token estimate for the session's context meter."""
        return self.voice.context_tokens() if self.voice is not None else None

    def context_window_tokens(self) -> int | None:
        """Return the talker's memory budget (``memory.context_tokens``), for the session's context meter."""
        if self.voice is None:
            return None
        return self.live_config.memory.context_tokens

    def attachment_fingerprint(self) -> str:
        """Hash critical frontend contracts for private reconnect matching, excluding credential values."""
        self.prompts.cascade.reconnect_note()
        endpoint = asdict(self.frontend_endpoint)
        endpoint.pop("api_key", None)

        def public(value):
            if isinstance(value, Mapping):
                return {
                    key: (
                        sorted(item)
                        if key.lower() in {"headers", "extra_headers"} and isinstance(item, Mapping)
                        else public(item)
                    )
                    for key, item in value.items()
                    if key.lower().replace("-", "_")
                    not in {"api_key", "x_api_key", "authorization", "access_token", "password", "secret", "token"}
                }
            if isinstance(value, (tuple, list)):
                return [public(item) for item in value]
            return value

        content = {
            "config": self.live_config.model_dump(),
            "prompts": {"cascade": self.prompts.cascade.model_dump(), "lines": self.prompts.lines.model_dump()},
            "instructions": self.instructions,
            "preset_routing": self.preset_routing,
            "endpoint": endpoint,
            "delegation": self.config.delegation.model_dump(),
        }
        encoded = json.dumps(public(content), sort_keys=True, ensure_ascii=False, default=str).encode()
        return hashlib.sha256(encoded).hexdigest()

    def export_attachment(self) -> dict | None:
        """Return bounded private text state; no live object, audio or pending action is transferable."""
        if self.voice is None:
            return None
        return {"fingerprint": self.attachment_fingerprint(), "voice": export_attachment(self.voice)}

    def restore_attachment(self, snapshot: dict | None) -> None:
        """Restore behind the host's input fence, scheduling no model call, action or speech."""
        if snapshot is None:
            return
        if snapshot.get("fingerprint") != self.attachment_fingerprint():
            raise ValueError("Frontend attachment configuration changed")
        if self.voice is None:
            raise RuntimeError("Start the replacement frontend before restoring its attachment")
        restore_attachment(self.voice, snapshot["voice"])
        self.voice.hold_pending_caller_turns()

    async def prepare_resume(self) -> None:
        """Reconcile frontend evidence behind the attachment fence, without running the model."""
        if self.voice is not None:
            resume_presentation(self.voice)

    def resume_pending(self) -> None:
        """Route proven pending obligations after the host admits this attachment generation."""
        if self.voice is not None:
            self.voice.resume_pending()

    async def history(self) -> dict | None:
        """Return the adapter's half of ``GET /v1/live/sessions/{id}/history``; ``None`` before the start."""
        frontend = self.frontend_history()
        if frontend is None:
            return None
        backend = None
        if self.delegation.reports_events:
            backend = {
                "busy": bool(self.voice.worknote.open()),
                "pending": [{"kind": kind, "text": text} for kind, text in self.voice.heard_log.lines()],
            }
        return json.loads(json.dumps({"frontend": frontend, "backend": backend}, default=str))

    def frontend_history(self) -> dict | None:
        """Return the talker's model, routing instructions and labeled history; ``None`` before the start."""
        if self.voice is None:
            return None
        return {
            "model": self.frontend_endpoint.model,
            "prompt": self._talker_prompt(),
            "messages": self.voice.conversation(),
        }

    def _talker_prompt(self) -> list[dict]:
        """Return the routing call's instructions part by part, each with its source, in the order they are sent."""
        own = own_instructions(self.config)
        base = "session.instructions" if own else f"agent_prompts.Talker.{self.live_config.prompt}"
        first, *appended = self.voice.instructions
        instructions = [PromptPart(base, first)]
        instructions += [PromptPart("session.instructions.append", text, "\n\n") for text in appended]
        layout = self.voice.layout
        parts = [{"source": part.source, "text": part.text} for part in layout.routing_parts(instructions)]
        rules = layout.routing_texts.rules
        parts.append({"source": rules.source, "text": rules.text})
        if runtime := self.voice.runtime_data():
            parts.append({"source": "runtime data", "text": runtime})
        return parts

    async def close(self) -> None:
        """Stop the pipeline and close the voice; a repeat call stops only a pipeline that started after the first."""
        if self._closed:
            if self.runner_task is not None and not self.runner_task.done():
                await self.stop_pipeline()
            return
        self._closed = True
        await self.stop_pipeline()
        if self.voice is not None:
            await self.voice.close()

    async def append_instructions(
        self, text: str, client_event_id: str | None = None, delegation_id: str | None = None
    ) -> None:
        """Interrupt current speech and decide on the new direction for the call; ``delegation_id`` is unused."""
        await self.voice.instruction(text)

    async def append_thinking(
        self, text: str, client_event_id: str | None = None, delegation_id: str | None = None
    ) -> None:
        """Keep silent context for the call and its next delegation; ``delegation_id`` is unused."""
        self.voice.thinking(text)

    async def append_commentary(
        self, text: str, client_event_id: str | None = None, delegation_id: str | None = None
    ) -> None:
        """Keep the facts and word them for the caller; ``delegation_id`` is the client delegation they answer."""
        self.voice.commentary(text, delegation_id)

    def typed(self, text: str) -> None:
        """Put the application's typed question into the talker's context, never as a caller turn."""
        if self.voice is not None:
            self.voice.typed(text)
