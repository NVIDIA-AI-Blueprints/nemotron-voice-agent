# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deliberate-reasoning Thinker worker subagent.

Runs the configured model with reasoning enabled over the conversation so far,
streaming reasoning and answer tokens to the client as ``agent-task-update``
bus frames and returning the final spoken answer to the transport worker.
"""

from __future__ import annotations

from typing import Any

from loguru import logger
from pipecat.bus.messages import BusFrameMessage, BusJobRequestMessage
from pipecat.pipeline.job_decorator import job
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pipecat.workers.base_worker import BaseWorker

from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.vlm_client import (
    VLMClient,
    text_part,
    with_thinking,
)
from nemotron_voice_agent.pipecat.runtime.utils import parse_env_float, parse_env_int

THINKING_TASK_NAME = "think"


class ThinkerWorker(BaseWorker):
    """Worker that re-answers a hard or stuck turn with reasoning enabled."""

    AGENT_NAME = "vision_thinker"

    def __init__(
        self,
        name: str | None = None,
        *,
        api_key: str,
        base_url: str,
        model_id: str,
        extra_params: dict[str, Any] | None = None,
        system_prompt: str,
    ) -> None:
        """Configure the reasoning-enabled VLM client for deliberate thinking."""
        super().__init__(name or self.AGENT_NAME, active=True)
        self._base_url = base_url
        self._model_id = model_id
        self._system_prompt = system_prompt.strip()
        if not self._system_prompt:
            raise ValueError("ThinkerWorker system prompt must be provided from prompts.yaml")
        self._temperature = parse_env_float("THINKER_TEMPERATURE", 0.6, min_value=0.0)
        self._max_tokens = min(parse_env_int("THINKER_MAX_TOKENS", 16384, min_value=1024), 32768)
        self._vlm = VLMClient(
            api_key=api_key,
            base_url=base_url,
            model=model_id,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            extra_params=with_thinking(extra_params, True),
            timeout=120.0,
        )

    async def stop(self) -> None:
        """Release the VLM client when the worker stops."""
        try:
            await super().stop()
        finally:
            await self._vlm.close()

    @job(name=THINKING_TASK_NAME)
    async def think(self, message: BusJobRequestMessage) -> None:
        """Reason over the conversation, stream updates, and return the final spoken answer."""
        payload = message.payload or {}
        requester = message.source
        task_id = message.job_id
        transcript = str(payload.get("transcript") or "").strip()
        conversation = str(payload.get("conversation") or "").strip()
        reason = str(payload.get("reason") or "").strip()

        await self._emit_update(
            target=requester, task_id=task_id, status="running", stage="started", detail="Thinking it through..."
        )
        answer = ""
        reasoning = ""
        try:
            answer, reasoning = await self._think(
                conversation,
                transcript,
                reason,
                requester=requester,
                task_id=task_id,
            )
        except Exception as exc:
            logger.exception(f"Thinker request failed: {exc}")
            answer = ""

        await self.send_job_response(
            message.job_id,
            {"response": answer, "reasoning": reasoning},
        )

    async def _think(
        self,
        conversation: str,
        transcript: str,
        reason: str,
        *,
        requester: str,
        task_id: str,
    ) -> tuple[str, str]:
        """Call the reasoning-enabled endpoint, streaming reasoning and answer tokens."""
        reason_line = f"\nEscalation reason: {reason}" if reason else ""
        user_text = f"Conversation so far:\n{conversation}{reason_line}\n\nLatest user request: {transcript}"
        messages = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": [text_part(user_text)]},
        ]
        logger.info(
            f"Thinker request: base_url={self._base_url}, model={self._model_id}, "
            f"max_tokens={self._max_tokens}, transcript_chars={len(transcript)}"
        )

        async def on_reasoning_delta(reasoning_delta: str) -> None:
            await self._emit_update(
                target=requester,
                task_id=task_id,
                status="running",
                stage="reasoning",
                detail="Thinking it through...",
                reasoning_delta=reasoning_delta,
            )

        async def on_text_delta(text_delta: str) -> None:
            await self._emit_update(
                target=requester,
                task_id=task_id,
                status="running",
                stage="answering",
                response_delta=text_delta,
            )

        result = await self._vlm.complete(
            messages,
            stream=True,
            on_reasoning_delta=on_reasoning_delta,
            on_text_delta=on_text_delta,
        )
        answer = result.text.strip()
        reasoning = (result.reasoning or "").strip()
        logger.info(
            f"Thinker answer: answer_chars={len(answer)}, finish_reason={result.finish_reason or 'unknown'}, "
            f"reasoning_chars={len(reasoning)}"
        )
        return answer, reasoning

    async def _emit_update(
        self,
        *,
        target: str,
        task_id: str,
        status: str,
        stage: str,
        detail: str = "",
        reasoning_delta: str = "",
        response_delta: str = "",
    ) -> None:
        """Emit a client-visible task update over the bus."""
        await self.bus.send(
            BusFrameMessage(
                source=self.name,
                target=target,
                direction=FrameDirection.DOWNSTREAM,
                frame=RTVIServerMessageFrame(
                    data={
                        "type": "agent-task-update",
                        "task_id": task_id,
                        "agent": self.name,
                        "status": status,
                        "stage": stage,
                        "detail": detail,
                        "reasoning_delta": reasoning_delta,
                        "response_delta": response_delta,
                    }
                ),
            )
        )
