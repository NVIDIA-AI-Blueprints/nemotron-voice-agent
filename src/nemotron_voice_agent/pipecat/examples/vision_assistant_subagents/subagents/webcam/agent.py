# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Browser webcam vision worker subagent.

Concatenates recent webcam frames into one continuous MP4 for motion and gesture
detection, and pairs it with the newest still frame at full detail so held items,
hand poses, and appearance are read accurately.
"""

from __future__ import annotations

import asyncio
import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio_ffmpeg
from loguru import logger
from pipecat.bus.messages import BusJobRequestMessage
from pipecat.pipeline.job_decorator import job
from pipecat.workers.base_worker import BaseWorker

from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.gestures import (
    normalize_visual_control,
)
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.vlm_client import (
    VLMClient,
    image_part,
    text_part,
    video_part,
    with_thinking,
)
from nemotron_voice_agent.pipecat.runtime.webcam_frame_store import WebcamFrame, recent_webcam_frames
from nemotron_voice_agent.pipecat.shared.json_parsing import extract_json_object

WEBCAM_SUMMARY_TASK_NAME = "summarize_webcam_frame"

WEBCAM_CONTEXT_PREFIX = "Live webcam state:"
WEBCAM_FIRST_SIGHT_PREFIX = "First live webcam sighting:"
SPEAKER_STATE_PREFIXES: tuple[str, ...] = (WEBCAM_CONTEXT_PREFIX, WEBCAM_FIRST_SIGHT_PREFIX)

_FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
_SUMMARY_MAX_TOKENS = 256
_WINDOW_SECONDS = 2.0
_MAX_FRAMES = 32
_ENCODE_FPS = 2
_TEMPERATURE = 0.2
_FFMPEG_TIMEOUT_SECONDS = 15


@dataclass(frozen=True)
class WebcamSteeringPrompts:
    """Steering blocks from ``prompts.yaml`` placed before each per-frame prompt."""

    conversation: str
    previous: str
    temporal: str

    def __post_init__(self) -> None:
        """Reject an empty steering prompt."""
        if not all(text.strip() for text in (self.conversation, self.previous, self.temporal)):
            raise ValueError("WebcamAgent steering prompts must be provided from prompts.yaml")


def _steering_preamble(prompts: WebcamSteeringPrompts, conversation: str, previous_observation: str = "") -> str:
    """Build the temporal-priority steering block prepended to the per-frame prompt."""
    parts: list[str] = []
    if conversation:
        parts.append(prompts.conversation.format(conversation=conversation))
    previous = previous_observation.strip()
    if previous:
        parts.append(prompts.previous.format(previous=previous))
    parts.append(prompts.temporal)
    return "\n".join(parts) + "\n"


class WebcamAgent(BaseWorker):
    """Worker that summarizes the recent webcam window as one video plus the newest still frame."""

    AGENT_NAME = "vision_webcam"

    def __init__(
        self,
        name: str | None = None,
        *,
        api_key: str,
        base_url: str,
        model_id: str,
        extra_params: dict[str, Any] | None = None,
        reasoning: str = "off",
        gesture_system_prompt: str = "",
        gesture_prompt: str = "",
        steering_prompts: WebcamSteeringPrompts,
    ) -> None:
        """Initialize the webcam vision worker with prompts from ``prompts.yaml``."""
        super().__init__(name or self.AGENT_NAME, active=True)
        self._base_url = base_url
        self._model_id = model_id
        self._max_tokens = _SUMMARY_MAX_TOKENS
        self._window_seconds = _WINDOW_SECONDS
        self._max_frames = _MAX_FRAMES
        self._encode_fps = _ENCODE_FPS
        self._temperature = _TEMPERATURE
        self._system_prompt = gesture_system_prompt.strip()
        self._prompt = gesture_prompt.strip()
        if not self._system_prompt or not self._prompt:
            raise ValueError("WebcamAgent system and user prompts must be provided from prompts.yaml")
        self._steering_prompts = steering_prompts
        self._vlm = VLMClient(
            api_key=api_key,
            base_url=base_url,
            model=model_id,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            extra_params=with_thinking(extra_params, reasoning == "on"),
            timeout=60.0,
        )

    async def stop(self) -> None:
        """Release the VLM client when the worker stops."""
        try:
            await super().stop()
        finally:
            await self._vlm.close()

    @job(name=WEBCAM_SUMMARY_TASK_NAME)
    async def summarize_webcam_frame(self, message: BusJobRequestMessage) -> None:
        """Summarize the recent webcam window and score deliberate hand gestures."""
        payload = message.payload or {}
        frame_metadata = payload.get("frame") if isinstance(payload.get("frame"), dict) else {}
        session_id = str(payload.get("session_id") or "").strip()
        conversation_context = str(payload.get("conversation_context") or "").strip()
        previous_observation = str(payload.get("previous_observation") or "").strip()
        try:
            window_seconds = float(payload.get("window_seconds") or self._window_seconds)
        except (TypeError, ValueError):
            window_seconds = self._window_seconds
        if not math.isfinite(window_seconds) or window_seconds <= 0:
            window_seconds = self._window_seconds

        observation = ""
        focus = ""
        visual_control = normalize_visual_control({})
        frames = recent_webcam_frames(session_id, max_seconds=window_seconds, max_count=self._max_frames)
        if frames:
            try:
                mp4 = await asyncio.to_thread(self._encode_mp4, frames)
                if mp4:
                    observation, visual_control, focus = await self._describe(
                        mp4,
                        frames[-1],
                        len(frames),
                        window_seconds,
                        conversation_context,
                        previous_observation,
                    )
            except Exception as exc:
                logger.exception(f"Webcam video summary failed: {exc}")
                observation = ""
                visual_control = normalize_visual_control({})

        await self.send_job_response(
            message.job_id,
            {
                "mode": "summary",
                "observation": observation,
                "focus": focus,
                "visual_control": visual_control,
                "frame": frame_metadata,
            },
        )

    def _encode_mp4(self, frames: list[WebcamFrame]) -> bytes | None:
        """Concatenate recent JPEG frames into one continuous MP4."""
        imgs = list(frames)
        if not imgs:
            return None
        if len(imgs) < 2:
            imgs = imgs + [imgs[-1]]
        with tempfile.TemporaryDirectory() as d:
            for i, f in enumerate(imgs):
                (Path(d) / f"{i:05d}.jpg").write_bytes(f.data)
            out = Path(d) / "out.mp4"
            subprocess.run(
                [
                    _FFMPEG,
                    "-y",
                    "-framerate",
                    str(self._encode_fps),
                    "-i",
                    str(Path(d) / "%05d.jpg"),
                    "-vf",
                    "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(out),
                ],
                check=True,
                capture_output=True,
                timeout=_FFMPEG_TIMEOUT_SECONDS,
            )
            return out.read_bytes()

    async def _describe(
        self,
        mp4: bytes,
        newest: WebcamFrame,
        n_frames: int,
        window_seconds: float,
        conversation: str = "",
        previous_observation: str = "",
    ) -> tuple[str, dict[str, Any], str]:
        """Describe the recent webcam window with the still image preceding the video clip."""
        steering = _steering_preamble(self._steering_prompts, conversation, previous_observation)
        prompt = f"{steering}\n{self._prompt}" if steering else self._prompt
        messages = [
            {"role": "system", "content": self._system_prompt},
            {
                "role": "user",
                "content": [
                    image_part(newest.data, newest.content_type),
                    video_part(mp4, "video/mp4"),
                    text_part(prompt),
                ],
            },
        ]
        logger.debug(
            f"Webcam vision request: base_url={self._base_url}, model={self._model_id}, "
            f"mp4_bytes={len(mp4)}, frames={n_frames}, window_s={window_seconds}, "
            f"conversation_chars={len(conversation)}, previous_chars={len(previous_observation)}"
        )
        result = await self._vlm.complete(messages)
        payload = extract_json_object(result.text.strip())
        if not payload:
            logger.warning("Ignoring malformed WebcamAgent response")
            return "", normalize_visual_control({}), ""
        observation = str(payload.get("observation") or "").strip()
        focus = str(payload.get("focus") or "").strip()
        return observation, normalize_visual_control(payload.get("visual_control")), focus
