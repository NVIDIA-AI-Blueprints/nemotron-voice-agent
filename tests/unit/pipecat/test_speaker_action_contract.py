# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D101, D102

import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import yaml
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.nvidia.llm import NvidiaLLMService

from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.pipeline import (
    _agent_prompt_content,
    _expand_fragments,
    _speaker_decision_config,
)
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.speaker.agent import (
    SubagentsSpeakerVisionService,
)
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.thinker.agent import ThinkerWorker
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.vlm_client import (
    VLMResult,
    with_thinking,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PROMPTS_PATH = REPO_ROOT / "src/nemotron_voice_agent/pipecat/examples/vision_assistant_subagents/prompts.yaml"


def _load_catalog() -> dict:
    return yaml.safe_load(PROMPTS_PATH.read_text(encoding="utf-8"))


async def _chunk_stream(*texts: str):
    for text in texts:
        yield ChatCompletionChunk(
            id="c1",
            object="chat.completion.chunk",
            created=0,
            model="test-model",
            choices=[Choice(index=0, delta=ChoiceDelta(role="assistant", content=text), finish_reason=None)],
        )


class PromptContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = _load_catalog()

    def test_main_prompt_expands_shared_fragments(self) -> None:
        system = _expand_fragments(self.catalog["vision_subagents_assistant"]["content"], self.catalog)
        self.assertNotIn("{{", system)
        self.assertIn("normal sentences with punctuation", system)

    def test_decision_config_loads_all_turn_and_media_criteria(self) -> None:
        cfg = _speaker_decision_config(
            self.catalog,
            {
                "text_decisions_url": "http://nemotron-35-decision-vllm:8000/v1",
                "text_decisions_model_id": "nvidia/nemotron-3.5-decision-8b",
            },
        )
        self.assertIsNotNone(cfg)
        assert cfg is not None
        self.assertEqual(
            set(cfg.turn_action_criteria),
            {"respond", "think", "analyze_attachment", "capture_highres", "clarify"},
        )
        self.assertEqual(set(cfg.media_action_criteria), {"none", "new", "rerun"})
        for text in cfg.turn_action_criteria.values():
            self.assertTrue(text.strip())


class SpeakerVisionServiceTests(unittest.IsolatedAsyncioTestCase):
    def _service(
        self,
        *,
        live_view: str = "the person holds a mug",
        camera_on: bool = True,
        upload_available: bool = False,
        upload_pending: bool = False,
    ) -> SubagentsSpeakerVisionService:
        service = object.__new__(SubagentsSpeakerVisionService)
        service._media_analysis_prompt_handler = AsyncMock()
        service._uploaded_attachment_available = lambda: upload_available
        service._attachment_pending = lambda: upload_pending
        service._thinking_handler = AsyncMock()
        service._highres_capture_handler = AsyncMock()
        service._visual_status_provider = lambda: live_view
        service._camera_on_provider = lambda: camera_on
        service._media_findings_provider = lambda: ""
        service._user_turn_handler = AsyncMock()
        service._realtime_turn = None
        service._decision_config = None
        service._voice_emotion_provider = None
        service._heard_turn = ""
        service._turn_instruction = ""
        service._turn_live_view = ""
        service._turn_voice_emotion = ""
        service._turn_json_mode = False
        service._settings = type("S", (), {"model": "test-model"})()
        return service

    def test_build_chat_completion_params_attaches_live_view_emotion_and_directive(self) -> None:
        service = self._service()
        service._turn_live_view = "[Live camera right now: Holding a mug.]"
        service._turn_voice_emotion = "[Voice emotion: confused]"
        service._turn_instruction = "Ask a clarifying question."
        base = {"messages": [{"role": "user", "content": "What is this?"}]}
        with patch.object(NvidiaLLMService, "build_chat_completion_params", return_value=base):
            params = service.build_chat_completion_params(LLMContext([]))
        self.assertNotIn("response_format", params)
        self.assertEqual(len(params["messages"]), 1)
        self.assertEqual(
            params["messages"][0]["content"],
            "[Live camera right now: Holding a mug.]\n\nWhat is this? "
            "[Voice emotion: confused]\n\nAsk a clarifying question.",
        )

    async def test_stream_decided_turn_dispatches_think(self) -> None:
        service = self._service()
        spoken = []
        async for chunk in service._stream_decided_turn(
            _chunk_stream("Let me ", "work that out."),
            "think",
            "Prove it",
            "none",
        ):
            if chunk.choices and chunk.choices[0].delta.content:
                spoken.append(chunk.choices[0].delta.content)

        self.assertEqual("".join(spoken), "Let me work that out.")
        service._thinking_handler.assert_awaited_once_with("Prove it", "")

    async def test_stream_decided_turn_dispatches_media_analysis(self) -> None:
        service = self._service(upload_available=True)
        spoken = []
        async for chunk in service._stream_decided_turn(
            _chunk_stream("Checking it now."),
            "analyze_attachment",
            "Check the chart",
            "new",
        ):
            if chunk.choices and chunk.choices[0].delta.content:
                spoken.append(chunk.choices[0].delta.content)

        self.assertEqual("".join(spoken), "Checking it now.")
        service._media_analysis_prompt_handler.assert_awaited_once_with(
            "Check the chart", "Check the chart", "new", "uploaded_attachment"
        )


class ThinkerWorkerTests(unittest.IsolatedAsyncioTestCase):
    def test_thinker_requires_system_prompt_from_catalog(self) -> None:
        with self.assertRaises(ValueError):
            ThinkerWorker(
                api_key="test",
                base_url="http://localhost:18004/v1",
                model_id="test-model",
                system_prompt="",
            )

    async def test_thinker_calls_vlm_with_thinking_enabled(self) -> None:
        catalog = _load_catalog()
        prompt = _agent_prompt_content(catalog, "ThinkerAgent", "thinking_system_prompt")
        worker = ThinkerWorker(
            api_key="test",
            base_url="http://localhost:18004/v1",
            model_id="test-model",
            system_prompt=prompt,
        )
        self.assertTrue(worker._vlm._extra["extra_body"]["chat_template_kwargs"]["enable_thinking"])
        worker._vlm.complete = AsyncMock(
            return_value=VLMResult(text="Five cents.", reasoning="step by step", finish_reason="stop")
        )
        worker._emit_update = AsyncMock()

        answer, reasoning = await worker._think(
            "User: bat and ball", "How much is the ball?", "", requester="t", task_id="1"
        )

        self.assertEqual(answer, "Five cents.")
        self.assertEqual(reasoning, "step by step")
        worker._vlm.complete.assert_awaited_once()

    async def test_thinker_stop_closes_vlm_client(self) -> None:
        catalog = _load_catalog()
        prompt = _agent_prompt_content(catalog, "ThinkerAgent", "thinking_system_prompt")
        worker = ThinkerWorker(
            api_key="test",
            base_url="http://localhost:18004/v1",
            model_id="test-model",
            system_prompt=prompt,
        )
        worker._vlm.close = AsyncMock()
        await worker.stop()
        worker._vlm.close.assert_awaited_once()

    def test_with_thinking_sets_chat_template_flag(self) -> None:
        updated = with_thinking({"extra_body": {"foo": 1}}, True)
        self.assertEqual(updated["extra_body"]["foo"], 1)
        self.assertTrue(updated["extra_body"]["chat_template_kwargs"]["enable_thinking"])


if __name__ == "__main__":
    unittest.main()
