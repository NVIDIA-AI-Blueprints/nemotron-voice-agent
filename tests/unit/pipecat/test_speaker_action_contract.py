# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D101, D102

import json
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
    _speaker_turn_prompts,
)
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.speaker.action_envelope import (
    ACTION_FALLBACK_RESPONSE,
    MEDIA_FIELD_PREFIXES,
    MISSING_UPLOAD_RESPONSE,
    lean_contract,
    normalize_action_envelope,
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


class ActionNormalizationTests(unittest.TestCase):
    def test_missing_action_is_inferred_from_single_structural_owner(self) -> None:
        payload, recovery = normalize_action_envelope(
            {"media_analysis_prompt": "Describe the upload"},
            transcript="What is in this image?",
            response="Taking a look.",
        )
        self.assertEqual(payload["turn_action"], "analyze_attachment")
        self.assertEqual(payload["media_analysis_prompt"], "Describe the upload")
        self.assertIn("inferred analyze_attachment", recovery)

    def test_response_only_envelope_infers_respond(self) -> None:
        payload, recovery = normalize_action_envelope(
            {},
            transcript="Count one to five",
            response="One, two, three, four, five.",
        )
        self.assertEqual(payload["turn_action"], "respond")
        self.assertNotIn("needs_thinking", payload)
        self.assertIn("inferred respond", recovery)

    def test_model_emitted_control_flags_are_dropped(self) -> None:
        payload, _ = normalize_action_envelope(
            {"turn_action": "respond", "needs_thinking": True, "request_highres_capture": True},
            transcript="Count one to five",
            response="One, two, three, four, five.",
        )
        self.assertEqual(payload["turn_action"], "respond")
        self.assertNotIn("needs_thinking", payload)
        self.assertNotIn("request_highres_capture", payload)

    def test_conflicting_action_and_arguments_fall_back_to_think(self) -> None:
        payload, recovery = normalize_action_envelope(
            {"turn_action": "respond", "media_analysis_prompt": "Read the chart"},
            transcript="Read the chart",
            response="Sure.",
        )
        self.assertEqual(payload["turn_action"], "think")
        self.assertTrue(payload.get("_action_fallback"))
        self.assertIn("contradicted", recovery)

    def test_missing_spoken_response_falls_back_to_think(self) -> None:
        payload, _ = normalize_action_envelope(
            {"turn_action": "respond"},
            transcript="Hello",
            response="",
        )
        self.assertEqual(payload["turn_action"], "think")
        self.assertTrue(payload.get("_action_fallback"))

    def test_capture_highres_uses_transcript_when_query_empty(self) -> None:
        payload, _ = normalize_action_envelope(
            {"turn_action": "capture_highres"},
            transcript="Yes, read the serial number",
            response="Grabbing a closer look.",
        )
        self.assertEqual(payload["turn_action"], "capture_highres")
        self.assertEqual(payload["highres_query"], "Yes, read the serial number")


class PromptContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = _load_catalog()

    def test_main_prompt_expands_shared_fragments(self) -> None:
        system = _expand_fragments(self.catalog["vision_subagents_assistant"]["content"], self.catalog)
        self.assertNotIn("{{", system)
        self.assertIn("normal sentences with punctuation", system)
        self.assertIn("latest Webcam Vision note", system)

    def test_lean_contract_drops_media_fields(self) -> None:
        prompts = _speaker_turn_prompts(self.catalog)
        lean = lean_contract(prompts.envelope_contract)
        for prefix in MEDIA_FIELD_PREFIXES:
            self.assertIn(prefix, prompts.envelope_contract)
            self.assertNotIn(prefix, lean)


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
        service._prompts = _speaker_turn_prompts(_load_catalog())
        service._media_analysis_prompt_handler = AsyncMock()
        service._uploaded_attachment_available = lambda: upload_available
        service._attachment_pending = lambda: upload_pending
        service._thinking_handler = AsyncMock()
        service._highres_capture_handler = AsyncMock()
        service._visual_status_provider = lambda: live_view
        service._camera_on_provider = lambda: camera_on
        service._user_turn_handler = AsyncMock()
        service._heard_turn = ""
        service._turn_instruction = ""
        service._envelope_turn = False
        service._settings = type("S", (), {"model": "test-model"})()
        return service

    def test_instruction_omits_live_view_when_camera_off(self) -> None:
        service = self._service(camera_on=False)
        instruction = service._instruction()
        self.assertNotIn("Live view right now:", instruction)

    def test_instruction_includes_live_view_when_camera_on(self) -> None:
        service = self._service(live_view="the person holds a banana", camera_on=True)
        instruction = service._instruction()
        self.assertIn("Live view right now: the person holds a banana", instruction)

    def test_build_chat_completion_params_sets_json_mode_on_envelope_turn(self) -> None:
        service = self._service()
        service._turn_instruction = "contract"
        service._envelope_turn = True
        base = {"messages": [{"role": "user", "content": "hi"}]}
        with patch.object(NvidiaLLMService, "build_chat_completion_params", return_value=base):
            params = service.build_chat_completion_params(LLMContext([]))
        self.assertEqual(params["response_format"], {"type": "json_object"})
        self.assertEqual(params["messages"][-1], {"role": "user", "content": "contract"})

    async def test_streams_response_and_dispatches_think(self) -> None:
        service = self._service()
        envelope = json.dumps({"turn_action": "think", "response": "Let me work that out."})
        spoken = []
        async for chunk in service._stream_action_envelope(_chunk_stream(envelope[:25], envelope[25:]), "Prove it"):
            if chunk.choices and chunk.choices[0].delta.content:
                spoken.append(chunk.choices[0].delta.content)

        self.assertEqual("".join(spoken), "Let me work that out.")
        service._thinking_handler.assert_awaited_once_with("Prove it", "")

    async def test_malformed_envelope_falls_back_to_thinker(self) -> None:
        service = self._service()
        spoken = []
        async for chunk in service._stream_action_envelope(_chunk_stream("not json at all"), "Help me"):
            if chunk.choices and chunk.choices[0].delta.content:
                spoken.append(chunk.choices[0].delta.content)

        self.assertEqual("".join(spoken), ACTION_FALLBACK_RESPONSE)
        service._thinking_handler.assert_awaited_once_with("Help me", "")

    async def test_analyze_attachment_with_empty_response_falls_back_to_thinker(self) -> None:
        service = self._service(upload_available=False)
        envelope = json.dumps(
            {
                "turn_action": "analyze_attachment",
                "response": "",
                "selected_input_source": "uploaded_attachment",
                "media_analysis_action": "new",
                "media_analysis_prompt": "Check the PDF",
            }
        )
        spoken = []
        async for chunk in service._stream_action_envelope(_chunk_stream(envelope), "Check the PDF"):
            if chunk.choices and chunk.choices[0].delta.content:
                spoken.append(chunk.choices[0].delta.content)

        self.assertEqual("".join(spoken), ACTION_FALLBACK_RESPONSE)
        service._media_analysis_prompt_handler.assert_not_awaited()
        service._thinking_handler.assert_awaited_once_with("Check the PDF", "")

    async def test_analyze_attachment_without_upload_but_with_response_clarifies(self) -> None:
        service = self._service(upload_available=False)
        envelope = json.dumps(
            {
                "turn_action": "analyze_attachment",
                "response": "Checking it now.",
                "selected_input_source": "uploaded_attachment",
                "media_analysis_action": "new",
                "media_analysis_prompt": "Check the PDF",
            }
        )
        spoken = []
        async for chunk in service._stream_action_envelope(_chunk_stream(envelope), "Check the PDF"):
            if chunk.choices and chunk.choices[0].delta.content:
                spoken.append(chunk.choices[0].delta.content)

        self.assertEqual("".join(spoken), MISSING_UPLOAD_RESPONSE)
        service._media_analysis_prompt_handler.assert_not_awaited()

    async def test_analyze_attachment_with_upload_dispatches_handler(self) -> None:
        service = self._service(upload_available=True)
        envelope = json.dumps(
            {
                "turn_action": "analyze_attachment",
                "response": "Checking it now.",
                "selected_input_source": "uploaded_attachment",
                "media_analysis_action": "new",
                "media_analysis_prompt": "Check the chart",
            }
        )
        spoken = []
        async for chunk in service._stream_action_envelope(_chunk_stream(envelope), "Check the chart"):
            if chunk.choices and chunk.choices[0].delta.content:
                spoken.append(chunk.choices[0].delta.content)

        self.assertEqual("".join(spoken), "Checking it now.")
        service._media_analysis_prompt_handler.assert_awaited_once_with(
            "Check the chart", "Check the chart", "new", "uploaded_attachment"
        )

    async def test_response_emitted_before_turn_action_is_buffered_and_spoken(self) -> None:
        service = self._service()
        spoken = []
        stream = _chunk_stream('{"response":"The answer is ', '42.","turn_action":"respond"}')
        async for chunk in service._stream_action_envelope(stream, "What is the answer?"):
            if chunk.choices and chunk.choices[0].delta.content:
                spoken.append(chunk.choices[0].delta.content)

        self.assertEqual("".join(spoken), "The answer is 42.")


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
