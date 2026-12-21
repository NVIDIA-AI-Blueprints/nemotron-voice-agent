# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D101, D102

import asyncio
import json
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta
from pipecat.processors.aggregators.llm_context import LLMContext

from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.pipeline import (
    _speaker_decision_config,
    subagent_registry,
)
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.speaker.action_envelope import (
    apply_decision_guardrails,
)
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.speaker.agent import (
    SpeakerDecisionConfig,
    SubagentsSpeakerVisionService,
)
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.transport.speaker_context import (
    SpeakerContextManager,
)
from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.transport.subagent_state_board import (
    SubagentStateBoard,
)
from nemotron_voice_agent.pipecat.runtime.utils import load_prompt_catalog
from nemotron_voice_agent.pipecat.shared.text_decision_client import TextDecisionClient

_PIPELINE_FILE = (
    Path(__file__).resolve().parents[3]
    / "src/nemotron_voice_agent/pipecat/examples/vision_assistant_subagents/pipeline.py"
)


def _chunk(text: str) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="test",
        object="chat.completion.chunk",
        created=int(time.time()),
        model="test-model",
        choices=[Choice(index=0, delta=ChoiceDelta(role="assistant", content=text), finish_reason="stop")],
    )


class DecisionGuardrailsTests(unittest.TestCase):
    def test_analyze_attachment_without_upload_becomes_clarify_missing_upload(self) -> None:
        action, media_action, missing = apply_decision_guardrails(
            "analyze_attachment",
            "new",
            camera_on=True,
            upload_available=False,
            upload_pending=False,
        )
        self.assertEqual((action, media_action, missing), ("clarify", "none", True))

    def test_capture_highres_with_camera_off_becomes_respond(self) -> None:
        action, media_action, missing = apply_decision_guardrails(
            "capture_highres",
            "none",
            camera_on=False,
            upload_available=False,
            upload_pending=False,
        )
        self.assertEqual((action, media_action, missing), ("respond", "none", False))

    def test_pending_upload_forces_new_and_analyzed_forces_rerun(self) -> None:
        self.assertEqual(
            apply_decision_guardrails(
                "analyze_attachment", "none", camera_on=True, upload_available=True, upload_pending=True
            ),
            ("analyze_attachment", "new", False),
        )
        self.assertEqual(
            apply_decision_guardrails(
                "analyze_attachment", "none", camera_on=True, upload_available=True, upload_pending=False
            ),
            ("analyze_attachment", "rerun", False),
        )


class CompactBoardAndConfigTests(unittest.TestCase):
    def test_board_renders_only_live_state_without_routing_prose(self) -> None:
        context = LLMContext([{"role": "system", "content": "base"}])
        mgr = SpeakerContextManager(context=context)
        board = SubagentStateBoard(registry=subagent_registry(), speaker_context=mgr)
        board.set_findings("vision_webcam", "The person is holding a yellow banana.")
        pinned = context.get_messages()[1]["content"]
        self.assertNotIn("use_when:", pinned)
        self.assertNotIn("selected_input_source", pinned)
        self.assertIn("what you currently see", pinned)
        self.assertIn("yellow banana", pinned)

    def test_speaker_decision_config_none_when_slot_inactive(self) -> None:
        catalog = load_prompt_catalog(_PIPELINE_FILE)
        self.assertIsNone(_speaker_decision_config(catalog, {}))


class SpeakerDecisionDispatchTests(unittest.TestCase):
    def _make_service(
        self,
        decision_choice: str,
        media_choice: str = "none",
        *,
        missing_upload_choice: str = "no",
        needs_live_camera_choice: str = "no",
        camera_on: bool = True,
        upload_available: bool = False,
        upload_pending: bool = False,
        decision_status: int = 200,
    ) -> tuple[SubagentsSpeakerVisionService, list[tuple]]:
        events: list[tuple] = []

        def handler(_request: httpx.Request) -> httpx.Response:
            if decision_status != 200:
                return httpx.Response(decision_status, text="down")
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "turn_action": {"choice": decision_choice, "confidence": 0.99},
                        "media_analysis_action": {"choice": media_choice, "confidence": 0.95},
                        "missing_upload": {"choice": missing_upload_choice, "confidence": 0.98},
                        "needs_live_camera": {"choice": needs_live_camera_choice, "confidence": 0.99},
                    }
                },
            )

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        cfg = SpeakerDecisionConfig(
            client=TextDecisionClient(
                base_url="http://decision:8000/v1",
                model_id="test/decision",
                http_client=http_client,
            ),
            turn_action_instructions="pick",
            turn_action_criteria={
                "respond": "r",
                "think": "t",
                "analyze_attachment": "a",
                "capture_highres": "h",
                "clarify": "c",
            },
            media_action_instructions="pick media",
            media_action_criteria={"none": "n", "new": "new", "rerun": "rerun"},
            action_directives={
                "think": "Say a brief ack.",
                "analyze_attachment": "Say a brief media ack.",
                "capture_highres": "Say a brief snapshot ack.",
                "clarify": "Ask one question.",
                "missing_upload": "Ask user to upload first.",
            },
            live_camera_instructions="Needs live camera?",
            live_camera_criteria={"yes": "y", "no": "n"},
            missing_upload_instructions="Missing upload?",
            missing_upload_criteria={"yes": "y", "no": "n"},
            camera_off_directive="[Live camera right now: Camera is OFF]",
        )

        async def on_think(transcript: str, hint: str) -> None:
            events.append(("think", transcript, hint))

        async def on_media(transcript: str, prompt: str, action: str, source: str) -> None:
            events.append(("media", transcript, prompt, action, source))

        async def on_highres(query: str) -> None:
            events.append(("highres", query))

        svc = SubagentsSpeakerVisionService(
            api_key="test",
            base_url="http://llm:8000/v1",
            thinking_handler=on_think,
            media_analysis_prompt_handler=on_media,
            highres_capture_handler=on_highres,
            uploaded_attachment_available=lambda: upload_available,
            attachment_pending=lambda: upload_pending,
            camera_on_provider=lambda: camera_on,
            visual_status_provider=lambda: "Holding a mug.",
            media_findings_provider=lambda: "",
            decision_config=cfg,
        )
        return svc, events

    def test_decided_think_streams_plain_text_and_dispatches_thinker(self) -> None:
        async def run() -> None:
            svc, events = self._make_service("think")
            svc._heard_turn = "Solve this hard Bayes probability problem."
            context = LLMContext(
                [
                    {"role": "system", "content": "lean"},
                    {"role": "user", "content": "Solve this hard Bayes probability problem."},
                ]
            )

            async def fake_parent_stream(_self, _ctx):
                self.assertEqual(svc._turn_instruction, "Say a brief ack.")

                async def _gen():
                    yield _chunk("Let me think that through.")

                return _gen()

            with patch(
                "pipecat.services.nvidia.llm.NvidiaLLMService.get_chat_completions",
                new=fake_parent_stream,
            ):
                stream = await svc.get_chat_completions(context)
                chunks = [c.choices[0].delta.content async for c in stream if c.choices and c.choices[0].delta.content]
            self.assertEqual("".join(chunks), "Let me think that through.")
            self.assertEqual(events, [("think", "Solve this hard Bayes probability problem.", "")])
            await svc.cleanup()

        asyncio.run(run())

    def test_missing_upload_choice_routes_to_missing_upload_directive(self) -> None:
        async def run() -> None:
            svc, events = self._make_service("clarify", missing_upload_choice="yes", upload_available=False)
            svc._heard_turn = "Can you analyze the PDF I uploaded?"
            context = LLMContext([{"role": "system", "content": "lean"}, {"role": "user", "content": svc._heard_turn}])

            async def fake_parent_stream(_self, _ctx):
                self.assertEqual(svc._turn_instruction, "Ask user to upload first.")

                async def _gen():
                    yield _chunk("Please upload the PDF first.")

                return _gen()

            with patch(
                "pipecat.services.nvidia.llm.NvidiaLLMService.get_chat_completions",
                new=fake_parent_stream,
            ):
                stream = await svc.get_chat_completions(context)
                chunks = [c.choices[0].delta.content async for c in stream if c.choices and c.choices[0].delta.content]
            self.assertEqual("".join(chunks), "Please upload the PDF first.")
            self.assertEqual(events, [])
            await svc.cleanup()

        asyncio.run(run())

    def test_decision_error_defaults_cleanly_to_plain_text_respond(self) -> None:
        async def run() -> None:
            svc, events = self._make_service("think", decision_status=503)
            svc._heard_turn = "Hello there"
            context = LLMContext([{"role": "system", "content": "lean"}, {"role": "user", "content": "Hello there"}])

            async def fake_parent_stream(_self, _ctx):
                self.assertEqual(svc._turn_instruction, "")

                async def _gen():
                    yield _chunk("Hi!")

                return _gen()

            with patch(
                "pipecat.services.nvidia.llm.NvidiaLLMService.get_chat_completions",
                new=fake_parent_stream,
            ):
                stream = await svc.get_chat_completions(context)
                chunks = [c.choices[0].delta.content async for c in stream if c.choices and c.choices[0].delta.content]
            self.assertEqual("".join(chunks), "Hi!")
            self.assertEqual(events, [])
            await svc.cleanup()

        asyncio.run(run())

    def test_stale_missing_upload_never_overrides_think_action(self) -> None:
        async def run() -> None:
            svc, events = self._make_service("think", missing_upload_choice="yes", upload_available=False)
            prompt = "How many ways can 6 people sit around a circular table?"
            svc._heard_turn = prompt
            context = LLMContext([{"role": "system", "content": "lean"}, {"role": "user", "content": prompt}])

            async def fake_parent_stream(_self, _ctx):
                self.assertEqual(svc._turn_instruction, "Say a brief ack.")
                self.assertEqual(svc._turn_live_view, "")

                async def _gen():
                    yield _chunk("Thinking it through.")

                return _gen()

            with patch(
                "pipecat.services.nvidia.llm.NvidiaLLMService.get_chat_completions",
                new=fake_parent_stream,
            ):
                stream = await svc.get_chat_completions(context)
                chunks = [c.choices[0].delta.content async for c in stream if c.choices and c.choices[0].delta.content]
            self.assertEqual("".join(chunks), "Thinking it through.")
            self.assertEqual(events, [("think", prompt, "")])
            await svc.cleanup()

        asyncio.run(run())

    def test_respond_turn_attaches_live_camera_note_only_when_needed(self) -> None:
        async def run() -> None:
            for needs_cam, camera_on, expected_snippet in [
                ("yes", True, "Holding a mug."),
                ("yes", False, "Camera is OFF"),
                ("no", True, ""),
                ("no", False, ""),
            ]:
                svc, _ = self._make_service(
                    "respond",
                    camera_on=camera_on,
                    needs_live_camera_choice=needs_cam,
                )
                svc._heard_turn = "Test turn"
                context = LLMContext([{"role": "system", "content": "lean"}, {"role": "user", "content": "Test turn"}])
                captured_live_view: list[str] = []

                async def fake_parent_stream(_self, _ctx, _svc=svc, _cap=captured_live_view):
                    _cap.append(_svc._turn_live_view)

                    async def _gen():
                        yield _chunk("OK")

                    return _gen()

                with patch(
                    "pipecat.services.nvidia.llm.NvidiaLLMService.get_chat_completions",
                    new=fake_parent_stream,
                ):
                    stream = await svc.get_chat_completions(context)
                    _ = [c async for c in stream]
                if expected_snippet:
                    self.assertIn(expected_snippet, captured_live_view[0])
                else:
                    self.assertEqual(captured_live_view[0], "")
                self.assertEqual(svc._turn_live_view, "")
                await svc.cleanup()

        asyncio.run(run())

    def test_consecutive_split_user_turns_merge_for_decision_and_thinker(self) -> None:
        async def run() -> None:
            svc, events = self._make_service("think")
            svc._heard_turn = "right then at what direction the smoke is flowing"
            context = LLMContext(
                [
                    {"role": "system", "content": "lean"},
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi there!"},
                    {"role": "user", "content": "And if an electric train is going towards"},
                    {"role": "user", "content": "right then at what direction the smoke is flowing"},
                ]
            )

            async def fake_parent_stream(_self, _ctx):
                async def _gen():
                    yield _chunk("Let me think about that.")

                return _gen()

            with patch(
                "pipecat.services.nvidia.llm.NvidiaLLMService.get_chat_completions",
                new=fake_parent_stream,
            ):
                stream = await svc.get_chat_completions(context)
                _ = [c async for c in stream]
            expected_full = (
                "And if an electric train is going towards right then at what direction the smoke is flowing"
            )
            self.assertEqual(events, [("think", expected_full, "")])
            self.assertEqual(
                svc._recent_history(context, 4),
                [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there!"}],
            )
            await svc.cleanup()

        asyncio.run(run())

    def test_voice_emotion_attaches_only_to_speaker_not_decision_client(self) -> None:
        async def run() -> None:
            svc, _ = self._make_service("respond")
            captured_utterances: list[str] = []
            orig_decide = svc._decision_config.client.decide

            async def spy_decide(*, state, questions):
                captured_utterances.append(state["latest_user_utterance"])
                return await orig_decide(state=state, questions=questions)

            svc._decision_config.client.decide = spy_decide
            svc._voice_emotion_provider = lambda: "[Voice emotion: frustrated]"
            svc._heard_turn = "This still isn't working."
            context = LLMContext(
                [{"role": "system", "content": "lean"}, {"role": "user", "content": "This still isn't working."}]
            )
            captured_emotion: list[str] = []

            async def fake_parent_stream(_self, _ctx):
                captured_emotion.append(svc._turn_voice_emotion)

                async def _gen():
                    yield _chunk("I'm sorry about that, let's fix it right away.")

                return _gen()

            with patch(
                "pipecat.services.nvidia.llm.NvidiaLLMService.get_chat_completions",
                new=fake_parent_stream,
            ):
                stream = await svc.get_chat_completions(context)
                _ = [c async for c in stream]
            self.assertEqual(captured_utterances, ["This still isn't working."])
            self.assertEqual(captured_emotion, ["[Voice emotion: frustrated]"])
            self.assertEqual(svc._turn_voice_emotion, "")
            await svc.cleanup()

        asyncio.run(run())

    def test_transport_voice_emotion_gating_and_consumption(self) -> None:
        from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents.subagents.transport.agent import (
            VisionTransportAgent,
        )
        from nemotron_voice_agent.pipecat.shared.audio_decision import AudioDecisionUpdate

        dummy = object.__new__(VisionTransportAgent)
        dummy._latest_voice_emotion = None
        dummy._audio_emotion_min_confidence = 0.55

        dummy.record_voice_emotion(
            AudioDecisionUpdate(
                answers={"emotion": {"neutral": 0.9, "happy": 0.1}},
                audio_seconds=1.0,
                latency_ms=25.0,
                finished=True,
            )
        )
        self.assertIsNone(dummy.consume_voice_emotion())

        dummy.record_voice_emotion(
            AudioDecisionUpdate(
                answers={"emotion": {"confused": 0.4, "neutral": 0.35}},
                audio_seconds=1.2,
                latency_ms=25.0,
                finished=True,
            )
        )
        self.assertIsNone(dummy.consume_voice_emotion())

        dummy.record_voice_emotion(
            AudioDecisionUpdate(
                answers={"emotion": {"confused": 0.78, "neutral": 0.22}},
                audio_seconds=1.5,
                latency_ms=25.0,
                finished=True,
            )
        )
        self.assertEqual(dummy.consume_voice_emotion(), "[Voice emotion: confused]")
        self.assertIsNone(dummy.consume_voice_emotion())

    def test_cfg_none_uses_fallback_envelope_for_delegation_and_live_view(self) -> None:
        async def run() -> None:
            events: list[tuple] = []

            async def on_think(transcript: str, hint: str) -> None:
                events.append(("think", transcript, hint))

            svc = SubagentsSpeakerVisionService(
                api_key="test",
                base_url="http://localhost:18004/v1",
                thinking_handler=on_think,
                visual_status_provider=lambda: "Holding a red mug.",
                camera_on_provider=lambda: True,
                decision_config=None,
                fallback_envelope_contract="Reply with JSON.",
            )
            svc._heard_turn = "Solve x^2 - 2x + 1 = 0"
            context = LLMContext(
                [{"role": "system", "content": "lean"}, {"role": "user", "content": "Solve x^2 - 2x + 1 = 0"}]
            )
            captured: list[tuple[bool, str]] = []

            async def fake_parent_stream(_self, _ctx):
                captured.append((svc._turn_json_mode, svc._turn_live_view))

                async def _gen():
                    yield _chunk(json.dumps({"turn_action": "think", "response": "Let me solve that."}))

                return _gen()

            with patch(
                "pipecat.services.nvidia.llm.NvidiaLLMService.get_chat_completions",
                new=fake_parent_stream,
            ):
                stream = await svc.get_chat_completions(context)
                chunks = [c.choices[0].delta.content async for c in stream if c.choices and c.choices[0].delta.content]
            self.assertEqual("".join(chunks), "Let me solve that.")
            self.assertEqual(captured, [(True, "[Live camera right now: Holding a red mug.]")])
            self.assertEqual(events, [("think", "Solve x^2 - 2x + 1 = 0", "")])
            await svc.cleanup()

        asyncio.run(run())

    def test_transient_decision_error_keeps_live_camera_grounding(self) -> None:
        async def run() -> None:
            svc, _ = self._make_service("respond", camera_on=True, decision_status=503)
            svc._heard_turn = "What am I holding?"
            context = LLMContext(
                [{"role": "system", "content": "lean"}, {"role": "user", "content": "What am I holding?"}]
            )
            captured_live: list[str] = []

            async def fake_parent_stream(_self, _ctx):
                captured_live.append(svc._turn_live_view)

                async def _gen():
                    yield _chunk("A mug.")

                return _gen()

            with patch(
                "pipecat.services.nvidia.llm.NvidiaLLMService.get_chat_completions",
                new=fake_parent_stream,
            ):
                stream = await svc.get_chat_completions(context)
                _ = [c async for c in stream]
            self.assertIn("Holding a mug.", captured_live[0])
            await svc.cleanup()

        asyncio.run(run())

    def test_capture_highres_dispatches_immediately_before_stream_ends(self) -> None:
        async def run() -> None:
            svc, events = self._make_service("capture_highres", camera_on=True)
            svc._heard_turn = "Yes, take a closer look"
            context = LLMContext(
                [{"role": "system", "content": "lean"}, {"role": "user", "content": "Yes, take a closer look"}]
            )
            dispatched_before_stream: list[list[tuple]] = []

            async def fake_parent_stream(_self, _ctx):
                dispatched_before_stream.append(list(events))

                async def _gen():
                    yield _chunk("Taking a closer snapshot.")

                return _gen()

            with patch(
                "pipecat.services.nvidia.llm.NvidiaLLMService.get_chat_completions",
                new=fake_parent_stream,
            ):
                stream = await svc.get_chat_completions(context)
                _ = [c async for c in stream]
            self.assertEqual(dispatched_before_stream[0], [("highres", "Yes, take a closer look")])
            self.assertEqual(events, [("highres", "Yes, take a closer look")])
            await svc.cleanup()

        asyncio.run(run())

    def test_build_chat_completion_params_handles_list_content_blocks(self) -> None:
        svc, _ = self._make_service("respond")
        svc._turn_live_view = "[Live camera right now: Holding a mug.]"
        svc._turn_voice_emotion = "[Voice emotion: happy]"
        svc._turn_instruction = "Keep it brief."
        base = {"messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]}
        with patch(
            "pipecat.services.nvidia.llm.NvidiaLLMService.build_chat_completion_params",
            return_value=base,
        ):
            params = svc.build_chat_completion_params(LLMContext([]))
        self.assertEqual(len(params["messages"]), 1)
        parts = params["messages"][0]["content"]
        self.assertEqual(parts[0]["text"], "[Live camera right now: Holding a mug.]\n\n")
        self.assertEqual(parts[-2]["text"], " [Voice emotion: happy]")
        self.assertEqual(parts[-1]["text"], "\n\nKeep it brief.")

    def test_cfg_none_camera_off_uses_neutral_status_not_imperative_directive(self) -> None:
        async def run() -> None:
            svc = SubagentsSpeakerVisionService(
                api_key="test",
                base_url="http://localhost:18004/v1",
                camera_on_provider=lambda: False,
                decision_config=None,
                fallback_envelope_contract="Reply with JSON.",
            )
            svc._heard_turn = "Tell me a joke"
            context = LLMContext([{"role": "system", "content": "lean"}, {"role": "user", "content": "Tell me a joke"}])
            captured_live: list[str] = []

            async def fake_parent_stream(_self, _ctx):
                captured_live.append(svc._turn_live_view)

                async def _gen():
                    yield _chunk(json.dumps({"turn_action": "respond", "response": "Why did the chicken cross?"}))

                return _gen()

            with patch(
                "pipecat.services.nvidia.llm.NvidiaLLMService.get_chat_completions",
                new=fake_parent_stream,
            ):
                stream = await svc.get_chat_completions(context)
                _ = [c async for c in stream]
            self.assertEqual(captured_live[0], "[Live camera right now: Camera is OFF.]")
            self.assertNotIn("tell the user", captured_live[0])
            await svc.cleanup()

        asyncio.run(run())

    def test_capture_highres_downgraded_with_camera_off_attaches_camera_off_directive(self) -> None:
        async def run() -> None:
            svc, events = self._make_service(
                "capture_highres",
                camera_on=False,
                needs_live_camera_choice="no",
            )
            svc._heard_turn = "Take a closer look"
            context = LLMContext(
                [{"role": "system", "content": "lean"}, {"role": "user", "content": "Take a closer look"}]
            )
            captured_live: list[str] = []

            async def fake_parent_stream(_self, _ctx):
                captured_live.append(svc._turn_live_view)

                async def _gen():
                    yield _chunk("My camera is off right now.")

                return _gen()

            with patch(
                "pipecat.services.nvidia.llm.NvidiaLLMService.get_chat_completions",
                new=fake_parent_stream,
            ):
                stream = await svc.get_chat_completions(context)
                _ = [c async for c in stream]
            self.assertEqual(events, [])
            self.assertIn("Camera is OFF", captured_live[0])
            await svc.cleanup()

        asyncio.run(run())

    def test_fallback_envelope_missing_upload_and_non_json_raw_text(self) -> None:
        async def run() -> None:
            events: list[tuple] = []

            async def on_media(transcript: str, prompt: str, action: str, source: str) -> None:
                events.append(("media", transcript, prompt, action, source))

            svc = SubagentsSpeakerVisionService(
                api_key="test",
                base_url="http://localhost:18004/v1",
                media_analysis_prompt_handler=on_media,
                uploaded_attachment_available=lambda: False,
                decision_config=None,
                fallback_envelope_contract="Reply with JSON.",
                fallback_missing_upload_response="Upload a file first, please.",
            )
            context = LLMContext([{"role": "system", "content": "lean"}, {"role": "user", "content": "Check my PDF"}])

            async def fake_missing_upload_stream(_self, _ctx):
                async def _gen():
                    yield _chunk(json.dumps({"turn_action": "analyze_attachment", "response": "Checking it."}))

                return _gen()

            svc._heard_turn = "Check my PDF"
            with patch(
                "pipecat.services.nvidia.llm.NvidiaLLMService.get_chat_completions",
                new=fake_missing_upload_stream,
            ):
                stream = await svc.get_chat_completions(context)
                spoken = "".join(
                    [c.choices[0].delta.content async for c in stream if c.choices and c.choices[0].delta.content]
                )
            self.assertEqual(spoken, "Upload a file first, please.")
            self.assertEqual(events, [])

            async def fake_plain_stream(_self, _ctx):
                async def _gen():
                    yield _chunk("Plain text answer without JSON.")

                return _gen()

            svc._heard_turn = "Hello"
            with patch(
                "pipecat.services.nvidia.llm.NvidiaLLMService.get_chat_completions",
                new=fake_plain_stream,
            ):
                stream = await svc.get_chat_completions(context)
                spoken = "".join(
                    [c.choices[0].delta.content async for c in stream if c.choices and c.choices[0].delta.content]
                )
            self.assertEqual(spoken, "Plain text answer without JSON.")
            await svc.cleanup()

        asyncio.run(run())

    def test_decision_below_threshold_defaults_to_respond(self) -> None:
        async def run() -> None:
            events: list[tuple] = []

            def handler(_request: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    200,
                    json={
                        "answers": {
                            "turn_action": {"choice": "think", "confidence": 0.4},
                            "media_analysis_action": {"choice": "none", "confidence": 0.9},
                            "needs_live_camera": {"choice": "no", "confidence": 0.9},
                        }
                    },
                )

            http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            cfg = SpeakerDecisionConfig(
                client=TextDecisionClient(
                    base_url="http://decision:8000/v1",
                    model_id="test/decision",
                    http_client=http_client,
                ),
                turn_action_instructions="pick",
                turn_action_criteria={"respond": "r", "think": "t"},
                media_action_instructions="pick media",
                media_action_criteria={"none": "n"},
                action_directives={"think": "Tell the user you are thinking."},
                min_confidence=0.6,
            )

            async def on_think(prompt: str, summary: str) -> None:
                events.append(("think", prompt, summary))

            svc = SubagentsSpeakerVisionService(
                api_key="test-key",
                base_url="http://speaker:8000/v1",
                thinking_handler=on_think,
                decision_config=cfg,
            )
            svc._heard_turn = "Quick question"
            context = LLMContext([{"role": "system", "content": "lean"}, {"role": "user", "content": "Quick question"}])

            async def fake_parent_stream(_self, _ctx):
                async def _gen():
                    yield _chunk("Direct answer.")

                return _gen()

            with patch(
                "pipecat.services.nvidia.llm.NvidiaLLMService.get_chat_completions",
                new=fake_parent_stream,
            ):
                stream = await svc.get_chat_completions(context)
                spoken = "".join(
                    [c.choices[0].delta.content async for c in stream if c.choices and c.choices[0].delta.content]
                )
            self.assertEqual(spoken, "Direct answer.")
            self.assertEqual(events, [])
            await svc.cleanup()

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
