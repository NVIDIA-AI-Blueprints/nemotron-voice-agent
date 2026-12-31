# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D101, D102, D103

"""Realtime responses finish whether or not the reply is spoken."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMRunFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService
from pipecat.services.tts_service import TTSService
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.utils.text.base_text_aggregator import TextType

from nemotron_voice_agent.core.realtime.lifecycle import track_assistant_announcement
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.observer import RealtimeLifecycleObserver
from nemotron_voice_agent.pipecat.runtime.gateways.realtime.serializer import RealtimeFrameSerializer

ITEM_EVENTS = {"conversation.item.created", "response.output_item.added", "response.content_part.added"}


def tool_calls_started(call_id: str = "call_1") -> FunctionCallsStartedFrame:
    return FunctionCallsStartedFrame(
        function_calls=[SimpleNamespace(tool_call_id=call_id, function_name="calculate_bmi", arguments={})]
    )


def tool_result(call_id: str = "call_1", **kwargs: Any) -> FunctionCallResultFrame:
    kwargs.setdefault("result", {"bmi": 22.86})
    return FunctionCallResultFrame(function_name="calculate_bmi", tool_call_id=call_id, arguments={}, **kwargs)


class RealtimeResponseLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.new_session()

    def new_session(self) -> None:
        self.emitted: list[dict[str, Any]] = []
        self.serializer = RealtimeFrameSerializer()

        async def emit(event: dict[str, Any]) -> None:
            with track_assistant_announcement(self.serializer.conversation, event):
                self.emitted.append(event)

        self.serializer.set_emit(emit)
        self.serializer.conversation.open_client_text()
        self.observer = RealtimeLifecycleObserver(emit=emit, conversation=self.serializer.conversation)
        self.serializer.set_on_response_cancel(self.observer.on_response_cancelled)

    async def push(self, frame: Frame, *, source: Any = None) -> None:
        await self.observer.on_push_frame(
            FramePushed(
                source=source or MagicMock(),
                destination=MagicMock(),
                frame=frame,
                direction=FrameDirection.DOWNSTREAM,
                timestamp=0,
            )
        )

    async def push_output_stop(self) -> None:
        """Simulate the output transport re-pushing TTSStoppedFrame after audio drains."""
        await self.push(TTSStoppedFrame(), source=MagicMock(spec=BaseOutputTransport))

    async def response_create(self) -> Frame | None:
        return await self.serializer.deserialize(json.dumps({"type": "response.create"}))

    def types(self) -> list[str]:
        return [event["type"] for event in self.emitted]

    def done_events(self) -> list[dict[str, Any]]:
        return [event for event in self.emitted if event["type"] == "response.done"]

    async def test_response_create_announces_only_the_response(self) -> None:
        frame = await self.response_create()

        self.assertIsInstance(frame, LLMRunFrame)
        self.assertEqual(self.types(), ["response.created"])

    async def test_reply_without_speech_finishes_when_the_llm_run_ends(self) -> None:
        for text in (None, "", "  \n "):
            with self.subTest(text=text):
                self.new_session()
                await self.response_create()
                await self.push(LLMFullResponseStartFrame())
                if text is not None:
                    await self.push(LLMTextFrame(text=text))
                await self.push(LLMFullResponseEndFrame())

                done = self.done_events()
                self.assertEqual(len(done), 1)
                self.assertEqual(done[0]["response"]["object"], "realtime.response")
                self.assertEqual(done[0]["response"]["status"], "completed")
                self.assertEqual(done[0]["response"]["output"], [])
                self.assertFalse(ITEM_EVENTS & set(self.types()))
                self.assertIsInstance(await self.response_create(), LLMRunFrame)

    async def test_spoken_reply_announces_item_on_first_speakable_text_and_waits_for_audio(self) -> None:
        await self.response_create()
        await self.push(LLMFullResponseStartFrame())
        await self.push(LLMTextFrame(text="\n\n"))
        self.assertEqual(self.types(), ["response.created"])

        await self.push(LLMTextFrame(text="Hello there."))
        self.assertEqual(
            self.types(),
            [
                "response.created",
                "conversation.item.created",
                "response.output_item.added",
                "response.content_part.added",
            ],
        )
        await self.push(LLMFullResponseEndFrame())
        self.assertEqual(self.done_events(), [])

        await self.push(TTSTextFrame(text="Hello there.", text_type=TextType.SENTENCE))
        await self.push_output_stop()
        done = self.done_events()
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0]["response"]["status"], "completed")
        self.assertEqual(done[0]["response"]["output"][0]["content"][0]["transcript"], "Hello there.")

    async def test_server_tool_round_stays_in_one_response(self) -> None:
        await self.response_create()
        await self.push(LLMFullResponseStartFrame())
        await self.push(tool_calls_started())
        await self.push(LLMFullResponseEndFrame())
        await self.push(FunctionCallInProgressFrame(function_name="calculate_bmi", tool_call_id="call_1", arguments={}))
        await self.push(tool_result())
        self.assertEqual(self.done_events(), [])

        await self.push(LLMFullResponseStartFrame())
        await self.push(LLMTextFrame(text="Your BMI is 22.9."))
        await self.push(LLMFullResponseEndFrame())
        await self.push(TTSTextFrame(text="Your BMI is 22.9.", text_type=TextType.SENTENCE))
        await self.push_output_stop()

        self.assertEqual(self.types().count("response.created"), 1)
        done = self.done_events()
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0]["response"]["status"], "completed")
        self.assertEqual(done[0]["response"]["output"][0]["content"][0]["transcript"], "Your BMI is 22.9.")

    async def test_tool_result_received_before_llm_run_ends_still_waits_for_follow_up(self) -> None:
        await self.response_create()
        await self.push(LLMFullResponseStartFrame())
        await self.push(LLMTextFrame(text="..."))
        await self.push(tool_calls_started())
        await self.push(tool_result())
        await self.push(LLMFullResponseEndFrame())
        self.assertEqual(self.done_events(), [])

        await self.push(LLMFullResponseStartFrame())
        await self.push(LLMFullResponseEndFrame())
        done = self.done_events()
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0]["response"]["status"], "completed")
        self.assertEqual(done[0]["response"]["output"], [])

    async def test_tool_result_without_follow_up_finishes_reply_without_speech(self) -> None:
        cases = {
            "run_llm=False": {"run_llm": False},
            "properties.run_llm=False": {"properties": FunctionCallResultProperties(run_llm=False)},
            "empty result": {"result": None},
        }
        for case, result_kwargs in cases.items():
            with self.subTest(case=case):
                self.new_session()
                await self.response_create()
                await self.push(LLMFullResponseStartFrame())
                await self.push(tool_calls_started())
                await self.push(LLMFullResponseEndFrame())
                self.assertEqual(self.done_events(), [])

                await self.push(tool_result(**result_kwargs))
                done = self.done_events()
                self.assertEqual(len(done), 1)
                self.assertEqual(done[0]["response"]["status"], "completed")
                self.assertEqual(done[0]["response"]["output"], [])

    async def test_sibling_tool_results_preserve_requested_follow_up(self) -> None:
        for followup_first in (True, False):
            for followup_text in (None, "Your BMI is 22.9."):
                with self.subTest(followup_first=followup_first, followup_text=followup_text):
                    self.new_session()
                    await self.response_create()
                    response_id = self.serializer.conversation.response_id
                    await self.push(LLMFullResponseStartFrame())
                    await self.push(
                        FunctionCallsStartedFrame(
                            function_calls=[
                                SimpleNamespace(tool_call_id=call_id, function_name="calculate_bmi", arguments={})
                                for call_id in ("followup", "no_followup")
                            ]
                        )
                    )
                    for call_id in ("followup", "no_followup"):
                        await self.push(
                            FunctionCallInProgressFrame(
                                function_name="calculate_bmi", tool_call_id=call_id, arguments={}, group_id="same"
                            )
                        )
                    await self.push(LLMFullResponseEndFrame())
                    results = [tool_result("followup", run_llm=True), tool_result("no_followup", run_llm=False)]
                    for result in results if followup_first else reversed(results):
                        await self.push(result)
                        self.assertEqual(self.done_events(), [])

                    await self.push(LLMFullResponseStartFrame())
                    if followup_text is not None:
                        await self.push(LLMTextFrame(text=followup_text))
                    await self.push(LLMFullResponseEndFrame())
                    if followup_text is not None:
                        self.assertEqual(self.done_events(), [])
                        await self.push(TTSTextFrame(text=followup_text, text_type=TextType.SENTENCE))
                        await self.push_output_stop()

                    self.assertEqual(self.types().count("response.created"), 1)
                    self.assertEqual(len(self.done_events()), 1)
                    self.assertEqual(self.done_events()[0]["response"]["id"], response_id)
                    self.assertEqual(self.done_events()[0]["response"]["status"], "completed")
                    self.assertIsInstance(await self.response_create(), LLMRunFrame)

    async def test_follow_up_can_start_before_sibling_tool_finishes(self) -> None:
        for llm_finishes_first in (True, False):
            with self.subTest(llm_finishes_first=llm_finishes_first):
                self.new_session()
                await self.response_create()
                await self.push(LLMFullResponseStartFrame())
                await self.push(tool_calls_started("followup"))
                await self.push(tool_calls_started("no_followup"))
                await self.push(LLMFullResponseEndFrame())
                await self.push(tool_result("followup", run_llm=True))
                await self.push(LLMFullResponseStartFrame())
                completions = [LLMFullResponseEndFrame(), tool_result("no_followup", run_llm=False)]
                if not llm_finishes_first:
                    completions.reverse()
                await self.push(completions[0])
                self.assertEqual(self.done_events(), [])
                await self.push(completions[1])

                self.assertEqual(self.types().count("response.created"), 1)
                self.assertEqual(len(self.done_events()), 1)
                self.assertEqual(self.done_events()[0]["response"]["status"], "completed")
                self.assertIsInstance(await self.response_create(), LLMRunFrame)

    async def test_default_tool_follow_up_respects_pending_siblings_in_its_group(self) -> None:
        """A default follow-up waits for its group. An explicit false result adds no run."""
        for sibling_group in (None, "same", "other"):
            for default_result_first in (True, False):
                with self.subTest(sibling_group=sibling_group, default_result_first=default_result_first):
                    self.new_session()
                    await self.response_create()
                    await self.push(LLMFullResponseStartFrame())
                    for call_id, group_id in (
                        ("default", "same" if sibling_group else None),
                        ("explicit", sibling_group),
                    ):
                        await self.push(tool_calls_started(call_id))
                        await self.push(
                            FunctionCallInProgressFrame(
                                function_name="calculate_bmi", tool_call_id=call_id, arguments={}, group_id=group_id
                            )
                        )
                    await self.push(LLMFullResponseEndFrame())
                    results = [tool_result("default"), tool_result("explicit", run_llm=False)]
                    for result in results if default_result_first else reversed(results):
                        await self.push(result)

                    expects_follow_up = not (sibling_group == "same" and default_result_first)
                    if expects_follow_up:
                        self.assertEqual(self.done_events(), [])
                        await self.push(LLMFullResponseStartFrame())
                        await self.push(LLMFullResponseEndFrame())
                    self.assertEqual(self.types().count("response.created"), 1)
                    self.assertEqual(len(self.done_events()), 1)
                    self.assertEqual(self.done_events()[0]["response"]["status"], "completed")
                    self.assertIsInstance(await self.response_create(), LLMRunFrame)

    async def test_cancelled_group_member_waits_for_sibling_follow_up_decision(self) -> None:
        await self.response_create()
        await self.push(LLMFullResponseStartFrame())
        calls = [
            SimpleNamespace(tool_call_id=call_id, function_name="calculate_bmi", arguments={})
            for call_id in ("timeout", "no_follow_up")
        ]
        await self.push(FunctionCallsStartedFrame(function_calls=calls, group_id="batch"))
        await self.push(
            FunctionCallInProgressFrame(
                function_name="calculate_bmi", tool_call_id="timeout", arguments={}, group_id="batch"
            )
        )
        await self.push(LLMFullResponseEndFrame())
        await self.push(FunctionCallCancelFrame(function_name="calculate_bmi", tool_call_id="timeout", run_llm=True))
        self.assertEqual(self.done_events(), [])

        await self.push(tool_result("no_follow_up", run_llm=False))

        self.assertEqual(len(self.done_events()), 1)
        self.assertIsInstance(await self.response_create(), LLMRunFrame)

    async def test_mixed_group_finishes_after_server_tool_without_requesting_follow_up(self) -> None:
        tools = MagicMock()
        tools.public_name.side_effect = {"lookup_inventory": "lookup_inventory"}.get
        tools.response_finished = AsyncMock()
        self.observer = RealtimeLifecycleObserver(
            emit=self.observer._emit_fn, conversation=self.serializer.conversation, client_tools=tools
        )
        await self.response_create()
        await self.push(LLMFullResponseStartFrame())
        await self.push(
            FunctionCallsStartedFrame(
                function_calls=[
                    SimpleNamespace(tool_call_id="lookup", function_name="lookup_inventory", arguments={}),
                    SimpleNamespace(tool_call_id="calculate", function_name="calculate_bmi", arguments={}),
                ],
                group_id="mixed",
            )
        )
        await self.push(LLMTextFrame(text="I will look that up."))
        await self.push(LLMFullResponseEndFrame())
        await self.push_output_stop()
        self.assertEqual(self.done_events(), [])

        await self.push(tool_result("calculate", run_llm=True))

        self.assertEqual(len(self.done_events()), 1)
        reply = self.done_events()[0]["response"]
        self.assertEqual([item["type"] for item in reply["output"]], ["function_call", "message"])
        self.assertEqual(reply["output"][0]["call_id"], "lookup")
        tools.response_finished.assert_awaited_once_with(response_id=reply["id"], status="completed")

    async def test_late_stop_from_cancelled_tts_context_cannot_complete_next_response(self) -> None:
        tts = MagicMock(spec=TTSService)
        await self.response_create()
        await self.push(TTSStartedFrame(context_id="previous"), source=tts)
        await self.serializer.deserialize(json.dumps({"type": "response.cancel"}))
        await self.response_create()
        next_id = self.serializer.conversation.response_id
        await self.push(ErrorFrame(error="Previous synthesis failed", processor=tts), source=tts)
        await self.push(TTSStartedFrame(context_id="current"), source=tts)

        await self.push(TTSStoppedFrame(context_id="previous"), source=MagicMock(spec=BaseOutputTransport))
        self.assertEqual(self.serializer.conversation.response_id, next_id)
        self.assertEqual(len(self.done_events()), 1)

        await self.push(
            TTSAudioRawFrame(audio=b"\x00\x01", sample_rate=24_000, num_channels=1, context_id="current"), source=tts
        )
        await self.push(TTSStoppedFrame(context_id="current"), source=MagicMock(spec=BaseOutputTransport))
        self.assertEqual(len(self.done_events()), 2)
        self.assertEqual(self.done_events()[1]["response"]["id"], next_id)
        self.assertEqual(self.done_events()[1]["response"]["status"], "completed")
        self.assertNotIn("error", self.types())

    async def test_llm_error_fails_reply_without_speech(self) -> None:
        await self.response_create()
        await self.push(LLMFullResponseStartFrame())
        error = ErrorFrame(error="Error during completion: upstream returned 500")
        error.processor = MagicMock(spec=LLMService)
        await self.push(error)
        await self.push(LLMFullResponseEndFrame())

        self.assertIn("error", self.types())
        done = self.done_events()
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0]["response"]["status"], "failed")
        self.assertIsInstance(await self.response_create(), LLMRunFrame)

    async def test_error_from_another_processor_does_not_fail_the_reply(self) -> None:
        await self.response_create()
        await self.push(LLMFullResponseStartFrame())
        await self.push(ErrorFrame(error="ASR stream reconnecting"))
        await self.push(LLMFullResponseEndFrame())

        self.assertEqual(self.done_events()[0]["response"]["status"], "completed")

    async def test_voice_turn_reply_without_speech_opens_no_response(self) -> None:
        await self.push(LLMFullResponseStartFrame())
        await self.push(LLMTextFrame(text="  "))
        await self.push(TTSTextFrame(text="...", text_type=TextType.SENTENCE))
        await self.push(LLMFullResponseEndFrame())

        self.assertEqual(self.emitted, [])
        self.assertIsNone(self.serializer.conversation.response_id)

    async def test_interruption_during_tool_round_cancels_and_resets_tracking(self) -> None:
        await self.response_create()
        await self.push(LLMFullResponseStartFrame())
        await self.push(tool_calls_started())
        await self.push(LLMFullResponseEndFrame())
        await self.push(InterruptionFrame())
        self.assertEqual(self.done_events()[0]["response"]["status"], "cancelled")

        self.emitted.clear()
        await self.response_create()
        await self.push(LLMFullResponseStartFrame())
        await self.push(LLMFullResponseEndFrame())
        done = self.done_events()
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0]["response"]["status"], "completed")

    async def test_response_cancel_before_speech_finishes_without_output(self) -> None:
        await self.response_create()
        frame = await self.serializer.deserialize(json.dumps({"type": "response.cancel"}))

        self.assertIsInstance(frame, InterruptionFrame)
        done = self.done_events()
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0]["response"]["status"], "cancelled")
        self.assertEqual(done[0]["response"]["output"], [])

    async def test_invalid_cancel_id_cannot_interrupt_the_active_response(self) -> None:
        await self.response_create()
        active_id = self.serializer.conversation.response_id
        for response_id in (3, "", " ", "resp_stale"):
            with self.subTest(response_id=response_id):
                frame = await self.serializer.deserialize(
                    json.dumps({"type": "response.cancel", "event_id": "cancel-invalid", "response_id": response_id})
                )
                self.assertIsNone(frame)
                self.assertEqual(self.serializer.conversation.response_id, active_id)
                error = self.emitted[-1]["error"]
                self.assertEqual(
                    (error["code"], error["param"], error["event_id"]),
                    ("invalid_value", "response_id", "cancel-invalid"),
                )
        self.assertEqual(self.done_events(), [])
        frame = await self.serializer.deserialize(json.dumps({"type": "response.cancel", "response_id": active_id}))
        self.assertIsInstance(frame, InterruptionFrame)
        terminal = self.done_events()[0]["response"]
        self.assertEqual((terminal["id"], terminal["status"]), (active_id, "cancelled"))

    async def test_cancel_frame_does_not_cancel_the_next_response(self) -> None:
        await self.response_create()
        interruption = await self.serializer.deserialize(json.dumps({"type": "response.cancel"}))
        self.emitted.clear()

        await self.response_create()
        response_id = self.serializer.conversation.response_id
        await self.push(interruption)
        await self.push(LLMFullResponseStartFrame())
        await self.push(LLMFullResponseEndFrame())

        self.assertEqual(len(self.done_events()), 1)
        self.assertEqual(self.done_events()[0]["response"]["id"], response_id)
        self.assertEqual(self.done_events()[0]["response"]["status"], "completed")

    async def test_delayed_applied_interruption_preserves_new_run_and_tools(self) -> None:
        """Deliver the old interruption after the replacement turn starts."""
        for event_type in ("response.cancel", "conversation.item.truncate"):
            for has_tool in (False, True):
                with self.subTest(event_type=event_type, has_tool=has_tool):
                    self.new_session()
                    await self.response_create()
                    event = {"type": event_type}
                    if event_type == "conversation.item.truncate":
                        history = MagicMock()
                        self.serializer.set_assistant_history(history)
                        await self.push(LLMTextFrame(text="The earlier response."))
                        event.update(
                            item_id=self.serializer.conversation.assistant_item_id,
                            content_index=0,
                            audio_end_ms=0,
                        )
                    interruption = await self.serializer.deserialize(json.dumps(event))
                    self.assertIsInstance(interruption, InterruptionFrame)
                    if event_type == "conversation.item.truncate":
                        history.discard_unheard.assert_called_once_with(event["item_id"])
                    self.emitted.clear()

                    await self.response_create()
                    response_id = self.serializer.conversation.response_id
                    await self.push(LLMFullResponseStartFrame())
                    if has_tool:
                        await self.push(tool_calls_started("new_call"))
                    await self.push(interruption)
                    await self.push(LLMFullResponseEndFrame())
                    if has_tool:
                        self.assertEqual(self.done_events(), [])
                        await self.push(tool_result("new_call", run_llm=False))

                    self.assertEqual(len(self.done_events()), 1)
                    self.assertEqual(self.done_events()[0]["response"]["id"], response_id)
                    self.assertEqual(self.done_events()[0]["response"]["status"], "completed")
                    self.assertIsInstance(await self.response_create(), LLMRunFrame)

    async def test_fresh_barge_in_still_cancels_after_an_old_cancellation(self) -> None:
        await self.response_create()
        old_interruption = await self.serializer.deserialize(json.dumps({"type": "response.cancel"}))
        self.emitted.clear()
        await self.response_create()
        await self.push(LLMFullResponseStartFrame())
        await self.push(old_interruption)
        await self.push(InterruptionFrame())

        self.assertEqual(len(self.done_events()), 1)
        self.assertEqual(self.done_events()[0]["response"]["status"], "cancelled")
        self.assertIsInstance(await self.response_create(), LLMRunFrame)
        await self.push(LLMFullResponseStartFrame())
        await self.push(LLMFullResponseEndFrame())
        self.assertEqual(self.done_events()[-1]["response"]["status"], "completed")

    async def test_idle_cancel_after_speech_with_no_model_run_returns_correlated_error(self) -> None:
        await self.push(UserStartedSpeakingFrame())
        await self.push(UserStoppedSpeakingFrame())
        cancel = {"type": "response.cancel", "event_id": "idle-after-speech"}
        self.assertIsNone(await self.serializer.deserialize(json.dumps(cancel)))
        error = self.emitted[-1]["error"]
        self.assertEqual((error["code"], error["event_id"]), ("response_cancel_not_active", "idle-after-speech"))
        self.assertIsInstance(await self.response_create(), LLMRunFrame)

    async def test_old_tool_result_does_not_finish_the_next_response(self) -> None:
        await self.response_create()
        await self.push(LLMFullResponseStartFrame())
        await self.push(tool_calls_started())
        await self.push(LLMFullResponseEndFrame())
        await self.push(InterruptionFrame())
        self.emitted.clear()

        await self.response_create()
        await self.push(tool_result(run_llm=False))
        self.assertEqual(self.done_events(), [])
        await self.push(LLMFullResponseStartFrame())
        await self.push(LLMFullResponseEndFrame())
        self.assertEqual(self.done_events()[0]["response"]["status"], "completed")

    async def test_overlapping_voice_run_error_does_not_fail_client_response(self) -> None:
        """Start the committed voice turn before the client requests its response."""
        await self.push(LLMFullResponseStartFrame())
        await self.response_create()
        await self.push(LLMFullResponseStartFrame())
        error = ErrorFrame(error="The older voice-turn completion failed")
        error.processor = MagicMock(spec=LLMService)
        await self.push(error)
        await self.push(LLMFullResponseEndFrame())
        self.assertEqual(self.done_events(), [])

        await self.push(LLMFullResponseEndFrame())
        self.assertEqual(len(self.done_events()), 1)
        self.assertEqual(self.done_events()[0]["response"]["status"], "completed")

    async def test_finished_turn_frames_at_later_edges_open_no_new_response(self) -> None:
        """Replay the same text frame after the output transport finishes the turn."""
        tts_text = TTSTextFrame(text="Hi there.", text_type=TextType.SENTENCE)
        await self.push(LLMFullResponseStartFrame())
        await self.push(LLMTextFrame(text="Hi there."))
        await self.push(LLMFullResponseEndFrame())
        await self.push(tts_text)
        await self.push_output_stop()
        self.assertEqual(len(self.done_events()), 1)

        self.emitted.clear()
        await self.push(tts_text)
        self.assertEqual(self.emitted, [])
        self.assertIsNone(self.serializer.conversation.response_id)


if __name__ == "__main__":
    unittest.main()
