# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D103

"""OpenAI Chat stream compatibility and terminal safeguards."""

import asyncio
import unittest
from unittest.mock import patch

from openai.types import CompletionUsage
from openai.types.chat import ChatCompletionChunk
from openai.types.completion_usage import PromptTokensDetails

from nemotron_voice_agent.core.realtime.provider_stream import (
    ProviderDeadlines,
    ProviderFailure,
    ProviderOutcome,
    normalize_tool_stream,
)


def chunk(delta=None, finish_reason=None, usage=None):
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
    return ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "fixture",
            "choices": choices,
            "usage": usage,
        }
    )


def fragment(index, name=None, call_id=None, arguments=""):
    return {"index": index, "id": call_id, "function": {"name": name, "arguments": arguments}}


class ProviderStreamTests(unittest.IsolatedAsyncioTestCase):
    async def normalize(self, *packets, emitted=None, **policy):
        async def replay():
            for packet in packets:
                yield packet

        outcome = ProviderOutcome()
        calls = {"lookup_order", "lookup_shipping"}
        normalized = [] if emitted is None else emitted
        async for packet in normalize_tool_stream(replay(), outcome, calls.__contains__, **policy):
            normalized.append(packet)
        return normalized, outcome

    async def test_interleaved_tools_replay_in_order_before_terminal_and_preserve_text_and_usage(self):
        usage = {"prompt_tokens": 7, "completion_tokens": 9, "total_tokens": 16}
        packets, outcome = await self.normalize(
            chunk(
                {
                    "content": "Checking now.",
                    "tool_calls": [
                        fragment(7, "lookup_shipping", "shipping", '{"city":'),
                        fragment(2, "lookup_", "order", '{"id":'),
                    ],
                }
            ),
            chunk({"tool_calls": [fragment(2, "order", arguments='"A-1"}'), fragment(7, arguments='"Paris"}')]}),
            chunk({}, "stop"),
            chunk({"content": ""}, usage=usage),
        )
        choices = [item for packet in packets for item in packet.choices]
        self.assertEqual("".join(choice.delta.content or "" for choice in choices), "Checking now.")
        self.assertEqual([packet.usage.model_dump(exclude_none=True) for packet in packets if packet.usage], [usage])
        self.assertEqual(
            [
                (call.index, call.id, call.function.name, call.function.arguments)
                for choice in choices
                for call in choice.delta.tool_calls or ()
            ],
            [(0, "order", "lookup_order", '{"id":"A-1"}'), (1, "shipping", "lookup_shipping", '{"city":"Paris"}')],
        )
        self.assertEqual(choices[-1].finish_reason, "tool_calls")
        self.assertTrue(outcome.finished and outcome.saw_text and outcome.saw_tool)
        self.assertEqual(outcome.finish_reason, "stop")

    async def test_trailing_usage_cannot_publish_text_or_change_the_first_terminal(self):
        usage = {"prompt_tokens": 7, "completion_tokens": 9, "total_tokens": 16}
        packets, outcome = await self.normalize(
            chunk({"content": "Complete."}, "stop"),
            chunk({"content": "Unexpected text."}),
            chunk({"tool_calls": [fragment(0, "lookup_order", "late-call", "{}")]}, "length", usage),
        )
        choices = [item for packet in packets for item in packet.choices]
        self.assertEqual("".join(choice.delta.content or "" for choice in choices), "Complete.")
        self.assertFalse(any(choice.delta.tool_calls for choice in choices))
        self.assertEqual([packet.usage.model_dump(exclude_none=True) for packet in packets if packet.usage], [usage])
        self.assertEqual([choice.finish_reason for choice in choices if choice.finish_reason], ["stop"])
        self.assertEqual(outcome.finish_reason, "stop")

    async def test_malformed_optional_usage_after_terminal_is_ignored(self):
        malformed = CompletionUsage.model_construct(
            prompt_tokens=7,
            completion_tokens=9,
            total_tokens=16,
            prompt_tokens_details=PromptTokensDetails.model_construct(cache_write_tokens="invalid"),
        )
        terminal = chunk({"content": "Complete."}, "stop")
        valid = chunk(usage={"prompt_tokens": 7, "completion_tokens": 9, "total_tokens": 16}).usage
        optional = [
            chunk(delta).model_copy(update={"usage": usage})
            for delta in (None, {"content": "Unexpected late text."})
            for usage in (
                malformed,
                valid.model_copy(update={"prompt_tokens": "7"}),
                valid.model_copy(update={"completion_tokens": True}),
                valid.model_copy(
                    update={"prompt_tokens_details": PromptTokensDetails().model_copy(update={"cached_tokens": "3"})}
                ),
            )
        ]

        packets, outcome = await self.normalize(terminal, *optional, chunk().model_copy(update={"usage": valid}))
        accounted = [packet.usage for packet in packets if packet.usage is not None]
        self.assertEqual(len(accounted), 1)
        self.assertIs(accounted[0], valid)
        self.assertTrue(outcome.finished)
        self.assertEqual(packets[-1].choices[0].finish_reason, "stop")

    async def test_malformed_usage_on_terminal_preserves_same_packet_text_and_outcome(self):
        malformed = CompletionUsage.model_construct(prompt_tokens="invalid", completion_tokens=9, total_tokens=16)
        terminal = chunk({"content": "Partial reply."}, "length").model_copy(update={"usage": malformed})

        packets, outcome = await self.normalize(terminal)

        self.assertTrue(all(packet.usage is None for packet in packets))
        self.assertEqual(packets[0].choices[0].delta.content, "Partial reply.")
        self.assertEqual(packets[-1].choices[0].finish_reason, "length")
        self.assertTrue(outcome.finished)

    async def test_incomplete_terminals_never_replay_even_parseable_calls(self):
        for reason in ("length", "content_filter"):
            with self.subTest(reason=reason):
                packets, outcome = await self.normalize(
                    chunk({"tool_calls": [fragment(0, "lookup_order", "order", "{}")]}),
                    chunk({}, reason),
                )
                self.assertFalse(any(choice.delta.tool_calls for packet in packets for choice in packet.choices))
                self.assertEqual(packets[-1].choices[0].finish_reason, reason)
                self.assertTrue(outcome.finished)
                self.assertFalse(outcome.saw_tool)

    async def test_invalid_complete_tool_call_batch_is_never_partially_dispatched(self):
        first = fragment(0, "lookup_order", "order", "{}")
        for invalid in (
            fragment(1, "lookup_shipping", "order", "{}"),
            fragment(1, "lookup_shipping", "ship", '{"city":'),
            fragment(1, "unavailable", "ship", "{}"),
        ):
            with self.subTest(invalid=invalid):
                emitted = []
                with self.assertRaises(ValueError):
                    await self.normalize(
                        chunk({"content": "Checking now.", "tool_calls": [first, invalid]}),
                        chunk({}, "tool_calls"),
                        emitted=emitted,
                    )
                self.assertFalse(any(choice.delta.tool_calls for packet in emitted for choice in packet.choices))

    async def test_stream_without_terminal_fails_before_replaying_calls(self):
        for packets in ((), (chunk({"tool_calls": [fragment(0, "lookup_order", "order", "{}")]}),)):
            with self.subTest(packets=packets), self.assertRaises(ProviderFailure) as error:
                await self.normalize(*packets)
            self.assertEqual(error.exception.code, "provider_stream_incomplete")

    async def test_tool_terminal_requires_structured_calls(self):
        for reason in ("tool_calls", "function_call"):
            with self.subTest(reason=reason), self.assertRaises(ProviderFailure) as error:
                await self.normalize(chunk({"content": "Checking now."}), chunk({}, reason))
            self.assertEqual(error.exception.code, "provider_stream_incomplete")

    async def test_negotiated_tool_policy_rejects_the_whole_batch(self):
        first = fragment(0, "lookup_order", "order", "{}")
        second = fragment(1, "lookup_shipping", "ship", "{}")
        for policy in (
            {"tool_choice": "none"},
            {"tool_choice": {"type": "function", "function": {"name": "lookup_order"}}},
            {"parallel_tool_calls": False},
        ):
            with self.subTest(policy=policy), self.assertRaises(ProviderFailure) as error:
                await self.normalize(chunk({"tool_calls": [first, second]}), chunk({}, "tool_calls"), **policy)
            self.assertEqual(error.exception.code, "provider_tool_policy_violation")

        packets, outcome = await self.normalize(
            chunk({"tool_calls": [first]}),
            chunk({}, "tool_calls"),
            tool_choice={"type": "function", "function": {"name": "lookup_order"}},
            parallel_tool_calls=False,
        )
        self.assertTrue(outcome.saw_tool)
        self.assertEqual(packets[-1].choices[0].finish_reason, "tool_calls")

    async def test_first_output_budget_includes_stream_establishment(self):
        outcome = ProviderOutcome(deadlines=ProviderDeadlines(first_output=1))
        async with outcome.waiting():
            pass
        clock = asyncio.get_running_loop().time
        with (
            patch.object(asyncio.get_running_loop(), "time", return_value=clock() + 2),
            self.assertRaises(ProviderFailure) as error,
        ):
            async with outcome.waiting():
                self.fail("The provider request budget was restarted")
        self.assertEqual(error.exception.code, "provider_timeout")

    async def test_empty_provider_updates_do_not_renew_the_progress_deadline(self):
        for emit_text in (False, True):
            with self.subTest(emit_text=emit_text):
                closed = asyncio.Event()

                async def stalled(emit_text=emit_text, closed=closed):
                    try:
                        if emit_text:
                            yield chunk({"content": "I started."})
                        while True:
                            yield chunk({"content": ""})
                            await asyncio.sleep(0)
                    finally:
                        closed.set()

                outcome = ProviderOutcome(deadlines=ProviderDeadlines(first_output=0.02, output_idle=0.02))
                with self.assertRaises(ProviderFailure) as error:
                    async for _ in normalize_tool_stream(stalled(), outcome, lambda _name: True):
                        pass
                self.assertTrue(closed.is_set())
                self.assertEqual(error.exception.code, "provider_timeout")
                self.assertEqual(outcome.saw_text, emit_text)

    async def test_reasoning_summary_delivery_does_not_consume_the_next_output_budget(self):
        loop = asyncio.get_running_loop()
        now = loop.time()
        summaries = []
        outcome = ProviderOutcome(deadlines=ProviderDeadlines(first_output=1, output_idle=1))

        async def replay():
            yield chunk({"reasoning_summary": "Checked available options."})
            yield chunk({"content": "The reply is ready."}, "stop")

        async def deliver(reasoning_id, delta):
            nonlocal now
            if delta is not None:
                now += 2
            summaries.append((reasoning_id, delta))

        with patch.object(loop, "time", side_effect=lambda: now):
            packets = [
                packet
                async for packet in normalize_tool_stream(
                    replay(), outcome, lambda _name: False, reasoning_summary=deliver
                )
            ]

        self.assertEqual([delta for _, delta in summaries], ["Checked available options.", None])
        self.assertEqual(summaries[0][0], summaries[1][0])
        self.assertEqual(packets[-2].choices[0].delta.content, "The reply is ready.")
        self.assertEqual(packets[-1].choices[0].finish_reason, "stop")
        self.assertTrue(outcome.finished)
        self.assertIsNone(outcome.failure)

    async def test_valid_terminal_finishes_after_bounded_usage_drain_even_without_eof(self):
        closed = asyncio.Event()

        async def stalled():
            try:
                yield chunk({"tool_calls": [fragment(0, "lookup_order", "order", "{}")]})
                yield chunk({}, "tool_calls")
                yield chunk(usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3})
                await asyncio.Event().wait()
            finally:
                closed.set()

        outcome = ProviderOutcome(deadlines=ProviderDeadlines(terminal_drain=0.02))
        packets = [packet async for packet in normalize_tool_stream(stalled(), outcome, lambda _name: True)]
        self.assertTrue(closed.is_set())
        self.assertTrue(outcome.finished and outcome.saw_tool)
        self.assertIsNone(outcome.failure)
        self.assertEqual(packets[-1].choices[0].finish_reason, "tool_calls")
        self.assertEqual(sum(packet.usage is not None for packet in packets), 1)
