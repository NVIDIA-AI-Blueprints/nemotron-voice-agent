# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D103

"""An IM session's responses: admission, the items and notes it writes, its instructions, history, failures, close."""

import asyncio
import json
from unittest import mock

from nemotron_voice_agent.core.delegation.backend.port import (
    Start,
    TaskSpec,
    ToolNotExecuted,
)
from nemotron_voice_agent.core.delegation.im.conversation import item_size
from nemotron_voice_agent.core.delegation.im.notes import ProgressNotes
from nemotron_voice_agent.core.delegation.im.results import (
    SpeakDisplay,
    recovered_result,
    result_fallback,
)
from nemotron_voice_agent.core.delegation.im.session import DelegationError
from nemotron_voice_agent.core.delegation.im.stop import StopReason
from nemotron_voice_agent.core.delegation.im.stream import (
    ResponseBook,
    ResponseStream,
)
from nemotron_voice_agent.core.delegation.ledger.records import WorkLedger
from nemotron_voice_agent.core.delegation_contract import WORK_STATUS_EVENT
from nemotron_voice_agent.core.work_provenance import decode_provenance
from tests.unit.pipecat.delegation_core.helpers import (
    CORE_SETTINGS,
    DEFAULTS,
    MENU,
    TEXTS,
    Attempt,
    Fail,
    IMCase,
    OwnCall,
    RecordingTools,
    ScriptedAdapter,
    ScriptedConductor,
    ScriptedProvider,
    ScriptedRun,
    ScriptStep,
    StartEach,
    answer,
    app_call,
    ask,
    call_item,
    call_round,
    gated,
    items_of,
    message_item,
    planned,
    progress,
    read_all,
    records_of,
    said,
    say,
    text_round,
    texts,
    wait,
)
from tests.unit.pipecat.delegation_core.helpers import (
    adapter as llm_adapter,
)

SPEAK_DISPLAY = SpeakDisplay(TEXTS.result_formats["speak_display"])


def failed_attempt():
    """Return an attempt that streams a message and fails; the run goes on with its next step (a retry)."""
    error = {"error": {"code": "server_error", "message": "The attempt failed."}}
    return Attempt(("Half an answ",), ("failed", error), ends=False)


def cut(reason):
    """Return an attempt cut short (``response.incomplete`` with ``reason``), after which the run raises."""
    details = {"incomplete_details": {"reason": reason}}
    return Attempt(("Half an answ",), ("incomplete", details), RuntimeError(f"The round was cut: {reason}"))


class ResponseTests(IMCase):
    async def test_completed_worker_reply_waits_for_resumption_before_publication(self):
        for empty in (False, True):
            with self.subTest(empty=empty):
                await self._resume_completed_worker_reply(empty=empty)

    async def _resume_completed_worker_reply(self, *, empty):
        terminal_ready, deliver_terminal = asyncio.Event(), asyncio.Event()
        reply = "The menu has decaf."
        paired = json.dumps({"speak": reply, "display": None})
        recoveries = []

        class PausableRun(ScriptedRun):
            async def events(self):
                async for event in super().events():
                    if event["type"] == "response.completed":
                        terminal_ready.set()
                        await deliver_terminal.wait()
                    yield event

            async def suspend(self):
                return "stopped"

        class PausableAdapter(ScriptedAdapter):
            async def format_result(self, model, payload):
                recoveries.append(payload)
                return {"output": [message_item(paired, "final_answer", "recovered")]}

        final = '{"speak":"","display":null}' if empty else paired
        backend = PausableAdapter([answer(final)], run=PausableRun)
        im = self.session(backend, result_format=SPEAK_DISPLAY)
        stream = im.admit(ask("Find decaf."), delegation_id="D1").stream
        await asyncio.wait_for(terminal_ready.wait(), 2)
        (run,) = backend.runs
        task = run.task

        task.request_pause()
        self.assertEqual(await task.wait_paused(), "stopped")
        deliver_terminal.set()
        await self.turns()
        self.assertEqual(task.record.state, "paused")
        self.assertEqual(task.record.answer_publication, "none")
        self.assertEqual(recoveries, [])

        task.request_resume()
        self.assertEqual(texts(await read_all(stream, timeout=2)), [reply])
        self.assertEqual(task.record.state, "answered")
        self.assertEqual(run.resumes, 0)
        self.assertEqual(len(recoveries), int(empty))
        if empty:
            self.assertEqual(recoveries[0]["tool_choice"], "none")

    async def test_a_response_publishes_caller_facing_items_and_the_newest_usage(self):
        usage = {"input_tokens": 12, "output_tokens": 3, "total_tokens": 15}
        note, draft = "Opening the menu.", "Let me look."
        gate = asyncio.Event()
        steps = [progress(note), say(draft), OwnCall(), say("Almost."), OwnCall(), wait(gate), answer(usage=usage)]
        adapter = ScriptedAdapter(steps)
        im = self.session(adapter)
        (stream,) = await self.admit_each(im, "Find teas.")
        (run,) = adapter.runs
        await self.until(lambda: draft in str(run.task.conversation.own()), "the worker's draft to be retained")
        self.assertNotIn(draft, str(im.history))
        gate.set()
        events = await read_all(stream)
        indexes = [e["output_index"] for e in events if e["type"] == "response.output_item.done"]
        self.assertEqual(indexes, list(range(len(indexes))))
        self.assertEqual(events[-1]["response"]["usage"], usage)
        self.assertEqual(said(events), [("commentary", note), ("final_answer", "Done.")])
        history = str(run.histories[-1])
        self.assertNotIn(note, history)
        self.assertIn(draft, history)
        self.assertNotIn(draft, run.task.record.progress or "")
        self.assertNotIn(draft, str(im.history))

    async def test_admission_refuses_a_full_queue_a_used_id_and_a_close(self):
        async def routing(given, place):
            if any(source.delegation_id == "D1" for source in given.arrivals):
                await place(Start(("D1",)))
            else:
                await asyncio.Event().wait()

        conductor = ScriptedConductor(routing)
        im = self.session(ScriptedAdapter([wait(asyncio.Event())], conductor=conductor))
        # One task runs and sixteen sources wait for the occupied routing producer.
        await self.admit_each(im, *(f"Request {n}." for n in range(1, 18)))
        with self.assertRaisesRegex(DelegationError, "full"):
            im.admit(ask("One too many."), delegation_id="D18")
        with self.assertRaisesRegex(DelegationError, "already exists"):
            im.admit(ask("Again."), delegation_id="D1")
        await im.close()
        with self.assertRaisesRegex(DelegationError, "closing"):
            im.admit(ask("Late."), delegation_id="D19")

    async def test_a_reader_that_stops_leaves_its_response_running(self):
        gate = asyncio.Event()
        adapter = ScriptedAdapter([wait(gate), OwnCall("book_table"), answer()], [answer()], conductor=StartEach())
        im = self.session(adapter)
        await im.admit(ask("Book it."), delegation_id="D1").stream.aclose()
        gate.set()
        await self.until(
            lambda: bool(adapter.runs) and adapter.runs[0].task.ended, "the original work to finish without its reader"
        )
        await self.request(im, "Booked?", "D2")
        (record,) = records_of(adapter.runs[1].histories[0][-1])
        self.assertEqual((record["state"], record["steps"]), ("answered", ["book_table: done"]))

    async def test_the_last_answer_counts_and_a_failed_attempt_is_unsaid(self):
        im = self.session(
            ScriptedAdapter([Attempt(("First.", "Last."))], [failed_attempt(), answer()], conductor=StartEach())
        )
        two = await self.request(im, "Find teas.", "D1")
        retried = await self.request(im, "Find coffee.", "D2")
        self.assertEqual(said(two), [("final_answer", "Last.")])
        self.assertEqual((said(retried), retried[-1]["type"]), ([("final_answer", "Done.")], "response.completed"))
        self.assertNotIn("Half an answ", str(retried))

    async def test_a_backend_call_is_an_mcp_call_with_official_events(self):
        failed = {"type": "mcp_tool_execution_error", "content": "No teas."}
        for fails, ending, error in ((False, "completed", None), (True, "failed", failed)):
            with self.subTest(ending):
                call = OwnCall(output="No teas.", fails=fails)
                events = await read_all(self.session(ScriptedAdapter([call, answer()])).admit(ask("Teas?")).stream)
                mcp = [e for e in events if "mcp" in e["type"] or e.get("item", {}).get("type") == "mcp_call"]
                kinds = ["output_item.added", "mcp_call.in_progress", f"mcp_call.{ending}", "output_item.done"]
                self.assertEqual([e["type"] for e in mcp], [f"response.{kind}" for kind in kinds])
                item = mcp[-1]["item"]
                self.assertEqual((item["server_label"], item["name"], item["status"]), ("cafe", "lookup", ending))
                self.assertEqual((item["output"], item["error"]), ("No teas.", error))
                self.assertEqual(len({e["item_id"] for e in mcp if "item_id" in e} | {item["id"]}), 1)

    async def test_progress_notes_come_one_per_interval(self):
        cases = (
            (0.05, [progress("First."), progress("Second."), progress("Third.")], ["First.", "Third."]),
            (5, [progress("First."), progress("Second.")], ["First."]),
            (0, [progress("First.")], []),
        )
        for seconds, notes, written in cases:
            with self.subTest(seconds=seconds):
                said_by_then = await self.said_with_notes(seconds, notes, due=len(written))
                self.assertEqual(said_by_then, [*(("commentary", note) for note in written), ("final_answer", "Done.")])

    async def test_resume_discards_a_held_progress_note_that_lost_eligibility(self):
        book = ResponseBook(WorkLedger("call"))
        notes = ProgressNotes(book, 1)
        eligible = True
        notes.note("D1", "Old progress.", hold=True, eligible=lambda: eligible)
        eligible = False
        stream = ResponseStream()
        book.open("D1", stream, "test", running=True)
        notes.resume("D1")
        eligible = True
        notes.resume("D1")
        book.end("D1", "response.completed")
        self.assertEqual(texts(await read_all(stream, timeout=2)), [])

    async def said_with_notes(self, seconds: float, notes: list[ScriptStep], due: int) -> list[tuple[str, str]]:
        """Return what a response says when its run gives ``notes`` at once and answers once ``due`` are written."""
        gate = asyncio.Event()
        adapter = ScriptedAdapter([*notes, wait(gate), answer()])
        im = self.session(adapter, progress_note_seconds=seconds)
        wired = len(self.wire.events)
        stream = im.admit(ask("Find teas."), delegation_id="D1").stream
        # The answer waits for the run at its gate, with only the answer left, and for the notes due by then: a slow
        # loop makes it wait longer, never cuts an interval short.
        await self.until(
            lambda: (
                bool(adapter.runs)
                and len(adapter.runs[0].steps) == 1
                and len(said([event for _, event in self.wire.events[wired:]])) >= due
            ),
            "the run at its gate with its notes written",
        )
        gate.set()
        return said(await read_all(stream))

    async def test_the_work_tools_follow_the_result_format(self):
        plain, envelope = (
            ["cancel_work", "set_work_state", "caller_message", "resolve_questions"],
            ["show", "cancel_work", "set_work_state", "caller_message", "resolve_questions"],
        )
        for result_format, offered in ((None, plain), (SPEAK_DISPLAY, envelope)):
            with self.subTest(offered=offered):
                gate = asyncio.Event()
                reply = (
                    '{"speak":"Tea is available.","display":"Earl Grey, $3.25"}'
                    if result_format
                    else "Tea is available."
                )
                adapter = ScriptedAdapter([wait(gate), answer(reply)])
                (stream,) = await self.admit_each(self.session(adapter, result_format=result_format), "Hi.")
                tools = adapter.runs[0].task.tools()
                self.assertEqual([tool["name"] for tool in tools.tools()], offered)
                gate.set()
                events = await read_all(stream)
                display = [(item["name"], item["output"]) for item in items_of(events, "mcp_call")]
                self.assertEqual(display, [("show", "Earl Grey, $3.25")] if result_format else [])
                self.assertEqual(texts(events), ["Tea is available."])
        schema, (tool, *_) = TEXTS.work_tools["show"], tools.tools()
        self.assertEqual((tool["description"], tool["parameters"]), (schema["description"], dict(schema["parameters"])))
        with self.assertRaises(ValueError):
            await tools.execute("c1", "show", "{}")
        unknown = TEXTS.unknown_tool_output.format(
            name="book_table", offered="show, cancel_work, set_work_state, caller_message, resolve_questions"
        )
        with self.assertRaises(ToolNotExecuted) as error:
            await tools.execute("c2", "book_table", "{}")
        self.assertEqual(str(error.exception), unknown)

    def test_recovery_rejects_malformed_response_output(self):
        for output in (None, [None], [{"type": []}]):
            for original in (None, "Your tea is booked."):
                with self.subTest(output=output, original=original):
                    self.assertEqual(recovered_result({"output": output}, original), (None, "unexpected_output"))

    def test_paired_result_does_not_publish_examples_inside_unfinished_metadata(self):
        example = '{"speak":"Example only.","display":null}'
        repaired = {"output": [message_item(example, "final_answer")]}
        for opening in (
            'Draft:\n{"metadata": [',
            "Draft:\n[",
            'Draft: {"metadata": [',
            'Draft:\n{"metadata": invalid,',
        ):
            for suffix in ("", "\nEnd of example."):
                with self.subTest(opening=opening, suffix=suffix):
                    original = f"{opening}\n\n{example}{suffix}"
                    self.assertIsNone(SPEAK_DISPLAY.update(original, paired=True))
                    self.assertIsNone(result_fallback(original))
                    self.assertEqual(recovered_result(repaired, original), (None, "changed_content"))

        incomplete = 'Draft:\n{"metadata": [\n\n{"speak":"Example only.","display":'
        self.assertIsNone(SPEAK_DISPLAY.update(incomplete, paired=True))
        self.assertIsNone(result_fallback(incomplete))
        self.assertEqual(recovered_result(repaired, incomplete), (None, "changed_content"))

        for metadata in ('[\n\n{"status":"draft"}', '{"metadata": invalid,\n\n{"status":"draft"}'):
            with self.subTest(metadata=metadata):
                plain = f"Your tea is booked.\n\n{metadata}"
                fallback = result_fallback(plain)
                self.assertEqual(fallback.speak if fallback else None, plain)

        actual = '{"speak":"Your tea is booked.","display":"Pickup counter."}'
        for prefix in (
            f'{{"metadata": [\n\n{example}\n]}}',
            f"[{example}]",
            f'Draft: {{"metadata": [\n\n{example}\n]}}',
            "Use {pickup} or [counter] for directions.",
            '```python\nvalues = {"metadata": [\n```',
            '```json\n{"metadata": [\n```',
        ):
            with self.subTest(prefix=prefix):
                direct = SPEAK_DISPLAY.update(f"{prefix}\n\n{actual}", paired=True)
                fallback = result_fallback(f"{prefix}\n\n{actual}\nNo further updates.")
                self.assertEqual(direct.speak if direct else None, "Your tea is booked.")
                self.assertEqual(fallback, direct)

    async def test_format_retry_uses_only_the_completed_answer_and_never_reruns_tools(self):
        original = "Your tea is booked.\nIt costs $4.50.\nPickup counter."
        notice = f"[Pickup notice] {original}"
        speech, display = "Your tea is booked.\nIt costs $4.50.", "Pickup counter."
        paired = json.dumps({"speak": speech, "display": display})
        literal_lines = paired.replace(r"\n", "\n")
        fenced = f"```json\n{paired}\n```"
        malformed_text = text_round(42)
        malformed = 'Here is the result.\n\n{"speak": "Incomplete'
        malformed_lines = f"{malformed}\n\nStill inside the result."
        nested = '{"speak": "Incomplete", "display": {"speak": "Nested reply", "display": null}'
        duplicate = '{"speak": "Different result.", ' + paired[1:]
        broken_json = '```json\n{"speak":"Incomplete"\n```'
        code = 'Here is the example.\n\n```python\nprint(42)\n\n{"example": 42}\n```'
        ordinary_json = 'Your tea is booked.\n\n{"pickup": true}'
        status = '{"status":"done"}'
        speech_pair = json.dumps({"speak": speech, "display": None})
        pair_with_status = f"{speech_pair}\n{status}"
        draft_notes = "Draft: wait for the caller before placing a new order."
        wrapped_pair = f"{draft_notes}\n\n{paired}\n\nNo further updates."
        wrapped_fence = f"{draft_notes}\n\n{fenced}\n\nNo further updates."
        line_pair = f"{draft_notes}\n{paired}\nNo further updates."
        line_fence = f"{draft_notes}\n{fenced}\n\nNo further updates."
        metadata_then_pair = (
            f'{draft_notes}\n{{"status": "done", "details": [{{"step": "lookup"}}]}}\n{paired}\nNo further updates.'
        )
        metadata_then_fence = f"{draft_notes}\n{status}\n{fenced}\nNo further updates."
        nested_metadata = f'{{"example":\n\n{paired.replace("$4.50", "$45.00")}\n}}'
        nested_metadata_then_pair = f"{draft_notes}\n{nested_metadata}\n{paired}\nNo further updates."
        bare_fence = f"{draft_notes}\n```\n{paired}\n```\nNo further updates."
        other_fence = f"Example:\n```python\n{paired}\n```\nNo further updates."
        array_example = f"Example:\n[\n{paired}\n]\nNo further updates."
        pair_with_metadata = f'{paired}\n\nFooter {{"complete": true}}\n\n{status}'
        pair_with_literal_braces = f"{paired}\nNote: {{reference}}\n\n{status}"
        pair_with_malformed_metadata = f'{paired}\nNote: {{reference}}\n\n{{"status": invalid}}\n\n{status}'
        pair_with_unquoted_result = f'{paired}\n\n{{speak: "Other answer."}}\n\n{status}'
        pair_with_single_quoted_result = f"{paired}\n\n{{'speak': 'Other answer.'}}\n\n{status}"
        pair_with_duplicate_metadata = f'{paired}\n\n{{"status": "done", "status": "pending"}}'
        annotated_display = "Pickup counter {east}."
        annotated_result = json.dumps({"speak": speech, "display": annotated_display})
        annotated_pair = f"{annotated_result}\n\n{draft_notes}"
        competing_pair = paired.replace("$4.50", "$45.00")
        ambiguous_pair = f"{paired}\n{competing_pair}\n\n{draft_notes}"
        broken_pair_with_status = '{"speak":"Incomplete\n' + status
        inline_json_example = f'Example text is {{"speak":"Sample answer"}}.\n{status}'
        footer_as_speech = json.dumps({"speak": status, "display": None})
        missing_display = json.dumps({"speak": speech}).replace(r"\n", "\n")
        invalid_display = json.dumps({"speak": speech, "display": [display]})
        invalid_utf8_display = json.dumps({"speak": speech, "display": "\ud800"})
        invalid_utf8_speech = json.dumps({"speak": "\ud800", "display": display})
        invented_display = text_round(json.dumps({"speak": speech, "display": speech}))
        display_only = json.dumps({"speak": " ", "display": speech})
        for reply, repair, expected, expected_display in (
            (original, text_round(paired), [speech], [display]),
            (notice, [ConnectionError("provider unavailable")], [notice], []),
            (notice, malformed_text, [notice], []),
            (original, text_round(paired.replace("$4.50", "$45.00")), [original], [display]),
            (original, text_round(json.dumps({"speak": "", "display": display})), [original], [display]),
            (original, text_round(paired.replace(display, "Pickup fee $4.50.")), [original], []),
            (missing_display, text_round(json.dumps({"speak": speech, "display": None})), [speech], []),
            (missing_display, invented_display, [speech], []),
            (missing_display, text_round("Invalid repair."), [speech], []),
            (invalid_display, invented_display, [speech], []),
            (invalid_utf8_display, text_round(speech_pair), [speech], []),
            (invalid_utf8_display, [ConnectionError("provider unavailable")], [speech], []),
            (invalid_utf8_speech, [ConnectionError("provider unavailable")], [], []),
            (display_only, text_round(json.dumps({"speak": speech, "display": None})), [], []),
            (literal_lines.replace("Your tea", "\x00Your tea"), text_round(paired), [], []),
            (duplicate, text_round(paired), [], []),
            (original, text_round(duplicate), [original], []),
            (malformed, text_round("Still prose."), [], []),
            (malformed_lines, [ConnectionError("provider unavailable")], [], []),
            (nested, [ConnectionError("provider unavailable")], [], []),
            (f"Result: {nested}", text_round('{"speak":"Nested reply","display":null}'), [], []),
            (malformed, call_round("book", {}, "unexpected"), [], []),
            (broken_json, [ConnectionError("provider unavailable")], [], []),
            (code, [ConnectionError("provider unavailable")], [code], []),
            (ordinary_json, [ConnectionError("provider unavailable")], [ordinary_json], []),
            (pair_with_status, [ConnectionError("provider unavailable")], [speech], []),
            (pair_with_status, text_round(speech_pair), [speech], []),
            (pair_with_status, text_round(footer_as_speech), [speech], []),
            (annotated_pair, text_round(annotated_result), [speech], [annotated_display]),
            (annotated_pair, text_round(speech_pair), [speech], [annotated_display]),
            (annotated_pair, [ConnectionError("provider unavailable")], [speech], [annotated_display]),
            (wrapped_pair, text_round(paired), [speech], [display]),
            (wrapped_fence, [ConnectionError("provider unavailable")], [speech], [display]),
            (line_pair, text_round(paired), [speech], [display]),
            (line_fence, text_round(paired), [speech], [display]),
            (metadata_then_pair, text_round(paired), [speech], [display]),
            (metadata_then_fence, [ConnectionError("provider unavailable")], [speech], [display]),
            (nested_metadata_then_pair, [ConnectionError("provider unavailable")], [speech], [display]),
            (bare_fence, [ConnectionError("provider unavailable")], [speech], [display]),
            (other_fence, [ConnectionError("provider unavailable")], [other_fence], []),
            (array_example, [ConnectionError("provider unavailable")], [array_example], []),
            (pair_with_metadata, [ConnectionError("provider unavailable")], [speech], [display]),
            (pair_with_literal_braces, text_round(paired), [speech], [display]),
            (pair_with_literal_braces, [ConnectionError("provider unavailable")], [speech], [display]),
            (pair_with_malformed_metadata, text_round(paired), [], []),
            (pair_with_unquoted_result, text_round(paired), [], []),
            (pair_with_single_quoted_result, text_round(paired), [], []),
            (pair_with_duplicate_metadata, text_round(paired), [], []),
            (ambiguous_pair, text_round(paired), [], []),
            (f"{draft_notes}\n\n{ambiguous_pair}", text_round(paired), [], []),
            (broken_pair_with_status, [ConnectionError("provider unavailable")], [], []),
            (f"{notice}\n\n{pair_with_status}", [ConnectionError("provider unavailable")], [speech], []),
            (f"{notice}\n\n{broken_pair_with_status}", [ConnectionError("provider unavailable")], [], []),
            (inline_json_example, [ConnectionError("provider unavailable")], [inline_json_example], []),
        ):
            with self.subTest(reply=reply, expected=expected, repair=repair[0]):
                tools = RecordingTools(["book"])
                provider = ScriptedProvider(call_round("book", {}), text_round(reply), repair)
                im = self.session(llm_adapter(provider, tools=[tools]), result_format=SPEAK_DISPLAY)
                events = await self.request(im, "Book my tea.", "D1", timeout=2)
                self.assertEqual(texts(events), expected)
                if reply in (wrapped_pair, line_pair, line_fence, metadata_then_pair) or (
                    reply == pair_with_literal_braces and not isinstance(repair[0], ConnectionError)
                ):
                    self.assertIsNone(self.traced("backend.result_repair.finished")[-1]["rejection"])
                if repair is malformed_text:
                    settled = self.traced("backend.result_repair.finished")[-1]
                    self.assertEqual(settled["rejection"], "unexpected_output")
                if reply == invalid_display:
                    self.assertEqual(self.traced("backend.result_repair.finished")[-1]["rejection"], "changed_content")
                displays = [item["output"] for item in items_of(events, "mcp_call") if item["name"] == "show"]
                self.assertEqual(displays, expected_display)
                self.assertEqual([name for _, name, _ in tools.calls], ["book"])
                self.assertEqual(provider.opened, 3)
                request = provider.payloads[-1]
                self.assertEqual(request["tools"], [])
                self.assertEqual(request["tool_choice"], "none")
                self.assertEqual(request["text"]["format"]["type"], "json_schema")
                (message,) = request["input"]
                self.assertEqual(json.loads(message["content"][0]["text"]), {"answer": reply})
        prefaced = f"{original}\n\n{paired}"
        for reply, result_format, settings, expected, expected_display in (
            (paired, SPEAK_DISPLAY, None, speech, [display]),
            (literal_lines, SPEAK_DISPLAY, None, speech, [display]),
            (prefaced + "\n\n", SPEAK_DISPLAY, None, speech, [display]),
            (fenced, SPEAK_DISPLAY, None, speech, [display]),
            (f"Use the {{counter}} label. Result: {paired}", SPEAK_DISPLAY, None, speech, [display]),
            (
                f'An earlier example is {{"display": "Example"}}. Final result.{paired}',
                SPEAK_DISPLAY,
                None,
                speech,
                [display],
            ),
            (original, None, None, original, []),
            (prefaced, SPEAK_DISPLAY, {"text": {"format": {"type": "text"}}}, prefaced, []),
        ):
            with self.subTest(settings=settings):
                provider = ScriptedProvider(text_round(reply))
                im = self.session(llm_adapter(provider), result_format=result_format)
                events = await self.request(im, "Show my tea.", "D1", settings=settings, timeout=2)
                self.assertEqual(events[-1]["type"], "response.completed")
                self.assertEqual(texts(events), [expected])
                self.assertEqual(
                    [item["output"] for item in items_of(events, "mcp_call") if item["name"] == "show"],
                    expected_display,
                )
                self.assertEqual(provider.opened, 1)

    async def test_controls_interrupt_format_retry_without_publishing_stale_output(self):
        for control in ("pause", "stop", "steer"):
            with self.subTest(control=control):
                before = len(self.traced("backend.result_repair.finished"))
                tools = RecordingTools(["book"])
                original = '{"speak":"Your pickup is confirmed.","display":null}'
                revised = "Pickup is available tomorrow."
                provider = ScriptedProvider(
                    call_round("book", {}),
                    text_round(original[:-1]),
                    gated(asyncio.Event(), text_round(original)),
                    text_round(json.dumps({"speak": revised, "display": None})),
                )
                im = self.session(llm_adapter(provider, tools=[tools]), result_format=SPEAK_DISPLAY)
                (stream,) = await self.admit_each(im, "Book my tea.")
                await self.until(lambda provider=provider: provider.opened == 3, "the formatting call to open")
                (work,) = im.works.values()
                (task,) = work.tasks
                if control == "pause":
                    task.request_pause()
                    self.assertEqual(await task.wait_paused(), "stopped")
                    task.request_resume()
                elif control == "stop":
                    await work.stop(StopReason())
                else:
                    self.assertEqual(texts(await self.request(im, "What about tomorrow?", "D2", timeout=2)), [revised])
                prior = await read_all(stream, timeout=2)
                self.assertEqual(texts(prior), [])
                if control == "steer":
                    self.assertEqual((prior[-1]["type"], task.record.state), ("response.completed", "answered"))
                self.assertEqual((provider.opened, len(tools.calls)), (4 if control == "steer" else 3, 1))
                (settled,) = self.traced("backend.result_repair.finished")[before:]
                self.assertEqual(settled["error_type"], "CancelledError")

    async def test_blank_reply_retries_only_the_final_answer_with_the_original_request_and_tool_result(self):
        blank = '{"speak":" ","display":null}'
        answer = "Your tea is booked for 4:30."
        settings = {"instructions": "Include the time.", "tools": [MENU]}
        receipt = '{"booking":"confirmed","time":"4:30"}'
        caller = "Book my tea."
        good_reply = text_round(json.dumps({"speak": answer, "display": None}))
        for original, reply, expected in (
            (blank, good_reply, [answer]),
            (f"Result: {blank}", good_reply, [answer]),
            ('{"speak":"\t","display":"\n"}', good_reply, [answer]),
            (blank, text_round('{"speak":"","display":""}'), []),
            (blank, call_round("get_menu", {}, "unexpected"), []),
        ):
            with self.subTest(original=original, reply=reply[0]):
                provider = ScriptedProvider(call_round("get_menu", {}, "booking"), text_round(original), reply)
                im = self.session(llm_adapter(provider), result_format=SPEAK_DISPLAY)
                opening = await self.request(im, caller, "D1", settings=settings, timeout=2)
                self.assertEqual([item["call_id"] for item in items_of(opening, "function_call")], ["booking"])
                ending = await self.answer_calls(im, opening, receipt, settings=settings)
                self.assertEqual(texts(ending), expected)
                self.assertEqual(ending[-1]["type"], "response.completed" if expected else "response.failed")
                self.assertEqual(items_of(ending, "function_call"), [])
                self.assertEqual(im.ledger.actions["booking"].output, receipt)
                self.assertNotIn("unexpected", im.ledger.actions)
                self.assertEqual(provider.opened, 3)
                request = provider.payloads[-1]
                self.assertEqual(
                    (request["tools"], request["tool_choice"], request["_restricted_tools"]), ([], "none", True)
                )
                self.assertIn("Include the time.", request["instructions"])
                self.assertIn(TEXTS.empty_result_note, request["instructions"])
                self.assertIn(caller, str(request["input"]))
                self.assertNotIn(original, str(request["input"]))
                (output,) = [item for item in request["input"] if item.get("type") == "function_call_output"]
                self.assertEqual((output["call_id"], output["output"]), ("booking", receipt))

    async def test_empty_final_after_a_written_question_completes_without_another_model_call(self):
        question = "Which size would you like?"
        ask_size = call_round("caller_message", {"kind": "question", "message": question}, "ask-size")
        blank = text_round('{"speak":"","display":null}')
        recovered = "The large tea is available."
        recovery = text_round(json.dumps({"speak": recovered, "display": None}))
        for waits_for_app, caller_turn_pending in ((False, False), (True, False), (False, True)):
            with self.subTest(waits_for_app=waits_for_app, caller_turn_pending=caller_turn_pending):
                app_round = [call_round("get_menu", {}, "menu")] if waits_for_app else []
                finish = asyncio.Event()
                provider = ScriptedProvider(ask_size, *app_round, gated(finish, blank), blank, recovery)
                im = self.session(llm_adapter(provider), result_format=SPEAK_DISPLAY)
                settings = {"tools": [MENU]}
                admitted = im.admit(ask("Find a tea."), delegation_id="D1", settings=settings)
                settle = None
                if caller_turn_pending:
                    await self.until(lambda provider=provider: provider.opened == 2, "the final reply to open")
                    settle = im.begin_caller_turn()
                    self.assertIsNotNone(settle)
                finish.set()
                try:
                    opening = await read_all(admitted.stream, timeout=2)
                finally:
                    if settle is not None:
                        settle()
                self.assertEqual(texts(opening), [question])
                if waits_for_app:
                    final = await self.answer_calls(im, opening, '{"tea":"available"}', settings=settings)
                    self.assertEqual(texts(final), [])
                else:
                    final = opening
                self.assertEqual(final[-1]["type"], "response.completed")
                self.assertEqual(provider.opened, 2 + waits_for_app)
                [asked] = im.ledger.tasks["W1.1"].questions
                self.assertTrue(asked.open)
                self.assertEqual(asked.dispatch, "written")

                # The next caller input cannot use that already-published question to excuse an empty answer.
                resumed = await self.request(im, "Large, please.", "D2", settings=settings, timeout=2)
                self.assertEqual(texts(resumed), [recovered])
                self.assertEqual(provider.opened, 4 + waits_for_app)
                self.assertIn(TEXTS.empty_result_note, provider.payloads[-1]["instructions"])

    async def test_resolved_question_cannot_make_an_empty_final_complete(self):
        finish = asyncio.Event()
        provider = ScriptedProvider(
            call_round("caller_message", {"kind": "question", "message": "Which size?"}, "ask-size"),
            gated(finish, text_round('{"speak":"","display":null}')),
            text_round('{"speak":"There is one size.","display":null}'),
        )
        im = self.session(llm_adapter(provider), result_format=SPEAK_DISPLAY)
        stream = im.admit(ask("Find tea."), delegation_id="D1").stream
        await self.until(lambda: provider.opened == 2, "the final reply to open")
        (task,) = im.works["W1"].tasks
        [asked] = task.presentation.owned_questions()
        resolution = [{"question_id": asked.id, "disposition": "no_longer_needed"}]
        await task.tools().execute("resolve-size", "resolve_questions", json.dumps({"resolutions": resolution}))
        finish.set()
        self.assertEqual(texts(await read_all(stream, timeout=2)), ["Which size?", "There is one size."])
        self.assertEqual(provider.opened, 3)

    async def test_newer_input_cancels_blank_reply_retry(self):
        blank = '{"speak":"","display":null}'
        reply = "Pickup is available tomorrow."
        provider = ScriptedProvider(
            text_round(blank),
            gated(asyncio.Event(), text_round('{"speak":"Pickup is today.","display":null}')),
            text_round(json.dumps({"speak": reply, "display": None})),
        )
        im = self.session(llm_adapter(provider), result_format=SPEAK_DISPLAY)
        (stream,) = await self.admit_each(im, "When is pickup?")
        await self.until(lambda: provider.opened == 2, "the final reply retry to open")
        revised = await self.request(im, "What about tomorrow?", "D2", timeout=2)
        self.assertEqual(texts(revised), [reply])
        self.assertEqual(texts(await read_all(stream, timeout=2)), [])
        self.assertEqual(provider.opened, 3)
        self.assertEqual(self.traced("backend.result_retry.finished")[-1]["error_type"], "CancelledError")

    async def test_rounds_and_snapshots_read_the_composed_instructions(self):
        notes = (TEXTS.caller_note.strip(), TEXTS.voice_note.strip())
        adapter = ScriptedAdapter([answer()], [answer()], conductor=StartEach())
        im = self.session(adapter, result_format=SPEAK_DISPLAY)
        brief = {"instructions": "Be brief."}
        events = await self.request(im, "Find teas.", "D1", settings=brief)
        await self.request(im, "Hours?", "D2")
        composed = "\n".join(["Be brief.", *notes, TEXTS.result_formats["speak_display"]])
        self.assertEqual(adapter.runs[0].requests[0]["instructions"], composed)
        self.assertEqual({event["response"]["instructions"] for event in events if "response" in event}, {composed})
        default = "\n".join([DEFAULTS.instructions, *notes, TEXTS.result_formats["speak_display"]])
        self.assertEqual(adapter.runs[1].requests[0]["instructions"], default)
        adapter = ScriptedAdapter([answer()])
        no_notes = TEXTS.model_copy(update={"caller_note": "", "voice_note": " "})
        await self.request(self.session(adapter, texts=no_notes), "Find teas.", "D1")
        self.assertEqual(adapter.runs[0].requests[0]["instructions"], DEFAULTS.instructions)

    async def test_a_request_carries_the_newest_ended_works_records(self):
        count = CORE_SETTINGS.delegation.records_max_works + 2
        scripts = [[OwnCall("book_table"), answer("Booked.")]]
        scripts.extend([OwnCall(f"lookup_{n}", call_id=f"lookup_{n}"), answer()] for n in range(1, count))
        im, adapter = self.scripted_session(*scripts, conductor=StartEach())
        for n in range(count):
            await self.request(im, f"Question {n}.", f"D{n}")
        first, second = (
            next(item for item in run.histories[0] if item.get("id") == f"D{index}")
            for index, run in enumerate(adapter.runs[:2])
        )
        self.assertEqual(first["content"], [{"type": "input_text", "text": "Question 0."}])
        self.assertEqual(second, {**ask("Question 1.")[0], "id": "D1"})
        context = adapter.runs[1].histories[0][-1]
        self.assertEqual(context["role"], "developer")
        self.assertTrue(context["id"].startswith("backend_context_"))
        self.assertEqual(context["content"][-1]["text"], TEXTS.closing_line)
        record = {"state": "answered", "steps": ["book_table: done"]}
        self.assertEqual(records_of(adapter.runs[1].histories[0][-1]), [record])
        steps = [record["steps"] for record in records_of(adapter.runs[-1].histories[0][-1])]
        self.assertEqual(steps, [[f"lookup_{n}: done"] for n in range(1, count - 1)])

    async def test_each_work_reads_its_own_segment_of_the_history(self):
        gate = asyncio.Event()
        scripts = ([app_call("get_menu"), answer("Menu.")], [OwnCall("lookup"), wait(gate), answer()], [answer()])
        im, adapter = self.scripted_session(*scripts, conductor=StartEach(), max_running=2)
        await self.request(im, "Menu?", "D1", settings={"tools": [MENU]})
        second = im.admit(ask("Hours?"), delegation_id="D2").stream
        await self.turns()
        gate.set()
        await read_all(second)
        await self.request(im, "Third?", "D3")
        own, later = adapter.runs[1].histories[-1], adapter.runs[2].histories[0]
        self.assertEqual([item["name"] for item in own if item.get("type") == "function_call"], ["lookup"])
        self.assertEqual(own[0], {**ask("Hours?")[0], "id": "D2"})
        self.assertEqual(own[1]["role"], "developer")
        self.assertEqual(records_of(own[1]), [{"state": "running"}])
        self.assertNotIn("get_menu", str(own))
        shared = [(item["type"], item["call_id"]) for item in later if "call_id" in item]
        self.assertEqual(shared, [])

    async def test_the_history_is_trimmed_and_a_long_output_is_cut(self):
        output = "H" * 60_000 + "T" * 40_000
        script = [OwnCall("book_table", output=output), answer("Booked.")]
        adapter = ScriptedAdapter(script, *([answer()] for _ in range(3)), conductor=StartEach())
        im = self.session(adapter, context_tokens=3000)
        await self.request(im, "Book a table.", "D1")
        (kept,) = [item["output"] for item in adapter.runs[0].histories[-1] if item["type"] == "function_call_output"]
        half = CORE_SETTINGS.delegation.tool_output_chars // 2
        self.assertEqual(kept, output[:half] + TEXTS.cut_output.format(chars=len(output) - 2 * half) + output[-half:])
        for n in range(3):
            await self.request(im, f"Question {n}." + "x" * 3000, f"D{n + 2}")
        last = adapter.runs[-1].histories[0]
        self.assertNotIn("book_table", str(last[:-1]))
        self.assertIn("book_table: done", str(records_of(last[-1])))
        im = self.session(ScriptedAdapter([answer()]), context_tokens=50)
        events = await self.request(im, "x" * 2000, "D1")
        self.assertEqual((texts(events), events[-1]["type"]), ([TEXTS.routing_rejected_output], "response.completed"))
        self.assertFalse(im.ledger.works)

    def test_the_budget_counts_the_id_of_no_input_message(self):
        said = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Teas."}]}
        self.assertEqual(item_size({**said, "id": "D1.2"}), item_size(said))
        # An output message counts its id.
        output = {**said, "status": "completed"}
        self.assertGreater(item_size({**output, "id": "msg_1"}), item_size(output))


class RateLimited(Exception):
    status_code = 429


class Dies(ScriptStep):
    """A round whose backend call starts, then the run raises."""

    async def play(self, run):
        call = call_item("lookup", {}, "call_x")
        for event in run.round_events([call]):
            yield event
        run.task.route(call)
        run.task.tool_started(call, "cafe")
        raise RuntimeError("the tool's host died")


class EndingTests(IMCase):
    async def test_a_failure_ends_with_its_official_code_or_reason(self):
        own = ("failed", {"error": {"code": "vector_store_timeout", "message": "The store timed out."}})
        cases = {
            "a raising run": ([Fail(RuntimeError("provider exploded"))], {"code": "server_error"}, "provider exploded"),
            "a 429": ([Fail(RateLimited("slow down"))], {"code": "rate_limit_exceeded"}, ""),
            "a 429 after a retry": ([failed_attempt(), Fail(RateLimited())], {"code": "rate_limit_exceeded"}, ""),
            "the backend's own code": (
                [Attempt((), own, RuntimeError("The backend gave up"))],
                {"code": "vector_store_timeout"},
                "",
            ),
            "an empty answer": ([OwnCall("book_table"), Attempt()], {"code": "server_error"}, ""),
            "a cut by the token limit": ([cut("max_output_tokens")], {"reason": "max_output_tokens"}, ""),
            "a cut by the content filter": ([cut("content_filter")], {"reason": "content_filter"}, ""),
        }
        for name, (script, official, detail) in cases.items():
            with self.subTest(name):
                ended = (await read_all(self.session(ScriptedAdapter(script)).admit(ask("Find teas.")).stream))[-1]
                status = "failed" if "code" in official else "incomplete"
                field = ended["response"]["error"] if "code" in official else ended["response"]["incomplete_details"]
                self.assertEqual((ended["type"], ended["response"]["status"]), (f"response.{status}", status))
                self.assertEqual({key: field[key] for key in official}, official)
                self.assertIn(detail, field.get("message", ""))

    async def test_a_failure_closes_an_open_mcp_call_and_its_response(self):
        ended = (await read_all(self.session(ScriptedAdapter([Dies()])).admit(ask("Teas?")).stream))[-1]
        (item,) = ended["response"]["output"]
        self.assertEqual((item["type"], item["status"]), ("mcp_call", "incomplete"))
        tea_ready, hours_ready = asyncio.Event(), asyncio.Event()
        split = planned(Start(("D1",), (TaskSpec("teas"), TaskSpec("hours"))))
        adapter = ScriptedAdapter(
            [wait(tea_ready), answer("Teas.")], [wait(hours_ready), Fail()], conductor=split, max_running=2
        )
        im = self.session(adapter)
        (stream,) = await self.admit_each(im, "Teas and hours.")
        await self.until(lambda: len(adapter.runs) == 2, "both silent tasks running")
        tea_ready.set()
        await self.until(lambda: im.ledger.tasks["W1.1"].ended, "the first task finishing")
        hours_ready.set()
        events = await read_all(stream)
        self.assertEqual((texts(events), events[-1]["type"]), (["Teas."], "response.failed"))
        states = []
        for event in events:
            if event["type"] == WORK_STATUS_EVENT:
                tasks = decode_provenance(event).tasks
                self.assertEqual(len({task.branch_ref for task in tasks}), 1)
                states.append(tuple((task.brief, task.state) for task in tasks))
        self.assertIn((("teas", "running"), ("hours", "running")), states)
        self.assertIn((("teas", "answered"), ("hours", "running")), states)

    async def test_at_close_queued_and_running_work_end_cancelled(self):
        def blocked(given, place):
            return asyncio.Event().wait()

        adapter = ScriptedAdapter([wait(asyncio.Event())], conductor=planned(Start(("D1",)), blocked))
        im = self.session(adapter, close_grace_seconds=0.02)
        streams = await self.admit_each(im, "Busy.", "Next.")
        await im.close()
        running, queued = [await read_all(stream) for stream in streams]
        self.assertEqual([e["type"] for e in queued], ["response.created", "response.queued", "response.incomplete"])
        for events in (running, queued):
            ended = events[-1]["response"]
            self.assertEqual((ended["status"], ended["incomplete_details"]), ("cancelled", None))
        self.assertEqual((len(adapter.runs), adapter.runs[0].stops, adapter.closed), (1, 1, True))

    async def test_at_close_waiting_work_stops_and_placing_ends(self):
        adapter = ScriptedAdapter([app_call("get_menu"), answer()])
        im = self.session(adapter, close_grace_seconds=60)
        await self.request(im, "Menu?", "D1", settings={"tools": [MENU]})
        await asyncio.wait_for(im.close(), 5)
        self.assertEqual(adapter.runs[0].stops, 1)
        im = self.session(ScriptedAdapter(conductor=ScriptedConductor(lambda given, place: asyncio.Event().wait())))
        (stream,) = await self.admit_each(im, "Hello?")
        await im.close()
        ended = (await read_all(stream))[-1]
        self.assertEqual((ended["type"], ended["response"]["status"]), ("response.incomplete", "cancelled"))

    async def test_the_adapter_closes_when_a_stop_fails_and_twice(self):
        class BrokenStop(ScriptedAdapter):
            def start(self, task):
                run = super().start(task)
                run.stop = mock.AsyncMock(side_effect=RuntimeError("stop failed"))
                return run

        adapter = BrokenStop([wait(asyncio.Event())])
        im = self.session(adapter, close_grace_seconds=0.01)
        (stream,) = await self.admit_each(im, "Long.")
        await im.close()
        await im.close()
        self.assertEqual((adapter.closed, (await read_all(stream))[-1]["type"]), (True, "response.incomplete"))
