# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102
"""The example's ``prompts.yaml`` as its reader reads it: a named prompt by group and name, the lines, the texts."""

import os
import re
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

from nemotron_voice_agent.pipecat.examples.frontend_backend_live import prompts
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.prompts import load_prompts

PROMPTS_PATH = Path(prompts.__file__).with_name("prompts.yaml")
GROUPS = yaml.safe_load(PROMPTS_PATH.read_text(encoding="utf-8"))["agent_prompts"]
LOADED = load_prompts()


class PromptFileTests(unittest.TestCase):
    def load(self, text: str):
        """Load the prompts of a server prompt file holding ``text``, in place of the example's own file."""
        folder = self.enterContext(TemporaryDirectory())
        path = Path(folder) / "other.yaml"
        path.write_text(text, encoding="utf-8")
        with patch.dict(os.environ, {"PROMPT_FILE_PATH": str(path)}):
            return load_prompts()

    def test_a_named_prompt_is_read_stripped_or_refused(self):
        self.assertEqual(LOADED.text("Channel", "cafe"), GROUPS["Channel"]["cafe"]["content"].strip())
        where = re.escape(str(PROMPTS_PATH))
        unknown = rf"agent_prompts\.Backend\.kiosk was not found in {where}; known: cafe, airline, generic"
        with self.assertRaisesRegex(KeyError, unknown):
            LOADED.text("Backend", "kiosk")
        blank = replace(LOADED, agent_prompts={"Channel": {"cafe": {"content": " \n"}}})
        with self.assertRaisesRegex(KeyError, rf"agent_prompts\.Channel\.cafe in {where} has no text"):
            blank.text("Channel", "cafe")

    def test_each_ui_channel_has_its_routing_backend_and_greeting(self):
        for channel in GROUPS["Channel"]:
            for group in ("Routing", "Backend", "Greeting"):
                self.assertTrue(LOADED.text(group, channel), f"{group}.{channel}")
        self.assertEqual(LOADED.channel_lines("airline").greeting, LOADED.text("Greeting", "airline"))
        self.assertEqual(LOADED.channel_lines("kiosk"), LOADED.lines)  # a catalog without the entry keeps its lines

    def test_the_lines_are_every_line_the_voice_says(self):
        lines = GROUPS["Lines"]
        for name, (given, message) in {
            "an unknown line": (
                {**lines, "farewell": {"content": "Bye."}},
                "farewell\n  Extra inputs are not permitted",
            ),
            "a missing line": ({k: v for k, v in lines.items() if k != "holding"}, "holding\n  Field required"),
            "an entry above its line": (
                {"holding.extra": {"content": "Hi."}, **lines},
                "the entry holding names a place that another text holds",
            ),
        }.items():
            refused = rf"agent_prompts\.Lines in .*: (?s:.*){message}"
            with self.subTest(name), self.assertRaisesRegex(ValueError, refused):
                self.load(yaml.safe_dump({"agent_prompts": {**GROUPS, "Lines": given}}, sort_keys=False))
        silent = {**lines, "holding": {"content": ""}}
        self.assertEqual(self.load(yaml.safe_dump({"agent_prompts": {**GROUPS, "Lines": silent}})).lines.holding, "")

    def test_a_file_may_omit_only_the_tools_style_texts_and_add_none(self):
        tools = ["tool_frame_before", "tool_routing", "tool_rules", "tools.delegate", "tools.wait"]
        json_only = {name: entry for name, entry in GROUPS["Cascade"].items() if name not in tools}
        cascade = self.load(yaml.safe_dump({"agent_prompts": {**GROUPS, "Cascade": json_only}})).cascade
        self.assertEqual((cascade.missing(tools), cascade.routing), (tools, LOADED.cascade.routing))
        self.assertEqual(LOADED.cascade.missing(tools), [])
        entry = {"content": "Text."}
        for name, (given, message) in {
            "missing routing rules": (
                {k: v for k, v in json_only.items() if k != "routing_json_rules"},
                "routing_json_rules\n  Field required",
            ),
            "a missing nested entry": (
                {k: v for k, v in json_only.items() if k != "work_texts.item"},
                "work_texts.item\n  Field required",
            ),
            "an unknown entry": ({**json_only, "farewell": entry}, "farewell\n  Extra inputs are not permitted"),
            "an invalid notice placeholder": (
                {**json_only, "notice_update": {"content": "Status: {unknown}"}},
                r"notice_update\n  Value error, notice_update must format with \{request\} and \{text\}",
            ),
            "an unknown nested entry": (
                {**json_only, "work_texts.extra": entry, "tools.extra": entry},
                "work_texts.extra\n  Extra inputs(?s:.*)tools.extra\n  Extra inputs are not permitted",
            ),
            "an entry under a text": (
                {**json_only, "routing.extra": entry},
                "the entry routing.extra names a place that another text holds",
            ),
            "an entry above its text": (
                {"routing.extra": entry, **json_only},
                "the entry routing names a place that another text holds",
            ),
        }.items():
            refused = rf"agent_prompts\.Cascade in .*: (?s:.*){message}"
            with self.subTest(name), self.assertRaisesRegex(ValueError, refused):
                self.load(yaml.safe_dump({"agent_prompts": {**GROUPS, "Cascade": given}}, sort_keys=False))

    def test_a_missing_or_malformed_file_is_refused(self):
        with TemporaryDirectory() as folder:
            missing, malformed, listed = (Path(folder) / name for name in ("missing.yaml", "bad.yaml", "list.yaml"))
            malformed.write_text("agent_prompts: [\n", encoding="utf-8")
            listed.write_text("- agent_prompts\n", encoding="utf-8")
            for path, cause in ((missing, FileNotFoundError), (malformed, yaml.YAMLError)):
                with self.subTest(path.name), patch.dict(os.environ, {"PROMPT_FILE_PATH": str(path)}):
                    failed = rf"Failed to load YAML from {re.escape(str(path))}: "
                    with self.assertRaisesRegex(RuntimeError, failed) as caught:
                        load_prompts()
                    self.assertIsInstance(caught.exception.__cause__, cause)
            root = rf"YAML root must be a mapping: {re.escape(str(listed))}"
            with patch.dict(os.environ, {"PROMPT_FILE_PATH": str(listed)}), self.assertRaisesRegex(RuntimeError, root):
                load_prompts()
        with self.assertRaisesRegex(KeyError, r"agent_prompts\.Cascade was not found in .*other\.yaml"):
            self.load("custom:\n  content: not the talker prompt\n")

    def test_an_older_writer_catalog_uses_plain_text(self):
        cascade = dict(GROUPS["Cascade"])
        del cascade["writer_rules"]
        del cascade["writer_notes.earlier_results"]
        cascade.update(
            dict.fromkeys(
                (
                    "json_rules",
                    "writer_batch_rules",
                    "call_hints.answer",
                    "call_hints.progress",
                    "writer_notes.heard_label",
                ),
                {"content": "Old JSON instructions."},
            )
        )
        loaded = self.load(yaml.safe_dump({"agent_prompts": {**GROUPS, "Cascade": cascade}}))
        self.assertEqual(loaded.cascade.writer_rules, LOADED.cascade.writer_rules)
        self.assertEqual(loaded.cascade.writer_notes.earlier_results, LOADED.cascade.writer_notes.earlier_results)
        self.assertEqual(loaded.cascade.routing, LOADED.cascade.routing)

    def test_writer_and_work_templates_are_validated_when_loaded(self):
        for field, message in {
            "writer_notes.earlier_results": r"earlier_results must format with \{results\}",
            "writer_notes.unfinished": r"unfinished must format with \{text\}",
            "writer_notes.pending": r"pending must format with \{work\}",
            "work_texts.request_group": r"request_group must format with \{request\}",
            "work_texts.progress_item": r"progress_item must format with \{number\}",
            "work_in_progress": r"work_in_progress must format with \{items\}",
        }.items():
            cascade = {**GROUPS["Cascade"], field: {"content": "Custom: {unknown}"}}
            with self.subTest(field), self.assertRaisesRegex(ValueError, message):
                self.load(yaml.safe_dump({"agent_prompts": {**GROUPS, "Cascade": cascade}}))

    def test_templates_accept_literal_text_and_numeric_formats(self):
        cascade = {
            **GROUPS["Cascade"],
            "writer_notes.heard_task_label": {"content": "Refer to {{the earlier task}}."},
            "work_texts.running": {"content": "Elapsed: {seconds:03d} s"},
        }
        loaded = self.load(yaml.safe_dump({"agent_prompts": {**GROUPS, "Cascade": cascade}})).cascade
        self.assertEqual(loaded.writer_notes.heard_task_label.format(task="task"), "Refer to {the earlier task}.")
        self.assertEqual(loaded.work_texts.running.format(seconds=2), "Elapsed: 002 s")

    def test_earlier_results_requires_the_full_result(self):
        for template in (
            "Earlier results.",
            "Earlier: {{results}}",
            "Earlier: {results:.0}",
            "Earlier: {results[0]}",
            "Earlier: {results!r}",
            "Earlier: {results}{unknown}",
        ):
            cascade = {**GROUPS["Cascade"], "writer_notes.earlier_results": {"content": template}}
            with (
                self.subTest(template),
                self.assertRaisesRegex(ValueError, r"earlier_results must format with \{results\}"),
            ):
                self.load(yaml.safe_dump({"agent_prompts": {**GROUPS, "Cascade": cascade}}))
        for field in ("{results}", "{results!s}", "{results:s}", "{results!s:s}"):
            template = "Earlier {{results}}:\n" + field
            cascade = {**GROUPS["Cascade"], "writer_notes.earlier_results": {"content": template}}
            with self.subTest(field):
                loaded = self.load(yaml.safe_dump({"agent_prompts": {**GROUPS, "Cascade": cascade}})).cascade
                self.assertEqual(
                    loaded.writer_notes.earlier_results.format(results="Two items.\nTotal $8.50."),
                    "Earlier {results}:\nTwo items.\nTotal $8.50.",
                )

    def test_reconnect_note_requires_plain_text_placeholders(self):
        for note in (
            None,
            "",
            "No uncertainty placeholder",
            "Unclosed {text",
            "{unknown} {text}",
            "Custom [{text:{text}}]",
            "Converted {text!r}",
            "Truncated {text:.5}",
        ):
            with self.subTest(note=note), self.assertRaisesRegex(ValueError, r"Cascade\.attachment_note"):
                LOADED.cascade.model_copy(update={"attachment_note": note}).reconnect_note()
        note = "Escaped {{literal}} with [{text}]"
        self.assertEqual(LOADED.cascade.model_copy(update={"attachment_note": note}).reconnect_note(), note)
