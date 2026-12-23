// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import test from "node:test";

import { buildTimeline, isStreaming, updateTask, type EventItem, type TranscriptItem } from "../src/lib/timeline.ts";

test("the timeline merges transcripts and events in time order, without empty segments", () => {
  const transcript = (id: string, at: number, text = "hi"): TranscriptItem => ({
    kind: "transcript", id, speaker: "user", text, streaming: false, at,
  });
  const event: EventItem = { kind: "event", id: "e", entry: { icon: "", text: "x", tone: "info" }, at: 2 };
  const tasks = updateTask([], { type: "task_update", task_id: "job", status: "planning" }, 2.5);
  const timeline = buildTimeline([transcript("b", 3), transcript("a", 1), transcript("blank", 0, " ")], [event], tasks);
  assert.deepEqual(timeline.map((item) => item.id), ["a", "e", "job", "b"]);
});

test("completion and cancellation update existing cards and keep their own results", () => {
  const event = { type: "task_update", task_id: "menu" } as const;
  const result = { id: "list", kind: "display", text: "Coffee\n  Latte\n\nPastries\n  Croissant" } as const;
  let tasks = updateTask([], { ...event, request: "Show the menu", status: "queued" }, 1);
  tasks = updateTask(tasks, { ...event, task_id: "order", status: "running" }, 2);
  tasks = updateTask(tasks, { ...event, worker: { id: "w", label: "Worker 1", status: "running" } }, 3);
  tasks = updateTask(tasks, { ...event, result }, 4);
  tasks = updateTask(tasks, { ...event, status: "done", worker: { id: "w", label: "Worker 1", status: "answered" } }, 5);
  tasks = updateTask(tasks, { ...event, result }, 6);
  tasks = updateTask(tasks, { ...event, task_id: "order", status: "cancelled" }, 7);

  assert.deepEqual(tasks.map(({ id, status, at }) => ({ id, status, at })), [
    { id: "menu", status: "done", at: 1 },
    { id: "order", status: "cancelled", at: 2 },
  ]);
  assert.equal(tasks[0].request, "Show the menu");
  assert.deepEqual(tasks[0].results, [result]);
  assert.deepEqual(tasks[0].workers, [{ id: "w", label: "Worker 1", status: "answered" }]);
  assert.deepEqual(tasks[1].results, []);
});

test("an agent segment is done once final or once the agent stops speaking", () => {
  assert.equal(isStreaming("agent", "true", true), false);
  assert.equal(isStreaming("agent", undefined, false), false);
  assert.equal(isStreaming("agent", undefined, true), true);
  assert.equal(isStreaming("user", undefined, false), true);
});
