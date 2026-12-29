// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { EventEntry, TaskResult, TaskUpdate, TaskWorker } from "./agentEvents.ts";

export type Speaker = "user" | "agent";

export interface TranscriptItem {
  kind: "transcript";
  id: string;
  speaker: Speaker;
  text: string;
  streaming: boolean;
  at: number;
}

export interface EventItem {
  kind: "event";
  id: string;
  entry: EventEntry;
  at: number;
}

export interface TaskItem {
  kind: "task";
  id: string;
  request: string;
  status: string;
  progress: string;
  workers: TaskWorker[];
  results: TaskResult[];
  at: number;
}

export type TimelineItem = TranscriptItem | EventItem | TaskItem;

function upsert<T extends { id: string }>(items: T[], item: T): T[] {
  return items.some(({ id }) => id === item.id)
    ? items.map((previous) => previous.id === item.id ? item : previous)
    : [...items, item];
}

/** Apply a room event to its task at the position of the original request. */
export function updateTask(tasks: TaskItem[], update: TaskUpdate, at: number): TaskItem[] {
  const id = update.task_id;
  const current = tasks.find((item) => item.id === id);
  const workers = current?.workers ?? [];
  const results = current?.results ?? [];
  return upsert(tasks, {
    kind: "task",
    id,
    at: current?.at ?? at,
    request: update.request ?? current?.request ?? "",
    status: update.status ?? current?.status ?? "queued",
    progress: update.progress ?? current?.progress ?? "",
    workers: update.worker ? upsert(workers, update.worker) : workers,
    results: update.result ? upsert(results, update.result) : results,
  });
}

/** Merge non-empty transcripts, agent events, and tasks in time order. */
export function buildTimeline(transcripts: TranscriptItem[], events: EventItem[], tasks: TaskItem[]): TimelineItem[] {
  return [...transcripts.filter((item) => item.text.trim()), ...events, ...tasks].sort((a, b) => a.at - b.at);
}

/**
 * Return whether a transcript is still being written.
 *
 * A user segment is final once the speech recognizer marks it so. An agent segment carries the final mark only in its
 * stream trailer, so it also counts as done once the agent stops speaking.
 */
export function isStreaming(speaker: Speaker, finalAttribute: string | undefined, agentSpeaking: boolean): boolean {
  if (finalAttribute === "true") return false;
  return speaker === "user" || agentSpeaking;
}
