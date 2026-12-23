// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useMemo } from "react";
import { useVoiceAssistant } from "@livekit/components-react";
import { useStickToBottom } from "../../hooks/useStickToBottom";
import { buildTimeline, type EventItem, type TaskItem, type TranscriptItem } from "../../lib/timeline";
import { useSession } from "../../session/session-context";
import { useTranscript } from "../../session/useTranscript";

function formatTime(at: number) {
  return new Date(at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function EventMessage({ item }: Readonly<{ item: EventItem }>) {
  return (
    <li className={`transcript-message message-event message-event--${item.entry.tone}`}>
      <span className="message-timestamp">{formatTime(item.at)}</span>
      <div className="message-content">
        <span aria-hidden="true">{item.entry.icon}</span>{" "}
        <span>{item.entry.text}</span>
      </div>
    </li>
  );
}

const STATUS_LABELS: Record<string, string> = {
  applying: "Applying decision",
  answered: "Completed",
  cancelled: "Cancelled",
  done: "Completed",
  failed: "Failed",
  handed_over: "Continued",
  paused: "Paused",
  pausing: "Pausing",
  planning: "Planning",
  queued: "Queued",
  running: "Running",
  stop_unconfirmed: "Stop unconfirmed",
  stopping: "Stopping",
  waiting_client: "Waiting for tool result",
  waiting_result: "Waiting for result",
};

function statusLabel(status: string) {
  return Object.hasOwn(STATUS_LABELS, status) ? STATUS_LABELS[status] : status.replaceAll("_", " ");
}

function TaskMessage({ item }: Readonly<{ item: TaskItem }>) {
  const tone = item.status === "failed" ? "error" : item.status === "done" ? "ok" : "info";
  const ended = ["done", "handed_over", "failed", "cancelled"].includes(item.status);
  const screen = new Set(item.results.filter((result) => result.kind === "display").map((result) => result.text));
  const answers = item.results.filter((result) => result.kind === "answer" && !screen.has(result.text));
  return (
    <li className={`transcript-message message-event message-event--${tone} message-task`}>
      <span className="message-timestamp">{formatTime(item.at)}</span>
      <div className="message-content d-flex flex-col gap-2">
        <div className="d-flex gap-2">
          <span className="font-semibold">Backend task</span>
          <span role="status">{statusLabel(item.status)}</span>
        </div>
        {item.request && <div>{item.request}</div>}
        <div className="message-task-updates d-flex flex-col gap-2" aria-live="polite">
          {!ended && item.progress && <div className="message-detail">{item.progress}</div>}
          {item.workers.map((worker) => (
            <div key={worker.id} className="text-xs">
              {`${worker.label} · ${statusLabel(worker.status)}`}
            </div>
          ))}
        </div>
        {[...screen].map((text) => <div key={text} className="message-detail">{text}</div>)}
        {answers.length > 0 && (
          <details>
            <summary>Backend response</summary>
            {answers.map((result) => <div key={result.id} className="message-detail">{result.text}</div>)}
          </details>
        )}
      </div>
    </li>
  );
}

function TranscriptMessage({ item }: Readonly<{ item: TranscriptItem }>) {
  const user = item.speaker === "user";
  return (
    <li className={`transcript-message ${user ? "message-user" : "message-bot"}${item.streaming ? " message-streaming" : ""}`}>
      <span className="message-timestamp">{formatTime(item.at)}</span>
      <div className="message-content">
        <span className="message-role">{user ? "You" : "Bot"}:</span> <span>{item.text}</span>
      </div>
    </li>
  );
}

/** Show the conversation alongside task updates and other agent events. */
export function ConversationPanel() {
  const { events, tasks } = useSession();
  const { state } = useVoiceAssistant();
  const transcripts = useTranscript(state === "speaking");
  const timeline = useMemo(() => buildTimeline(transcripts, events, tasks), [transcripts, events, tasks]);
  const bottomAnchorRef = useStickToBottom(timeline);

  return (
    <div className="p-4">
      <ul className="d-flex flex-col gap-2" style={{ listStyle: "none", padding: 0, margin: 0 }}>
        {timeline.map((item) => {
          const key = `${item.kind}-${item.id}`;
          switch (item.kind) {
            case "event":
              return <EventMessage key={key} item={item} />;
            case "task":
              return <TaskMessage key={key} item={item} />;
            case "transcript":
              return <TranscriptMessage key={key} item={item} />;
          }
        })}
      </ul>
      <div ref={bottomAnchorRef} className="conversation-bottom-spacer" aria-hidden="true" />
    </div>
  );
}
