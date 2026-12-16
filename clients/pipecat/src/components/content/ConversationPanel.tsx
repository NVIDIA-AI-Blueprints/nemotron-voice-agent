// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Fragment, useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent } from "react";
import { RTVIEvent } from "@pipecat-ai/client-js";
import {
  usePipecatConversation,
  useRTVIClientEvent,
  filterEmptyMessages,
  type ConversationMessage,
  type ConversationMessagePart,
} from "@pipecat-ai/client-react";
import { useUploader } from "../../hooks/useUploader";
import { useApp } from "../../context/useApp";
import { useStickToBottom } from "../../hooks/useStickToBottom";
import {
  hasContainingFinalizedTurn,
  isSpeakerLabeledTurn,
  joinTranscriptParts,
  normalizeTranscript,
  resolveChronologicalAnchor,
  resolveSuppressionAnchor,
  speakerDisplayLabel,
  speakerTurnMessageId,
  splitAssistantMessagesAtTurnBoundaries,
  stripSilenceSentinel,
} from "../../lib/conversation";
import { isRecord, stringField } from "../../utils";
import { TranscriptMessage } from "./TranscriptMessage";

type MediaKind = "image" | "audio" | "video";
type UploadStatus = "uploading" | "uploaded" | "failed";

type LocalAttachment = {
  id: string;
  kind: MediaKind;
  name: string;
  createdAt: string;
  anchorCreatedAt: string;
  status: UploadStatus;
  previewUrl: string;
  error?: string;
};

type AgentWorker = {
  id: string;
  label: string;
  status: string;
  statusLabel: string;
};

type AgentTask = {
  id: string;
  agent: string;
  status: string;
  statusLabel?: string;
  stage: string;
  detail: string;
  query: string;
  reasoning: string;
  response: string;
  createdAt: string;
  updatedAt: string;
  attachmentName: string;
  anchorCreatedAt: string;
  workers?: AgentWorker[];
};

type ToolCallItem = {
  id: string;
  name: string;
  args: Record<string, unknown>;
  result?: unknown;
  status: "running" | "done" | "cancelled";
  createdAt: string;
  anchorCreatedAt: string;
};

type AssistantTurn = {
  id: string;
  text: string;
  createdAt: string;
  anchorCreatedAt: string;
};

type LabeledUserTurn = {
  id: string;
  text: string;
  createdAt: string;
  suppressionAnchorCreatedAt: string;
  boundaryCreatedAt: string;
  speakerId: number | null;
  displayName: string;
  streaming: boolean;
};

type IdentifyingTranscript = {
  text: string;
  createdAt: string;
};

const renderPartText = (part: ConversationMessagePart): string => {
  const { text } = part;
  if (text === null || text === undefined) return "";
  if (typeof text === "string") return text;
  if (typeof text === "number" || typeof text === "boolean") return String(text);
  if (
    typeof text === "object" &&
    text !== null &&
    "spoken" in text &&
    "unspoken" in text
  ) {
    const { spoken, unspoken } = text as { spoken: string; unspoken: string };
    return `${spoken}${unspoken}`;
  }
  return "";
};

const renderMessageText = (message: ConversationMessage): string => {
  const text = joinTranscriptParts(message.parts.map(renderPartText));
  return message.role === "assistant" ? stripSilenceSentinel(text) : text;
};

const isUserOrAssistant = (m: ConversationMessage) =>
  m.role === "user" || m.role === "assistant";

function mediaKindFromFile(file: File): MediaKind | null {
  if (file.type.startsWith("image/")) return "image";
  if (file.type.startsWith("audio/")) return "audio";
  if (file.type.startsWith("video/")) return "video";
  return null;
}

function attachmentNameFromMessage(message: Record<string, unknown>) {
  const attachment = message.attachment;
  if (!isRecord(attachment)) return "";
  return stringField(attachment, "name");
}

function workersFromMessage(message: Record<string, unknown>): AgentWorker[] | undefined {
  if (!Array.isArray(message.workers)) return undefined;
  return message.workers.flatMap((worker) => {
    if (!isRecord(worker)) return [];
    const id = stringField(worker, "id");
    const status = stringField(worker, "status");
    return id && status ? [{
      id,
      label: stringField(worker, "label") || id,
      status,
      statusLabel: stringField(worker, "status_label") || status,
    }] : [];
  });
}

function AgentTaskCard({ task }: Readonly<{ task: AgentTask }>) {
  const status = task.status || task.stage || "running";
  const statusTone = status === "queued" ? "queued"
    : status === "done" || status === "cancelled" ? "done"
    : status === "failed" || status === "error" ? "failed" : "running";
  const workerAnnouncement = useRef<HTMLSpanElement>(null);
  const previousWorkers = useRef(new Map<string, AgentWorker>());

  useEffect(() => {
    const workers = task.workers ?? [];
    const changed = workers.filter((worker) => {
      const previous = previousWorkers.current.get(worker.id);
      return previous?.status !== worker.status || previous.statusLabel !== worker.statusLabel;
    });
    previousWorkers.current = new Map(workers.map((worker) => [worker.id, worker]));
    if (workerAnnouncement.current && changed.length) {
      workerAnnouncement.current.textContent = changed
        .map((worker) => `${worker.label} ${worker.statusLabel}.`)
        .join(" ");
    }
  }, [task.workers]);

  return (
    <li className={`agent-task-card agent-task-card-${statusTone}`}>
      <span ref={workerAnnouncement} className="agent-task-worker-announcement" role="status" aria-atomic="true" />
      <details open={task.status !== "done"}>
        <summary>
          <span className={`agent-task-indicator agent-task-indicator-${statusTone}`} aria-hidden="true" />
          <span className="agent-task-title">Agent task</span>
          <span className="agent-task-agent">{task.agent || "agent"}</span>
          <span className="agent-task-status" role="status">{task.statusLabel || status}</span>
        </summary>
        <div className="agent-task-body">
          {task.attachmentName && <p><strong>Attachment:</strong> {task.attachmentName}</p>}
          {task.query && <p><strong>Query:</strong> {task.query}</p>}
          {task.stage && <p><strong>Stage:</strong> {task.stage}</p>}
          {task.detail && <p className="agent-task-detail">{task.detail}</p>}
          {task.workers && task.workers.length > 0 && (
            <ul className="agent-task-workers" aria-label="Backend jobs">
              {task.workers.map((worker) => (
                <li key={worker.id}>
                  <span>{worker.label}</span>
                  <span className="agent-task-worker-status">{worker.statusLabel}</span>
                </li>
              ))}
            </ul>
          )}
          {task.reasoning && (
            <div className="agent-task-stream">
              <strong>Reasoning</strong>
              <pre>{task.reasoning}</pre>
            </div>
          )}
          {task.response && (
            <div className="agent-task-stream">
              <strong>Response</strong>
              <pre>{task.response}</pre>
            </div>
          )}
        </div>
      </details>
    </li>
  );
}

function formatToolArgsPreview(args: Record<string, unknown>): string {
  const entries = Object.entries(args);
  if (entries.length === 0) return "";
  return entries
    .map(([key, value]) => {
      const rendered = typeof value === "string" ? value : JSON.stringify(value);
      return `${key}=${rendered}`;
    })
    .join(", ");
}

function formatToolPayload(value: unknown): string {
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}

function ToolCallCard({ call }: Readonly<{ call: ToolCallItem }>) {
  const statusTone = call.status === "done" ? "done" : call.status === "cancelled" ? "failed" : "running";
  const argsPreview = formatToolArgsPreview(call.args);
  const hasArgs = Object.keys(call.args).length > 0;
  const hasResult = call.result !== undefined && call.result !== null;
  const hasDetails = hasArgs || hasResult;

  return (
    <li className={`agent-task-card tool-call-card agent-task-card-${statusTone}`}>
      <details>
        <summary aria-label={`Tool ${call.name}, ${call.status}`}>
          <span className={`agent-task-indicator agent-task-indicator-${statusTone}`} aria-hidden="true" />
          <span className="tool-call-label">Tool</span>
          <span className="tool-call-name">{call.name}</span>
          {argsPreview && <span className="tool-call-args-preview">{argsPreview}</span>}
          {call.status !== "done" && (
            <span className="agent-task-status" role="status">{call.status}</span>
          )}
          {hasDetails && (
            <svg
              className="tool-call-chevron"
              viewBox="0 0 16 16"
              width="14"
              height="14"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.75"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d="M4 6l4 4 4-4" />
            </svg>
          )}
        </summary>
        {hasDetails && (
          <div className="agent-task-body">
            {hasArgs && (
              <div className="agent-task-stream">
                <strong>Arguments</strong>
                <pre>{formatToolPayload(call.args)}</pre>
              </div>
            )}
            {hasResult && (
              <div className="agent-task-stream">
                <strong>Result</strong>
                <pre>{formatToolPayload(call.result)}</pre>
              </div>
            )}
          </div>
        )}
      </details>
    </li>
  );
}

function AttachmentPreview({ attachment }: Readonly<{ attachment: LocalAttachment }>) {
  return (
    <li className={`attachment-preview attachment-preview-${attachment.status}`}>
      <div className="attachment-preview-media">
        {attachment.kind === "image" && <img src={attachment.previewUrl} alt={attachment.name} />}
        {attachment.kind === "audio" && <audio src={attachment.previewUrl} controls />}
        {attachment.kind === "video" && <video src={attachment.previewUrl} controls />}
      </div>
      <div className="attachment-preview-meta">
        <strong>{attachment.name}</strong>
        {attachment.status === "uploading" && <small>Uploading...</small>}
      </div>
      {attachment.error && <small>{attachment.error}</small>}
    </li>
  );
}

function AttachMediaButton({ onClick }: Readonly<{ onClick: () => void }>) {
  return (
    <li className="attachment-upload-row">
      <button className="btn-icon attachment-icon-button" type="button" onClick={onClick} title="Attach media" aria-label="Attach media">
        <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
          <path d="M7.5 12.5 13 7a3.2 3.2 0 0 1 4.5 4.5l-7.1 7.1a4.6 4.6 0 0 1-6.5-6.5l7.4-7.4" />
          <path d="m8.7 15.3 7.1-7.1" />
        </svg>
      </button>
    </li>
  );
}

const START_ANCHOR = "__start__";

type ExtraItem =
  | { kind: "task"; id: string; anchor: string; createdAt: string; sortKey: number; task: AgentTask }
  | { kind: "tool-call"; id: string; anchor: string; createdAt: string; sortKey: number; call: ToolCallItem }
  | { kind: "user-turn"; id: string; anchor: string; createdAt: string; sortKey: number; turn: LabeledUserTurn }
  | { kind: "assistant-turn"; id: string; anchor: string; createdAt: string; sortKey: number; turn: AssistantTurn }
  | { kind: "attachment"; id: string; anchor: string; createdAt: string; sortKey: number; attachment: LocalAttachment };

export function ConversationPanel() {
  const {
    currentSessionId,
    selectedExample,
    selectedPrompt,
    setCurrentSessionId,
  } = useApp();
  const { messages } = usePipecatConversation();
  const upload = useUploader();
  const uploadInputRef = useRef<HTMLInputElement>(null);
  const [attachments, setAttachments] = useState<LocalAttachment[]>([]);
  const attachmentsRef = useRef<LocalAttachment[]>([]);
  const [agentTasks, setAgentTasks] = useState<AgentTask[]>([]);
  const agentTasksRef = useRef<AgentTask[]>([]);
  const [toolCalls, setToolCalls] = useState<ToolCallItem[]>([]);
  const [assistantTurns, setAssistantTurns] = useState<AssistantTurn[]>([]);
  const [labeledUserTurns, setLabeledUserTurns] = useState<LabeledUserTurn[]>([]);
  const [identifying, setIdentifying] = useState<IdentifyingTranscript | null>(null);
  const labeledTurnSequenceRef = useRef(0);
  const canUploadAttachments = selectedExample?.capabilities?.includes("attachments") ?? false;

  useEffect(() => {
    attachmentsRef.current = attachments;
  }, [attachments]);

  useEffect(() => {
    agentTasksRef.current = agentTasks;
  }, [agentTasks]);

  const resetConversationExtras = useCallback(() => {
    setAttachments((prev) => {
      prev.forEach((attachment) => URL.revokeObjectURL(attachment.previewUrl));
      return [];
    });
    setAgentTasks([]);
    setToolCalls([]);
    setAssistantTurns([]);
    setLabeledUserTurns([]);
    setIdentifying(null);
    labeledTurnSequenceRef.current = 0;
  }, []);

  const visibleMessages = useMemo(
    () =>
      splitAssistantMessagesAtTurnBoundaries(
        filterEmptyMessages(messages).filter(isUserOrAssistant),
        labeledUserTurns.map((turn) => turn.boundaryCreatedAt),
      ),
    [labeledUserTurns, messages]
  );

  const visibleMessagesRef = useRef<ConversationMessage[]>(visibleMessages);
  useEffect(() => {
    visibleMessagesRef.current = visibleMessages;
  }, [visibleMessages]);

  useRTVIClientEvent(
    RTVIEvent.ServerMessage,
    useCallback((message: unknown) => {
      if (!isRecord(message)) return;
      const type = stringField(message, "type");

      if (type === "user-turn-identifying") {
        // Words still in progress wait here until the ASR final assigns them a speaker.
        const text = normalizeTranscript(stringField(message, "transcript"));
        const receivedAt = new Date().toISOString();
        setIdentifying((prev) => (text ? { text, createdAt: prev?.createdAt ?? receivedAt } : null));
        return;
      }

      if (type === "user-turn-progress" || type === "user-turn-finalized") {
        // Unlabeled turns repeat text the raw RTVI transcript stream already renders.
        if (!isSpeakerLabeledTurn(message)) return;
        setIdentifying(null);
        const text = normalizeTranscript(stringField(message, "transcript"));
        if (!text) return;
        // Browser receipt time, like the SDK's own messages. A server clock can be skewed from this one.
        const receivedAt = new Date().toISOString();
        const rawSpeakerId = message.speaker_id;
        const speakerId =
          typeof rawSpeakerId === "number" && Number.isInteger(rawSpeakerId)
            ? rawSpeakerId
            : null;
        labeledTurnSequenceRef.current += 1;
        const id = speakerTurnMessageId(
          message,
          `user-turn-${labeledTurnSequenceRef.current}`,
        );
        setLabeledUserTurns((prev) => {
          const existing = prev.find((turn) => turn.id === id);
          const next = {
            id,
            text,
            createdAt: existing?.createdAt ?? receivedAt,
            // The first anchor predates the raw RTVI bubble, so advance it on
            // each upsert to suppress the duplicate.
            suppressionAnchorCreatedAt: resolveSuppressionAnchor(
              existing?.suppressionAnchorCreatedAt,
              visibleMessagesRef.current.at(-1)?.createdAt,
              receivedAt,
            ),
            boundaryCreatedAt: existing?.boundaryCreatedAt ?? receivedAt,
            speakerId,
            displayName: stringField(message, "speaker_display_name"),
            streaming: type === "user-turn-progress",
          };
          return [...prev.filter((turn) => turn.id !== id), next];
        });
      } else if (type === "agent-task-update") {
        const taskId = stringField(message, "task_id");
        if (!taskId) return;
        const now = new Date().toISOString();
        const spokenResponse = stringField(message, "spoken_response");
        const workers = workersFromMessage(message);
        const existing = agentTasksRef.current.find((task) => task.id === taskId);
        const anchorCreatedAt =
          existing?.anchorCreatedAt ?? (visibleMessagesRef.current.at(-1)?.createdAt ?? "");
        setAgentTasks((prev) => {
          const previous = prev.find((task) => task.id === taskId);
          const status = stringField(message, "status") || previous?.status || "running";
          const statusLabel =
            stringField(message, "status_label") || (previous?.status === status ? previous.statusLabel : undefined);
          const next: AgentTask = {
            id: taskId,
            agent: stringField(message, "agent") || previous?.agent || "agent",
            status,
            statusLabel,
            stage: stringField(message, "stage") || previous?.stage || "",
            detail: stringField(message, "detail") || previous?.detail || "",
            query: stringField(message, "query") || previous?.query || "",
            reasoning:
              stringField(message, "reasoning") ||
              `${previous?.reasoning || ""}${stringField(message, "reasoning_delta")}`,
            response:
              message.response === null
                ? ""
                : stringField(message, "response") ||
                  `${previous?.response || ""}${stringField(message, "response_delta")}`,
            attachmentName: attachmentNameFromMessage(message) || previous?.attachmentName || "",
            createdAt: previous?.createdAt || now,
            updatedAt: now,
            anchorCreatedAt: previous?.anchorCreatedAt || anchorCreatedAt,
            workers: workers ?? previous?.workers,
          };
          return [...prev.filter((task) => task.id !== taskId), next].slice(-20);
        });
        if (stringField(message, "status") === "done" && spokenResponse) {
          setAssistantTurns((prev) => [
            ...prev.filter((turn) => turn.id !== taskId),
            { id: taskId, text: spokenResponse, createdAt: now, anchorCreatedAt },
          ].slice(-20));
        }
      }
    }, [])
  );

  useRTVIClientEvent(
    RTVIEvent.LLMFunctionCallInProgress,
    useCallback((data: { tool_call_id?: string; function_name?: string; arguments?: Record<string, unknown> }) => {
      const id = data.tool_call_id || crypto.randomUUID();
      const name = data.function_name || "tool";
      const args = isRecord(data.arguments) ? data.arguments : {};
      const now = new Date().toISOString();
      const anchorCreatedAt = visibleMessagesRef.current.at(-1)?.createdAt ?? "";
      setToolCalls((prev) => {
        const existing = prev.find((item) => item.id === id);
        const next: ToolCallItem = {
          id,
          name,
          args,
          result: existing?.result,
          status: existing?.status === "done" || existing?.status === "cancelled" ? existing.status : "running",
          createdAt: existing?.createdAt || now,
          anchorCreatedAt: existing?.anchorCreatedAt ?? anchorCreatedAt,
        };
        return [...prev.filter((item) => item.id !== id), next].slice(-30);
      });
    }, [])
  );

  useRTVIClientEvent(
    RTVIEvent.LLMFunctionCallStopped,
    useCallback((data: { tool_call_id?: string; function_name?: string; cancelled?: boolean; result?: unknown }) => {
      const id = data.tool_call_id;
      if (!id) return;
      const now = new Date().toISOString();
      const anchorCreatedAt = visibleMessagesRef.current.at(-1)?.createdAt ?? "";
      setToolCalls((prev) => {
        const existing = prev.find((item) => item.id === id);
        const next: ToolCallItem = {
          id,
          name: data.function_name || existing?.name || "tool",
          args: existing?.args ?? {},
          result: data.result ?? existing?.result,
          status: data.cancelled ? "cancelled" : "done",
          createdAt: existing?.createdAt || now,
          anchorCreatedAt: existing?.anchorCreatedAt ?? anchorCreatedAt,
        };
        return [...prev.filter((item) => item.id !== id), next].slice(-30);
      });
    }, [])
  );

  useRTVIClientEvent(
    RTVIEvent.Disconnected,
    useCallback(() => {
      resetConversationExtras();
      setCurrentSessionId("");
    }, [resetConversationExtras, setCurrentSessionId])
  );

  useEffect(() => () => {
    attachmentsRef.current.forEach((attachment) => URL.revokeObjectURL(attachment.previewUrl));
  }, []);

  const handleAttachmentSelected = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file || !currentSessionId || !canUploadAttachments) return;
    const kind = mediaKindFromFile(file);
    if (!kind) return;

    const localId = crypto.randomUUID();
    const anchorCreatedAt = visibleMessagesRef.current.at(-1)?.createdAt ?? "";
    const createdAt = new Date().toISOString();
    const previewUrl = URL.createObjectURL(file);
    setAttachments((prev) => [
      ...prev,
      {
        id: localId,
        kind,
        name: file.name,
        status: "uploading",
        createdAt,
        anchorCreatedAt,
        previewUrl,
      },
    ]);
    try {
      const uploaded = await upload(file, { target: "attachment", name: file.name, kind });
      setAttachments((prev) =>
        prev.map((attachment) =>
          attachment.id === localId
            ? { ...attachment, id: String(uploaded.id || localId), status: "uploaded" }
            : attachment
        )
      );
    } catch (err) {
      setAttachments((prev) =>
        prev.map((attachment) =>
          attachment.id === localId
            ? { ...attachment, status: "failed", error: err instanceof Error ? err.message : "Upload failed" }
            : attachment
        )
      );
    }
  };

  const assistantMessageTexts = useMemo(
    () =>
      new Set(
        visibleMessages
          .filter((m) => m.role === "assistant")
          .map((m) => normalizeTranscript(renderMessageText(m)))
          .filter(Boolean)
      ),
    [visibleMessages]
  );

  const extras = useMemo<ExtraItem[]>(() => {
    const list: ExtraItem[] = [];
    labeledUserTurns.forEach((turn) =>
      list.push({
        kind: "user-turn",
        id: turn.id,
        anchor: turn.createdAt,
        createdAt: turn.createdAt,
        sortKey: 0,
        turn,
      })
    );
    agentTasks.forEach((task) =>
      list.push({ kind: "task", id: task.id, anchor: task.anchorCreatedAt, createdAt: task.createdAt, sortKey: 1, task })
    );
    toolCalls.forEach((call) =>
      list.push({ kind: "tool-call", id: call.id, anchor: call.anchorCreatedAt, createdAt: call.createdAt, sortKey: 1, call })
    );
    assistantTurns
      .map((turn) => ({ ...turn, text: stripSilenceSentinel(turn.text) }))
      .filter((turn) => turn.text && !assistantMessageTexts.has(normalizeTranscript(turn.text)))
      .forEach((turn) =>
        list.push({ kind: "assistant-turn", id: turn.id, anchor: turn.anchorCreatedAt, createdAt: turn.createdAt, sortKey: 2, turn })
      );
    attachments.forEach((attachment) =>
      list.push({ kind: "attachment", id: attachment.id, anchor: attachment.anchorCreatedAt, createdAt: attachment.createdAt, sortKey: 3, attachment })
    );
    return list;
  }, [agentTasks, toolCalls, assistantTurns, assistantMessageTexts, attachments, labeledUserTurns]);

  const { startExtras, extrasByAnchor, anchoredFinalizedUserTurns } = useMemo(() => {
    const messageCreatedAts = visibleMessages.map((m) => m.createdAt);
    const messageIds = new Set(messageCreatedAts);
    const lastCreatedAt = visibleMessages.at(-1)?.createdAt ?? "";
    const resolve = (extra: ExtraItem) => {
      const { anchor } = extra;
      if (!anchor) return START_ANCHOR;
      if (messageIds.has(anchor)) return anchor;
      if (extra.kind === "user-turn") {
        return resolveChronologicalAnchor(anchor, messageCreatedAts) ?? START_ANCHOR;
      }
      return lastCreatedAt || START_ANCHOR;
    };
    const byAnchor = new Map<string, ExtraItem[]>();
    const anchoredUserTurns: { text: string; anchorCreatedAt: string }[] = [];
    for (const extra of extras) {
      const key = resolve(extra);
      const bucket = byAnchor.get(key) ?? [];
      bucket.push(extra);
      byAnchor.set(key, bucket);
      if (extra.kind === "user-turn" && extra.turn.suppressionAnchorCreatedAt) {
        anchoredUserTurns.push({
          text: extra.turn.text,
          anchorCreatedAt: extra.turn.suppressionAnchorCreatedAt,
        });
      }
    }
    for (const bucket of byAnchor.values()) {
      bucket.sort((a, b) => a.sortKey - b.sortKey || a.createdAt.localeCompare(b.createdAt));
    }
    return {
      startExtras: byAnchor.get(START_ANCHOR) ?? [],
      extrasByAnchor: byAnchor,
      anchoredFinalizedUserTurns: anchoredUserTurns,
    };
  }, [extras, visibleMessages]);

  const renderExtra = (extra: ExtraItem) => {
    if (extra.kind === "task") return <AgentTaskCard key={extra.id} task={extra.task} />;
    if (extra.kind === "tool-call") return <ToolCallCard key={`tool-call-${extra.id}`} call={extra.call} />;
    if (extra.kind === "attachment") return <AttachmentPreview key={extra.id} attachment={extra.attachment} />;
    if (extra.kind === "user-turn") {
      return (
        <TranscriptMessage
          key={extra.id}
          role="user"
          text={extra.turn.text}
          timestamp={extra.turn.createdAt}
          streaming={extra.turn.streaming}
          displayName={speakerDisplayLabel(
            selectedPrompt?.multiSpeakerSupport === true,
            extra.turn.speakerId,
            extra.turn.displayName,
          )}
        />
      );
    }
    return (
      <TranscriptMessage
        key={`assistant-turn-${extra.id}`}
        role="bot"
        text={extra.turn.text}
        timestamp={extra.turn.createdAt}
        streaming={false}
      />
    );
  };

  const showAttachmentControl = Boolean(currentSessionId) && canUploadAttachments && visibleMessages.length > 0;
  const stickSignal = useMemo(
    () => ({ messages: visibleMessages, extras, identifying }),
    [visibleMessages, extras, identifying],
  );
  const bottomAnchorRef = useStickToBottom(stickSignal);

  return (
    <div className="p-4">
      <ul className="d-flex flex-col gap-2" style={{ listStyle: "none", padding: 0, margin: 0 }}>
        {startExtras.map(renderExtra)}
        {visibleMessages.map((message, idx) => {
          const text = renderMessageText(message);
          const bucket = extrasByAnchor.get(message.createdAt);
          const hasFinalizedUserTurn =
            message.role === "user"
            && hasContainingFinalizedTurn(
              text,
              message.createdAt,
              anchoredFinalizedUserTurns,
            );
          return (
            <Fragment key={`${message.createdAt}-${idx}`}>
              {text && !hasFinalizedUserTurn && (
                <TranscriptMessage
                  role={message.role === "assistant" ? "bot" : "user"}
                  text={text}
                  timestamp={message.createdAt}
                  streaming={!message.final}
                />
              )}
              {bucket?.map(renderExtra)}
            </Fragment>
          );
        })}
        {identifying && (
          <TranscriptMessage
            role="user"
            text={identifying.text}
            timestamp={identifying.createdAt}
            streaming
            displayName="Identifying speaker"
          />
        )}
        {showAttachmentControl && <AttachMediaButton onClick={() => uploadInputRef.current?.click()} />}
      </ul>
      <div ref={bottomAnchorRef} className="conversation-bottom-spacer" aria-hidden="true" />
      <input
        ref={uploadInputRef}
        type="file"
        accept="image/*,audio/*,video/*"
        hidden
        onChange={handleAttachmentSelected}
      />
    </div>
  );
}
