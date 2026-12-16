// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useState } from "react";
import { RTVIEvent } from "@pipecat-ai/client-js";
import { usePipecatClient, useRTVIClientEvent } from "@pipecat-ai/client-react";
import { useApp } from "../context/useApp";
import { useConnectionState } from "../hooks/useConnectionState";
import { isRecord, numberField, stringField } from "../utils";
import { CollapsibleCard } from "./CollapsibleCard";
import { StatusRow } from "./status-panel/StatusRow";

const FALLBACK_OPTIONS = [
  { value: "off", label: "Off" },
  { value: "1", label: "1 s" },
  { value: "2", label: "2 s" },
  { value: "3", label: "3 s" },
  { value: "5", label: "5 s" },
];

const THRESHOLD_OPTIONS = ["0.5", "0.6", "0.65", "0.7", "0.75", "0.8", "0.85", "0.9"];

interface DecisionOption {
  label: string;
  probability: number;
}

interface Decision {
  name: string;
  options: DecisionOption[];
  modelSecs: number;
  drivesTurns: boolean;
}

interface AudioDecisions {
  modelSecs: number;
  latencySecs: number;
  turnDecisionSecs: number | null;
  decisions: Decision[];
}

function parseOption(value: unknown): DecisionOption | null {
  if (!isRecord(value)) return null;
  const label = stringField(value, "label");
  return label ? { label, probability: numberField(value, "probability") } : null;
}

function parseDecision(value: unknown): Decision | null {
  if (!isRecord(value) || !Array.isArray(value.options)) return null;
  const name = stringField(value, "name");
  const options = value.options.map(parseOption).filter((option): option is DecisionOption => option !== null);
  if (!name || options.length === 0) return null;
  return { name, options, modelSecs: numberField(value, "model_secs"), drivesTurns: value.drives_turns === true };
}

function parseAudioDecisions(message: unknown): AudioDecisions | null {
  if (!isRecord(message) || stringField(message, "type") !== "audio-decisions") return null;
  if (!Array.isArray(message.decisions)) return null;
  return {
    modelSecs: numberField(message, "model_secs"),
    latencySecs: numberField(message, "latency_secs"),
    turnDecisionSecs: typeof message.turn_decision_secs === "number" ? message.turn_decision_secs : null,
    decisions: message.decisions.map(parseDecision).filter((decision): decision is Decision => decision !== null),
  };
}

function percent(probability: number): string {
  return `${Math.round(probability * 100)}%`;
}

function milliseconds(seconds: number): string {
  return `${Math.round(seconds * 1000)} ms`;
}

function TurnTaking() {
  const client = usePipecatClient();
  const { isConnected } = useConnectionState();
  const {
    audioTurnFallbackSecs,
    setAudioTurnFallbackSecs,
    audioTurnThreshold,
    setAudioTurnThreshold,
  } = useApp();

  const send = (fallbackSecs: string, threshold: string) => {
    if (!isConnected || client?.state !== "ready") return;
    try {
      client.sendClientMessage("audio-turn-settings", {
        fallback_secs: fallbackSecs,
        threshold,
      });
    } catch (err) {
      console.warn("Could not send audio turn settings:", err);
    }
  };

  const fallbackValue = audioTurnFallbackSecs ?? "2";
  const thresholdValue = audioTurnThreshold ?? "0.8";

  return (
    <div className="audio-turn-taking">
      <div className="settings-row">
        <span className="settings-label">Silence fallback</span>
        <select
          className="select-dark"
          value={fallbackValue}
          onChange={(e) => {
            setAudioTurnFallbackSecs(e.target.value);
            send(e.target.value, thresholdValue);
          }}
          title="When the model hears you are not done, how long you stay silent before your turn ends anyway. Off waits until you speak again"
          aria-label="Silence fallback"
        >
          {FALLBACK_OPTIONS.map((option) => (
            <option key={option.value} value={option.value}>{option.label}</option>
          ))}
        </select>
      </div>
      <div className="settings-row">
        <span className="settings-label">Turn threshold</span>
        <select
          className="select-dark"
          value={thresholdValue}
          onChange={(e) => {
            setAudioTurnThreshold(e.target.value);
            send(fallbackValue, e.target.value);
          }}
          title="The model's probability that your turn is finished from which it ends"
          aria-label="Turn threshold"
        >
          {THRESHOLD_OPTIONS.map((value) => (
            <option key={value} value={value}>{percent(Number(value))}</option>
          ))}
        </select>
      </div>
    </div>
  );
}

export function AudioDecisionsPanel() {
  const [latest, setLatest] = useState<AudioDecisions | null>(null);
  const { selectedExample, audioTurnDetectionEnabled } = useApp();
  const audioTurns = audioTurnDetectionEnabled && selectedExample?.capabilities?.includes("audio_turns") === true;

  useRTVIClientEvent(
    RTVIEvent.ServerMessage,
    useCallback((message: unknown) => {
      const decisions = parseAudioDecisions(message);
      if (decisions) setLatest(decisions);
    }, []),
  );

  if (!latest && !audioTurns) return null;

  return (
    <CollapsibleCard label="AUDIO DECISIONS" storageKey="audio-decisions">
      {audioTurns && <TurnTaking />}
      {latest && <Decisions latest={latest} />}
    </CollapsibleCard>
  );
}

function Decisions({ latest }: { latest: AudioDecisions }) {
  return (
    <>
      <div className="audio-decisions-timing">
        {latest.turnDecisionSecs === null ? (
          <>
            <StatusRow
              label="Inference"
              value={milliseconds(latest.modelSecs)}
              title={`${latest.decisions.length} forward passes, one per question`}
            />
            <StatusRow
              label="Shown after pause"
              value={milliseconds(latest.latencySecs)}
              title="From the user pausing to the answers: waiting for earlier clips, network and inference"
            />
          </>
        ) : (
          <StatusRow
            label="Turn decision"
            value={milliseconds(latest.turnDecisionSecs)}
            title="From your pause to the model deciding whether your turn is over: the request, waiting for the model and its forward pass"
          />
        )}
      </div>
      <ul className="audio-decisions-list">
        {latest.decisions.map((decision) => (
          <li key={decision.name} className="audio-decision">
            <span className="audio-decision-header">
              <span className="audio-decision-name">
                {decision.name.replaceAll("_", " ")}
                <span className="audio-decision-time">{milliseconds(decision.modelSecs)}</span>
                {decision.drivesTurns && (
                  <span
                    className="subagent-badge subagent-badge-reasoning-on"
                    title="This answer decided your turn in the pipeline, in Smart Turn's place"
                  >
                    drives turns
                  </span>
                )}
              </span>
              <span className="audio-decision-answer">
                {decision.options[0].label.replaceAll("_", " ")} {percent(decision.options[0].probability)}
              </span>
            </span>
            {decision.options.map((option) => (
              <span key={option.label} className="audio-decision-option" title={percent(option.probability)}>
                <span className="audio-decision-option-label">{option.label.replaceAll("_", " ")}</span>
                <span className="audio-decision-bar">
                  <span className="audio-decision-bar-fill" style={{ width: percent(option.probability) }} />
                </span>
              </span>
            ))}
          </li>
        ))}
      </ul>
    </>
  );
}
