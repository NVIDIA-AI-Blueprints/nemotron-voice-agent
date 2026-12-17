// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useApp } from "../context/useApp";
import { useConnectionState } from "../hooks/useConnectionState";
import { PanelSection } from "./PanelSection";

export function TurnDetectionSettings() {
  const { isLocked } = useConnectionState();
  const { selectedExample, selectedAudioDecision, audioTurnDetectionEnabled, setAudioTurnDetectionEnabled } = useApp();

  if (!selectedExample?.capabilities?.includes("audio_turns") || !selectedAudioDecision) return null;
  const unavailable = selectedAudioDecision.builtIn && selectedAudioDecision.status !== "ready";

  const toggleTitle = isLocked
    ? "Disconnect, change the setting, then Connect again to apply"
    : "Silero still detects speech, while the audio decision model replaces Smart Turn to decide when you have finished speaking. Tune it live in the Audio Decisions panel";

  return (
    <PanelSection label="TURN DETECTION">
      <div className="settings-row">
        <span className="settings-label">Audio decision model</span>
        <button
          type="button"
          className={`nvidia-checkbox${audioTurnDetectionEnabled ? " is-checked" : ""}`}
          role="switch"
          aria-label="Audio decision model"
          aria-checked={audioTurnDetectionEnabled}
          onClick={() => setAudioTurnDetectionEnabled(!audioTurnDetectionEnabled)}
          disabled={isLocked || unavailable}
          title={unavailable ? "Audio decision service is not ready" : toggleTitle}
        >
          <span className="nvidia-checkbox__box" aria-hidden="true">
            {audioTurnDetectionEnabled ? "✓" : ""}
          </span>
          <span>{audioTurnDetectionEnabled ? "On" : "Off"}</span>
        </button>
      </div>
    </PanelSection>
  );
}
