// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { PipelineExampleSelector } from "../PipelineExampleSelector";
import { TransportSelector } from "../TransportSelector";
import { PromptSelector } from "../PromptSelector";
import { ToolsSection } from "../ToolsSection";
import { VoiceSettings } from "../VoiceSettings";
import { SpeakerLabelsSettings } from "../SpeakerLabelsSettings";
import { TurnDetectionSettings } from "../TurnDetectionSettings";

export function StatusPanel() {
  return (
    <aside className="status-panel">
      <PipelineExampleSelector />
      <TransportSelector />
      <PromptSelector />
      <ToolsSection />
      <VoiceSettings />
      <SpeakerLabelsSettings />
      <TurnDetectionSettings />
    </aside>
  );
}
