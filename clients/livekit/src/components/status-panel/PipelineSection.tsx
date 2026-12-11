// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useDeployment } from "../../api";
import { useApp } from "../../context/useApp";
import { AUDIO_DECISION_MODEL_KIND, audioDecisionModelRow } from "../../lib/audioDecisions";
import { useSession } from "../../session/session-context";
import { PanelSection } from "../PanelSection";
import { StatusRow } from "./StatusRow";

/**
 * The models of the cascaded pipeline. A session shows what the agent reports, which includes its own choices. Before
 * one, the deployment's defaults, except the Audio Decision Model, which follows the Services tab.
 */
export function PipelineSection() {
  const { models: sessionModels } = useSession();
  const { data: deployment } = useDeployment();
  const { audioDecisions: { model, preset } } = useApp();
  const models = sessionModels ?? (deployment?.models ?? []).map((row) => (
    row.kind === AUDIO_DECISION_MODEL_KIND ? audioDecisionModelRow(model, preset) : row
  ));
  if (models.length === 0) return null;

  return (
    <PanelSection label={sessionModels ? "PIPELINE IN USE" : "DEFAULT PIPELINE"} storageKey="PIPELINE">
      {models.map((model) => (
        <StatusRow
          key={model.kind}
          label={model.kind}
          value={model.name}
          title={[model.id, model.runs].filter(Boolean).join(" · ")}
          valueClassName="status-value--wrap"
        />
      ))}
    </PanelSection>
  );
}
