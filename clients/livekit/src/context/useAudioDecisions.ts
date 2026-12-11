// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useMemo, useState } from "react";
import { useAudioPresets, useDeployment, type AudioDecisionsChoice, type AudioPreset } from "../api";
import {
  audioDecisionsChoice, parseSavedEdits, presetEdit, questionsError, sameEdit, type AudioDecisionModel, type PresetEdit,
} from "../lib/audioDecisions";
import { readLSJson, writeLSJson } from "../utils";

const STORAGE_KEY = "nvidia-voice-agent-livekit-audio-decisions";
const NO_PRESETS: AudioPreset[] = [];
const NO_EDIT: PresetEdit = {
  wholeTurn: true, clipSeconds: "", thresholdPercent: "", agreementPercent: "", context: "", questions: [], guidance: "",
};

export interface AudioDecisionsState {
  presets: AudioPreset[];
  /** Whether the preset list failed to load: Hume cannot start a session until it does, and None still can. */
  presetsFailed: boolean;
  /** Undefined until the deployment says whether the agent worker has `HUME_API_KEY`. False when it cannot say. */
  humeAvailable: boolean | undefined;
  model: AudioDecisionModel;
  preset: AudioPreset | undefined;
  /** The fields as the Services tab shows them, saved or not. */
  draft: PresetEdit;
  /** Whether the draft differs from what the next session uses. */
  unsaved: boolean;
  /** Whether the draft differs from the preset's own values. */
  changedFromPreset: boolean;
  /** Why the draft cannot be saved. Empty when it can. */
  error: string;
  /**
   * What the next session is started with: the saved values. Undefined until the deployment is known, and while Hume
   * is chosen without a preset list, as before it loads or when it fails. No session starts while it is undefined.
   */
  choice: AudioDecisionsChoice | undefined;
  selectModel: (model: AudioDecisionModel) => void;
  selectPreset: (id: string) => void;
  /** Change some fields of the draft. */
  editDraft: (fields: Partial<PresetEdit>) => void;
  save: () => void;
  discard: () => void;
  resetToPreset: () => void;
}

/**
 * The Audio Decision Model slot: Hume or none, the preset, and its audio, cut-offs, context, questions, and guidance.
 *
 * Field changes stay in a draft per preset until `save`, which stores them in this browser. Sessions use the saved
 * values, or the preset's own. Hume is the default when the agent worker has `HUME_API_KEY`, and none otherwise.
 * Nothing changes while `locked`.
 */
export function useAudioDecisions(locked: boolean): AudioDecisionsState {
  const { data: presets = NO_PRESETS, isError: presetsFailed } = useAudioPresets();
  const { data: deployment, isError: deploymentFailed } = useDeployment();
  // A deployment that failed to load, or that predates the slot, does not offer Hume, so None keeps Connect usable.
  const humeAvailable = deployment?.audio_decisions?.hume_available
    ?? (deployment?.models || deploymentFailed ? false : undefined);
  const [chosenModel, setChosenModel] = useState<AudioDecisionModel>();
  const [chosenPreset, setChosenPreset] = useState("");
  const [saved, setSaved] = useState<Record<string, PresetEdit>>(() => parseSavedEdits(readLSJson(STORAGE_KEY)));
  const [drafts, setDrafts] = useState<Record<string, PresetEdit>>({});

  const model: AudioDecisionModel = humeAvailable ? (chosenModel ?? "hume") : "none";
  const preset = presets.find((item) => item.id === chosenPreset) ?? presets.find((item) => item.default) ?? presets[0];
  const original = useMemo(() => (preset ? presetEdit(preset) : NO_EDIT), [preset]);
  const current = (preset && saved[preset.id]) || original;
  const draft = (preset && drafts[preset.id]) || current;
  const unsaved = !sameEdit(draft, current);
  const error = questionsError(draft);
  const choice = useMemo(
    // A missing preset list is not a choice of None.
    () => (humeAvailable === undefined || (model === "hume" && !preset)
      ? undefined
      : audioDecisionsChoice(model, preset, current)),
    [humeAvailable, model, preset, current],
  );

  const selectModel = useCallback((next: AudioDecisionModel) => {
    if (!locked) setChosenModel(next);
  }, [locked]);
  const selectPreset = useCallback((id: string) => {
    if (!locked) setChosenPreset(id);
  }, [locked]);
  const setDraft = useCallback((next: PresetEdit) => {
    if (!locked && preset) setDrafts((previous) => ({ ...previous, [preset.id]: next }));
  }, [locked, preset]);
  const editDraft = useCallback((fields: Partial<PresetEdit>) => setDraft({ ...draft, ...fields }), [setDraft, draft]);
  const discard = useCallback(() => {
    if (locked || !preset) return;
    setDrafts((previous) => Object.fromEntries(Object.entries(previous).filter(([id]) => id !== preset.id)));
  }, [locked, preset]);
  const save = useCallback(() => {
    if (locked || !preset || questionsError(draft)) return;
    // The preset's own values are not stored, so a later change to the preset reaches this browser.
    const rest = Object.fromEntries(Object.entries(saved).filter(([id]) => id !== preset.id));
    const next = sameEdit(draft, original) ? rest : { ...rest, [preset.id]: draft };
    setSaved(next);
    writeLSJson(STORAGE_KEY, next);
    discard();
  }, [locked, preset, draft, original, saved, discard]);
  const resetToPreset = useCallback(() => setDraft(original), [setDraft, original]);

  return useMemo(() => ({
    presets, presetsFailed, humeAvailable, model, preset, draft, unsaved, changedFromPreset: !sameEdit(draft, original), error, choice,
    selectModel, selectPreset, editDraft, save, discard, resetToPreset,
  }), [presets, presetsFailed, humeAvailable, model, preset, draft, unsaved, original, error, choice,
       selectModel, selectPreset, editDraft, save, discard, resetToPreset]);
}
