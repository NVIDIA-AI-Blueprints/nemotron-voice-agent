// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { PRIMITIVES } from "./types.ts";
import type {
  AudioDecisionsChoice, AudioPreset, AudioQuestion, HumeQuestion, Model, Primitive, ServiceSettingsSchema,
  ServiceSettingValues,
} from "./types.ts";

// Hume's limits, from its API reference. The agent's server checks the same ones.
export const MAX_AUDIO_QUESTIONS = 20;
export const MAX_CONTEXT_CHARS = 1000;
/** The agent's limit, not Hume's: the guidance goes into the LLM's prompt. */
export const MAX_GUIDANCE_CHARS = 2000;
const MAX_INSTRUCTIONS_CHARS = 500;
const CHOICE_OPTIONS = [2, 20] as const;
const SCORE_LEVELS = [2, 10] as const;
export const MAX_CHOICE_OPTIONS = CHOICE_OPTIONS[1];
export const MAX_SCORE_LEVELS = SCORE_LEVELS[1];
const MAX_OPTION_NAME_CHARS = 50;
const MAX_OPTION_DESCRIPTION_CHARS = 100;
const MAX_LEVEL_CHARS = 150;
// The agent's limits: Hume takes 1 second to 5 minutes of audio per request.
const CLIP_SECONDS = [1, 300] as const;
/** What the clip length starts at when the user switches a whole-turn preset to the end of each turn. */
const DEFAULT_CLIP_SECONDS = 5;
/** Stricter than Hume, which takes any ID: the ID labels the answer in the LLM's tag. */
const QUESTION_ID = /^[a-z][a-z0-9_]{0,39}$/;

export type AudioDecisionModel = AudioDecisionsChoice["model"];

/** A question ID as typed, in the form the IDs take: lowercase, with `_` for spaces and hyphens. */
export function questionId(typed: string): string {
  return typed.toLowerCase().replace(/[\s-]/g, "_");
}

/** A new question of a type, with two empty options and levels ready for a choice or a score. */
export function blankQuestion(type: Primitive = "noul"): AudioQuestion {
  return {
    id: "", type, instructions: "",
    options: [{ name: "", description: "" }, { name: "", description: "" }],
    levels: ["", ""],
  };
}

/** The preset's questions as editable rows. */
export function presetQuestions(preset: AudioPreset): AudioQuestion[] {
  return Object.entries(preset.questions).map(([id, question]) => {
    const row = { ...blankQuestion(question.type), id, instructions: question.instructions };
    if (question.type === "choice") {
      row.options = question.criteria.map(({ name, description }) => ({ name, description: description ?? "" }));
    }
    if (question.type === "score") row.levels = [...question.criteria];
    return row;
  });
}

function textError(value: string, limit: number, what: string): string {
  if (!value.trim()) return `${what} is empty.`;
  return value.trim().length <= limit ? "" : `${what} is over ${limit} characters.`;
}

function countError(count: number, [low, high]: readonly [number, number], what: string): string {
  return count >= low && count <= high ? "" : `${what} must number ${low} to ${high}.`;
}

function distinctError(values: string[], what: string): string {
  return new Set(values.map((value) => value.trim())).size === values.length ? "" : `${what} must be distinct.`;
}

function questionError(question: AudioQuestion): string {
  const { id, type, instructions, options, levels } = question;
  const error = textError(instructions, MAX_INSTRUCTIONS_CHARS, `In "${id}", the question`);
  if (error || type === "noul") return error;
  if (type === "choice") {
    return countError(options.length, CHOICE_OPTIONS, `In "${id}", the options`)
      || options.map(({ name, description }) =>
        textError(name, MAX_OPTION_NAME_CHARS, `In "${id}", an option name`)
        || (description.trim() ? textError(description, MAX_OPTION_DESCRIPTION_CHARS, `In "${id}", an option description`) : ""),
      ).find(Boolean)
      || distinctError(options.map(({ name }) => name), `In "${id}", the option names`);
  }
  return countError(levels.length, SCORE_LEVELS, `In "${id}", the levels`)
    || levels.map((level) => textError(level, MAX_LEVEL_CHARS, `In "${id}", a level`)).find(Boolean)
    || distinctError(levels, `In "${id}", the levels`);
}

/** The part of a preset that the Services tab edits. Numbers stay as typed until they are sent. */
export interface PresetEdit {
  /** Whether Hume hears the whole turn, or only its last `clipSeconds`, which is kept while the whole turn is chosen. */
  wholeTurn: boolean;
  clipSeconds: string;
  /** The percentage of listeners saying yes at which a noul answer reaches the LLM. */
  thresholdPercent: string;
  /** The percentage of agreement among listeners, Hume's confidence, at which a choice or score answer reaches the LLM. */
  agreementPercent: string;
  context: string;
  questions: AudioQuestion[];
  guidance: string;
}

/** The preset as the Services tab first shows it. */
export function presetEdit(preset: AudioPreset): PresetEdit {
  return {
    wholeTurn: preset.clip_seconds === null,
    clipSeconds: String(preset.clip_seconds ?? DEFAULT_CLIP_SECONDS),
    thresholdPercent: String(Math.round(preset.threshold * 100)),
    agreementPercent: String(Math.round(preset.agreement * 100)),
    context: preset.context,
    questions: presetQuestions(preset),
    guidance: preset.guidance,
  };
}

/** The edit's numbers, in the controls that the service parameters use. */
const AUDIO_SETTINGS: ServiceSettingsSchema = {
  end_of_turn: { label: "Only the end of each turn", type: "bool" },
  clip_seconds: {
    label: "Seconds heard", type: "int", min: CLIP_SECONDS[0], max: CLIP_SECONDS[1], requires: "end_of_turn",
  },
  threshold: { label: "Yes/no threshold, %", type: "int", min: 0, max: 100 },
  agreement: { label: "Choice and score agreement, %", type: "int", min: 0, max: 100 },
};

/** Which cut-offs the questions use: the yes/no threshold for noul, and the agreement for choice and score. */
function cutOffs(questions: AudioQuestion[]): { threshold: boolean; agreement: boolean } {
  return {
    threshold: questions.some(({ type }) => type === "noul"),
    agreement: questions.some(({ type }) => type !== "noul"),
  };
}

/** The controls for the edit's questions: a cut-off shows only while a question uses it. */
export function audioSettings(questions: AudioQuestion[]): ServiceSettingsSchema {
  const used = cutOffs(questions);
  const { threshold, agreement, ...rest } = AUDIO_SETTINGS;
  return { ...rest, ...(used.threshold && { threshold }), ...(used.agreement && { agreement }) };
}

const typed = (value: string): number | undefined => (value.trim() ? Number(value) : undefined);

/** The edit's values for `audioSettings`. An empty number shows as unset. */
export function audioSettingValues(
  { wholeTurn, clipSeconds, thresholdPercent, agreementPercent }: PresetEdit,
): ServiceSettingValues {
  return {
    end_of_turn: !wholeTurn,
    clip_seconds: typed(clipSeconds),
    threshold: typed(thresholdPercent),
    agreement: typed(agreementPercent),
  };
}

const FIELDS: Record<string, "clipSeconds" | "thresholdPercent" | "agreementPercent"> = {
  clip_seconds: "clipSeconds", threshold: "thresholdPercent", agreement: "agreementPercent",
};

/** The fields of the edit that a change to one of `audioSettings` sets. */
export function audioSettingChange(name: string, value: unknown): Partial<PresetEdit> {
  if (name === "end_of_turn") return { wholeTurn: !value };
  return { [FIELDS[name]]: typeof value === "number" ? String(value) : "" };
}

function numberError(value: string, [low, high]: readonly [number, number], what: string): string {
  const number = Number(value);
  return value.trim() && number >= low && number <= high ? "" : `${what} must be ${low} to ${high}.`;
}

/** Return why the edit cannot be sent, or an empty string when it can. */
export function questionsError(
  { wholeTurn, clipSeconds, thresholdPercent, agreementPercent, context, questions, guidance }: PresetEdit,
): string {
  const used = cutOffs(questions);
  const numbers = (wholeTurn ? "" : numberError(clipSeconds, CLIP_SECONDS, "The seconds Hume hears"))
    || (used.threshold ? numberError(thresholdPercent, [0, 100], "The yes/no threshold") : "")
    || (used.agreement ? numberError(agreementPercent, [0, 100], "The choice and score agreement") : "");
  if (numbers) return numbers;
  if (context.trim().length > MAX_CONTEXT_CHARS) return `The context must be at most ${MAX_CONTEXT_CHARS} characters.`;
  if (guidance.trim().length > MAX_GUIDANCE_CHARS) return `The guidance must be at most ${MAX_GUIDANCE_CHARS} characters.`;
  if (questions.length === 0) return "Add at least one question.";
  if (questions.length > MAX_AUDIO_QUESTIONS) return `Hume answers at most ${MAX_AUDIO_QUESTIONS} questions.`;
  const ids = new Set<string>();
  for (const question of questions) {
    if (!QUESTION_ID.test(question.id)) {
      return `"${question.id}" must start with a lowercase letter and use only a-z, 0-9 and _, up to 40 characters.`;
    }
    if (ids.has(question.id)) return `"${question.id}" is used twice.`;
    ids.add(question.id);
    const error = questionError(question);
    if (error) return error;
  }
  return "";
}

/** Return the question in Hume's format, trimmed. */
export function toHumeQuestion({ type, instructions, options, levels }: AudioQuestion): HumeQuestion {
  const base = { instructions: instructions.trim() };
  if (type === "choice") {
    return {
      ...base, type,
      criteria: options.map(({ name, description }) =>
        (description.trim() ? { name: name.trim(), description: description.trim() } : { name: name.trim() })),
    };
  }
  if (type === "score") return { ...base, type, criteria: levels.map((level) => level.trim()) };
  return { ...base, type };
}

/** Build what the agent receives for the slot. */
export function audioDecisionsChoice(
  model: AudioDecisionModel,
  preset: AudioPreset | undefined,
  { wholeTurn, clipSeconds, thresholdPercent, agreementPercent, context, questions, guidance }: PresetEdit,
): AudioDecisionsChoice {
  if (model === "none" || !preset) return { model: "none" };
  // A cut-off that no question uses is hidden and may hold anything, so the preset's own is sent.
  const used = cutOffs(questions);
  return {
    model: "hume",
    preset: preset.id,
    clip_seconds: wholeTurn ? null : Number(clipSeconds),
    threshold: used.threshold ? Number(thresholdPercent) / 100 : preset.threshold,
    agreement: used.agreement ? Number(agreementPercent) / 100 : preset.agreement,
    context: context.trim(),
    questions: Object.fromEntries(questions.map((question) => [question.id, toHumeQuestion(question)])),
    guidance: guidance.trim(),
  };
}

/** The slot's row of the pipeline panel, as the agent reports it for a session. */
export const AUDIO_DECISION_MODEL_KIND = "Audio Decision Model";

/** The row that the pipeline panel shows for the slot before a session: the Services tab's choice. */
export function audioDecisionModelRow(model: AudioDecisionModel, preset: AudioPreset | undefined): Model {
  if (model === "none") return { kind: AUDIO_DECISION_MODEL_KIND, name: "None", runs: "" };
  // Hume without a preset list yet: still Hume, and the preset is not known.
  return { kind: AUDIO_DECISION_MODEL_KIND, name: "Hume", runs: "Hume API", id: preset ? `${preset.name} preset` : null };
}

/** Whether two edits hold the same values. */
export function sameEdit(a: PresetEdit, b: PresetEdit): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

const isString = (value: unknown): value is string => typeof value === "string";
const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null;

function isQuestion(value: unknown): value is AudioQuestion {
  return isRecord(value) && isString(value.id) && isString(value.instructions)
    && PRIMITIVES.includes(value.type as Primitive)
    && Array.isArray(value.options)
    && value.options.every((option) => isRecord(option) && isString(option.name) && isString(option.description))
    && Array.isArray(value.levels) && value.levels.every(isString);
}

/** The saved edits from browser storage, keyed by preset. An entry that is malformed or not sendable is dropped. */
export function parseSavedEdits(raw: unknown): Record<string, PresetEdit> {
  if (!isRecord(raw)) return {};
  return Object.fromEntries(Object.entries(raw).flatMap(([presetId, value]) => {
    if (!isRecord(value) || !isString(value.context) || !isString(value.guidance)) return [];
    if (typeof value.wholeTurn !== "boolean" || !isString(value.clipSeconds)) return [];
    if (!isString(value.thresholdPercent) || !isString(value.agreementPercent)) return [];
    if (!Array.isArray(value.questions) || !value.questions.every(isQuestion)) return [];
    const edit: PresetEdit = {
      wholeTurn: value.wholeTurn,
      clipSeconds: value.clipSeconds,
      thresholdPercent: value.thresholdPercent,
      agreementPercent: value.agreementPercent,
      context: value.context,
      questions: value.questions,
      guidance: value.guidance,
    };
    return questionsError(edit) ? [] : [[presetId, edit]];
  }));
}
