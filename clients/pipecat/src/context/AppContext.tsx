// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import {
  useState,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  type ReactNode,
} from "react";
import { useDeployment, useDefaultLLMs, useDefaultPrompts, useDefaultASR, useDefaultTTS, useDefaultAudioDecisions, useDefaultTools, usePromptLayout, type DeploymentOption, type LLMService, type Prompt, type PromptLayoutGroup, type ServiceSettingValues, type SimpleService, type Tool, type TransportOption, type TransportType } from "../api";
import { isRecord, isSelectablePrompt, readLSArray, writeLSJson } from "../utils";
import { AppContext } from "./app-context";

const ASR_STORAGE = "nvidia-voice-agent-asr-custom";
const TTS_STORAGE = "nvidia-voice-agent-tts-custom";
const AUDIO_DECISIONS_STORAGE = "nvidia-voice-agent-audio-decisions-custom";
const LLM_STORAGE = "nvidia-voice-agent-llm-custom";
const PROMPT_STORAGE = "nvidia-voice-agent-prompts-custom";
const PROMPT_OVERRIDE_STORAGE = "nvidia-voice-agent-prompt-overrides";
const EMPTY_PROMPT_LAYOUT: PromptLayoutGroup[] = [];

type PromptOverride = { example: string; key: string; content: string };

function readPromptOverrides(): PromptOverride[] {
  return readLSArray<unknown>(PROMPT_OVERRIDE_STORAGE, []).filter((entry): entry is PromptOverride =>
    isRecord(entry) && typeof entry.example === "string" && typeof entry.key === "string" &&
    typeof entry.content === "string" && Boolean(entry.content.trim()),
  );
}

/** Fallback session language when an example declares none. */
export const DEFAULT_SESSION_LANGUAGE = "en-US";

type ManagedService = {
  id: string;
  builtIn: boolean;
};

function readCustomServices<T extends ManagedService>(key: string): T[] {
  return readLSArray<T>(key, []).map((service) => ({ ...service, builtIn: false }));
}

function getEffectiveSelectedId<T extends ManagedService>(
  selectedId: string,
  items: T[],
  loading: boolean,
  preferredBuiltInId = "",
): string {
  // User's explicit selection (built-in or custom) always wins.
  if (selectedId && items.some((item) => item.id === selectedId)) return selectedId;
  if (loading) return "";
  // Otherwise prefer the registry's declared default for this slot.
  if (preferredBuiltInId && items.some((item) => item.id === preferredBuiltInId)) return preferredBuiltInId;
  return items.find((item) => item.builtIn)?.id || items[0]?.id || "";
}

function getEffectivePromptKey(
  selectedKey: string,
  prompts: Prompt[],
  loading: boolean,
  preferredBuiltInKey = "",
): string {
  const selectablePrompts = prompts.filter(isSelectablePrompt);
  if (selectedKey && selectablePrompts.some((prompt) => prompt.key === selectedKey)) return selectedKey;
  if (loading) return "";
  if (preferredBuiltInKey && selectablePrompts.some((prompt) => prompt.key === preferredBuiltInKey)) {
    return preferredBuiltInKey;
  }
  return selectablePrompts.find((prompt) => prompt.default)?.key || selectablePrompts[0]?.key || "";
}

function getDefaultServiceId(selectedExample: DeploymentOption | undefined, slot: string): string {
  const entry = selectedExample?.defaults?.[slot]?.[0];
  return entry && "id" in entry && typeof entry.id === "string" ? entry.id : "";
}

function getDefaultPromptKey(selectedExample: DeploymentOption | undefined): string {
  const entry = selectedExample?.defaults?.prompt?.[0];
  return entry && "key" in entry && typeof entry.key === "string" ? entry.key : "";
}

type ManagedServiceCatalogOptions<T extends ManagedService> = {
  defaultItems: T[];
  loading: boolean;
  customStorageKey: string;
  preferredBuiltInId?: string;
};

function useManagedServiceCatalog<T extends ManagedService>({
  defaultItems,
  loading,
  customStorageKey,
  preferredBuiltInId = "",
}: ManagedServiceCatalogOptions<T>) {
  const [customItems, setCustomItems] = useState<T[]>(() => readCustomServices<T>(customStorageKey));
  const [selectedId, setSelectedId] = useState("");

  const items = useMemo(() => [...defaultItems, ...customItems], [defaultItems, customItems]);

  const effectiveSelectedId = useMemo(
    () => getEffectiveSelectedId(selectedId, items, loading, preferredBuiltInId),
    [selectedId, items, loading, preferredBuiltInId],
  );

  const persistCustom = useCallback((next: T[]) => {
    setCustomItems(next);
    writeLSJson(customStorageKey, next);
  }, [customStorageKey]);

  const removeCustom = useCallback((id: string) => {
    persistCustom(customItems.filter((item) => item.id !== id));
    if (effectiveSelectedId === id) {
      setSelectedId("");
    }
  }, [customItems, effectiveSelectedId, persistCustom]);

  const selected = useMemo(
    () => items.find((item) => item.id === effectiveSelectedId),
    [items, effectiveSelectedId],
  );

  return {
    customItems,
    items,
    selected,
    selectedId: effectiveSelectedId,
    select: setSelectedId,
    persistCustom,
    removeCustom,
  };
}

export interface AppState {
  /** Currently selected example (server-provided). Undefined until /api/deployment resolves. */
  selectedExample: DeploymentOption | undefined;
  /** Switch to an option by its registry ``key`` (the example id). */
  selectExample: (key: string) => void;
  /** Full list of examples available on this deployment. */
  deploymentOptions: DeploymentOption[];

  /** When false, the server pinned a single bot — clients must not let the user switch examples. */
  deploymentSelectable: boolean;

  availableTransports: TransportOption[];
  selectedTransport: TransportType;
  setTransport: (t: TransportType) => void;
  currentSessionId: string;
  setCurrentSessionId: (id: string) => void;

  llms: LLMService[];
  llmsLoading: boolean;
  selectedLLMId: string;
  selectLLM: (id: string) => void;
  addLLM: (name: string, modelId: string, baseUrl: string, systemPrompt: string, extraParams: string) => LLMService;
  updateLLM: (id: string, updates: Partial<Omit<LLMService, "id" | "builtIn">>) => void;
  removeLLM: (id: string) => void;
  selectedLLM: LLMService | undefined;
  serviceSettings: Record<string, ServiceSettingValues>;
  setServiceSetting: (settingsKey: string, name: string, value: unknown) => void;
  streamingInput: Record<string, boolean>;
  setStreamingInput: (settingsKey: string, enabled: boolean) => void;

  asrServices: SimpleService[];
  asrLoading: boolean;
  selectedASRId: string;
  selectASR: (id: string) => void;
  addASR: (name: string, server: string, model?: string) => SimpleService;
  updateASR: (id: string, updates: Partial<Omit<SimpleService, "id" | "builtIn">>) => void;
  removeASR: (id: string) => void;
  selectedASR: SimpleService | undefined;

  ttsServices: SimpleService[];
  ttsLoading: boolean;
  selectedTTSId: string;
  selectTTS: (id: string) => void;
  addTTS: (name: string, server: string, voiceId?: string) => SimpleService;
  updateTTS: (id: string, updates: Partial<Omit<SimpleService, "id" | "builtIn">>) => void;
  removeTTS: (id: string) => void;
  selectedTTS: SimpleService | undefined;

  audioDecisionServices: SimpleService[];
  audioDecisionsLoading: boolean;
  selectedAudioDecisionId: string;
  selectAudioDecision: (id: string) => void;
  addAudioDecision: (name: string, server: string, backend?: string) => SimpleService;
  updateAudioDecision: (id: string, updates: Partial<Omit<SimpleService, "id" | "builtIn">>) => void;
  removeAudioDecision: (id: string) => void;
  selectedAudioDecision: SimpleService | undefined;

  selectedVoiceId: string;
  setSelectedVoiceId: (id: string) => void;

  /** The language the whole session is locked to when session language selection is enabled. */
  selectedSessionLanguage: string;
  setSelectedSessionLanguage: (code: string) => void;

  /** Settings for speaker labels, applied when the next ASR stream opens. */
  speakerDiarizationEnabled: boolean;
  setSpeakerDiarizationEnabled: (enabled: boolean) => void;

  /** Whether the audio decision model decides when the user's turn ends, applied when the next session starts. */
  audioTurnDetectionEnabled: boolean;
  setAudioTurnDetectionEnabled: (enabled: boolean) => void;
  /** Seconds of silence after the model says the turn goes on that end it anyway, or ``off``. Undefined uses catalog default. */
  audioTurnFallbackSecs: string | undefined;
  setAudioTurnFallbackSecs: (secs: string) => void;
  /** The model's probability from which the user's turn ends. Undefined uses catalog default. */
  audioTurnThreshold: string | undefined;
  setAudioTurnThreshold: (threshold: string) => void;

  prompts: Prompt[];
  promptsLoading: boolean;
  promptLayout: PromptLayoutGroup[];
  promptOverrides: ReadonlyMap<string, string>;
  promptEditsStatus: "ready" | "loading" | "unavailable";
  setPromptOverride: (key: string, content: string | null) => void;
  selectedPromptKey: string;
  selectPrompt: (key: string) => void;
  addPrompt: (key: string, description: string, content: string) => string | null;
  updatePrompt: (key: string, description: string, content: string) => void;
  removePrompt: (key: string) => void;
  selectedPrompt: Prompt | undefined;

  tools: Tool[];
  toolsLoading: boolean;
}

export function AppProvider({ children }: Readonly<{ children: ReactNode }>) {
  const { data: deployment } = useDeployment();
  const deploymentSelectable = deployment ? deployment.selectable : true;
  const deploymentOptions = useMemo(() => deployment?.options ?? [], [deployment]);

  // --- Selected example state (one source of truth, driven by /api/deployment) ---
  const [selectedKey, selectExample] = useState("");

  const selectedExample = useMemo<DeploymentOption | undefined>(() => {
    if (!deployment) return undefined;
    if (!deployment.selectable) return deployment.active;
    return (
      deployment.options.find((option) => option.key === selectedKey)
      ?? deployment.options[0]
    );
  }, [deployment, selectedKey]);

  // --- Transport state ---
  const availableTransports = useMemo<TransportOption[]>(() => {
    return deployment?.transports ?? [];
  }, [deployment]);

  const [selectedTransport, setTransport] = useState<TransportType>("webrtc");

  const effectiveTransport = useMemo<TransportType>(() => {
    if (availableTransports.some((transport) => transport.id === selectedTransport)) return selectedTransport;
    return availableTransports[0]?.id ?? selectedTransport;
  }, [selectedTransport, availableTransports]);

  const [currentSessionId, setCurrentSessionId] = useState("");

  // --- LLM state ---
  const serviceCatalogKey = selectedExample?.key ?? "";

  const { data: defaultLLMs = [], isLoading: llmsLoading } = useDefaultLLMs(serviceCatalogKey);
  const {
    customItems: customLLMs,
    items: llms,
    selectedId: effectiveSelectedLLMId,
    select: selectLLM,
    persistCustom: persistLLMs,
    removeCustom: removeLLM,
    selected: selectedLLM,
  } = useManagedServiceCatalog<LLMService>({
    defaultItems: defaultLLMs,
    loading: llmsLoading,
    customStorageKey: LLM_STORAGE,
    preferredBuiltInId: getDefaultServiceId(selectedExample, "llm"),
  });

  const addLLM = useCallback((name: string, modelId: string, baseUrl: string, systemPrompt: string, extraParams: string) => {
    const svc: LLMService = { id: `custom-${crypto.randomUUID()}`, name, modelId, baseUrl, systemPrompt, extraParams, builtIn: false };
    persistLLMs([...customLLMs, svc]);
    return svc;
  }, [customLLMs, persistLLMs]);

  const updateLLM = useCallback((id: string, updates: Partial<Omit<LLMService, "id" | "builtIn">>) => {
    persistLLMs(customLLMs.map((s) => (s.id === id ? { ...s, ...updates } : s)));
  }, [customLLMs, persistLLMs]);

  const [settingsByExample, setSettingsByExample] = useState<Record<string, Record<string, ServiceSettingValues>>>({});
  const serviceSettings = useMemo(() => settingsByExample[serviceCatalogKey] ?? {}, [settingsByExample, serviceCatalogKey]);
  const setServiceSetting = useCallback((settingsKey: string, name: string, value: unknown) => {
    setSettingsByExample((prev) => {
      const exampleSettings = prev[serviceCatalogKey] ?? {};
      const next = { ...exampleSettings[settingsKey] };
      if (value === undefined) delete next[name];
      else next[name] = value;
      return { ...prev, [serviceCatalogKey]: { ...exampleSettings, [settingsKey]: next } };
    });
  }, [serviceCatalogKey]);

  const [streamingByExample, setStreamingByExample] = useState<Record<string, Record<string, boolean>>>({});
  const streamingInput = useMemo(() => streamingByExample[serviceCatalogKey] ?? {}, [streamingByExample, serviceCatalogKey]);
  const setStreamingInput = useCallback((settingsKey: string, enabled: boolean) => {
    setStreamingByExample((prev) => ({
      ...prev,
      [serviceCatalogKey]: { ...prev[serviceCatalogKey], [settingsKey]: enabled },
    }));
  }, [serviceCatalogKey]);

  // --- ASR state ---
  const { data: defaultASR = [], isLoading: asrLoading } = useDefaultASR(serviceCatalogKey);
  const {
    customItems: customASR,
    items: asrServices,
    selectedId: effectiveSelectedASRId,
    select: selectASR,
    persistCustom: persistASR,
    removeCustom: removeASR,
    selected: selectedASR,
  } = useManagedServiceCatalog<SimpleService>({
    defaultItems: defaultASR,
    loading: asrLoading,
    customStorageKey: ASR_STORAGE,
    preferredBuiltInId: getDefaultServiceId(selectedExample, "asr"),
  });

  const addASR = useCallback((name: string, server: string, model?: string) => {
    const svc: SimpleService = { id: `custom-asr-${crypto.randomUUID()}`, name, server, model, builtIn: false };
    persistASR([...customASR, svc]);
    return svc;
  }, [customASR, persistASR]);

  const updateASR = useCallback((id: string, updates: Partial<Omit<SimpleService, "id" | "builtIn">>) => {
    persistASR(customASR.map((s) => (s.id === id ? { ...s, ...updates } : s)));
  }, [customASR, persistASR]);

  const [selectedVoiceId, setSelectedVoiceId] = useState("");

  const [selectedSessionLanguage, setSelectedSessionLanguage] = useState(DEFAULT_SESSION_LANGUAGE);
  const defaultSessionLanguageExampleKey = useRef("");
  const selectedExampleDefaultSessionLanguage = selectedExample?.default_session_language ?? DEFAULT_SESSION_LANGUAGE;

  useEffect(() => {
    const selectedExampleKey = selectedExample?.key ?? "";
    if (!selectedExampleKey || defaultSessionLanguageExampleKey.current === selectedExampleKey) return;
    defaultSessionLanguageExampleKey.current = selectedExampleKey;
    setSelectedSessionLanguage(selectedExampleDefaultSessionLanguage || DEFAULT_SESSION_LANGUAGE);
    setSelectedVoiceId("");
  }, [selectedExample?.key, selectedExampleDefaultSessionLanguage]);

  const [speakerDiarizationEnabled, setSpeakerDiarizationEnabled] = useState(false);
  const [audioTurnOverride, setAudioTurnDetectionEnabled] = useState<boolean>();
  const [audioTurnFallbackSecs, setAudioTurnFallbackSecs] = useState<string>();
  const [audioTurnThreshold, setAudioTurnThreshold] = useState<string>();

  // --- Audio Decision Services state ---
  const { data: defaultAudioDecisions = [], isLoading: audioDecisionsLoading } = useDefaultAudioDecisions(serviceCatalogKey);
  const {
    customItems: customAudioDecisions,
    items: audioDecisionServices,
    selectedId: effectiveSelectedAudioDecisionId,
    select: selectAudioDecision,
    persistCustom: persistAudioDecisions,
    removeCustom: removeAudioDecision,
    selected: selectedAudioDecision,
  } = useManagedServiceCatalog<SimpleService>({
    defaultItems: defaultAudioDecisions,
    loading: audioDecisionsLoading,
    customStorageKey: AUDIO_DECISIONS_STORAGE,
    preferredBuiltInId: getDefaultServiceId(selectedExample, "audio-decisions"),
  });
  const audioTurnDetectionEnabled = selectedExample?.capabilities?.includes("audio_turns") === true
    && !!selectedAudioDecision
    && (!selectedAudioDecision.builtIn || selectedAudioDecision.status === "ready")
    && (audioTurnOverride ?? selectedAudioDecision.builtIn);

  const addAudioDecision = useCallback((name: string, server: string, backend?: string) => {
    const svc: SimpleService = {
      id: `custom-audio-decisions-${crypto.randomUUID()}`,
      name,
      server,
      backend: backend || undefined,
      builtIn: false,
    };
    persistAudioDecisions([...customAudioDecisions, svc]);
    return svc;
  }, [customAudioDecisions, persistAudioDecisions]);

  const updateAudioDecision = useCallback((id: string, updates: Partial<Omit<SimpleService, "id" | "builtIn">>) => {
    persistAudioDecisions(customAudioDecisions.map((s) => (s.id === id ? { ...s, ...updates } : s)));
  }, [customAudioDecisions, persistAudioDecisions]);

  // --- TTS state ---
  const { data: defaultTTS = [], isLoading: ttsLoading } = useDefaultTTS(serviceCatalogKey);
  const {
    customItems: customTTS,
    items: ttsServices,
    selectedId: effectiveSelectedTTSId,
    select: selectTTSBase,
    persistCustom: persistTTS,
    removeCustom: removeTTS,
    selected: selectedTTS,
  } = useManagedServiceCatalog<SimpleService>({
    defaultItems: defaultTTS,
    loading: ttsLoading,
    customStorageKey: TTS_STORAGE,
    preferredBuiltInId: getDefaultServiceId(selectedExample, "tts"),
  });

  const selectTTS = useCallback((id: string) => {
    selectTTSBase(id);
    setSelectedVoiceId("");
  }, [selectTTSBase]);

  const addTTS = useCallback((name: string, server: string, voiceId?: string) => {
    const svc: SimpleService = { id: `custom-tts-${crypto.randomUUID()}`, name, server, voiceId, builtIn: false };
    persistTTS([...customTTS, svc]);
    return svc;
  }, [customTTS, persistTTS]);

  const updateTTS = useCallback((id: string, updates: Partial<Omit<SimpleService, "id" | "builtIn">>) => {
    persistTTS(customTTS.map((s) => (s.id === id ? { ...s, ...updates } : s)));
  }, [customTTS, persistTTS]);

  // --- Prompt state ---
  const { data: defaultPrompts = [], isLoading: promptsLoading, isError: promptsUnavailable } = useDefaultPrompts(
    serviceCatalogKey,
    effectiveSelectedASRId,
  );
  const { data: promptLayout = EMPTY_PROMPT_LAYOUT, isPending: layoutLoading, isError: layoutUnavailable } =
    usePromptLayout(serviceCatalogKey, effectiveSelectedLLMId);
  const [customPrompts, setCustomPrompts] = useState<Prompt[]>(() => readLSArray<Prompt>(PROMPT_STORAGE, []).map((p) => ({ ...p, builtIn: false })));
  const [savedPromptOverrides, setSavedPromptOverrides] = useState(readPromptOverrides);
  const [selectedPromptKey, setSelectedPromptKey] = useState("");

  let promptEditsStatus: AppState["promptEditsStatus"] = "ready";
  if (savedPromptOverrides.some(({ example }) => example === serviceCatalogKey)) {
    if (promptsLoading || llmsLoading || layoutLoading) promptEditsStatus = "loading";
    else if (promptsUnavailable || layoutUnavailable) promptEditsStatus = "unavailable";
  }

  const prompts = useMemo(() => [...defaultPrompts, ...customPrompts], [defaultPrompts, customPrompts]);

  const effectiveSelectedPromptKey = useMemo(
    () => getEffectivePromptKey(selectedPromptKey, prompts, promptsLoading, getDefaultPromptKey(selectedExample)),
    [selectedPromptKey, prompts, promptsLoading, selectedExample],
  );

  const persistPrompts = useCallback((next: Prompt[]) => {
    setCustomPrompts(next);
    writeLSJson(PROMPT_STORAGE, next);
  }, []);

  const addPrompt = useCallback((key: string, description: string, content: string): string | null => {
    const slug = key.trim().toLowerCase().replaceAll(/\s+/g, "_");
    if (prompts.some((p) => p.key === slug)) return `Prompt '${slug}' already exists`;
    persistPrompts([...customPrompts, { key: slug, description, content, builtIn: false }]);
    return null;
  }, [prompts, customPrompts, persistPrompts]);

  const updatePrompt = useCallback((key: string, description: string, content: string) => {
    persistPrompts(customPrompts.map((p) => (p.key === key ? { ...p, description, content } : p)));
  }, [customPrompts, persistPrompts]);

  const removePrompt = useCallback((key: string) => {
    persistPrompts(customPrompts.filter((p) => p.key !== key));
    if (effectiveSelectedPromptKey === key) setSelectedPromptKey("");
  }, [customPrompts, persistPrompts, effectiveSelectedPromptKey]);

  const selectedPrompt = useMemo(
    () => prompts.find((p) => p.key === effectiveSelectedPromptKey && isSelectablePrompt(p)),
    [prompts, effectiveSelectedPromptKey],
  );

  const editablePromptKeys = useMemo(() => {
    const builtInKeys = new Set(prompts.filter((prompt) => prompt.builtIn).map((prompt) => prompt.key));
    const editable = new Set<string>();
    for (const { parts } of promptLayout) {
      for (const part of parts) {
        const key = part.active ? selectedPrompt?.key : part.key;
        if (part.editable && key && builtInKeys.has(key)) editable.add(key);
      }
    }
    return editable;
  }, [promptLayout, prompts, selectedPrompt]);

  const promptOverrides = useMemo(() => new Map(
    savedPromptOverrides
      .filter(({ example, key }) => example === serviceCatalogKey && editablePromptKeys.has(key))
      .map(({ key, content }) => [key, content]),
  ), [savedPromptOverrides, serviceCatalogKey, editablePromptKeys]);

  const setPromptOverride = useCallback((key: string, content: string | null) => {
    if (!editablePromptKeys.has(key)) return;
    setSavedPromptOverrides((previous) => {
      const next = previous.filter((entry) => entry.example !== serviceCatalogKey || entry.key !== key);
      if (content?.trim()) next.push({ example: serviceCatalogKey, key, content });
      return next;
    });
  }, [editablePromptKeys, serviceCatalogKey]);

  useEffect(() => writeLSJson(PROMPT_OVERRIDE_STORAGE, savedPromptOverrides), [savedPromptOverrides]);

  // --- Tools (read-only catalog for the active example) ---
  const { data: tools = [], isLoading: toolsLoading } = useDefaultTools(serviceCatalogKey);

  const value = useMemo<AppState>(() => ({
    selectedExample, selectExample, deploymentOptions,
    deploymentSelectable,
    availableTransports,
    selectedTransport: effectiveTransport, setTransport,
    currentSessionId, setCurrentSessionId,
    llms, llmsLoading, selectedLLMId: effectiveSelectedLLMId, selectLLM, addLLM, updateLLM, removeLLM, selectedLLM,
    serviceSettings, setServiceSetting, streamingInput, setStreamingInput,
    asrServices, asrLoading, selectedASRId: effectiveSelectedASRId, selectASR, addASR, updateASR, removeASR, selectedASR,
    ttsServices, ttsLoading, selectedTTSId: effectiveSelectedTTSId, selectTTS, addTTS, updateTTS, removeTTS, selectedTTS,
    audioDecisionServices, audioDecisionsLoading, selectedAudioDecisionId: effectiveSelectedAudioDecisionId,
    selectAudioDecision, addAudioDecision, updateAudioDecision, removeAudioDecision, selectedAudioDecision,
    selectedVoiceId, setSelectedVoiceId,
    speakerDiarizationEnabled, setSpeakerDiarizationEnabled,
    audioTurnDetectionEnabled, setAudioTurnDetectionEnabled, audioTurnFallbackSecs, setAudioTurnFallbackSecs,
    audioTurnThreshold, setAudioTurnThreshold,
    selectedSessionLanguage, setSelectedSessionLanguage,
    prompts, promptsLoading, promptLayout, promptOverrides, promptEditsStatus, setPromptOverride,
    selectedPromptKey: effectiveSelectedPromptKey, selectPrompt: setSelectedPromptKey, addPrompt, updatePrompt, removePrompt, selectedPrompt,
    tools, toolsLoading,
  }), [selectedExample, selectExample, deploymentOptions, deploymentSelectable, availableTransports, effectiveTransport, setTransport, currentSessionId,
       llms, llmsLoading, effectiveSelectedLLMId, selectLLM, addLLM, updateLLM, removeLLM, selectedLLM,
       serviceSettings, setServiceSetting, streamingInput, setStreamingInput,
       asrServices, asrLoading, effectiveSelectedASRId, selectASR, addASR, updateASR, removeASR, selectedASR,
       ttsServices, ttsLoading, effectiveSelectedTTSId, selectTTS, addTTS, updateTTS, removeTTS, selectedTTS,
       audioDecisionServices, audioDecisionsLoading, effectiveSelectedAudioDecisionId,
       selectAudioDecision, addAudioDecision, updateAudioDecision, removeAudioDecision, selectedAudioDecision,
       speakerDiarizationEnabled, setSpeakerDiarizationEnabled,
       audioTurnDetectionEnabled, setAudioTurnDetectionEnabled, audioTurnFallbackSecs, setAudioTurnFallbackSecs,
       audioTurnThreshold, setAudioTurnThreshold,
       selectedVoiceId, selectedSessionLanguage, setSelectedSessionLanguage,
       prompts, promptsLoading, promptLayout, promptOverrides, promptEditsStatus, setPromptOverride,
       effectiveSelectedPromptKey, addPrompt, updatePrompt, removePrompt, selectedPrompt,
       tools, toolsLoading]);

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}
