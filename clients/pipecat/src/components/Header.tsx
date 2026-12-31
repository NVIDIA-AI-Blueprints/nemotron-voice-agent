// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useLayoutEffect, useRef, useState } from "react";
import { usePipecatClient } from "@pipecat-ai/client-react";
import { useConnectionState } from "../hooks/useConnectionState";
import { useApp } from "../context/useApp";
import {
  createSessionConfig,
  serviceSettingsKey,
  useServiceCatalog,
  type DeploymentOption,
  type LLMService,
  type Prompt,
  type ServiceCatalog,
  type ServiceSettingValues,
  type SessionConfig,
  type SimpleService,
} from "../api";
import { DevicesSection } from "./status-panel/DevicesSection";

type StartBotClient = {
  connect: (args: {
    wsUrl?: string;
    webrtcRequestParams?: { endpoint: string; requestData?: Record<string, unknown> };
  }) => Promise<void>;
  disconnect: () => Promise<void>;
  initDevices: () => Promise<void>;
};

const WEBRTC_CONNECT_TIMEOUT_MS = 30_000;
const WEBRTC_TIMEOUT_ERROR_NAME = "WebRTCConnectionTimeoutError";
const CLIENT_SELECTED_SLOTS = new Set(["llm", "asr", "tts", "audio-decisions"]);

type SessionConfigOptions = {
  selectedExample: DeploymentOption;
  selectedLLM?: LLMService;
  catalog?: ServiceCatalog;
  serviceSettings: Record<string, ServiceSettingValues>;
  streamingInput: Record<string, boolean>;
  selectedASR?: SimpleService;
  selectedTTS?: SimpleService;
  selectedAudioDecision?: SimpleService;
  selectedVoiceId: string;
  selectedPrompt?: Prompt;
  selectedPromptKey: string;
  promptOverrides: ReadonlyMap<string, string>;
  selectedSessionLanguage?: string;
  speakerDiarizationEnabled?: boolean;
  audioTurnDetectionEnabled: boolean;
  audioTurnFallbackSecs?: string;
  audioTurnThreshold?: string;
};

type HeaderProps = {
  onClientReset: () => void;
};

function getConnectionErrorMessage(err: unknown): string {
  const fallback = "Connection failed. Please try again.";
  let rawMessage = fallback;
  if (err instanceof Error) {
    rawMessage = err.message;
  } else if (typeof err === "string") {
    rawMessage = err;
  }

  const jsonStart = rawMessage.indexOf("{");
  if (jsonStart >= 0) {
    try {
      const parsed = JSON.parse(rawMessage.slice(jsonStart)) as { info?: string; detail?: string };
      if (parsed.info) return parsed.info;
      if (parsed.detail) return parsed.detail;
    } catch {
      // Fall back to the original message when the SDK error is not JSON.
    }
  }

  return rawMessage.replace(/^HTTP \d+:?\s*/, "") || fallback;
}

function getWebRTCTimeoutMessage(): string {
  const timeoutSecs = WEBRTC_CONNECT_TIMEOUT_MS / 1000;
  return `WebRTC connection timed out after ${timeoutSecs}s. Check browser microphone permissions and network connectivity, or configure TURN if connecting from another network.`;
}

function isWebRTCTimeoutError(err: unknown): boolean {
  return err instanceof Error && err.name === WEBRTC_TIMEOUT_ERROR_NAME;
}

async function withWebRTCConnectTimeout(promise: Promise<void>): Promise<void> {
  let timeoutId: ReturnType<typeof globalThis.setTimeout> | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timeoutId = globalThis.setTimeout(() => {
      const error = new Error("WebRTC connection timed out");
      error.name = WEBRTC_TIMEOUT_ERROR_NAME;
      reject(error);
    }, WEBRTC_CONNECT_TIMEOUT_MS);
  });

  try {
    await Promise.race([promise, timeout]);
  } finally {
    if (timeoutId !== undefined) {
      globalThis.clearTimeout(timeoutId);
    }
  }
}

function applyService(
  config: Record<string, string>,
  enabled: boolean,
  prefix: "asr" | "tts",
  service: SimpleService | undefined,
  optional: Record<string, string | undefined>,
  settings: string | undefined,
): void {
  if (!enabled || !service) return;
  config[`${prefix}_id`] = service.id;
  if (settings) config[`${prefix}_settings`] = settings;
  if (!service.builtIn) {
    config[`${prefix}_server`] = service.server;
    for (const [field, value] of Object.entries(optional)) {
      if (value) config[`${prefix}_${field}`] = value;
    }
  }
}

function settingsParam(values: ServiceSettingValues | undefined): string | undefined {
  return values && Object.keys(values).length > 0 ? JSON.stringify(values) : undefined;
}

function buildSessionConfig({
  selectedExample,
  selectedLLM,
  catalog,
  serviceSettings,
  streamingInput,
  selectedASR,
  selectedTTS,
  selectedAudioDecision,
  selectedVoiceId,
  selectedPrompt,
  selectedPromptKey,
  promptOverrides,
  selectedSessionLanguage = "",
  speakerDiarizationEnabled = false,
  audioTurnDetectionEnabled,
  audioTurnFallbackSecs,
  audioTurnThreshold,
}: SessionConfigOptions): SessionConfig {
  const slots = new Set(selectedExample.slots);
  const config: Record<string, string> = { pipeline_mode: selectedExample.key };
  const sessionLanguagesEnabled = selectedExample.capabilities?.includes("session_languages") ?? false;

  if (slots.has("llm") && selectedLLM) {
    config.llm_id = selectedLLM.id;
    if (!selectedLLM.builtIn) {
      config.model_id = selectedLLM.modelId;
      config.base_url = selectedLLM.baseUrl;
      if (selectedLLM.systemPrompt) config.system_prompt = selectedLLM.systemPrompt;
      if (selectedLLM.extraParams) config.extra_params = selectedLLM.extraParams;
    }
    const llmSettings = settingsParam(serviceSettings[serviceSettingsKey("llm", selectedLLM.id)]);
    if (llmSettings) config.llm_settings = llmSettings;
    if (selectedLLM.streamingUrl && streamingInput[serviceSettingsKey("llm", selectedLLM.id)]) config.llm_streaming = "true";
  }

  for (const slot of slots) {
    const entry = CLIENT_SELECTED_SLOTS.has(slot) ? undefined : catalog?.[slot]?.find((item) => item.selected === true);
    if (!entry) continue;
    const field = slot.replace(/-/g, "_");
    config[`${field}_id`] = entry.id;
    const settings = settingsParam(serviceSettings[serviceSettingsKey(slot, entry.id)]);
    if (settings) config[`${field}_settings`] = settings;
  }

  applyService(config, slots.has("asr"), "asr", selectedASR, {
    model: selectedASR?.model,
    function_id: selectedASR?.functionId,
  }, settingsParam(serviceSettings[serviceSettingsKey("asr", selectedASR?.id ?? "")]));
  if (slots.has("asr") && sessionLanguagesEnabled) {
    config.asr_language_code = selectedSessionLanguage || "auto";
  }
  const speakerLabelsAvailable = selectedExample.capabilities?.includes("speaker_labels") ?? false;
  if (slots.has("asr") && speakerLabelsAvailable) {
    const diarizationEnabled = speakerDiarizationEnabled && selectedASR?.speakerDiarizationSupported === true;
    config.asr_speaker_diarization = String(diarizationEnabled);
  }
  if (slots.has("audio-decisions") && audioTurnDetectionEnabled && selectedAudioDecision) {
    config.audio_decisions_id = selectedAudioDecision.id;
    if (!selectedAudioDecision.builtIn) {
      config.audio_decisions_url = selectedAudioDecision.server;
      if (selectedAudioDecision.backend) config.audio_decisions_backend = selectedAudioDecision.backend;
    }
    const adSettings = settingsParam(serviceSettings[serviceSettingsKey("audio-decisions", selectedAudioDecision.id)]);
    if (adSettings) config.audio_decisions_settings = adSettings;
  }
  if (selectedExample.capabilities?.includes("audio_turns")) {
    config.audio_turn_detection = String(audioTurnDetectionEnabled);
    if (audioTurnFallbackSecs !== undefined) config.audio_turn_fallback_secs = audioTurnFallbackSecs;
    if (audioTurnThreshold !== undefined) config.audio_turn_threshold = audioTurnThreshold;
  }
  applyService(config, slots.has("tts"), "tts", selectedTTS, {
    function_id: selectedTTS?.functionId,
  }, settingsParam(serviceSettings[serviceSettingsKey("tts", selectedTTS?.id ?? "")]));

  if (slots.has("tts")) {
    const voiceToSend = selectedVoiceId || selectedTTS?.voiceId;
    if (voiceToSend) config.tts_voice_id = voiceToSend;
  }

  if (selectedPromptKey) {
    config.prompt_key = selectedPromptKey;
    if (selectedPrompt && !selectedPrompt.builtIn) config.prompt_content = selectedPrompt.content;
    const editedContent = promptOverrides.get(selectedPromptKey);
    if (editedContent !== undefined) config.prompt_content = editedContent;
  }

  const fragmentOverrides = [...promptOverrides].filter(([key]) => key !== selectedPromptKey);
  if (fragmentOverrides.length) return { ...config, prompt_overrides: Object.fromEntries(fragmentOverrides) };
  return config;
}

export function Header({ onClientReset }: Readonly<HeaderProps>) {
  const client = usePipecatClient() as StartBotClient | undefined;
  const { isConnected, isConnecting } = useConnectionState();
  const mountedRef = useRef(true);
  const actionInFlightRef = useRef(false);
  const disconnectingRef = useRef(false);
  const [actionInFlight, setActionInFlight] = useState(false);
  const {
    selectedExample,
    selectedTransport,
    selectedLLM,
    selectedASR,
    selectedTTS,
    selectedAudioDecision,
    selectedVoiceId,
    selectedPrompt,
    selectedPromptKey,
    promptOverrides,
    promptEditsStatus,
    selectedSessionLanguage,
    speakerDiarizationEnabled,
    audioTurnDetectionEnabled,
    audioTurnFallbackSecs,
    audioTurnThreshold,
    setCurrentSessionId,
    serviceSettings,
    streamingInput,
  } = useApp();
  const { data: catalog, isLoading: catalogLoading } = useServiceCatalog(selectedExample?.key ?? "");
  const awaitingAudioDefault = catalogLoading && selectedExample?.slots.includes("audio-decisions");
  const [connectionError, setConnectionError] = useState("");

  useLayoutEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const handleClick = async () => {
    if (isConnected) {
      if (disconnectingRef.current) return;
      disconnectingRef.current = true;
    } else {
      if (actionInFlightRef.current) return;
      actionInFlightRef.current = true;
      setActionInFlight(true);
    }
    setConnectionError("");

    try {
      if (!client) {
        throw new Error("Connection client is not ready yet.");
      }
      if (!selectedExample) {
        throw new Error("Pipeline example not loaded yet. Please retry in a moment.");
      }

      if (isConnected) {
        try {
          await client.disconnect();
        } finally {
          setCurrentSessionId("");
          onClientReset();
        }
      } else {
        const config = buildSessionConfig({
          selectedExample,
          selectedLLM,
          catalog,
          serviceSettings,
          streamingInput,
          selectedASR,
          selectedTTS,
          selectedAudioDecision,
          selectedVoiceId,
          selectedPrompt,
          selectedPromptKey,
          promptOverrides,
          selectedSessionLanguage,
          speakerDiarizationEnabled,
          audioTurnDetectionEnabled,
          audioTurnFallbackSecs,
          audioTurnThreshold,
        });

        if (selectedTransport !== "websocket") {
          await client.initDevices();
          if (!mountedRef.current) return;
        }
        const { ticket, sessionId } = await createSessionConfig(config);
        if (!mountedRef.current) return;
        setCurrentSessionId(sessionId);
        if (selectedTransport === "websocket") {
          const wsProto = globalThis.location.protocol === "https:" ? "wss:" : "ws:";
          await client.connect({
            wsUrl: `${wsProto}//${globalThis.location.host}/api/ws?ticket=${encodeURIComponent(ticket)}`,
          });
        } else {
          await withWebRTCConnectTimeout(
            client.connect({ webrtcRequestParams: { endpoint: "/api/offer", requestData: { session_ticket: ticket } } }),
          );
        }
      }
    } catch (err) {
      if (!mountedRef.current) return;
      setCurrentSessionId("");
      if (isWebRTCTimeoutError(err)) {
        await client?.disconnect().catch(() => undefined);
        onClientReset();
        setConnectionError(getWebRTCTimeoutMessage());
      } else {
        setConnectionError(getConnectionErrorMessage(err));
      }
      console.error("Connection error:", err);
    } finally {
      if (isConnected) {
        disconnectingRef.current = false;
      } else {
        actionInFlightRef.current = false;
        if (mountedRef.current) {
          setActionInFlight(false);
        }
      }
    }
  };

  let buttonText = "Connect";
  if (isConnecting || (actionInFlight && !isConnected)) {
    buttonText = "Connecting...";
  } else if (isConnected) {
    buttonText = "Disconnect";
  } else if (promptEditsStatus === "loading") {
    buttonText = "Loading prompt edits...";
  }
  const promptEditsUnavailable = !isConnected && promptEditsStatus === "unavailable";

  return (
    <header className="px-4 py-3 border-b">
      <div className="d-flex justify-between items-center">
        <h1 className="text-lg font-semibold">
          <span style={{ color: "#76b900", fontWeight: 700, letterSpacing: "0.08em" }}>Nemotron</span> Voice Agent
        </h1>
        <div className="d-flex items-center gap-3">
          {isConnected && <DevicesSection />}
          <button
            className={isConnected ? "btn-secondary" : "btn-primary"}
            onClick={handleClick}
            disabled={(actionInFlight && !isConnected) || isConnecting || (!isConnected && (awaitingAudioDefault || promptEditsStatus !== "ready"))}
          >
            {buttonText}
          </button>
        </div>
      </div>
      {connectionError && (
        <p className="mt-2 text-xs" style={{ color: "#f87171" }}>
          {connectionError}
        </p>
      )}
      {promptEditsUnavailable && (
        <p className="mt-2 text-xs" role="alert">
          Could not load saved prompt edits. Reload the page to try again.
        </p>
      )}
    </header>
  );
}
