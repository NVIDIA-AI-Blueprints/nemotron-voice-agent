# Changelog

All notable changes to this project will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<a id="v2-5-0"></a>

## [2.5.0] - TBD

### Added

- **Browser UI with several workers.** The browser UI now works with multiple server workers on both WebRTC and WebSocket.
- **Vision Assistant Subagents.** A cascaded multi-agent vision example (`vision-assistant-subagents`) supporting live webcam vision, uploaded image/audio/video analysis, and reasoning escalation across Cloud, Server, and Single GPU (including Jetson Thor). Defaults to Nemotron 3.5 Bolt E4B, enables vision support for Nemotron 3.5 Bolt 74B, Nemotron 3.5 Super VL, and Nemotron 3 Nano Omni, adds optional **Text Decisions** (`nemotron-decision-8b`) on Single GPU for faster turn routing, and enables optional **Audio Decisions** (`dialog-dcn-1`) on Server and Single GPU for streaming turn detection and voice emotion adaptation.
- **Standalone LiveKit gateway.** Run `nva-livekit-gateway` to connect an application to `/v1/live` over WebSocket or WebRTC. On Cloud, the frontend defaults to Nemotron 3.5 Lightning and the backend to Nemotron 3.5 Super VL. Both model roles default to Super VL on Server and Lightning on Single GPU. [Use the Live Gateway](docs/how-to/use-live-gateway.md#livekit)
- **Frontend/Backend Café on LiveKit.** Set `LIVEKIT_FRONTEND_BACKEND=1` to enable **Bluebird Cafe** in the browser. For phone calls, enable SIP and map a number to the `cafe` scenario. The stock Server recipe with the Café enabled uses 3 GPUs. GPU 0 runs Lightning and the speech services, and GPUs 1 and 2 run Super VL. [Frontend/Backend Café](src/nemotron_voice_agent/livekit/examples/generic_assistant/README.md#frontendbackend-café)
- **Standalone Realtime gateways.** Run `nva-pipecat --realtime-only` or `nva-livekit-realtime` to serve `WS /v1/realtime` with client-executed functions. Both gateways enforce tool selection, report stalled model responses, and acknowledge playback cutoffs. You can seed assistant text history and subscribe to reasoning summaries from compatible providers. On Pipecat, Generic Assistant and Multilingual Assistant support client functions. LiveKit also supports text output and manually committed audio turns. [Use the Realtime Gateway](docs/how-to/use-realtime-gateway.md)
- **Generic Assistant audio decisions.** The Single GPU recipe now includes Audio Decision model turn detection and voice emotion detection by default, and the Server recipe supports it as an optional overlay, plus inline tool-call indicators in the conversation panel.
- **Speech pause check-in for Frontend/Backend Live.** Backend work continues while speech is paused. Set `frontend.cascade.speech.pause_check_in_seconds` to change the 20 s check-in delay or to `null` to disable the check-in.

### Removed

- **Old session start and upload endpoints.** `POST /api/start`, the HTTP upload routes and `WS /api/ws?session_id=` are gone. Custom clients should call `POST /api/session-config` and connect with the ticket it returns, and send uploads as RTVI `upload-*` messages over the open connection.
- **Omni Assistant Subagents (`omni-assistant-subagents`).** Replaced by `vision-assistant-subagents`; `omni-assistant` remains available.

### Changed

- **Pipecat Realtime client migration.** Use GA event names or explicitly request the Beta dialect if your client listens for legacy audio events. Generic Assistant Realtime now starts without server tools. Set `prompt.id` to `generic_assistant` in the initial session update to restore them. [Use the Realtime Gateway](docs/how-to/use-realtime-gateway.md)
- **Breaking change to Frontend/Backend Live imports and prompt paths.** Update imports from `nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core` to `nemotron_voice_agent.core.delegation` and from `nemotron_voice_agent.pipecat.runtime.gateways.live` to `nemotron_voice_agent.core.live`. Update any configuration that points to the old bundled Pipecat example `prompts.yaml` to use `src/nemotron_voice_agent/core/fbl_prompts.yaml`. [Configure Prompts](docs/how-to/configure-prompts.md#frontendbackend-live-prompt-catalog)
- **LiveKit upgraded to 1.9.2.** Updated `livekit-agents` and plugins (including PyPI `livekit-plugins-nvidia`, removing the git override) to `1.9.2`, `livekit-server` to `v1.14.0`, `livekit/sip` to `v1.28.0`, and LiveKit client packages (`livekit-client` `2.26.3`, `@livekit/components-react` `2.9.26`).
- **Pipecat upgraded to 1.18.0.** Updated server (`pipecat-ai==1.18.0`, RTVI `2.4.0`) and `@pipecat-ai/*` client packages, migrating speaker diarization, G.711 codecs, word-TTS sequencing, and audio-level events to the 1.18 APIs.
- **Updated NIM container images.** Updated Chatterbox TTS Multilingual to `1.1.1`, Nemotron ASR Streaming to `1.5.0`, Parakeet 1.1B CTC English ASR to `1.6.4`, Nemotron 3.5 Lightning NIM to `2.1.7`, Nemotron 3.5 Super VL NIM to `2.1.7`, and Nemotron 3 Nano Omni NIM to `2.1.7`. Consolidated Magpie TTS Zeroshot into `docker-compose.magpie-tts.yaml` using the `magpie-tts-multilingual:1.11.0` container image.
- **Generic Assistant Server no longer starts audio decisions.** If you ran an earlier release, stop the old sidecar with `docker compose --profile audio-decisions stop dialog-dcn` before you start the recipe again. [Generic Assistant Audio Decision Service](docs/how-to/configure-llm.md#generic-assistant-audio-decision-service)
- **Shared session secret.** Replicas behind one load balancer must set the same `SESSION_TICKET_SECRET`.
- **Frontend/Backend Live Writer prompts.** The Writer returns a plain-text reply using conversation history, pending work, and ready results.
- **Steadier sessions under heavy load.** A multi-worker server spreads new sessions evenly across its workers, including bursts of simultaneous connections. A worker full of sessions no longer refuses new clients with a health-check timeout, and new sessions no longer pause the ones already running. The Generic and Multilingual Assistants also use less CPU per session.

### Fixed

- **Pipecat Frontend/Backend Live results and holds.** Blocking questions wait for caller input. Results that finish as work pauses stay available after work resumes. Ready replies stay queued until the caller releases a speech hold.
- **Pipecat Frontend/Backend Live speech and screen results.** When a reply needs format repair, verified screen details can accompany the original spoken answer.
- **Pipecat Frontend/Backend Live playback.** With per-sentence synthesis, completed sentences stay in conversation history after an interruption. The frontend keeps the unplayed part of an interrupted reply separate from other ready results. If no words from an interrupted Writer draft were recorded, the original result stays available. Earlier unplayed results wait while an update to the same work is pending. If a Writer stream fails, for example after reaching an output limit or losing its connection, Pipecat drops text awaiting synthesis and plays queued audio.
- **Pipecat Frontend/Backend Live reply order.** Ready outcomes for the latest accepted caller request, including cancellation confirmations, play before older queued replies. Unrelated replies stay available.
- **Frontend/Backend Live Café receipts.** A checkout receipt stays available when work moves to a newer request. The worker can finish a step the caller requested after checkout without delaying the receipt.
- **LiveKit Frontend/Backend Live reply recovery.** If speech synthesis fails again with a retryable error after part of the original reply played, the rest stays available for the next caller turn.

<a id="v2-4-0"></a>

## [2.4.0] - 2026-12-04

### Added

- **Generic Assistant on LiveKit.** A new example built on LiveKit Agents with Cloud, Server, and Single GPU deployment profiles, a web UI for selecting services, settings, and prompts, optional phone call support over SIP, and optional session audio recording.
- **Nemotron 3.5 Transcribe ASR.** Self-hosted whole-turn speech recognition for the Generic and Multilingual Assistants on Server and Single GPU recipes, with optional transcription prompts in the Generic Assistant.
- **NVIDIA Dynamo recipes.** Run Nemotron 3.5 Lightning through NVIDIA Dynamo for the Generic and Multilingual Assistants, including Streaming Input in the Generic Assistant and multi-GPU worker scaling.
- **Frontend/Backend Live example and Live gateway.** A voice assistant that stays responsive while delegating work to a backend LLM, agent, or external harness such as Hermes, with Cloud, Server, and Single GPU recipes and `/v1/live` WebRTC and WebSocket support.
- **Nemotron 3.5 Super VL on NVIDIA Cloud.** The Cloud endpoint exposes a Reasoning Effort setting. Frontend/Backend Live uses this endpoint as its Cloud backend default. The stock Server recipe instead starts a local Super VL NIM on GPUs `1` and `2`, with the talker and speech services on GPU `0`.
- **LLM time to first answer token (TTFAT).** Shown per LLM in the client Metrics tab and reported in the scaling benchmark.

### Changed

- **Audio recorder uses one flag.** Set `ENABLE_AUDIO_DUMP=true` instead of `ENABLE_ASR_AUDIO_DUMP` and `ENABLE_TTS_AUDIO_DUMP`. The recorder saves the streams it captures: a server-side stereo conversation mix, ASR input, and TTS output. Refer to [Enable the Audio Recorder](docs/how-to/enable-audio-recorder.md) for formats and storage.
- **Separate NeMo-Speech.cpp services for Pipecat Single-GPU recipes.** Use `nemo-speech-tts` for TTS logs and the recipe's `nemo-speech-asr*` service for ASR logs. Omni recipes use only the TTS sidecar. If you switch to Transcribe, you can now scale streaming ASR to zero without stopping TTS. Recreate the stack with `--remove-orphans` on upgrade to remove the old combined service.
- **Repository layout organized by framework.** Code and configuration are now grouped by framework (Pipecat and LiveKit), and the Pipecat server starts with `uv run nva-pipecat`.
- **Docker Compose 2.24.4 or newer required.** Needed for the unified Compose setup that includes LiveKit.
- **Pipecat upgraded to 1.15.0.** Updated server and browser client packages, and switched Omni examples to Pipecat's built-in NVIDIA Omni service.
- **Streaming Input updated to OpenAI Realtime.** Self-hosted vLLM sidecars now serve Streaming Input over `/v1/realtime`, and reasoning text is no longer streamed when Streaming Input is enabled.
- **Omni vLLM upgraded to 0.33.0.** Updated from 0.20.0.
- **NeMo-Speech.cpp upgraded to 26.10 on single-GPU hosts.** The streaming ASR and Magpie TTS services of the `*/single-gpu` recipes use `nvcr.io/nvidia/nemo-speech.cpp:26.10`, up from `0.2.0`, so they run the same image as Nemotron 3.5 Transcribe.
- **Scaling benchmark metric names updated.** Renamed `llm_ttft` to `llm_ttfb` and `vad_smart_turn` to `turn_taking_latency`.
- **Startup readiness checks cover all self-hosted LLMs.** The server now verifies every self-hosted LLM required by an example before starting a session.
- **Magpie TTS Multilingual NIM updated to 1.11.0.** Fixes a start-up hang on H100 GPUs, where version 1.10.1 never became ready and logged no error.

### Removed

- **Frontend/Backend Agent example.** Replaced by the Frontend/Backend Live example.

## [2.3.1] - 2026-10-29

This patch release adds Nemotron 3.5 Bolt E4B on NVIDIA Cloud, server, and single-GPU hosts, and Nemotron 3.5 Bolt 74B A9B on single-GPU hosts.

### Added

- **Nemotron 3.5 Bolt 74B A9B on single-GPU hosts.** The `nemotron-35-bolt-single-gpu` profile serves it with vLLM on GPU `0` of a Blackwell workstation or DGX Spark, with LiLiCorr speculative decoding, the language model only, and Streaming Input. Scale Lightning to zero with `--scale nvidia-llm-vllm-lightning=0`.
- **Nemotron 3.5 Bolt E4B across cloud, server, and single-GPU profiles.** The `nemotron-bolt-4b` catalog entry is available from NVIDIA Cloud (`nvidia/nemotron-3.5-bolt-e4b`), on `*/server` recipes with the `nemotron-35-bolt-e4b` NIM sidecar profile, and on `*/single-gpu` recipes with the `nemotron-35-bolt-e4b-single-gpu` vLLM sidecar profile (with DFlash speculative decoding on Blackwell GPUs and Streaming Input). Its Services card adds a **Conversational Mode** toggle, on by default.

### Changed

- **Reasoning Budget stays under Max Tokens.** When **Max Tokens** is set, an LLM's **Reasoning Budget** stays 64 tokens under it. Under 192 **Max Tokens**, the backend turns **Reasoning** off for the session.

## [2.3.0] - 2026-10-19

This minor release upgrades Pipecat to 1.12.0, adopts its built-in transcript-independent Smart Turn handling for audio-only user turns, adds streaming-input prefill and speaker labels to the Generic Assistant, replaces Nemotron 3 Super with Nemotron 3.5 Super VL on server and single-GPU hosts, and upgrades the single-GPU Lightning vLLM image to 0.31.0.

### Added

- **Streaming-input prefill** for the Generic Assistant. The single-GPU Lightning vLLM sidecar also serves a text StreamingInput WebSocket at `/v1/streaming-session`, and the **Streaming Input** toggle on the Lightning service card streams each ASR update into it, so the prompt is prefilled while the user is still speaking. `NvidiaStreamingLLMService` and `StreamingLLMUserAggregator` are drop-in replacements for `NvidiaLLMService` and `LLMUserAggregator`.
- One root `services.yaml` for every example, selected by `SERVICE_RECIPE`, and editable LLM parameters such as reasoning and temperature in the Services tab.
- Services tab controls for TTS and ASR: **Synthesis Mode** on Magpie TTS entries and **Punctuation** on the single-GPU NeMo-Speech.cpp ASR entries.
- **Nemotron 3.5 Super VL on single-GPU hosts.** The `nemotron-35-super-vl-single-gpu` profile serves it with vLLM on GPU `0`, with MTP speculative decoding, the language model only, and Streaming Input. Scale Lightning to zero with `--scale nvidia-llm-vllm-lightning=0`.
- Speaker labels for the Generic Assistant. NVIDIA streaming ASR can tag who is talking, and the conversation panel shows those labels while diarization is on.
- Self-hosted service cards in the Services tab show **Starting…**, **Ready**, or **Error**, and they refresh every five seconds. Entries whose container has not been seen running are hidden, so a scaled-down Lightning no longer stays the default. Connecting to a stopped service reports that it is not running instead of still starting.
- Token `usage` and per-response NVIDIA timing in the Realtime gateway's `response.done` event. Timing is in `response.metadata.nvidia_metrics`.
- OpenAI Realtime clients for the Full-Duplex-Bench (`inference_realtime.py`) and `benchmarking_tools/scaling-perf` benchmarks. The Full-Duplex-Bench RTVI client is now `inference_rtvi.py`.

### Changed

- Upgraded Pipecat from 1.7.0 to 1.12.0.
- NVIDIA streaming ASR now finalizes after 320 ms of trailing silence in the Generic, Multilingual, and Frontend/Backend examples.
- Replaced Nemotron 3 Super with **Nemotron 3.5 Super VL** (`nemotron-super`) on the server recipe. The Multilingual Assistant now lists it after Lightning, as the Generic Assistant does. Lightning stays the default.
- Upgraded the single-GPU Lightning vLLM image from `vllm/vllm-openai:v0.27.1` to `v0.31.0`.
- Updated Nemotron 3.5 Lightning NIM to version 2.1.4.
- Updated Magpie TTS Multilingual NIM to version 1.10.1.
- Updated Nemotron ASR Streaming NIM to version 1.4.0.
- The `*/single-gpu` speech services run NeMo-Speech.cpp 0.2.0 with Magpie TTS Multilingual v2607, up from 0.1.0 with v2602.
- The single-GPU Frontend/Backend Agent speaks validated Thinker responses directly instead of having the Talker rephrase them. Set `FRONTEND_BACKEND_DIRECT_TOOL_RESPONSE`, which is on in the single-GPU Compose profile.
- Replaced the custom Omni audio-only Smart Turn stop strategy with Pipecat's built-in `TurnAnalyzerUserTurnStopStrategy`, configured with `wait_for_transcript=False`.
- With streaming prefill, vLLM on a single GPU can't use DSpark due to regressions, so DGX Spark serves Nemotron 3.5 Lightning without the DSpark draft model.
- UI selections (example, transport, services, prompt) no longer persist in browser localStorage. They survive disconnect and reconnect, and a page refresh resets them to the server defaults. Custom services and prompts stay saved.

### Fixed

- The Frontend/Backend Agent Thinker honors the Max Tokens setting.
- `GET /health` returns the server status when the client UI is built, instead of the UI.
- Session configs with a non-string service selection ID are rejected with a clear error.
- The Generic Assistant welcome message follows the selected prompt's persona.
- The Metrics Board shows per-turn latency summaries, and exports them to Excel, for the Generic and Multilingual Assistants too.
- WebSocket sessions no longer log "Unknown frame kind" in the browser console on each interruption.
- Custom services can't be edited or removed during a session, the same as prompts.
- The idle screen no longer suggests flower-shop questions for every example.

### Removed

- `SERVICES_CLOUD_PATH`, `SERVICES_LOCAL_PATH`, and the `*-reasoning` catalog entries. Use `SERVICE_RECIPE` and the Reasoning setting instead.
- The per-example `services.cloud.yaml` and `services.local.yaml` files, and the `slots` field and `defaults.llm`, `defaults.asr`, and `defaults.tts` keys in `examples_registry.yaml`. List each example's services under `services` instead. The first available key is the default.
- The `nemotron-voice-agent-configure-pipeline` skill. `nemotron-voice-agent-deploy` now covers configuration changes.

## [2.2.0] - 2026-09-22

This minor release adds Nemotron 3.5 Lightning and Nemotron 3 Nano Omni support, universal `*/single-gpu` recipes with the NeMo-Speech.cpp stack, an OpenAI Realtime-compatible WebSocket gateway, and the `nemotron-voice-agent-builder` skill. It consolidates on-prem deployment under `*/server` and `*/single-gpu`, upgrades Pipecat to 1.7.0, and removes the platform-specific recipes and Nemotron 3 Nano cascaded LLM.

### Added

- **Nemotron 3.5 Lightning** NIM and vLLM sidecars. Single-GPU recipes load the NVFP4 checkpoint on supported GPUs. Blackwell, DGX Spark, and Jetson Thor serve native NVFP4, with DSpark speculative decoding on DGX Spark and DFlash on Blackwell workstations. Hopper and Ada serve the same NVFP4 checkpoint as W4A16 through Marlin.
- **Nemotron 3 Nano Omni NIM** for the Omni `*/server` recipes.
- **`*/single-gpu` recipes** running the NeMo-Speech.cpp speech stack next to vLLM on one GPU across all examples.
- **`scripts/download-nemo-speech-models.sh`** for one-time NeMo-Speech.cpp GGUF setup on single-GPU hosts.
- **OpenAI Realtime–compatible WebSocket gateway** (`WS /v1/realtime`) that drives the existing cascaded ASR → LLM → TTS pipelines for OpenAI Realtime–shaped clients, with NVIDIA-only knobs under `session.nvidia`.
- **`nemotron-voice-agent-builder` agent skill** for scaffolding and refining NVIDIA voice agents (cascaded or Omni) across Pipecat and LiveKit.
- Optional `NvidiaWordTTSService` for Magpie word streaming and timestamp-based context commits.

### Changed

- Serve Nemotron 3.5 Lightning NVFP4 as W4A16 through Marlin on Hopper and Ada single-GPU hosts, instead of a BF16 checkpoint with online FP8.
- Upgraded Pipecat to version 1.7.0.
- Set **Nemotron 3.5 Lightning** as the default LLM across cascaded examples. Nemotron 3 Super remains available in the service catalogs.
- Standardized the self-hosted Nemotron 3.5 Lightning served model ID with NVIDIA Cloud across NIM and single-GPU vLLM deployments.
- Consolidated on-prem deployment recipes under `<example>/server` for scaling-oriented stacks and universal `<example>/single-gpu` for supported one-GPU deployments on workstations, DGX Spark, and Jetson Thor. Renamed `generic-assistant/workstation-perf` to `generic-assistant/server-perf`.
- Replaced `PLATFORM`-based local service selection with endpoint reachability.
- Gated the NVIDIA Cloud (NVCF) service catalog on `NVIDIA_API_KEY`, so those entries appear in the UI and pipeline only when a cloud key is set.
- Updated Nemotron ASR Streaming NIM to version 1.3.1.
- Updated Parakeet CTC 1.1B ASR NIM to version 1.5.3.
- Updated Magpie TTS Multilingual NIM to version 1.10.0 and `nvidia-riva-client` to version 2.27.0.
- Renamed the Magpie Multilingual Compose services to `magpie-multilingual-tts-service` and `magpie-multilingual-tts-service-perf`.
- Updated Chatterbox TTS Multilingual NIM to version 1.1.0 and documented its available model profiles.
- Updated the React UI client to `@pipecat-ai/client-react` 1.8.2 and rendered the conversation transcript directly from Pipecat's `usePipecatConversation()` hook, removing the custom client-side turn reconstruction and timestamp re-anchoring.
- Relicensed the repository from BSD-2-Clause to a dual CC-BY-4.0 and Apache-2.0 license.

### Fixed

- Cap Omni NIM KV cache (`NIM_KVCACHE_PERCENT` default `0.6`, `NIM_MAX_MODEL_LEN` `32768`) so Magpie TTS can share GPU 0.
- Emit `user-turn-finalized` from Omni Assistant Subagents so the server signals user-turn boundaries.
- Keep chat transcripts in speaking order by rendering the Pipecat SDK message stream directly instead of merging server- and client-derived timestamps, which could reorder turns under clock skew.
- Render each bot turn as a single transcript bubble instead of splitting multi-sentence responses into separate messages.
- Show the negotiated RTVI protocol version in the Session panel instead of the client library version.
- Resolve shared TTS voice ids (`John`) against the catalog default language so the disabled language dropdown shows `en-US` instead of the alphabetically first locale.

### Removed

- Platform-specific **`*/workstation`, `*/dgx-spark`, and `*/jetson-thor` recipes** and the Jetson Riva sidecars (`nemotron-speech`, `nemotron-speech-tts`), along with the CUDA MPS helper scripts, CPU-pinning knobs, and `RIVA_*` environment knobs. Use `*/server`, `generic-assistant/server-perf`, or `*/single-gpu` instead.
- **Nemotron 3 Nano** cascaded LLM catalog entries and its NIM compose file. Use Nemotron 3.5 Lightning instead.
- **NVIDIA Cloud (NVCF) catalog entries** for Nemotron 3 Super (`nemotron-super`, `nemotron-super-reasoning`) and Parakeet CTC 1.1B (`parakeet-ctc`). Both models remain available self-hosted.

## [2.1.1] - 2026-08-21

Patch release replacing the deprecated Nemotron 3 Nano cloud endpoint in cascaded pipelines.

### Changed

- Replaced the deprecated Nemotron 3 Nano cloud endpoint with Nemotron 3.5 Lightning across cascaded NVIDIA Cloud service catalogs and defaults.

## [2.1.0] - 2026-08-18

Minor release with expanded TTS options, improved turn-taking, Omni Assistant Subagents refinements, multilingual model compatibility checks, and broader evaluation coverage.

### Added

- Chatterbox TTS Multilingual with 23 languages and Magpie TTS Zeroshot with optional voice cloning.
- Omni Assistant webcam steering, thinker reasoning, and subagent handoff improvements.
- Pipecat evaluation coverage for core examples, latency, and tool scenarios.

### Changed

- Updated Magpie TTS Multilingual NIM to version 1.9.0 and documented its 12 supported languages.
- Upgraded Pipecat to **1.5.0** and refreshed NIM, vLLM, and CVE-related dependency pins.
- Improved Smart Turn defaults and added inactivity checks for the Generic Assistant.
- Refactored `NvidiaOmniLLMService` on Pipecat's `NvidiaLLMService` base.
- Grouped sentence-level bot output into turn-level transcript messages across all examples.

### Fixed

- Improved Omni Assistant Subagents media handling.
- Restricted multilingual sessions to supported ASR, TTS, and LLM combinations.

## [2.0.0] - 2026-07-09

Re-architecture by upstreaming `nvidia-pipecat` changes to [Pipecat](https://github.com/pipecat-ai/pipecat) and a unified React UI client, new multimodal Nemotron Omni and Frontend Backend Agent examples and recipe-style deployment profiles.

### Added

- **Example pipelines**, each shipped as self-contained Compose recipes:
  - `generic-assistant`: baseline English cascaded pipeline (Nemotron ASR + LLM + Magpie TTS).
  - `multilingual-assistant`: showcases a multilingual pipeline using Multilingual ASR and TTS, with a fixed language per session for better reliability.
  - `omni-assistant`: Nemotron 3 Nano Omni as a single multimodal ASR + LLM service with Magpie TTS.
  - `omni-assistant-subagents`: the Omni service split across cooperating Pipecat Subagents with live webcam, vision and uploaded-media analysis.
  - `frontend-backend-agent`: a talker LLM front-ending a stateful backend agent (airline-booking reference).
- `NvidiaOmniLLMService`: an upstream-compatible Pipecat `LLMService` for Nemotron Omni
- **Unified UI client** (`client/`) with grouped LLM/ASR/TTS selectors (Self-hosted / NVIDIA Cloud / Custom), a prompt-preset picker, a Metrics panel, attachment upload, and a webcam panel.
- **New models**: Nemotron 3 Super 120B A12B and Nemotron 3 Nano Omni (LLMs), plus Nemotron ASR Streaming (English and Multilingual).
- **DGX Spark and single-GPU workstation** local NIM deployment, plus improved Jetson Thor support.
- Agent skills for example deployments and configurations.

### Fixed

- Improve TTS text filter to avoid removing commonly used special chars like $, %
- Summarize chat history for long sessions to limit LLM context growth.

### Changed

- Pipecat is used directly and upgraded **0.0.98 → 1.3.0**.
- Enabled Pipecat smart turn detection model as default turn taking solution replacing Silero VAD based silence EOU.
- **Recipe-style Compose profiles**: `<example>` (cloud-only) and `<example>/<hardware>` (on-prem, for example `generic-assistant/dgx-spark`, `omni-assistant/jetson-thor`). Each is a complete, self-contained stack. `tracing` (Phoenix OTel) and `turn` (Coturn) remain optional overlays.

### Removed

- `nvidia-pipecat` Git submodule (NVIDIA Services Upstreamed to Pipecat directly).
- The previous `frontend/` WebRTC and WebSocket UIs, replaced by the React `client/` in the Pipecat-based re-architecture.
- Speculative speech processing (`ENABLE_SPECULATIVE_SPEECH`), the latency optimization that used intermediate ASR transcripts.
- Legacy configuration environment variables (per-slot `DEFAULT_*`, `DEPLOYMENT_PLATFORM`, pipeline-shaping CLI flags, and example-specific service URLs). Configuration now lives in the example service catalogs and `examples_registry.yaml`.

## [1.0.0] - 2026-03-03

Initial release of Nemotron Voice Agent — an end-to-end voice agent blueprint powered by NVIDIA Nemotron ASR, LLM, and TTS, designed for scalable, production-ready deployments.

### Added

- End-to-end voice agent pipeline with NVIDIA Nemotron ASR, LLM, and TTS, supporting streaming audio and mid-conversation interruptions
- Built on the open source [Pipecat-ai](https://github.com/pipecat-ai/pipecat) and [nvidia-pipecat](https://github.com/NVIDIA/voice-agent-examples) frameworks
- NVIDIA Nemotron Speech models:
  - [Parakeet CTC 1.1B](https://build.nvidia.com/nvidia/parakeet-ctc-1_1b-asr/modelcard) (English ASR)
  - [Parakeet 1.1B RNNT](https://build.nvidia.com/nvidia/parakeet-1_1b-rnnt-multilingual-asr/modelcard) (Multilingual ASR)
  - [Magpie TTS Multilingual](https://build.nvidia.com/nvidia/magpie-tts-multilingual/modelcard)
- NVIDIA Nemotron LLMs using NVIDIA NIM:
  - [Nemotron 3 Nano 30B A3B](https://build.nvidia.com/nvidia/nemotron-3-nano-30b-a3b/modelcard)
  - [Llama 3.3 Nemotron Super 49B v1.5](https://build.nvidia.com/nvidia/llama-3_3-nemotron-super-49b-v1_5/modelcard)
- WebRTC transport for real-time, low-latency voice communication with a custom frontend UI
- Docker Compose deployment with optional TURN server support for remote access
- Multilingual support with automatic language detection and mid-conversation language switching
- Jetson Thor edge deployment support
- Pipeline customizations using environment variables and config files
  - ASR, LLM, TTS model change
  - Speculative speech processing enable/disable
  - Conversation history thresholds
  - output audio buffering
- Open telemetry tracing and monitoring support
- Documentation:
  - [Getting started guide](docs/01-getting-started.md) covering prerequisites, GPU configuration, and step-by-step setup
  - [Configuration guide](docs/02-configuration-guide.md) for pipeline customizations
  - [Jetson Thor deployment guide](docs/03-jetson-thor.md) for edge use cases
  - [Best practices guide](docs/05-best-practices.md) covering production deployment, latency optimization, and conversational UX
- AI agent deployment skill for Cursor and Claude Code to streamline deployment on workstations and Jetson Thor

### Known Issues

- ASR transcription can occasionally be inaccurate, though the LLM generally compensates by inferring meaning from context.
- The context aggregator limits chat history to 20 turns by default. Older turns are dropped when this limit is reached, rather than summarized.
