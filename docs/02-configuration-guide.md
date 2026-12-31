# Configuration Guide

Use this guide to find where to configure your deployment. For recipe selection and credentials, start with [Getting Started](01-getting-started.md).

## Where to Make Changes

Choose the scope of your change before editing configuration:

| Scope | Where to Make the Change |
| --- | --- |
| Try a different service or prompt | Use the browser controls before connecting. Pipecat selections survive reconnecting in the same tab but reset on refresh. |
| Change the defaults | Use `examples_registry.yaml` for example selection and service order, `services.yaml` for endpoints, `settings.yaml` for service controls, and example-local prompt catalogs for presets. Follow the relevant guide below for reload or restart requirements. |
| Change a Compose app environment variable | Edit `.env` and rerun `docker compose --profile <recipe> up -d` with the same profiles. `docker compose restart` does not apply changed environment values. |

## Model Services

Use these references to compare automatic speech recognition (ASR), large language models (LLMs), and text-to-speech (TTS) models.

| Reference | Covers |
|-----------|--------|
| [Configure LLM](how-to/configure-llm.md) | Nemotron LLM models, reasoning on/off, GPU sizing & precision |
| [Configure ASR](how-to/configure-asr.md) | ASR models, VRAM, hardware support, Domain Adaptation & endpointing |
| [Configure TTS](how-to/configure-tts.md) | TTS models, VRAM, hardware support, voice selection, pronunciation (IPA), and text filters |

## Configuration How-To Guides

The guides apply to Pipecat by default. Refer to the linked guides for details on LiveKit support.

| Guide | Description |
|-------|-------------|
| [Configure Services](how-to/configure-services.md) | How the catalog works: switch, add, and override LLM/ASR/TTS services through the UI or YAML, and the LiveKit catalog differences |
| [Configure Prompts](how-to/configure-prompts.md) | Configure Pipecat prompt presets and the shared Frontend/Backend Live catalog for Pipecat and LiveKit |
| [Enable Speaker Labels](how-to/enable-speaker-labels.md) | Turn on speaker labels in the Generic Assistant for single-speaker or multi-speaker diarization |
| [Multilingual Voice Agent](../src/nemotron_voice_agent/pipecat/examples/multilingual/README.md) | Prompt-driven multilingual replies with a fixed language and TTS voice per session |
| [Enable OpenTelemetry Tracing](how-to/enable-opentelemetry-tracing.md) | Monitor latency and conversation flows with Phoenix or any OTLP backend |
| [Enable a TURN Server](how-to/enable-turn-server.md) | TURN server for remote / cross-network WebRTC access |
| [Enable the Audio Recorder](how-to/enable-audio-recorder.md) | Record session audio for debugging |
| [Use the Realtime Gateway](how-to/use-realtime-gateway.md) | Run the OpenAI Realtime–compatible `WS /v1/realtime` on Pipecat or LiveKit, configure media, and register application functions. |
| [Use the Live Gateway](how-to/use-live-gateway.md) | Application-facing WebRTC and WebSocket sessions at `/v1/live` on Pipecat and LiveKit |
| [Configure Streaming Input](how-to/configure-llm.md#deployment-tuning-parameters) | Pipeline-to-LLM text prefill over the model sidecar's own `/v1/realtime` endpoint, not a client voice connection |
| [Frontend/Backend Live on Pipecat](../src/nemotron_voice_agent/pipecat/examples/frontend_backend_live/README.md#configuration) | Choose a backend adapter and configure the talker and UI bot |
| [Frontend/Backend Live on LiveKit](../src/nemotron_voice_agent/livekit/examples/frontend_backend_live/README.md) | Run and configure the standalone gateway or the Café room scenario |
| [Configure Models (Generic Assistant on LiveKit)](../src/nemotron_voice_agent/livekit/examples/generic_assistant/README.md#configure-models) | Choose the ASR, LLM, and TTS models of the Generic Assistant on LiveKit per profile |
| [Phone Calls (SIP)](../src/nemotron_voice_agent/livekit/examples/generic_assistant/SIP.md) | Connect a phone number to the Generic Assistant on LiveKit |
| [Connect an Agent Harness](how-to/connect-an-agent-harness.md) | Deploy Hermes or another Agent Client Protocol (ACP) agent for the Frontend/Backend Live example's harness backend |

## Welcome Message

When a client connects, the bot greets the user and introduces itself before the user speaks. Disable the welcome message to have the bot wait for the user instead. This behavior applies to the Generic, Multilingual, Omni, and Vision Assistant Subagents examples, and to the Frontend/Backend Live example's repository UI bot.

- **Per example (backend-only):** set `welcome_message: false` on an example under `pipecat.examples` in [`examples_registry.yaml`](../examples_registry.yaml). The default is `true` when the key is omitted.
- **Global override:** set `ENABLE_WELCOME_MESSAGE` in `.env`. When set, `ENABLE_WELCOME_MESSAGE` overrides every example's registry value. For example, the `generic-assistant/server-perf` profile uses it to disable the greeting.

```yaml
# examples_registry.yaml: keep one example quiet until the user speaks
pipecat:
  examples:
    generic-assistant:
      welcome_message: false
```

While the welcome message is enabled, the user is muted until the bot finishes its opening turn (`MuteUntilFirstBotCompleteUserMuteStrategy`), which prevents interruption. When you disable the welcome message, the pipeline removes that mute strategy because there is no first bot turn. The user is unmuted immediately.

## Performance Tuning

This section applies to the Pipecat examples. Pipeline tuning knobs (smart turn, chat-history window, audio buffering, transport) live in [Tune Pipeline Performance](how-to/tune-pipeline-performance.md). For benchmark results, refer to [Evaluation and Performance](04-evaluation-and-performance.md).
