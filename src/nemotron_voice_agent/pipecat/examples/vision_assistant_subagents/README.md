# Vision Assistant Subagents Example

Multi-agent cascaded voice pipeline built on Pipecat's built-in multi-agent framework (`pipecat.workers`). This example combines Nemotron streaming automatic speech recognition (ASR), a vision-language model (VLM), and Magpie text-to-speech (TTS). A transport agent owns I/O, ASR, and TTS. A speaker agent owns spoken output, while background worker agents handle uploaded media, live webcam vision, and deliberate reasoning. This split keeps the voice conversation responsive while specialized agents analyze uploaded media and live webcam frames or escalate difficult turns to a reasoning pass.

The pattern divides responsibility across five workers (`VisionTransportAgent`, `SpeakerVisionAgent`, `MediaAnalyzerWorker`, `WebcamAgent`, and `ThinkerWorker`) over a shared `WorkerBus` with explicit dispatch and acknowledgement points. It showcases agent boundaries and prompt separation, visual barge-in, deferred media dispatch, rolling webcam scene summaries, on-demand high-resolution capture, proactive hand-gesture behavior, streaming audio turn detection and voice emotion adaptation (`audio_turns`), and UI capability declarations for attachments and webcam support.

The following diagram shows the Vision Assistant Subagents architecture.

![Vision Assistant Subagents architecture](images/vision-subagent-example.jpeg)

## Default Models

The `services` lists under `pipecat.examples.vision-assistant-subagents` in [`examples_registry.yaml`](../../../../../examples_registry.yaml) resolve to the following default models for each profile. Service entries live in the root [`services.yaml`](../../../../../services.yaml).

| Profile | ASR | VLM | TTS |
| --- | --- | --- | --- |
| Cloud | Nemotron ASR Streaming English | Nemotron 3.5 Bolt E4B | Magpie TTS Multilingual |
| Server | Nemotron ASR Streaming English NIM | Nemotron 3.5 Bolt E4B NIM | Magpie TTS Multilingual NIM |
| Single GPU | Nemotron ASR Streaming English through NeMo-Speech.cpp | Nemotron 3.5 Bolt E4B through vLLM | Magpie TTS Multilingual through NeMo-Speech.cpp |

The example supports four VLMs in the Services tab: **Nemotron 3.5 Bolt E4B** (`nemotron-bolt-4b`, default), **Nemotron 3.5 Bolt 74B A9B** (`nemotron-bolt-74b`), **Nemotron 3 Nano Omni 30B A3B Reasoning** (`nemotron-omni-nvfp4`), and **Nemotron 3.5 Super VL 120B A12B** (`nemotron-super`). All workers share the active VLM and apply role-specific prompts and reasoning settings. For TTS, you can also select **Chatterbox TTS Multilingual** (`chatterbox-multilingual-tts`) or **Magpie TTS Zeroshot** (`magpie-zeroshot-tts`) when their endpoints are available.

## Running the Example

This example runs with **Cloud**, **Server** (NIM ASR, Bolt E4B NIM, and Magpie TTS NIM, recommended for scaling), and universal **Single GPU** profiles. Server is workstation-only (not DGX Spark or Jetson Thor). The Single GPU profile covers compatible workstations, DGX Spark, and Jetson Thor. Refer to the [Getting Started guide](../../../../../docs/01-getting-started.md) for prerequisites and hardware details. Run every command from the repository root.

1. Create `.env` only if it does not exist:

   ```bash
   test -f .env || cp .env.example .env
   ```

2. Set `NVIDIA_API_KEY` in `.env` for Cloud or Server, or set `HF_TOKEN` for Single GPU. The Single GPU vLLM service downloads Nemotron 3.5 Bolt E4B weights from Hugging Face.
3. [Log in to the NGC registry](../../../../../docs/01-getting-started.md#log-in-to-the-ngc-registry) for Server only.
4. Download the speech assets for Single GPU only. Run the script as your regular user, not with `sudo`.

   ```bash
   bash scripts/download-nemo-speech-models.sh
   ```

5. Start one recipe from the table. Substitute its profile for `<recipe>`.

   ```bash
   docker compose --profile <recipe> up -d
   ```

   Each recipe starts the following services:

   | Recipe profile | App service | Shared sidecars pulled from `docker/sidecars/` |
   | --- | --- | --- |
   | `vision-assistant-subagents` | `vision-assistant-subagents` | None (cloud NVCF) |
   | `vision-assistant-subagents/server` | `vision-assistant-subagents-server` | `nemotron-asr-streaming-english`, `nemotron-35-bolt-e4b`, `magpie-multilingual-tts-service`, `dialog-dcn` |
   | `vision-assistant-subagents/single-gpu` | `vision-assistant-subagents-single-gpu` | `nemo-speech-asr-frontend-backend`, `nemotron-35-bolt-e4b-vllm`, `nemotron-35-decision-vllm`, `dialog-dcn`, `nemo-speech-tts` |

6. Open the UI at `https://localhost:7860/`. Keep TLS enabled for browser UI and webcam testing. Setting `PIPELINE_TLS=false` serves plain HTTP for headless performance and API testing. For plain-HTTP browser testing, refer to [Browser Access](../../../../../docs/06-troubleshooting.md#browser-access).
7. Select **Connect**.
8. Allow microphone access if prompted. Allow camera access if you plan to test live webcam vision.
9. Ask a question. Expect a spoken reply from the speaker agent.
10. Select **Disconnect** to end the session.
11. Stop the deployment with `docker compose --profile <recipe> down` using the same recipe.

For a [host-native run](../../../../../docs/01-getting-started.md#optional-local-development-without-docker), set `pipecat.selection` to `vision-assistant-subagents` in [`examples_registry.yaml`](../../../../../examples_registry.yaml).

## Optional Decision Services

- **Text Decisions (`nemotron-35-decision-vllm`, port `18006`, ~10 GiB VRAM):** Included in `vision-assistant-subagents/single-gpu` (supports SM80+ GPUs, native NVFP4 on Blackwell SM100+ / DGX Spark / Jetson Thor). Routes user turns (`respond`, `think`, `analyze_attachment`, `capture_highres`, `clarify`) via `/v1/systemone`. When unavailable (for example on Cloud or Server), the Speaker automatically falls back to its built-in JSON action-envelope routing. When cold-starting alongside Bolt E4B on a single GPU, set `VLLM_VRAM_HEADROOM_MIB=14336` in `.env` so Bolt E4B leaves enough free VRAM for Decision 8B without blocking startup.
- **Audio Decisions (`dialog-dcn`, port `8610`, ~13 GiB VRAM):** Included in `vision-assistant-subagents/server` and `vision-assistant-subagents/single-gpu`. Replaces Smart Turn with streaming audio turn detection and voice emotion adaptation. Toggle **Audio decision model** in the browser UI's settings panel and tune threshold / silence fallback live in the **Audio Decisions** panel.

## Customization

The following files define the pipeline, subagents, routing rules, and prompts for this example.

| Path | Role |
| --- | --- |
| `pipeline.py` | Entry point that wires the five workers into a `WorkerRunner` over a shared `WorkerBus`. |
| `subagents/speaker/agent.py` | `SpeakerVisionAgent` and `SubagentsSpeakerVisionService`. Offloads per-turn action routing to the `text-decisions` slot so the Speaker streams plain text directly with a lean prompt. |
| `subagents/transport/agent.py` | `VisionTransportAgent` for transport I/O, Nemotron streaming ASR, TTS, visual barge-in, analyzer dispatch, and the pinned subagent state board. |
| `subagents/media_analyzer/agent.py` | `MediaAnalyzerWorker` (`vision_media_analyzer`) for uploaded image, audio, and video attachments. Uses the VLM for visual content and Nemotron ASR (`speech_transcript.py`) for speech in audio and video files. |
| `subagents/webcam/agent.py` | `WebcamAgent` (`vision_webcam`) for rolling scene summaries and gesture signals from live webcam frames. |
| `subagents/thinker/agent.py` | `ThinkerWorker` (`vision_thinker`) that reruns difficult or low-confidence turns with reasoning enabled. |
| `subagents/vlm_client.py` | Shared OpenAI-compatible multimodal client used by the background VLM workers. |
| `media_dispatch_processor.py` | Frame processor that defers analyzer dispatch until the speaker acknowledgement closes. |
| `subagents.yaml` | Source of truth for worker IDs (`vision_media_analyzer`, `vision_webcam`, `vision_thinker`), capabilities, routing rules, reasoning modes, reasoning budgets, and UI labels. |
| `prompts.yaml` | Example-local prompt catalog with the top-level `vision_subagents_assistant` prompt and per-agent prompts under `agent_prompts`. |

The example declares `capabilities: [attachments, webcam, audio_turns]` under `pipecat.examples.vision-assistant-subagents` in [`examples_registry.yaml`](../../../../../examples_registry.yaml). The registry gates both the matching UI surfaces and the `upload-*` messages: `VisionTransportAgent` builds its upload receiver from that entry, so removing a capability turns off its uploads as well.

Uploads travel over the session's own RTVI connection (WebRTC data channel or WebSocket), so they reach the bot's process at any `UVICORN_WORKERS` value. The protocol is defined in `runtime/session_uploads.py`.

| Client message | Purpose |
| --- | --- |
| `upload-start` | `{upload_id, target, name, content_type, total_bytes, kind?, request_id?}` where `target` is `attachment`, `webcam-frame`, or `webcam-capture`. |
| `upload-chunk` | `{upload_id, seq, data}` with base64 data chunks arriving in order from `0`. |
| `upload-end` | `{upload_id}` stores the payload and replies with an `upload-ack` or `upload-error` server message. |
| `upload-abort` | `{upload_id}` drops an aborted upload without a reply. |

`GET /api/webcam-config` returns the browser's webcam capture defaults.

## Tips and Best Practices

Follow these guidelines when extending or deploying this example.

- **Keep the voice loop responsive.** Media, webcam, and reasoning analysis run as separate worker agents so the transport and speaker agents never block on vision or reasoning work. Preserve that split when adding new capabilities.
- **Reuse the deferred-dispatch pattern.** `media_dispatch_processor.py` holds analyzer dispatch until the current spoken turn finishes, which avoids cutting the user off. Reuse it for any new asynchronous worker.
- **Size your GPU for the selected VLM.** Model selection, optional sidecar profiles (such as `nemotron-35-bolt-single-gpu` and `nemotron-35-super-vl-single-gpu`), and VRAM sizing are documented in [Configure LLM](../../../../../docs/how-to/configure-llm.md). For deployment and general failure modes, refer to the [Troubleshooting guide](../../../../../docs/06-troubleshooting.md).
