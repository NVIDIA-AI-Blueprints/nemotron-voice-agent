# Recipes

Sidecars are the only per-example difference. Apply the same auth and preflight for the family. Do not invent extra steps.

`*/server` and `generic-assistant/server-perf` are **workstation only**. They are not supported on DGX Spark or Jetson Thor. On those hosts use `*/single-gpu` or cloud.

Every app service except the `*-dynamo` ones sets `SERVICE_RECIPE`. `server` and `single-gpu` pick that section of the root `services.yaml`, and `cloud` uses the `server` entries that declare `nvcf`. `examples_registry.yaml` lists the services each example offers.

| Recipe | App | Sidecars |
| --- | --- | --- |
| `generic-assistant` | `generic-assistant` | None |
| `generic-assistant/server` | `generic-assistant-server` | `nvidia-llm`, `nemotron-asr-streaming-english`, `magpie-multilingual-tts-service` |
| `generic-assistant/server-perf` | `generic-assistant-server-perf` | `nvidia-llm-perf`, `nemotron-asr-streaming-english-perf`, `magpie-multilingual-tts-service-perf` |
| `generic-assistant/single-gpu` | `generic-assistant-single-gpu` | `nvidia-llm-vllm-lightning`, `nemo-speech-asr` (ASR), `nemo-speech-tts` (TTS), `dialog-dcn` |
| `generic-assistant/dynamo` | `generic-assistant-dynamo` | `dynamo-frontend`, `dynamo-lightning-worker` (one vLLM worker on GPU `0`. To add workers, follow `docs/how-to/configure-llm.md#add-dynamo-workers`), `nemotron-asr-streaming-english`, `magpie-multilingual-tts-service`. Workstation only. Needs `NVIDIA_API_KEY` and `HF_TOKEN`. The app leaves `SERVICE_RECIPE` unset and picks the reachable `server` entries. |
| `multilingual-assistant` | `multilingual-assistant` | None |
| `multilingual-assistant/server` | `multilingual-assistant-server` | `nvidia-llm`, `nemotron-asr-streaming-multilingual`, `magpie-multilingual-tts-service` |
| `multilingual-assistant/single-gpu` | `multilingual-assistant-single-gpu` | `nvidia-llm-vllm-lightning`, `nemo-speech-asr-multilingual` (multilingual ASR), `nemo-speech-tts` (TTS) |
| `multilingual-assistant/dynamo` | `multilingual-assistant-dynamo` | `dynamo-frontend`, `dynamo-lightning-worker` (one vLLM worker on GPU `0`. To add workers, follow `docs/how-to/configure-llm.md#add-dynamo-workers`), `nemotron-asr-streaming-multilingual`, `magpie-multilingual-tts-service`. Workstation only. Needs `NVIDIA_API_KEY` and `HF_TOKEN`. Chat completions only. |
| `omni-assistant` | `omni-assistant` | None |
| `omni-assistant/server` | `omni-assistant-server` | `nvidia-llm-omni`, `magpie-multilingual-tts-service` |
| `omni-assistant/single-gpu` | `omni-assistant-single-gpu` | `nvidia-llm-vllm-omni`, `nemo-speech-tts` (TTS only) |
| `vision-assistant-subagents` | `vision-assistant-subagents` | None |
| `vision-assistant-subagents/server` | `vision-assistant-subagents-server` | `nemotron-asr-streaming-english`, `nemotron-35-bolt-e4b`, `magpie-multilingual-tts-service`, `dialog-dcn` |
| `vision-assistant-subagents/single-gpu` | `vision-assistant-subagents-single-gpu` | `nemo-speech-asr-frontend-backend` (ASR, network alias `nemo-speech-asr`), `nemotron-35-bolt-e4b-vllm`, `nemo-speech-tts` (TTS, network alias `nemo-speech`), `dialog-dcn`, `nemotron-35-decision-vllm` |
| `frontend-backend-live` | `frontend-backend-live` | None |
| `frontend-backend-live/server` | `frontend-backend-live-server` | `nvidia-llm`, `nemotron-35-super-vl`, `nemotron-asr-streaming-english`, `magpie-multilingual-tts-service` |
| `frontend-backend-live/single-gpu` | `frontend-backend-live-single-gpu` | `nvidia-llm-vllm-lightning-frontend-backend`, `nemo-speech-asr-frontend-backend` (ASR, network alias `nemo-speech-asr`), `nemo-speech-tts` (TTS, network alias `nemo-speech`) |

`generic-assistant/single-gpu`, `vision-assistant-subagents/server`, and `vision-assistant-subagents/single-gpu` start the audio decision service on GPU `0` without extra profiles. `generic-assistant/server` leaves it opt-in via `--profile audio-decisions` so the default NIMs fit on an 80 GB GPU. `vision-assistant-subagents/single-gpu` also starts `nemotron-35-decision-vllm` on GPU `0`. Cloud does not start either service.

- `audio-decisions` uses `dialog-dcn` on host port `8610`. Add `--profile audio-decisions` to `down` too, or the sidecar keeps running. By default, Silero detects speech and Dialog-DCN detects turn endings and voice emotion. You can turn off audio decisions in the browser.
- `text-decisions` uses `nemotron-35-decision-vllm` on host port `18006` for `/v1/systemone` turn-action routing.

`NVIDIA_API_KEY` is required for cloud-only, `*/server`, and `generic-assistant/server-perf`. `HF_TOKEN` is required for `*/single-gpu`. NVIDIA Cloud entries appear only when `NVIDIA_API_KEY` is set. Host-native `uv run` leaves `SERVICE_RECIPE` unset and picks the section whose sidecars are reachable.

UI is `https://<host>:7860/` by default, or `http://<host>:7860/` when `PIPELINE_TLS=false`.

## Example Deltas

Do not treat these as extra preflights.

- **Generic:** cascaded NVIDIA STT, NIM/vLLM LLM, NVIDIA TTS, with function calling.
- **Omni:** Nemotron 3 Nano Omni handles ASR and LLM in one multimodal chat-completions call. No ASR sidecar. Magpie or `nemo-speech-tts` speaks the reply. First vLLM start downloads `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4` from Hugging Face (`HF_TOKEN`) and can take ~30 minutes. Orin-class Jetson is unsupported.
  - Server NIM health: `curl -f http://localhost:18002/v1/health/ready`
  - Single-GPU vLLM health: `curl -f http://localhost:8002/health`
- **Vision Assistant Subagents:** cascaded Nemotron streaming ASR, vision-language model (VLM, defaults to Nemotron 3.5 Bolt E4B), and Magpie TTS. Five Pipecat workers (transport, speaker, media analyzer, webcam, thinker) share a `WorkerBus`. Declares `capabilities: [attachments, webcam, audio_turns]` in `examples_registry.yaml`. Uploads arrive as `upload-*` RTVI client messages on the session connection; `GET /api/webcam-config` returns capture defaults. Single-GPU covers compatible workstations, DGX Spark, and Jetson Thor.
  - App logs should show `Starting Vision Assistant Subagents pipeline (prompt=..., agents=transport,speaker,media,webcam,thinker)`.
  - Webcam config: `curl -fk https://<host>:7860/api/webcam-config`
  - Missing webcam/attachment UI → `EXAMPLE_SELECTION` is not `vision-assistant-subagents`, or the registry lost those capabilities.
  - Webcam uploads fail silently → page is not HTTPS (`PIPELINE_TLS=true`) and not `http://localhost`.
  - Media analyzer never runs after upload → speaker did not choose `analyze_attachment`. Look for `Speaker turn:` with `action=analyze_attachment` in app logs. If absent, `src/nemotron_voice_agent/pipecat/examples/vision_assistant_subagents/prompts.yaml` was overridden.
- **Frontend/Backend Live:** the recipes serve the Live API at `/v1/live` when `.env` sets `LIVE_API_TOKEN`, or `LIVE_ENABLED=true` to serve it without a token. Each recipe's app service sets `EXAMPLE_SELECTION` to `frontend-backend-live`, so do not override it in `.env` or the shell. With `all`, or more than one Uvicorn worker, no Live route is served. Check it with `curl -fk https://<host>:7860/v1/live/info`, adding `-H "Authorization: Bearer <LIVE_API_TOKEN>"` when a token is set. Without a token, `<host>` must be an IP address, `localhost`, or a name in `allowed_hosts` under `live.settings` in `examples_registry.yaml`. The backend adapter comes from `core.backend.adapter` in the `config` block of the `frontend-backend-live` entry in `examples_registry.yaml` (`llm` by default, or `llm-agent` or `harness`, each together with `core.delegation.result_format: speak_display`). Restart the app service after you change it.
  - `frontend-backend-live/server`: the talker runs on the Lightning NIM on GPU `0`, and the backend defaults to the Nemotron 3.5 Super VL NIM (`nemotron-super`) with reasoning enabled, which the recipe starts on GPUs `1` and `2`. The workstation needs three GPUs. When the Super VL NIM is not running, the backend runs on the Lightning NIM.
- **`generic-assistant/server-perf`:** four-GPU Blackwell layout, pinned NVFP4 TP2 LLM profile, 200 Uvicorn workers. The browser UI also works with it on WebRTC and WebSocket. On older hardware, select a compatible TP2 profile first. See `benchmarking_tools/scaling-perf/README.md`.
