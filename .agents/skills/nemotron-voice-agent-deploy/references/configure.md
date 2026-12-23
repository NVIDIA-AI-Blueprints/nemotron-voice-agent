# Configure a Running Deployment

Open this file only to change the configuration of a deployed agent. Edit the smallest surface that satisfies the request and preserve unrelated keys and comments.

## Where Configuration Lives

| File | Owns |
| --- | --- |
| `.env` | Feature flags, tracing, chat history, audio debugging, buffering, supported vLLM memory overrides |
| `examples_registry.yaml` | `pipecat.selection` (`all` or one example id, overridden by the `EXAMPLE_SELECTION` env var that each Compose app service sets), `pipecat.transports`, and per example under `pipecat.examples.<example>`: `services` (offered keys per slot, first available is the default), `settings.<slot>.<key>` (setting defaults), `categories.<slot>` (slot reads another catalog category), `defaults.prompt`, and, on `frontend-backend-live` only, `live` and `config` (below) |
| `services.yaml` | Built-in LLM, ASR, and TTS entries under `server` (NIM) and `single-gpu` (vLLM and NeMo-Speech.cpp). An entry with `nvcf` is also served by NVIDIA Cloud |
| `settings.yaml` | Editable LLM setting profiles referenced by `settings: <profile>` in `services.yaml` |
| `src/nemotron_voice_agent/pipecat/examples/<package>/prompts.yaml` | Built-in prompts for that example |

The `frontend-backend-live` entry also has the following blocks:

- `prompt_catalog`: the default prompt catalog, `src/nemotron_voice_agent/core/fbl_prompts.yaml`.
- `live`: the Live API hooks `factory`, `describe`, and `core`, and the gateway's limits and lists under `live.settings`, such as `max_sessions` and `allowed_hosts`.
- `config`: the Live example's own settings. Their defaults live in the example's settings models.
  - `frontend`: the talker and the voice. `frontend.cascade.talker_style` names the style per `llm` services key: `json` by default, or `tools`.
  - `core`: the delegation core. `core.backend.adapter` is `llm`, `llm-agent`, or `harness`. With `llm-agent` or `harness`, also set `core.delegation.result_format: speak_display`. The harness defaults to `protocol: acp`. Refer to `docs/how-to/connect-an-agent-harness.md`. The Core uses the `agent_prompts.Core` entries in the prompt catalog.
  - `ui_bot`: the UI bot's channel and its core, with `ui_bot.core` merged over `core`.

Example ids map to packages under `src/nemotron_voice_agent/pipecat/examples/`: `generic-assistant` → `generic`, `multilingual-assistant` → `multilingual`, `omni-assistant` → `omni_assistant`, `vision-assistant-subagents` → `vision_assistant_subagents`, `frontend-backend-live` → `frontend_backend_live`.

## Validate

- Every key under an example's `services` exists in `services.yaml` for the active `SERVICE_RECIPE`, or has `nvcf` for the cloud recipe.
- Multilingual prompts pair with multilingual ASR (`nemotron-asr-streaming-multilingual`, `parakeet-rnnt`) and TTS (`magpie-multilingual-tts`, `magpie-zeroshot-tts`, `chatterbox-multilingual-tts`).
- Every TTS entry sets `synthesis_mode`: `stitched` for Magpie Multilingual and Magpie Zeroshot, `per_sentence` for Chatterbox.
- Local endpoints use Compose service names or aliases (`nvidia-llm:8000`, `nvidia-llm-vllm:8000`, `nvidia-llm-vllm-omni:8002`, `nemo-speech:50051`, `nemotron-asr-streaming-english:50052`, `magpie-multilingual-tts-service:50051`, and so on). Host-native runs rewrite them to `localhost`.
- Alternate local ASR and TTS (`parakeet-ctc-asr`, `parakeet-rnnt-asr`, `transcribe-asr`, `transcribe-asr-single-gpu`, `chatterbox-tts`, `magpie-zeroshot-tts` profiles) publish their own host ports, so they can run beside the default. Scale the default to zero only to free its GPU, for example `--scale magpie-multilingual-tts-service=0`.
## Apply

- `.env` change: re-run `docker compose --profile <recipe> up -d` with the same overlays (`tracing`, `turn`). The environment is read at container start.
- YAML change: `docker compose restart <app-service>`, then refresh the browser. `./src` and the root YAML files are bind-mounted, so no rebuild is needed.
- Dependency, `Dockerfile`, or `pipeline.py` import changes: add `--build`.
- UI-only services and prompts stay in browser localStorage. Write only repository files.

## Examples

- **Switch the default LLM:** move the key to the front of the example's `services.llm`, for example `llm: [nemotron-super, nemotron-lightning]`. Restart the app service. The key must also have a running sidecar, or the Services tab hides it and the next visible entry stays the default.
- **Run Nemotron 3.5 Super VL (Generic and Multilingual Assistants):** available on NVIDIA Cloud (`nemotron-super` when `NVIDIA_API_KEY` is set) or as a self-hosted sidecar. Server: `docker compose --profile <example>/server --profile nemotron-35-super-vl up -d`, which serves the NIM on GPUs `1` and `2`. Single-GPU: `docker compose --profile <example>/single-gpu --profile nemotron-35-super-vl-single-gpu up -d --scale nvidia-llm-vllm-lightning=0`, which needs a Blackwell workstation, DGX Spark, or Jetson Thor with at least 78 GiB usable memory. It requires `HF_TOKEN` for model download. Then select `nemotron-super` in the Services tab before connecting. Use the same `--profile` flags on `down`, without `--scale`. Refer to `docs/how-to/configure-llm.md#run-nemotron-35-super-vl`.
- **Run Nemotron 3.5 Bolt 74B (Generic and Multilingual Assistants):** single-GPU only, because no NIM exists for Bolt 74B. Run `docker compose --profile <example>/single-gpu --profile nemotron-35-bolt-single-gpu up -d --scale nvidia-llm-vllm-lightning=0`, which needs a Blackwell workstation GPU (SM120) or DGX Spark (SM121) with at least 32 GiB usable memory. It requires `HF_TOKEN` for model download. Then select `nemotron-bolt-74b` in the Services tab before connecting. Use the same `--profile` flags on `down`, without `--scale`. Refer to `docs/how-to/configure-llm.md#run-nemotron-35-bolt-74b`.
- **Run Nemotron 3.5 Bolt E4B (Generic and Multilingual Assistants):** available on NVIDIA Cloud (`nemotron-bolt-4b` when `NVIDIA_API_KEY` is set) or as a self-hosted sidecar. Server: `docker compose --profile <example>/server --profile nemotron-35-bolt-e4b up -d --scale nvidia-llm=0`, which serves the NIM in place of the Lightning NIM. Single-GPU: `docker compose --profile <example>/single-gpu --profile nemotron-35-bolt-e4b-single-gpu up -d --scale nvidia-llm-vllm-lightning=0`, which needs at least 24 GiB usable memory and `HF_TOKEN`. Then select `nemotron-bolt-4b` in the Services tab before connecting. Use the same `--profile` flags on `down`, without `--scale`. Refer to `docs/how-to/configure-llm.md#run-nemotron-35-bolt-e4b`.
- **Run Nemotron 3.5 Transcribe (Generic and Multilingual Assistants):** for Generic Assistant, run `docker compose --profile generic-assistant/server --profile transcribe-asr up -d --scale nemotron-asr-streaming-english=0`. For Multilingual Assistant, run `docker compose --profile multilingual-assistant/server --profile transcribe-asr up -d --scale nemotron-asr-streaming-multilingual=0`. Both default server recipes place the LLM, ASR, and TTS on GPU `0`, so the scale option keeps the NIM ASR sidecar from using GPU memory next to Transcribe. The Transcribe sidecar uses GPU `1` and HTTP port `9002`. Confirm GPU `1` exists or change `device_ids` in `docker/sidecars/docker-compose.nemotron-transcribe.yaml` before starting. Then select **Nemotron 3.5 Transcribe** in **Services > ASR**. Use the same profiles on `down`, without `--scale`. Refer to `docs/how-to/configure-asr.md#hardware-requirements-and-deployment-configs`.
- **Run Nemotron 3.5 Transcribe on a single-GPU recipe:** run `bash scripts/download-transcribe-models.sh` once. It downloads about 22 GB from the public Hugging Face repository and picks the NVFP4 decoder on Blackwell GPUs or IQ4_NL on other GPUs. It writes to `models/transcribe`, or to `TRANSCRIBE_MODEL_LOC` when you set it. Use an absolute path for `TRANSCRIBE_MODEL_LOC`. Then run `docker compose --profile generic-assistant/single-gpu --profile transcribe-asr-single-gpu up -d`, or use `multilingual-assistant/single-gpu` for the Multilingual Assistant. Start it on a stopped stack so Lightning starts after Transcribe is healthy. To run only Transcribe, add `--scale nemo-speech-asr=0` (or `--scale nemo-speech-asr-multilingual=0` for Multilingual), which frees the streaming ASR memory and keeps the TTS running. Use the same `--profile` flags on `down`, without `--scale`. Then select **Nemotron 3.5 Transcribe** in **Services > ASR**. Refer to `docs/how-to/configure-asr.md#hardware-requirements-and-deployment-configs`.
- **Turn reasoning on for one service:** add `settings: {llm: {nemotron-lightning: {enable_thinking: true}}}` to the example. Restart the app service.
- **Add a multilingual persona prompt:** add it to the example's `prompts.yaml`, set it in `defaults.prompt`, and confirm multilingual ASR and TTS lead the example's `services`. Restart the app service.
- **Configure a custom Live catalog or reconnect:** Refer to [Configure Prompts](../../../../docs/how-to/configure-prompts.md#frontendbackend-live-prompt-catalog) and [Use the Live Gateway](../../../../docs/how-to/use-live-gateway.md#resume-a-dropped-websocket-call).
- **Word-level TTS input streaming:** `NvidiaWordTTSService` is a source-level opt-in. Change only the import and constructor in `pipeline.py` as documented in `docs/how-to/configure-tts.md#word-level-input-streaming-and-timestamps`.
- **Turn speaker labels on:** Generic Assistant only, with an ASR entry that sets `speaker_diarization_supported: true`, for example `nemotron-asr-streaming-english`. In the browser, switch **Speaker Labels** > **Diarization** before you connect. To set the default for API clients, set `ENABLE_SPEAKER_DIARIZATION=true` in `.env` and re-run `docker compose --profile <recipe> up -d` with the same overlays. Verify with `docker compose logs <app-service> | grep "Speaker diarization enabled"`. On `generic-assistant/dynamo`, multi-speaker replies need **Streaming Input** off, because Dynamo does not accept `response_format` in realtime sessions yet. Refer to `docs/how-to/enable-speaker-labels.md`.
## Troubleshooting

- **Change does not appear in the UI** -> restart the app service and refresh the browser.
- **Service missing from the Services tab** -> the key is not under the example's `services`, or it has no entry in the `services.yaml` section for the active `SERVICE_RECIPE`. Host-native runs list only reachable sidecars.
- **Local LLM returns 400 (`auto tool choice requires ...`) or speaks `<think>`** -> the reasoning and tool-call parsers are missing. They are set in the `docker/sidecars/docker-compose.nemotron*.yaml` files. Parser names differ per model, so copy them from the model's own Compose file. Refer to `docs/06-troubleshooting.md`.
- **Raw vLLM lacks `nemotron_v3` or Super (`MIXED_PRECISION`) does not load** -> the vLLM image is older than the stock one. Use the image pinned in the matching Compose file: `vllm/vllm-openai:v0.31.0` for Lightning, Super VL, and Bolt E4B, and `vllm/vllm-openai:v0.32.0` for Bolt 74B.
- **No Speaker Labels panel** -> select Generic Assistant and an ASR entry that sets `speaker_diarization_supported: true` in `services.yaml`.
