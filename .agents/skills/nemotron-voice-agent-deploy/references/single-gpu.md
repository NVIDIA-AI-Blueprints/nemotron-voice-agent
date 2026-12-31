# Single-GPU Memory Fit

Use only for `*/single-gpu`. Skip for cloud and `*/server`.

Auth is in `../SKILL.md`. Use `HF_TOKEN` only. Do not require `NVIDIA_API_KEY` or `docker login nvcr.io`.

Generic, Multilingual, Omni, Vision Assistant Subagents, and Frontend/Backend cover compatible workstations, DGX Spark, and Jetson Thor. Orin-class Jetson is unsupported. The Lightning compose file (`docker/sidecars/docker-compose.nemotron35-lightning.yaml`), Bolt E4B compose file (`docker/sidecars/docker-compose.nemotron35-bolt-e4b.yaml`), and Omni compose file (`docker/sidecars/docker-compose.nemotron3-omni.yaml`) detect product and compute capability. Speech sidecars live in `docker/sidecars/docker-compose.nemo-speech-cpp.yaml`.

## Speech GGUFs

Once, from the repo root, as your user (not sudo):

```bash
bash scripts/download-nemo-speech-models.sh
```

The script reads `HF_TOKEN` from `.env` and also downloads Magpie TTS text-normalization grammars from the matching NeMo-Speech.cpp GitHub release. If `docker compose` already created `models/nemo-speech` as root, the script reclaims ownership automatically.

## Memory Fit

Derive vLLM `--gpu-memory-utilization` from **this host's** measured memory. Never copy a value from another platform or budget against advertised unified-memory size (for example 128 GB).

### 1. Record Available Memory

If the recipe already ran before the ASR and TTS split, run `docker compose --profile <recipe> --profile transcribe-asr-single-gpu down --remove-orphans` first. This removes the old combined speech container and any Transcribe container from an earlier run, which would otherwise keep their GPU memory.

Record CUDA-visible total and free memory plus host memory:

```bash
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader
free -b
awk '/MemTotal|MemAvailable/ {print}' /proc/meminfo
```

On DGX Spark and Jetson Thor, treat `MemAvailable` as the host-side limit because GPU, OS, containers, and page cache share unified memory. Use the smaller of CUDA-visible free memory and `MemAvailable`.

### 2. Measure the Speech Reservation

Start **only** the speech sidecars that the deployment runs, with the service names from `recipes.md`. Wait until they are loaded and warmed. Measure again. The drop is the speech reservation. Do not estimate from GGUF file sizes.

- Streaming ASR: start the ASR sidecar (for example `nemo-speech-asr`) and `nemo-speech-tts`.
- Omni recipes: these recipes have no ASR sidecar. Start `nemo-speech-tts` alone.
- Transcribe only: do not start the streaming ASR sidecar. Start `nemo-speech-tts` and `nemotron-transcribe-single-gpu` with the `transcribe-asr-single-gpu` profile. The measured drop then includes Transcribe, and step 3 subtracts it once.

```bash
# Streaming ASR
docker compose --profile <recipe> up -d <asr-sidecar> nemo-speech-tts
# Omni
docker compose --profile <recipe> up -d nemo-speech-tts
# Transcribe only
docker compose --profile <recipe> --profile transcribe-asr-single-gpu up -d nemo-speech-tts nemotron-transcribe-single-gpu
```

### 3. Calculate the vLLM Budget

For `generic-assistant/single-gpu`, also measure the extra VRAM used by `dialog-dcn` on GPU `0`. Start it with `docker compose --profile generic-assistant/single-gpu up -d dialog-dcn` after measuring speech, and wait until `curl -f http://localhost:8610/docs` succeeds before you record the drop. Audio decisions target 13 GiB. For `vision-assistant-subagents/single-gpu`, start both `dialog-dcn` and `nemotron-35-decision-vllm` with `docker compose --profile vision-assistant-subagents/single-gpu up -d dialog-dcn nemotron-35-decision-vllm` after measuring speech, and sum their VRAM drop into `measured_decision_bytes`. Before you record a drop, wait until `dialog-dcn` answers `curl -f http://localhost:8610/docs`, and for Vision also until `nemotron-35-decision-vllm` answers `curl -f http://localhost:18006/health`, because compose returns before the models finish loading. `dialog-dcn` targets 13 GiB, and `nemotron-35-decision-vllm` targets 10 GiB (clamped to `0.08` through `0.25` via `DECISION_GPU_MEMORY_UTILIZATION`). These targets do not guarantee that the full recipe fits. For other recipes, use zero for `measured_decision_bytes`.

Reserve extra memory for the OS, agent, CUDA context, request spikes, and model warm-up (`operational_headroom_bytes`). Calculate the remaining safe vLLM budget after normalizing values to bytes:

```text
safe_vllm_bytes =
  min(cuda_free_before_speech, host_mem_available_before_speech)
  - measured_speech_bytes
  - measured_decision_bytes
  - operational_headroom_bytes

gpu_memory_utilization =
  safe_vllm_bytes / cuda_total_bytes
```

`--gpu-memory-utilization` is a fraction of **total** CUDA-visible memory, not of memory left after speech. Round down, stay conservative, never exceed `0.90`. If any input is missing or there is no clear headroom, do not guess: use cloud or stop and ask.

### 4. Compare the Budget with the Recipe

Compare that budget with the vLLM recipe: `docker/sidecars/docker-compose.nemotron35-lightning.yaml` for cascaded examples, `docker/sidecars/docker-compose.nemotron3-omni.yaml` for Omni. For Bolt E4B, use `docker/sidecars/docker-compose.nemotron35-bolt-e4b.yaml`, which needs at least 24 GiB usable after `VLLM_VRAM_HEADROOM_MIB`. If the automatic plan leaves the wrong reserve for this host, set only the supported `.env` controls: `VLLM_VRAM_HEADROOM_MIB` or, when an explicit fraction is required, `VLLM_GPU_MEMORY_UTILIZATION`. If the model does not fit with safe headroom, use cloud. When the `transcribe-asr-single-gpu` profile is on, Transcribe takes about 26 GiB more before Lightning starts. Step 2 already includes it in the measured speech reservation. On a workstation GPU, Lightning waits for Transcribe to be healthy and then sizes its memory from the free memory that remains, so measure free memory after Transcribe loads. This applies when `VLLM_GPU_MEMORY_UTILIZATION` is unset. When you set it, that value replaces the calculated fraction. The 28 GiB minimum still applies, and the fraction is not checked against the remaining free memory. DGX Spark and Jetson Thor do not size from free memory. Lightning uses a fixed `--gpu-memory-utilization` of `0.35` there.

### 5. Verify the Warm Stack

After `up`, a healthy container is not proof of fit. Warm ASR, TTS, and vLLM, and then complete a spoken turn while watching memory. On OOM, allocation failure, or swap pressure, lower utilization in `0.05` steps and repeat.

The Lightning Compose matrix selects the following model and precision automatically:

- DGX Spark: NVFP4.
- Blackwell workstation: NVFP4 with DFlash speculative decoding.
- Jetson Thor: NVFP4 without a draft model.
- Ada/Hopper workstation: NVFP4 checkpoint served as W4A16 via Marlin.
- Older compute capabilities: unsupported → cloud.

The `frontend-backend-live/single-gpu` recipe runs `nvidia-llm-vllm-lightning-frontend-backend` with `VLLM_USE_V2_MODEL_RUNNER: "0"` (Model Runner V1), so DGX Spark and Blackwell workstations serve NVFP4 there without DSpark or DFlash speculative decoding.

Lightning vLLM health: `curl -f http://localhost:18000/health`. The same server serves chat completions and OpenAI Realtime text sessions for streaming input at `ws://localhost:18000/v1/realtime`.

For `generic-assistant/single-gpu` and `vision-assistant-subagents/single-gpu`, also check `dialog-dcn` with `curl -f http://localhost:8610/docs`. For `vision-assistant-subagents/single-gpu`, also check `nemotron-35-decision-vllm` with `curl -f http://localhost:18006/health`.

The Bolt E4B command scales Lightning to zero, so port `18000` does not answer. Bolt E4B vLLM health: `curl -f http://localhost:18004/health`.

Omni examples use the hardware selection in `docker/sidecars/docker-compose.nemotron3-omni.yaml`. Omni vLLM health: `curl -f http://localhost:8002/health`.

## Failures

- Hang or OOM → GGUFs are missing, or `--gpu-memory-utilization` was not sized with the speech sidecars loaded. Follow the memory-fit procedure and use the documented `.env` controls when an override is required.
- `Engine core initialization failed` in a vLLM service, or `Free memory on device ... is less than desired GPU memory utilization` on Jetson Thor after a vLLM stopped or crashed → reclaim page cache and retry:

```bash
free -h
sudo sync && sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'
docker compose --profile <recipe> up -d
```

- Lightning `max_num_seqs (256) exceeds available Mamba cache blocks` on vLLM startup → `--gpu-memory-utilization` is too **low** for the recipe's 256 sequences. On workstations, raise `VLLM_GPU_MEMORY_UTILIZATION` or unset it so the planner sizes it. DGX Spark and Jetson Thor fix utilization at `0.35`, so lower `--max-num-seqs` with a Compose override instead.
- Omni `No available memory for the cache blocks` on vLLM startup → `--gpu-memory-utilization` is too **low** (no room for KV cache after weights). Raise it. Do not lower it. True CUDA OOM during load is the opposite: the fraction collides with another process on the same GPU. Lower `--gpu-memory-utilization` or `--max-model-len`, or move TTS off that GPU.
