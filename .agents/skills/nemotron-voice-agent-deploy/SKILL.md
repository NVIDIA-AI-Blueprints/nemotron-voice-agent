---
name: nemotron-voice-agent-deploy
description: Deploy and configure Nemotron Voice Agent using root Compose recipe profiles. Use when deploying, troubleshooting authentication and startup, or changing `.env`, prompts, default services, LLM settings, or speaker labels of a running deployment. Not for Pipecat version upgrades or `pipeline.py` changes (use nemotron-voice-agent-upgrade-pipecat), or for building a new voice-agent project (use nemotron-voice-agent-builder).
license: CC-BY-4.0 AND Apache-2.0
metadata:
  version: "2.4.0"
  author: NVIDIA Voice Agent Team <nemotron-voice-agent@nvidia.com>
  tags: [deployment, docker-compose, voice-agent, nemotron]
---

# Nemotron Voice Agent Deployment

`SKILL.md` is the decision tree. Open a reference only for the family or task you chose. Do not open the others.

## When to Use This Skill

Use this skill to bring up or tear down the Nemotron Voice Agent with a Docker Compose recipe profile. It covers choosing a cloud, `*/server`, `*/single-gpu`, or `*/dynamo` recipe, wiring the right credentials (`NVIDIA_API_KEY` plus an `nvcr.io` login for `*/server`, `HF_TOKEN` for `*/single-gpu`, and both for `*/dynamo`), inspecting host hardware, selecting a recipe, and troubleshooting startup or authentication failures.

This skill covers the Pipecat recipes. For the `generic-assistant-livekit` profiles, follow `src/nemotron_voice_agent/livekit/examples/generic_assistant/README.md`.

It also covers configuration changes to a running deployment (`.env`, prompts, default services, LLM settings, speaker labels, exposed examples and transports) through `references/configure.md`.

Do not use this skill to change `pipeline.py` or migrate Pipecat versions (use `nemotron-voice-agent-upgrade-pipecat`), or for work unrelated to this blueprint.

## Rules

- Run commands from the repository root that contains `docker-compose.yml`. Use Docker Compose.
- Specify **exactly one recipe**. Each profile is a complete recipe. `docker compose up` with no profile is a no-op. Never combine two recipes. `tracing` and `turn` compose orthogonally with any Pipecat recipe. The optional LLM sidecar profiles `nemotron-35-super-vl`, `nemotron-35-super-vl-single-gpu`, `nemotron-35-bolt-single-gpu`, `nemotron-35-bolt-e4b`, and `nemotron-35-bolt-e4b-single-gpu` are added next to a matching recipe (refer to `references/configure.md`). None of these are recipes.
- The optional `transcribe-asr` sidecar runs with `generic-assistant/server` or `multilingual-assistant/server`. The optional `transcribe-asr-single-gpu` sidecar runs with `generic-assistant/single-gpu` or `multilingual-assistant/single-gpu`. Neither is a recipe. Refer to `references/configure.md` for setup, `references/server.md` for server GPU placement, and `references/single-gpu.md` for single-GPU memory.
- Preserve existing `.env`. Create it only if missing: `test -f .env || cp .env.example .env`.
- Use `references/configure.md` for `.env`, catalog, setting, or prompt changes. Do not write host-specific vLLM flags into `.env`.
- Recipe names: `<example>` = cloud NVCF, `<example>/server` = local NIM on a **workstation** (not DGX Spark, not Jetson Thor), `<example>/single-gpu` = local vLLM + NeMo-Speech.cpp. `generic-assistant/server-perf` is a 4-GPU Blackwell workstation load benchmark with a pinned NVFP4 TP2 LLM profile. The browser UI also works with it on WebRTC and WebSocket. Older hardware requires a compatible TP2 profile. Refer to `benchmarking_tools/scaling-perf/README.md`. `generic-assistant/dynamo` and `multilingual-assistant/dynamo` are workstation recipes with the LLM on NVIDIA Dynamo and the Server ASR and TTS NIMs. Refer to `references/recipes.md`.
- Each Pipecat recipe sets `EXAMPLE_SELECTION` to its own example. To show the example selector in the UI, set `EXAMPLE_SELECTION=all` in `.env` or the shell before `up`. Only the chosen recipe's sidecars start, so the other examples work only when their services are reachable, and `/v1/live` is not served. `generic-assistant/server-perf` always serves `generic-assistant`. Host-native `uv run nva-pipecat` reads `pipecat.selection` in `examples_registry.yaml` instead.
- Generic, Multilingual, Omni, and Frontend/Backend `/single-gpu` support compatible workstations, DGX Spark, and Jetson Thor. `omni-assistant-subagents/single-gpu` is **not supported on Jetson Thor** (workstation and DGX Spark only). On Thor, that example is cloud-only (`omni-assistant-subagents`). Orin-class Jetson is unsupported (the model does not fit). Do not infer fit from the platform name. Complete memory-fit first. The single-GPU compose files detect product and compute capability. Do not set those by hand.

## Auth (Do Not Mix)

| Recipe family | `.env` key | `docker login nvcr.io` |
| --- | --- | --- |
| Cloud (`<example>`) | `NVIDIA_API_KEY` (NVCF) | **No** |
| Server (`<example>/server`, including `server-perf`) | `NVIDIA_API_KEY` (NGC + NIM) | **Yes**, before `up` |
| Single-GPU (`<example>/single-gpu`) | `HF_TOKEN` (Hugging Face download speed / rate limits) | **No**. Do not use `NVIDIA_API_KEY`. |
| Dynamo (`<example>/dynamo`) | `NVIDIA_API_KEY` for the NIMs and `HF_TOKEN` for the Lightning weights | **Yes**, before `up` |

`HF_TOKEN` is not a substitute for `NVIDIA_API_KEY`. The reverse is also false. `TURN_USERNAME` and `TURN_PASSWORD` are required only with `--profile turn`.

Server NGC login:

```bash
set -a; . ./.env; set +a
printf '%s' "$NVIDIA_API_KEY" | docker login nvcr.io --username '$oauthtoken' --password-stdin
```

## Deploy

### 1. Inspect Hardware

```bash
cat /sys/class/dmi/id/product_name 2>/dev/null || true
cat /proc/device-tree/model 2>/dev/null || true
nvidia-smi --query-gpu=index,name,memory.total,memory.free,compute_cap --format=csv,noheader
free -h
```

### 2. Choose One Recipe

Choose **one** recipe from `references/recipes.md`. Hardware only tells you what *can* run:

- Cloud: needs `NVIDIA_API_KEY`. It is the fallback when local VRAM is not enough.
- `server`: workstation NIM only. **Not supported on DGX Spark or Jetson Thor.** If the hardware readout is Spark or Thor, do not open `references/server.md`. Use `single-gpu` or cloud. On a workstation: NGC login + `references/server.md`.
- `single-gpu`: one GPU (workstation, DGX Spark, Jetson Thor). Needs `HF_TOKEN` + `references/single-gpu.md`. Exception: `omni-assistant-subagents/single-gpu` is **not supported on Jetson Thor**. Use cloud.
- `dynamo`: Generic and Multilingual only, on a workstation GPU with compute capability 8.9 or newer (Ada, Hopper, Blackwell) and at least 64 GB. **Not supported on DGX Spark or Jetson Thor.** Offer it when the user asks for NVIDIA Dynamo. Needs NGC login + `HF_TOKEN` + the Dynamo row in `references/recipes.md`. The first `up` builds the Dynamo image.

If more than one family is viable, present the options and let the user pick. Auto-select only when a single option is viable (for example no usable GPU → cloud).

### 3. Run the Matching Preflight

Apply **only** that family's preflight. Never run the other family's login or key checks.

### 4. Start the Recipe

```bash
docker compose --profile <recipe> up -d
```

Add `--profile tracing` (Phoenix) freely. Add `--profile turn` only after `references/turn.md`. Use `--build` only after source or `Dockerfile` changes.

Local recipes: the first voice turn may be slow while GPU sidecars finish loading. If later turns are fast, the deploy is fine.

### 5. Verify the Deployment

```bash
docker compose ps
docker compose logs --tail 200 <app-or-sidecar>
```

For `*/dynamo`, wait until `dynamo-frontend` is healthy, then confirm the model and worker count with `curl -s localhost:18005/v1/models/nvidia/nemotron-3.5-lightning-30b-a3b/ready`. Each worker counts twice, once for chat and once for realtime. Loading the model takes several minutes on the first start.

UI is `https://<host>:7860/` by default, or `http://<host>:7860/` when `PIPELINE_TLS=false`.

Tear down with the same recipe: `docker compose --profile <recipe> down`. After a service rename, add `--remove-orphans`.

## References

Open only what the chosen family needs:

- Recipe table and sidecar names: `references/recipes.md`
- Server NIM profile selection: `references/server.md`
- Single-GPU memory-fit: `references/single-gpu.md`
- External clients: `references/turn.md`
- Configuration changes to a running deployment: `references/configure.md`
