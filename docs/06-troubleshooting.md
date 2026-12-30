# Troubleshooting

Known issues and fixes for **startup and deployment** of the Nemotron Voice Agent. Find your symptom in the **Error** column, apply the **Cause & fix**, and follow the **Reference** for depth.

## Containers and First Run

| Error / symptom | Cause & fix | Reference |
|-----------------|-------------|-----------|
| `docker compose up` does nothing | No profile selected. Every deployment needs exactly one recipe profile, for example `--profile generic-assistant`. The no-profile no-op is intentional. | [Getting Started → Docker Based Deployment](01-getting-started.md#docker-based-deployment) |
| First deploy takes 30–60 minutes | Expected. Images and models download on first run. | [Getting Started](01-getting-started.md#docker-based-deployment) |
| First voice turn slow on local recipes, later turns fast | Expected warmup while GPU LLM sidecars load. The deploy is healthy if later turns are fast. | [Getting Started](01-getting-started.md#docker-based-deployment) |
| A local LLM / ASR / TTS is missing from the Services tab | Check that the example lists the service in `examples_registry.yaml` and that its sidecar is running (`docker compose ps`). For `*/dynamo` profiles and host-native runs, check `SERVICE_RECIPE` in `.env`. Remove a previous `cloud` setting or set it to `auto` to detect reachable sidecars. Restart the host-native app or recreate the Dynamo app container after changing its environment. | [Configure Services](how-to/configure-services.md#how-the-active-recipe-selects-entries) |
| NVIDIA Cloud services are missing from the Pipecat Services tab | Check whether `NVIDIA_API_KEY` is unset, empty, or `not-needed`. Cloud catalog entries (`server` entries with `nvcf`) stay hidden until a real key is set. Expected on `*/single-gpu` recipes, which require `HF_TOKEN` instead. Cloud, Server, Performance Server, and Dynamo recipes require `NVIDIA_API_KEY`. | [Configure Services](how-to/configure-services.md) |
| ASR/TTS sidecar image fails to pull (`*/server` or `server-perf`) | Log in to `nvcr.io` with an `NVIDIA_API_KEY` that has access to the image. Single-GPU recipes require `HF_TOKEN` and do not use `nvcr.io` login. The active image is set in the matching compose file. | [`docker/`](../docker/) compose files |
| `mkdir: Permission denied` on `models/nemo-speech` | Docker created the bind-mount as root because the host path was missing. Do **not** use `sudo`. Re-run `bash scripts/download-nemo-speech-models.sh` as your user. It reclaims ownership. | [Getting Started](01-getting-started.md#docker-based-deployment) |
| Download script: `Neither 'hf' nor 'uvx' is available` | Neither supported downloader is on `PATH`. Install the Hugging Face `hf` CLI or `uv` for `uvx`, and then rerun the script as your user without `sudo`. | [Getting Started](01-getting-started.md#docker-based-deployment) |
| Hugging Face `Permission denied` under `~/.cache/huggingface` | The vLLM sidecar bind-mounts that cache and writes as root. Re-run the download script as your user (it reclaims the cache) or `chown` it back to your user. | [Getting Started](01-getting-started.md#docker-based-deployment) |

<a id="local-llm-wont-start-self-hosted"></a>

## Local LLM Does Not Start (Self-Hosted)

| Error / symptom | Cause & fix | Reference |
|-----------------|-------------|-----------|
| `No available memory for the cache blocks` | The LLM's VRAM fraction is too **low**, leaving no room for the KV cache after the weights. Raise `NIM_KVCACHE_PERCENT` for NIM. For single-GPU vLLM, inspect the startup VRAM plan. Lower `VLLM_VRAM_HEADROOM_MIB` or set `VLLM_GPU_MEMORY_UTILIZATION` only after confirming enough memory remains for speech and the system. | [Configure LLM → VRAM](how-to/configure-llm.md#vram--hardware-support) · [NIM GPU memory](https://docs.nvidia.com/nim/large-language-models/latest/troubleshooting/memory.html) |
| LLM process killed / true CUDA OOM / latency degrades under load | Too much is running on one GPU. Put speech sidecars on a second GPU (their `device_ids`), reduce KV cache or context length, or lower batch size or precision. Confirm `NVIDIA_API_KEY` or `HF_TOKEN` so an authentication failure is not mistaken for OOM. | [Configure LLM → VRAM](how-to/configure-llm.md#vram--hardware-support) · [NIM GPU memory](https://docs.nvidia.com/nim/large-language-models/latest/troubleshooting/memory.html) |
| Startup fails CUDA-graph capture | The cache holds fewer Mamba blocks than `LLM_MAX_NUM_SEQS` sequences (Nemotron 3.5 Lightning is a hybrid Mamba model). Lower `LLM_MAX_NUM_SEQS`, for example to `64`–`128`. | [Configure LLM → Deployment tuning parameters](how-to/configure-llm.md#deployment-tuning-parameters) |
| `The quantization method modelopt is not supported … Minimum capability: 89. Current capability: 80` | The GPU does not meet the FP8 compute-capability requirement. Use a supported GPU and select a compatible model profile from the NIM support matrix. NVFP4 needs a Blackwell GPU or newer. | [Configure LLM → VRAM](how-to/configure-llm.md#vram--hardware-support) · [NIM support matrix](https://docs.nvidia.com/nim/large-language-models/latest/reference/support-matrix.html) |
| LLM weights fail to download (`*/single-gpu` vLLM recipes) | Set `HF_TOKEN` in `.env`. The raw-vLLM recipes pull the Nemotron weights from Hugging Face, which needs a valid token. | [Getting Started](01-getting-started.md#docker-based-deployment) · [Jetson Thor](03-jetson-thor.md) |
| `Unsupported GPU for Super single-GPU (needs Blackwell NVFP4)` | The single-GPU Super VL service requires Blackwell NVFP4. On Hopper, Ada, or Ampere it exits and restarts. Use the Super VL server NIM (`nemotron-35-super-vl`) with a matching profile: 1× H200, 2× H100 SXM5 80 GB, or 2× A100 80 GB. On 2× H100 PCIe 80 GB, automatic profile selection finds no matching manifest entry, so run `list-model-profiles` and set `NIM_MODEL_PROFILE` explicitly. L40 / L40S (Ada) GPUs have no listed Super VL NIM profile and are not supported for Super VL server deployment. | [Configure LLM → VRAM](how-to/configure-llm.md#vram--hardware-support) |
| `Not enough free memory for Super (need >= 78GiB …)` | Super VL needs at least 78 GiB usable after `VLLM_VRAM_HEADROOM_MIB`. Scale Lightning to zero (`--scale nvidia-llm-vllm-lightning=0`), stop other GPU workloads, then start it again. On Jetson Thor, a FlashInfer compile killed by the OOM killer (`ninja` exit 137) can leave memory pinned and make this check fail on every restart. Stop the container, drop the page cache, then start it again. The Thor recipe compiles one kernel at a time. | [Run Super VL](how-to/configure-llm.md#run-nemotron-35-super-vl) |
| `Unsupported GPU for Bolt single-GPU (needs SM120 or SM121)` | The Bolt 74B b12x kernels target only Blackwell workstation GPUs (SM120) and DGX Spark (SM121). On Jetson Thor, Hopper, Ada, Ampere, or Blackwell data center GPUs it exits and restarts. No NIM exists for Bolt 74B. Use a supported GPU, or use Lightning, Super VL, or Bolt E4B instead. | [Run Bolt 74B](how-to/configure-llm.md#run-nemotron-35-bolt-74b) |
| `Not enough free memory for Bolt (need >= 32GiB …)` | Bolt 74B needs at least 32 GiB usable after `VLLM_VRAM_HEADROOM_MIB`. Scale Lightning to zero (`--scale nvidia-llm-vllm-lightning=0`), stop other GPU workloads, or lower `VLLM_VRAM_HEADROOM_MIB`. Then start it again. | [Run Bolt 74B](how-to/configure-llm.md#run-nemotron-35-bolt-74b) |
| `Unsupported GPU for Bolt E4B single-GPU (needs SM80+)` | The Bolt E4B single-GPU service requires an Ampere (SM80) or newer GPU. Use a supported GPU or the NVIDIA Cloud `nemotron-bolt-4b` endpoint. | [Run Bolt E4B](how-to/configure-llm.md#run-nemotron-35-bolt-e4b) |
| `Not enough free memory for Bolt E4B (need >= 24GiB …)` | Bolt E4B needs at least 24 GiB usable after `VLLM_VRAM_HEADROOM_MIB`. Scale Lightning to zero (`--scale nvidia-llm-vllm-lightning=0`), stop other GPU workloads, or lower `VLLM_VRAM_HEADROOM_MIB`. Then start it again. | [Run Bolt E4B](how-to/configure-llm.md#run-nemotron-35-bolt-e4b) |
| `Free memory on device ... is less than desired GPU memory utilization` on Jetson Thor | A stopped or crashed vLLM can leave its memory held. `free -g` shows the memory as used with no process holding it, and the next vLLM start fails. Drop the page cache with `sudo sync && sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'`, then start the profile again. | [Jetson Thor](03-jetson-thor.md) · [Configure LLM → VRAM](how-to/configure-llm.md#vram--hardware-support) |
| `Ninja build failed` / `fp8_gemm_cutlass` killed during Super VL startup on Jetson Thor | FlashInfer JIT-compiles after the weights are resident in unified memory. Parallel `nvcc` jobs exhaust that memory. The Thor recipe sets `MAX_JOBS=1`. Recreate `nemotron-35-super-vl-vllm` from the current Compose file. | [Run Super VL](how-to/configure-llm.md#run-nemotron-35-super-vl) |

> Full GPU sizing and precision detail lives in [Configure LLM → VRAM & hardware support](how-to/configure-llm.md#vram--hardware-support). For other self-hosted LLM NIM issues (CUDA driver-init errors 802/803, profile selection, and more), see the [NIM for LLMs troubleshooting guide](https://docs.nvidia.com/nim/large-language-models/latest/troubleshooting/index.html).

## Self-Hosted LLM Tool Calling and Reasoning

Self-hosted Nemotron 3 and Nemotron 3.5 models only. Cloud (NVCF) has the parsers enabled server-side, and the repo's `docker/sidecars/docker-compose.nemotron3*.yaml` files already set them. The parser names differ per model, so take them from the model's own Compose file.

| Error / symptom | Cause & fix | Reference |
|-----------------|-------------|-----------|
| `HTTP 400: "auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser` | The 2.x LLM NIM versions do not enable the parsers automatically. The stock Compose files already include the required NIM and raw-vLLM flags. Use the stock 2.4.0 Compose definition for your model. If you maintain an override, restore the complete parser arguments from that definition. Setting `NIM_PASSTHROUGH_ARGS` only in `.env` does not replace the stock service's value. | [Configure LLM → Parser and Tool Calling](how-to/configure-llm.md#reasoning-parser--tool-calling-self-hosted) · [`docker-compose.nemotron35-lightning.yaml`](../docker/sidecars/docker-compose.nemotron35-lightning.yaml) |
| Reasoning is spoken by TTS / `<think>` leaks into the answer | The reasoning parser is not set. Add the `--reasoning-parser` value from the model's stock Compose file, for example `nemotron_v3` for Lightning or `gemma4` for Bolt E4B. The parser separates reasoning output from answer content so TTS can speak the answer without the reasoning text. | [Configure LLM → Parser and Tool Calling](how-to/configure-llm.md#reasoning-parser--tool-calling-self-hosted) |
| Bot speaks tool names and planning text before the tool result (with Reasoning OFF) | Known model limitation with **Nemotron 3.5 Lightning 30B A3B** when `enable_thinking` is `false`: the model can occasionally emit tool-selection scratchpad text as normal assistant `content` tokens before or instead of the structured tool call, and once that text enters the chat history, later turns in the same session can continue repeating the pattern. Start a new session to clear the context, or turn **Reasoning** ON / use **Nemotron 3.5 Super VL** for tool-heavy sessions. | [Configure LLM → Reasoning (Thinking) On/Off](how-to/configure-llm.md#reasoning-thinking-onoff) |
| Raw vLLM: `nemotron_v3` parser not found, or `MIXED_PRECISION` not supported | Check for a stale image or a custom override. The stock Lightning sidecar pins `vllm/vllm-openai:v0.31.0` and sets the parser arguments in Compose. Restore the stock image and arguments before recreating the service. | [`docker-compose.nemotron35-lightning.yaml`](../docker/sidecars/docker-compose.nemotron35-lightning.yaml) |

## ASR (Speech-to-Text)

| Error / symptom | Cause & fix | Reference |
|-----------------|-------------|-----------|
| ASR sidecar OOMs or does not start | The ASR NIM needs **≥ 16 GB VRAM** (compute capability ≥ 8.0). Put ASR on a second GPU (its `device_ids`) or run it from the cloud. For a Server recipe, confirm `NVIDIA_API_KEY` in `.env` and the NGC login so an authentication failure is not mistaken for OOM. Single-GPU recipes use the local NeMo-Speech.cpp sidecar instead of the ASR NIM. | [Configure ASR → VRAM](how-to/configure-asr.md#vram-and-hardware-support) · [ASR support matrix](https://docs.nvidia.com/nim/speech/latest/reference/support-matrix/asr.html) |
| Session language is unavailable, or startup rejects it (multilingual) | The locale must be supported by the active **ASR**, **TTS**, and built-in **LLM**. Select a locale shown in Voice Settings; a stale or bypassed unsupported request is rejected before the pipeline starts. | [Multilingual example → Troubleshooting](../src/nemotron_voice_agent/pipecat/examples/multilingual/README.md#troubleshooting) · [Configure LLM](how-to/configure-llm.md#multilingual-session-languages) |
| `Model not found for language` | The deployed ASR model does not cover that `language_code`. Switch to the multilingual ASR model or pin a supported locale. | [Configure ASR → Customization](how-to/configure-asr.md#customization) · [ASR NIM troubleshooting](https://docs.nvidia.com/nim/speech/latest/troubleshooting/asr.html) |
| No transcription in a cascaded Pipecat example | For Cloud, check `NVIDIA_API_KEY` in `.env`. For Server, check the NGC login and the selected ASR sidecar with `docker compose ps`. For Single-GPU streaming ASR, check your example's service (`nemo-speech-asr`, `nemo-speech-asr-multilingual`, or `nemo-speech-asr-frontend-backend`). Check its weights in `NEMO_SPEECH_MODEL_LOC` (default `models/nemo-speech`). If you selected Transcribe, check `nemotron-transcribe` on Server or `nemotron-transcribe-single-gpu` on Single-GPU. | [Configure ASR](how-to/configure-asr.md#hardware-requirements-and-deployment-configs) |
| Mic or ASR stops accepting input after a long idle period (around 8-10 minutes) | The Pipecat pipeline idle timeout ended the session or ASR server connection timeout due to no audio. `PIPELINE_IDLE_TIMEOUT_SECS` defaults to **600 seconds**. Start a new browser session (reload the page) to reconnect with a fresh pipeline. To allow longer idle sessions, raise `PIPELINE_IDLE_TIMEOUT_SECS` in `.env` (minimum 300) and send silence buffers to avoid ASR timeout. | [`.env.example`](../.env.example) |

## TTS (Text-to-Speech)

| Error / symptom | Cause & fix | Reference |
|-----------------|-------------|-----------|
| No voices discovered at startup | Check whether the selected TTS endpoint is ready. For Cloud, check `NVIDIA_API_KEY` in `.env`. For Server, check the NGC login and TTS sidecar with `docker compose ps`. For Pipecat Single-GPU recipes, including Omni, check `nemo-speech-tts` and the downloaded TTS weights in `NEMO_SPEECH_MODEL_LOC` (default `models/nemo-speech`). | [Multilingual Example → Troubleshooting](../src/nemotron_voice_agent/pipecat/examples/multilingual/README.md#troubleshooting) |
| Synthesis fails or produces odd audio on code / Markdown / JSON output | Characters reserved by the Magpie preprocessor (`{`, `}`, `<tag>`) reached the engine. Apply the text transform, using `nemotron_speech_markdown_text_transform` for Markdown-heavy output. | [Configure TTS → TTS text filter](how-to/configure-tts.md#tts-text-filter) |
| Mispronounced brand / domain terms | Add them to an IPA dictionary using `TTS_IPA_FILE_PATH`. | [Configure TTS → Pronunciation (IPA)](how-to/configure-tts.md#pronunciation-ipa) |
| Single-GPU TTS reads digits, dates, or currency as characters (for example "2" instead of "two") | Magpie TTS text normalization is off. Re-run `bash scripts/download-nemo-speech-models.sh` so `tn_configs` is present in `NEMO_SPEECH_MODEL_LOC` (default `models/nemo-speech`), then restart the `*/single-gpu` profile. The sidecar must receive `--tts.tn-model-dir=/models/tn_configs`. | [Getting Started](01-getting-started.md#docker-based-deployment) · [Jetson Thor](03-jetson-thor.md) |
| Long replies are rejected or truncated | The TTS NIM caps a request at **2,000 normalized characters**. The NVIDIA Pipecat TTS service streams replies **sentence-by-sentence with a 200-character hard limit per sentence**, so the cap is not reached in normal use. It mainly affects custom integrations that synthesize large blocks at once. Split long text into sentence or paragraph chunks. | [Configure TTS](how-to/configure-tts.md) · [TTS NIM troubleshooting](https://docs.nvidia.com/nim/speech/latest/troubleshooting/tts.html) |

## Response Quality (Hallucination and Repetition)

These are runtime behavior issues and apply to any deployment, cloud or local.

| Error / symptom | Cause & fix | Reference |
|-----------------|-------------|-----------|
| Bot invents facts or answers something the user did not ask (hallucination) | Two common sources. First, ASR mis-transcription feeds a wrong query to the LLM, which is worse under background noise. Improve transcription with word boosting and domain finetuning. Second, the LLM fabricates. Lower `temperature`, prefer Nemotron 3.5 Super VL or reasoning ON for hard questions, ground answers with tool calls, and instruct the prompt to say it does not know rather than guess. | [Configure ASR → Customization](how-to/configure-asr.md#customization) · [Configure LLM → request parameters](how-to/configure-llm.md#tuning-llm-request-parameters) · [Configure Prompts](how-to/configure-prompts.md) |
| Bot repeats the same words or phrases, or loops | The model is not penalizing repetition, or the context has degenerated. Raise `repetition_penalty` above `1` in the catalog entry's `extra_body` (repo default `1.05`), and avoid an over-low `temperature`. If repetition builds up over a long session, check the chat-history window and summarization so stale or duplicated turns are not fed back into the context. | [Configure LLM → request parameters](how-to/configure-llm.md#tuning-llm-request-parameters) · [Tune Pipeline Performance](how-to/tune-pipeline-performance.md) |

## Turn-Taking and Interruptions

| Error / symptom | Cause & fix | Reference |
|-----------------|-------------|-----------|
| Background or random noise interrupts the bot mid-reply (false barge-in) and leaves the conversation in a confused state | Silero VAD is detecting ambient noise as the onset of user speech, which barges in and stops the TTS. When no real utterance follows, the turn is left half-finished. The most effective fix is to reduce input noise: use a wired or directional headset mic in a quieter room. If noise still trips it, raise the Silero VAD sensitivity (its confidence and minimum-volume thresholds in `VADParams`) where the pipeline builds the transport. | [Tune Pipeline Performance → Smart Turn Detection](how-to/tune-pipeline-performance.md#smart-turn-detection) · [Configure ASR → Customization](how-to/configure-asr.md#customization) |

## Runtime Service Failures

| Error / symptom | Cause & fix | Reference |
|-----------------|-------------|-----------|
| The voice session ends after an ASR, LLM, or TTS error | The service reported that it cannot recover, for example because a provider rejected its API key, model, or voice, or because reconnection attempts were exhausted. The pipeline ends the session gracefully instead of repeatedly sending work to an unusable service. Correct the credential or service configuration, confirm that the local sidecar is healthy, and then start a new session. | [Configure Services](how-to/configure-services.md) |

## Cloud (NVCF)

The hosted **[build.nvidia.com](https://build.nvidia.com/)** endpoints are for **experimentation and trials only**. For production, and for the most predictable latency and throughput, **self-host the models on-prem** (local NIM / vLLM sidecar).

| Error / symptom | Cause & fix | Reference |
|-----------------|-------------|-----------|
| `Error code: 429 - {'status': 429, 'title': 'Too Many Requests'}` | The hosted API key hit its rate limit (tied to your `NVIDIA_API_KEY` / account, not the machine). Check the current per-model rate limits on build.nvidia.com and request a higher limit if needed. For production use, self-host with a local NIM / vLLM sidecar. | [build.nvidia.com](https://build.nvidia.com/) · [Configure LLM](how-to/configure-llm.md) |

> Cloud responses are also slower with reasoning on. High latency on its own is not a rate-limit error. Only an explicit `429` indicates rate limiting.

## Single GPU

| Error / symptom | Cause & fix | Reference |
|-----------------|-------------|-----------|
| `RuntimeError: Engine core initialization failed` (vLLM) | Often low available memory from cached pages held by the kernel (the `nvidia-llm-vllm-lightning` logs, or the `nvidia-llm-vllm-lightning-frontend-backend` logs for Frontend/Backend Live, show the engine-core failure). Reclaim caches with `sudo sync && sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'`, then re-up the `<example>/single-gpu` profile and re-check `free -h`. | [Jetson Thor](03-jetson-thor.md) · [Configure LLM → VRAM](how-to/configure-llm.md#vram--hardware-support) |
| Choppy / glitchy bot speech (vLLM and the speech sidecars share one GPU) | vLLM is starved of GPU or host memory. For automatically sized recipes, increase `VLLM_VRAM_HEADROOM_MIB` in `.env` or set a lower `VLLM_GPU_MEMORY_UTILIZATION` override. Lightning on DGX Spark and Jetson Thor already uses a fixed value of `0.35`, so inspect host memory and reduce workload or concurrency first. Restart the profile and re-measure with the speech sidecars loaded. | [Jetson Thor](03-jetson-thor.md) |
| Transcribe models not found (single-GPU `transcribe-asr-single-gpu`) | The Transcribe GGUF files are missing. Run `bash scripts/download-transcribe-models.sh` as your user (not sudo), or point `TRANSCRIBE_MODEL_LOC` in `.env` at the absolute path holding them. | [Configure ASR](how-to/configure-asr.md#hardware-requirements-and-deployment-configs) |
| `Not enough free VRAM for Lightning` with single-GPU Transcribe | Lightning needs 28 GiB plus `VLLM_VRAM_HEADROOM_MIB` free after Transcribe loads. With the default 4 GiB headroom, Lightning checks for at least 32 GiB free **after** Transcribe loads. This is not a total GPU memory requirement. Use a GPU with enough memory, or run the default streaming ASR instead. To switch, stop the stack with `docker compose --profile <example>/single-gpu --profile transcribe-asr-single-gpu down`, so the Transcribe container releases its GPU memory, then start the recipe without `transcribe-asr-single-gpu`. On DGX Spark or Jetson Thor, stop other GPU workloads and re-check `free -g`. | [Configure ASR](how-to/configure-asr.md#hardware-requirements-and-deployment-configs) |
| `port is already allocated` for `50051` after an upgrade | The combined `nemo-speech` container of an earlier release still runs and holds the port. Start the recipe with `docker compose --profile <example>/single-gpu up -d --remove-orphans` to remove that container. | [Jetson Thor](03-jetson-thor.md) |
| Speech models not found | The GGUF weights are missing. Run `bash scripts/download-nemo-speech-models.sh` as your user (not sudo), or point `NEMO_SPEECH_MODEL_LOC` in `.env` at the absolute path holding them. The same script also downloads TTS TN grammars into `tn_configs`. | [Jetson Thor](03-jetson-thor.md) |

## Frontend/Backend Live

| Symptom | What to Check |
| --- | --- |
| `/v1/live` returns 404 or the WebSocket upgrade returns 403 | Confirm the selected example, worker count, and Live settings. For a WebSocket refusal, send the same headers to `GET /v1/live/info` to check the token, host, or origin. If that returns 200, check the session ID and whether the session is still open. [Live Gateway Authentication](how-to/use-live-gateway.md#authentication) |
| Startup fails and names `live.settings` | Check the rejected key or value in the registry against the supported settings. [Live Server Settings](how-to/use-live-gateway.md#server-settings) |
| A session reports that a service is still starting | Check `docker compose ps`. Wait for speech and model services to become ready, then start a new session. If the selected model is unavailable, check the recipe and service address. [Default Models](../src/nemotron_voice_agent/pipecat/examples/frontend_backend_live/README.md#default-models) |
| A session fails at startup with a configuration or pipeline error | Check the server log for the rejected setting, endpoint, or prompt entry. This includes required prompts for the `tools` talker style. Restart after editing the registry. [Live Configuration](../src/nemotron_voice_agent/pipecat/examples/frontend_backend_live/README.md#configuration) · [Live Prompt Catalog](how-to/configure-prompts.md#frontendbackend-live-prompt-catalog) |
| Live fails to prepare a caller turn | The assembled request can exceed `frontend.cascade.memory.context_tokens` after Live trims older turns. Check the length of the instructions, caller input, and retained tool evidence against the configured limit. [Live Configuration](../src/nemotron_voice_agent/pipecat/examples/frontend_backend_live/README.md#configuration) |
| The assistant repeats spoken details in a comparison | The assistant can repeat details when parallel tasks return the same facts. Check the worker results for overlapping details. |
| The session reports `responses_validation_failed` | Check the event's `param`. For model errors, choose a model from `backend_models` in `GET /v1/live/info`. [Live Session Settings](how-to/use-live-gateway.md#session-settings) |
| The session cannot continue a conversation or returns `resume_unavailable` | For a new session continuing after-call work, use a retained conversation ID and `store: true`. To resume a dropped connection, use the current resume token and generation before the grace period expires. [After-Call Work](how-to/use-live-gateway.md#work-that-outlives-the-call) · [WebSocket Resume](how-to/use-live-gateway.md#resume-a-dropped-websocket-call) |
| The session uses the default voice or audio repeatedly fails | Verify the voice ID against the TTS service and check that service's health. The server log reports unknown or unverifiable voice IDs and pipeline failures. [Live Session Settings](how-to/use-live-gateway.md#session-settings) · [Runtime Service Failures](#runtime-service-failures) |
| Harness sessions fail to open or lose their connection | Check the configured command or WebSocket URL, the agent's model access, and the agent logs. For stdio, keep stdout reserved for Agent Client Protocol messages. [Connect an Agent Harness](how-to/connect-an-agent-harness.md) |
| Hermes ignores the backend instructions | Check the Hermes home's `SOUL.md`. For a separate Hermes deployment, verify that both processes see the session folder under `work_root` at the same path. [Connect an Agent Harness](how-to/connect-an-agent-harness.md) |

## Generic Assistant on LiveKit

For the Generic Assistant on LiveKit, including its web UI, agent worker, and phone calls, refer to [Troubleshooting](../src/nemotron_voice_agent/livekit/examples/generic_assistant/README.md#troubleshooting) in its README and [Troubleshooting](../src/nemotron_voice_agent/livekit/examples/generic_assistant/SIP.md#troubleshooting) in the SIP guide.

## Browser Access

This section applies to the Pipecat examples.

| Error / symptom | Cause & fix | Reference |
|-----------------|-------------|-----------|
| Microphone / WebRTC blocked | Browsers require a secure context. Keep TLS enabled (default HTTPS). Setting `PIPELINE_TLS=false` serves plain HTTP and is intended for headless / API testing only. | [Getting Started](01-getting-started.md#docker-based-deployment) |
| Need plain HTTP for temporary browser testing | Set `PIPELINE_TLS=false`, then mark the origin secure in your browser. Open `chrome://flags/#unsafely-treat-insecure-origin-as-secure` (or `edge://flags/#unsafely-treat-insecure-origin-as-secure`), enable **Insecure origins treated as secure**, add `http://<machine-ip>:7860`, relaunch the browser, and remove the origin when done. | — |
| Remote client on a different network cannot connect | Deploy a TURN server. | [Enable a TURN Server](how-to/enable-turn-server.md) |
