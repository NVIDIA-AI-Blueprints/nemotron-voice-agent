# Frontend/Backend Live Cascaded Example

The Pipecat server runs the same pipeline for the Bluebird Cafe UI bot and Live API sessions. It uses automatic speech recognition (ASR), a talker large language model (LLM), and text-to-speech (TTS). The talker replies, delegates, or waits. The backend does the delegated work. The frontend uses recent conversation to word backend replies and speaks when the caller is idle.

![Frontend/Backend Live flow for the Bluebird Cafe example: ASR feeds the talker LLM, which speaks through TTS and delegates work through the request ledger to the backend LLM and the cafe tools](images/frontend-backend-live-flow.gif)

Open the repository UI to ask about the cafe menu, update a cart, or place an order. Each task card in the **Conversation** tab tracks one delegated request and shows the status of any jobs that request starts. If routing fails without assigning any jobs, the card's **Stage** field shows **Couldn't start**. The **Backend tools** section of the **Tools** tab lists the functions configured for the browser example. To connect your own app over WebRTC or WebSocket and supply its prompts and tools, follow the [Live Gateway guide](../../../../../docs/how-to/use-live-gateway.md).

Say “Place my order” to submit your current cart in one step. A successful checkout returns the order number, total, and estimated wait time. If you speak before the receipt plays, it stays queued for playback. The café demo keeps orders in memory.

## Default Models

[`examples_registry.yaml`](../../../../../examples_registry.yaml) selects the models for each profile from [`services.yaml`](../../../../../services.yaml).

| Profile | ASR | Talker | Backend | TTS |
| --- | --- | --- | --- | --- |
| Cloud | Nemotron ASR Streaming English | Nemotron 3.5 Lightning 30B A3B | Nemotron 3.5 Super VL 120B A12B with reasoning | Magpie TTS Multilingual |
| Server | Nemotron ASR Streaming English NIM | Nemotron 3.5 Lightning 30B A3B NIM | Nemotron 3.5 Super VL 120B A12B NIM with reasoning | Magpie TTS Multilingual NIM |
| Single GPU | Nemotron Speech Streaming English 0.6B through NeMo-Speech.cpp | Nemotron 3.5 Lightning 30B A3B through vLLM | Nemotron 3.5 Lightning 30B A3B through vLLM with reasoning | Magpie TTS Multilingual through NeMo-Speech.cpp |

The talker uses the `llm` slot, and the backend uses `thinker-llm`. Each uses the first catalog entry available for the active recipe. The Server recipe can use Lightning for the backend when Super VL is unavailable. Restart the app to refresh the Live session catalog after changing models.

By default, the Talker and Writer use the frontend model provider's output limit. To set a limit for both, set **Max Tokens** on the frontend model's **Services** card or configure `max_tokens` for that model under `settings.llm` in the example's registry entry.

## Running the Example

The Cloud recipe uses hosted services. The Server recipe requires a workstation with 3 GPUs. It uses GPU 0 for Lightning, ASR, and TTS, and GPUs 1 and 2 for Super VL. Single GPU supports workstations, DGX Spark, and Jetson Thor. For prerequisites, refer to [Getting Started](../../../../../docs/01-getting-started.md).

Run these commands from the repository root.

1. Create `.env` only if it does not exist.

   ```bash
   test -f .env || cp .env.example .env
   ```

2. Set `NVIDIA_API_KEY` for Cloud or Server, or `HF_TOKEN` for Single-GPU.
3. [Log in to the NGC registry](../../../../../docs/01-getting-started.md#log-in-to-the-ngc-registry) for Server only.

4. Download the speech weights for Single-GPU only. Run the script as your user, not with `sudo`.

   ```bash
   bash scripts/download-nemo-speech-models.sh
   ```

5. Start one recipe. Replace `<recipe>` with `frontend-backend-live` for Cloud, `frontend-backend-live/server` for Server, or `frontend-backend-live/single-gpu` for Single-GPU.

   ```bash
   docker compose --profile <recipe> up -d
   ```

6. Open `https://localhost:7860/`. For connection issues, refer to [Browser Access](../../../../../docs/06-troubleshooting.md#browser-access).
7. Select **Connect**.
8. Allow microphone access if prompted.
9. Ask what teas the cafe has after the greeting. Expect a spoken reply and a delegated task in the **Conversation** tab.
10. Select **Disconnect** to end the session.
11. Stop the deployment with `docker compose --profile <recipe> down` using the same recipe.

For a [host-native run](../../../../../docs/01-getting-started.md#optional-local-development-without-docker), use `frontend-backend-live` as `pipecat.selection`. The browser procedure does not require `LIVE_API_TOKEN`; for an external client, follow [Use the Live Gateway](../../../../../docs/how-to/use-live-gateway.md).

## Configuration

Edit the `config` block of the `pipecat.examples.frontend-backend-live` entry in [`examples_registry.yaml`](../../../../../examples_registry.yaml), then restart the app. Omitted optional settings use the defaults in the corresponding settings model.

| Block | What It Controls |
| --- | --- |
| `frontend.cascade` | Talker model slot, [routing format](#talker-style), and [turn and speech settings](#turns-and-interruptions). Refer to the [frontend settings](config_manager/schema.py). |
| `frontend.cascade.decision_models` | Optional Audio Decision for turn endings and Text Decision for caller routing. Set `text.mode: route` to choose whether to wait, speak, or delegate during backend work. Follow [Enable a Decision Model](../../../../../docs/how-to/configure-services.md#enable-a-decision-model) for the browser and Live gateway. |
| `core` | Backend adapter, model slot, and delegation behavior. Refer to [Choose a Backend Adapter](#choose-a-backend-adapter) and the [Core settings](../../../core/delegation/config.py). |
| `ui_bot` | The cafe's channel and overrides for its backend prompt and tools. The shipped `ui_bot.core` selects `llm` for the UI. |

For credentials and backend endpoint APIs, refer to [Configure Services](../../../../../docs/how-to/configure-services.md#frontendbackend-live-backend-endpoints).

### Choose a Backend Adapter

For Live API sessions, set `config.core.backend.adapter` to one of the following values. To change the browser bot, set `config.ui_bot.core.backend.adapter`. Adapter settings under `core.backend` also apply to the browser bot unless you override them in `ui_bot.core.backend`.

| Adapter | How It Runs Work | Workers per Call |
| --- | --- | --- |
| `llm` (default) | Calls the backend model directly. | 1 |
| `llm-agent` | Runs backend model workers. A conductor routes requests when more than one worker is enabled. | `core.backend.llm-agent.max_running` (3 by default) |
| `harness` | Runs workers and, for parallel work, a conductor through NeMo Fabric or an Agent Client Protocol (ACP) agent. | `core.backend.harness.max_running` (3 by default) |

Set `core.delegation.result_format: speak_display` to separate spoken answers and optional screen details. The café bot enables it under `ui_bot.core.delegation` and groups screen details by request on the task card. For harness setup, follow [Connect an Agent Harness](../../../../../docs/how-to/connect-an-agent-harness.md). For routing and interruption behavior, refer to the [Delegation Core](../../../core/delegation/README.md).

Set `core.backend.llm-agent.conductor.strict_tool_arguments` to `true` if your Chat Completions endpoint supports strict function arguments and accepts the `submit_decision` schema. The default is `false`.

### Talker Style

Set `frontend.cascade.talker_style` by the model's service key, such as `nemotron-lightning`. The `json` default asks for a structured reply. For endpoints without JSON schema support, set `response_format: none` on the model's service entry. The experimental `tools` style requires an endpoint that streams tool calls with `tool_choice: "auto"`. In this mode, the frontend waits for the routing decision to complete before speaking. Refer to [Configure LLM](../../../../../docs/how-to/configure-llm.md#reasoning-parser--tool-calling-self-hosted).

### Turns and Interruptions

While the assistant speaks, the first recognized caller word starts a turn by default. Set `frontend.cascade.speech.interrupt_min_words` to require more words. By default, Smart Turn checks pauses to decide when the caller has finished. Enable [Audio Decision](../../../../../docs/how-to/configure-services.md#frontendbackend-live-decision-models) to use Dialog-DCN-1 for turn endings.

The frontend handles requests to stop speaking and delegates requests to stop, pause, or resume work. With per-sentence synthesis, the frontend records a sentence after its audio clears the server output. If you interrupt, the frontend carries the completed sentences into the next delegated request.

If you ask for time, speech pauses while backend work continues. The assistant can check in once after 20 s. Set `frontend.cascade.speech.pause_check_in_seconds` to change the delay or to `null` to disable the check-in.

The Writer can start speaking an eligible backend answer while the model generates the rest. If an interruption leaves no words recorded as played, the frontend can use the original backend result after your next input. If generation ends early after words are recorded, the frontend keeps those words and holds the original result until your next input. If you interrupt after generation completes, the assistant handles your new request before resuming unplayed wording that still applies. When the backend accepts an update to the same work, the frontend holds earlier unplayed replies for that work. The Writer can refer to the earlier wording when it presents the updated result.

Set `frontend.cascade.tts_preroll_ms` to buffer generated audio before playback starts. The default is 0 ms.

Set `TTS_STOP_FRAME_TIMEOUT_S` to adjust how long the TTS service waits for audio before closing an idle synthesis context. The default is 30 s, with a minimum of 5 s. This setting applies to the browser bot and Live API sessions.

The frontend can speak a progress update when the backend sends a new progress note. Set `frontend.cascade.delegation.progress_after_seconds` to change the initial delay of 8 seconds or to `null` to disable automatic progress updates.

### Prompts

The shared [`fbl_prompts.yaml`](../../../core/fbl_prompts.yaml) catalog contains the `cafe` preset for the UI and the Live defaults under `agent_prompts`. To adapt the UI bot to another domain, update its talker prompt and greeting, `ui_bot.channel`, and the prompt and tools in `ui_bot.core.backend`. For Live prompt overrides, refer to [Frontend/Backend Live Prompt Catalog](../../../../../docs/how-to/configure-prompts.md#frontendbackend-live-prompt-catalog).

## Customization

| Path | Role |
| --- | --- |
| [`pipeline.py`](pipeline.py) and [`factory.py`](factory.py) | Entry points for the UI bot and Live sessions |
| [`frontend.py`](frontend.py) | Shared Pipecat pipeline builder |
| [Delegation Core](../../../core/delegation/README.md) | Work routing, tool authorization, and backend adapters |

For deployment and connection issues, refer to [Frontend/Backend Live Troubleshooting](../../../../../docs/06-troubleshooting.md#frontendbackend-live).
