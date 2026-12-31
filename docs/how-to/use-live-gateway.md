# Use the Live Gateway

The Live gateway serves voice sessions at `/v1/live` over WebSocket and WebRTC using GPT-Live event shapes. Choose the [Pipecat Frontend/Backend Live example](../../src/nemotron_voice_agent/pipecat/examples/frontend_backend_live/README.md) or the standalone LiveKit gateway. [GPT-Live documentation](https://developers.openai.com/api/docs/guides/live)

## When the Routes Are Served

### Pipecat

The Live routes require a single example selection and one Uvicorn worker. `EXAMPLE_SELECTION=all` does not serve these routes. The repository browser UI does not need the Live gateway.

1. Set `LIVE_API_TOKEN` in `.env`. For token-free use on a trusted network only, leave it unset and set `LIVE_ENABLED=true`. `LIVE_ENABLED=false` disables the routes even if a token is set.
2. Start a `frontend-backend-live` [deployment profile](../01-getting-started.md#docker-based-deployment) with its default `EXAMPLE_SELECTION=frontend-backend-live` and one worker (`UVICORN_WORKERS=1`). If the profile is already running, rerun its `up -d` command to apply environment changes.

### LiveKit

Set `LIVE_API_TOKEN` and the credentials for your model services in `.env`. For NVIDIA Cloud, set `SERVICE_RECIPE=cloud` and `NVIDIA_API_KEY`. For Server or Single GPU, first [configure local models](#run-with-local-models).

The standalone gateway starts one Uvicorn worker. You can use a shared `.env` that sets a higher `UVICORN_WORKERS` value for another deployment. Run the following command from the repository root.

```bash
uv run --env-file .env --no-default-groups --group livekit \
  nva-livekit-gateway --host 127.0.0.1 --port 7861
```

Use `http://127.0.0.1:7861` for HTTP requests and `ws://127.0.0.1:7861` for WebSocket connections. To enable TLS, pass `--ssl-certfile` and `--ssl-keyfile`.

On Cloud, the frontend Talker and Writer default to Nemotron 3.5 Lightning, and the backend Worker defaults to Nemotron 3.5 Super VL. Server defaults to Super VL for both model roles, and Single GPU defaults to Lightning for both. Reasoning is off for the frontend and on for the backend Worker by default.

Set `LLM_SERVICE` to select a frontend model for the deployment. The same key sets the default direct backend model if the backend slot includes it for the active recipe. Start the required local model services before connecting.

For Responses delegation, set the required `session.delegation.responses.model` field to a model ID from `backend_models` in `GET /v1/live/info`. The configured backend slot and active recipe provide this list for direct model backends. Fabric reports the model selected in its runtime profile. [Connect an Agent Harness](connect-an-agent-harness.md#connect-through-nemo-fabric)

In [`examples_registry.yaml`](../../examples_registry.yaml), the gateway reads its frontend `llm`, `asr`, and `tts` slots from `livekit.examples.frontend-backend-live.services`. In the same example entry, set the recipe defaults in `llm_defaults` for the frontend and `backend_llm_defaults` for the backend. Configure backend behavior in `core`. To use a custom service catalog, set `SERVICES_PATH` to its path and keep `settings.yaml` beside it.

The Talker requests strict JSON Schema from catalog models by default. To request a JSON decision through the prompt alone, set `response_format: none` on the frontend LLM entry in `services.yaml`. Custom LiveKit LLM endpoints use the prompt alone by default.

When the Talker uses strict JSON Schema and speech is unpaused, LiveKit can begin a direct reply as the model generates it. The frontend applies a routing decision from the Talker after its model response completes.

Each Talker routing request has one 10-second deadline, including retries. If the deadline expires, the frontend follows the same recovery path as for other Talker failures.

On Pipecat and LiveKit, the Writer can start speaking an eligible backend answer while the model generates the rest. Routing questions, proposals that require separate playback, and check-ins wait for complete wording. The frontend speaks trusted receipts as written.

#### Run with Local Models

Run these commands from the repository root. Follow the [LiveKit prerequisites](../../src/nemotron_voice_agent/livekit/examples/generic_assistant/README.md#prerequisites) for your recipe, then start its model services.

- For Server, set `SERVICE_RECIPE=server` in `.env` and [log in to the NGC registry](../01-getting-started.md#log-in-to-the-ngc-registry). The following command starts the two language models and the speech services.

  ```bash
  docker compose --profile generic-assistant-livekit/server --profile generic-assistant-livekit/super \
    up -d livekit-nvidia-llm livekit-nemotron-35-super-vl livekit-nemotron-asr livekit-magpie-tts
  ```

- For Single GPU, set `SERVICE_RECIPE=single-gpu` in `.env`. Run the following commands to download the speech weights and start the model services.

  ```bash
  bash scripts/download-nemo-speech-models.sh
  docker compose --profile generic-assistant-livekit/single-gpu \
    up -d livekit-nvidia-llm-vllm livekit-nemo-speech-asr livekit-nemo-speech
  ```

The host-run gateway connects through the ports published by Compose. Make a separate copy of the service catalog and its settings with the following commands.

```bash
mkdir -p "$HOME/.config/nva-live"
cp -i services.yaml settings.yaml "$HOME/.config/nva-live/"
```

The following table lists the fields to update for your recipe in the copied `services.yaml`.

| Recipe | Catalog Field | Endpoint from the Host |
| --- | --- | --- |
| Server | `server.llm.nemotron-super.base_url` | `http://127.0.0.1:18001/v1` |
| Server | `server.llm.nemotron-lightning.base_url` | `http://127.0.0.1:18000/v1` |
| Server | `server.asr.nemotron-asr-streaming-english.server` | `127.0.0.1:50152` |
| Server | `server.tts.magpie-multilingual-tts.server` | `127.0.0.1:50151` |
| Single GPU | `single-gpu.llm.nemotron-lightning.base_url` | `http://127.0.0.1:18000/v1` |
| Single GPU | `single-gpu.asr.nemotron-asr-streaming-english.server` | `127.0.0.1:50052` |
| Single GPU | `single-gpu.tts.magpie-multilingual-tts.server` | `127.0.0.1:50051` |

Set the catalog path with the following command.

```bash
export SERVICES_PATH="$HOME/.config/nva-live/services.yaml"
```

After the model services are ready, run the [gateway command](#livekit) in the same terminal.

### Authentication

Send `Authorization: Bearer <LIVE_API_TOKEN>` on every request to a gateway configured with a token, including WebSocket connections. The LiveKit gateway requires a token. The gateway checks browser origins against the request host. A token-free Pipecat deployment accepts an IP address, `localhost`, or a name in [`allowed_hosts`](#server-settings).

## Routes

Use the route that matches your transport or app operation.

| Route | Purpose |
| --- | --- |
| `WS /v1/live/sessions` | Start a call and exchange audio and events on the primary WebSocket. |
| `POST /v1/live/sessions` | Start a WebRTC call by sending a Session Description Protocol (SDP) offer. |
| `WS /v1/live/sessions/{id}/attach` | Send commands and observe new events from an active call on a sideband connection. |
| `GET /v1/live/sessions/{id}/history` | Inspect the active call's frontend context and shared backend history. |
| `GET /v1/live/info` | Discover settings, limits, prompt names, and backend model IDs in `backend_models`. When present, `one_shot_models` lists the models for `POST /v1/live/delegate`. |
| `POST /v1/live/delegate` | Run a stateless backend round with the caller history and tools your app supplies. |

## Connect a Client

Use HTTPS and `wss://` with TLS. Use HTTP and `ws://` for the standalone LiveKit gateway on loopback or for a Pipecat server with `PIPELINE_TLS=false`. The Live gateway is separate from the [Realtime gateway](use-realtime-gateway.md).

### Verify the Gateway

Check the gateway before opening a session. A successful info request confirms routing and authentication, not model readiness.

1. Request the gateway's capabilities. This example assumes TLS and a token. Set `LIVE_API_TOKEN` in your shell to the same value as on the server.

    ```bash
    curl --fail-with-body --silent --show-error \
      -H "Authorization: Bearer ${LIVE_API_TOKEN}" \
      https://localhost:7860/v1/live/info
    ```

    With the built-in self-signed certificate on your own local instance, add `--insecure`. For a token-free Pipecat instance, omit the authorization header. For the standalone LiveKit gateway, use `http://127.0.0.1:7861/v1/live/info`. HTTP 200 returns JSON including `backend_models`.

    For an invalid Fabric profile on Pipecat, the info request and WebRTC Responses session setup return HTTP 503. WebSocket Responses sessions receive `server_error` at startup. Check the Voice Agent server logs for the configuration field to correct.

2. Use a model ID from `backend_models` in the client examples below. For a 404 or a token, host, or origin error, refer to [Frontend/Backend Live Troubleshooting](../06-troubleshooting.md#frontendbackend-live).

### WebSocket

Send `session.start` as the first JSON text message. The following example uses [Responses delegation](#delegation-modes). Replace the backend model with one from `GET /v1/live/info`.

```json
{
  "type": "session.start",
  "session": {
    "model": "live-1",
    "delegation": {
      "type": "responses",
      "responses": {"model": "<backend model>"}
    }
  }
}
```

Wait for `session.started`, and then send base64 audio in the `audio` field of `session.input_audio.append`. Read base64 reply audio in the `delta` field of `session.output_audio.delta`. Set `session.audio.format` at startup to choose PCM at 16 or 24 kHz, or G.711 `audio/pcmu` or `audio/pcma` at 8 kHz. The default is 24 kHz PCM. Send `session.close` to end the call.

### WebRTC

Create a peer connection with an audio track and an event data channel. Send its SDP offer to `POST /v1/live/sessions`. Include the same `session` settings as for WebSocket, and let SDP negotiate audio.

```json
{
  "transport": {"type": "webrtc", "sdp": "<SDP offer>"},
  "session": {
    "model": "live-1",
    "delegation": {
      "type": "responses",
      "responses": {"model": "<backend model>"}
    }
  }
}
```

Apply `transport.sdp` from the HTTP 201 response as the peer's answer. The response also includes `session.id`. Wait for `session.started` on the data channel before sending caller audio. Send JSON events on the data channel and audio on the media track. For a Pipecat deployment that needs a relay, configure [a TURN server](enable-turn-server.md#live-sessions).

### Connect a Pipecat App

`OpenAILiveLLMService` handles the WebSocket events. This example assumes a local server with TLS disabled. Register any function handlers and schemas in your Pipecat pipeline as usual.

```python
from pipecat.services.openai.live.llm import OpenAILiveLLMService
from pipecat.services.openai.responses.llm import OpenAIResponsesLLMService

llm = OpenAILiveLLMService(
    api_key="<LIVE_API_TOKEN>",
    base_url="ws://localhost:7860/v1/live/sessions",
    delegation=OpenAILiveLLMService.ResponsesDelegation(
        settings=OpenAIResponsesLLMService.Settings(model="<backend model>"),
    ),
)
```

For a token-free local server, the client accepts any nonempty value for `api_key`. To run a Pipecat worker as your app's backend, use `OpenAILiveLLMService.ClientDelegation`.

## Delegation Modes

Choose a mode at startup with `session.delegation.type`. Supply `session.instructions` to set the frontend prompt for the call. If you omit it or send blank instructions, the deployment uses its configured prompt, `generic` by default.

### Server Delegation

Set `type: responses` and provide `delegation.responses.model`. Put your backend instructions and the function tools your app authorizes for this session in `delegation.responses.instructions` and `delegation.responses.tools`. The server runs the delegated work and forwards its events inside `response.event`. Your app executes its registered functions. For actions that require approval, verify the caller's confirmation of the exact proposal in the tool before applying the change.

With Fabric, `delegation.responses.model` must match the model in the runtime profile. If `session.update` requests another model, the gateway returns `responses_validation_failed` for that field and keeps the previous session settings. To continue the existing work, [return any pending function outputs](#continue-a-shared-response).

The backend can send multiple caller-facing messages before a response ends. Use `response.completed`, `response.failed`, or `response.incomplete` to tell when it ends. If it ends with app calls to process, follow the continuation procedure below. To choose the adapter or worker limit, refer to [Choose a Backend Adapter](../../src/nemotron_voice_agent/pipecat/examples/frontend_backend_live/README.md#choose-a-backend-adapter).

During stateful work, use `caller_message` with `kind: question` and `wait_for_reply: true` when the worker needs an answer to proceed. Wait for the worker to receive its outstanding app function results before asking a blocking question. Core blocks new tool calls it manages and publishes the question after the worker's turn ends. If Fabric confirms that cancellation did not start, the turn can finish on its own within its remaining turn budget. Core keeps the question open for the caller's reply. Leave `wait_for_reply` unset to ask a question while the worker continues other work. Core reuses an open question when the same task repeats the same wording on the same caller input.

If the worker finishes before an interim question is published and still needs the answer, it can use the exact question as the entire spoken part of its final reply. Core keeps the question under the same ID and publishes it once.

Core sends questions and direct replies to control requests as `final_answer` messages. When a direct outcome for the latest delegated caller request is ready, the voice pipeline presents it ahead of older replies waiting to play. Use `caller_message` with `kind: status` for routine progress. These updates arrive as `commentary`, and the voice pipeline keeps the latest one per task. Worker drafts and harness plans stay private. Stateless Responses requests can also return model `commentary` items.

With `core.delegation.result_format: speak_display`, the worker can include an optional `display` field in `caller_message` or use `show` for a screen-only update. In a final result, `speak` is a brief spoken answer with the requested facts and any question the caller needs to answer. Core sends this text as a `final_answer` message. Supporting detail in `display` arrives as the `output` of a completed `mcp_call` named `show`, with the default `server_label` of `delegation_core`.

Use `null` for `display` when the answer has no useful screen detail. If draft text surrounds a single complete result, Core can recover its `speak` and `display` fields and leave the draft private. Core can also retry formatting once with tools disabled. If the retry omits or changes the speech, Core can use the original speech with display detail verified against the original answer. Valid original display detail can also survive a retry that omits it. If Core cannot recover speech, the response ends with `response.failed`.

Without new findings, a task can finish with empty `speak` and `null` `display` if it published a still-open question for the current caller input. If both fields are empty and there is no such question, Core can retry the final reply once using the existing caller input and tool results, with tools disabled. For harness workers, both retries use the backend endpoint configured for Live. A client-supplied response format takes precedence.

### Client Delegation

Set `type: client`, or omit `delegation`. When your app receives `session.delegation.created`, run the work in your app. Send the answer as `session.commentary.append` with the announced `delegation.id` as `delegation_id`. You can call `POST /v1/live/delegate` explicitly for a stateless backend round. Send the whole history in `input`, then run any returned calls and include their results in the next round.

### Continue a Shared Response

For each pending function call, send its output with the same `call_id`. The output can be a string, a JSON data array, or an array of Responses-compatible text, image, or file parts.

```json
{
  "type": "response.item.create",
  "item": {
    "type": "function_call_output",
    "call_id": "<original call_id>",
    "output": "{\"available\": true}"
  }
}
```

Send `{"type": "response.create"}` after returning the complete batch. Shared responses send one tool batch at a time. If you receive `function_call_outputs_required`, return the outstanding results before continuing. The built-in Core uses `delegation.client_tool_timeout_seconds` to limit the wait after a response ends and queues its remaining calls. The default is 60 seconds.

You can also queue a typed user message with `response.item.create` and submit it with `response.create`. With an open tool batch, typed input accompanying the complete batch goes to the job that owns it. Send late tool results as a separate outputs-only batch with their original `call_id` values. The Core can record them as outcome evidence for ended work. Read the [reserved work tool names](../../src/nemotron_voice_agent/core/delegation/README.md#build-and-configure-the-core) before naming your own tools.

### Resume a Dropped WebSocket Call

Before negotiating resumption, check that `reconnect.transports` in `GET /v1/live/info` includes `websocket`. The standalone LiveKit gateway returns an empty list.

A custom client can resume the same Responses-mode WebSocket call on Pipecat. To enable version 1 reconnect, send `reconnect: {"version": 1}` next to `session` in `session.start` and set `session.delegation.reconnect_grace_seconds` to a positive value up to 120 seconds. The default is 0 seconds. With custom prompts, include the [reconnect attachment template](configure-prompts.md#frontendbackend-live-prompt-catalog).

1. Save the token and generation from `session.reconnect.ready` after `session.started`. Keep the token private.
2. Send `response.item.create`, `response.create`, and the instruction, thinking, and commentary appends on the primary socket with a stable `operation_id`. The `session.operation.receipt` reports gateway admission. Resend the same payload with the same ID to retrieve its recorded or unknown status.
3. If the connection drops, open a new primary WebSocket at the same endpoint with the same authentication, host, and origin before the grace period expires. Use the saved token and generation in the first message.

    ```json
    {
      "type": "session.start",
      "resume": {
        "version": 1,
        "token": "<protected token>",
        "generation": 1,
        "request_id": "<stable resume request identifier>"
      }
    }
    ```

4. Wait for `session.resumed` before sending audio. Save its new token and generation. The server discards audio read during restoration, keeps the call's audio clock, and retains mute until `session.input_audio.unmute`.

Use valid UTF-8 text of 1 through 128 characters for `operation_id` and `request_id`. An exact retry of a successful claim returns `session.resume.receipt` until that claim's original grace deadline. Only the first successful claim opens an attachment. An unavailable claim returns `resume_unavailable`.

Use `pending.results` and `pending.unclear_calls` in `session.resumed` to check the state of earlier work. Return known tool results with their original call IDs and stable operation IDs. Verify an uncertain action's outcome before issuing it again. A clean close, grace expiry, or server restart ends the reconnect lease. The gateway ends the call if it cannot retain required events within the journal limits of 512 records and 2 MiB. An optional work status update can replace its earlier snapshot only if the update fits.

### Work That Outlives the Call

Set `store: true` in a Responses session to let eligible work continue after hang-up. This requires an `llm-agent` or `harness` backend with `max_running` above 1. The backend can keep work that can finish without the caller or the app.

Save `delegation.responses.conversation` from the session object in `session.started`. `session.closed` includes it if the server kept the conversation. To continue, start a new session with `store: true` and that ID in `delegation.responses.conversation` after the earlier call closes. The caller can then ask about the job. Treat the conversation ID as sensitive and associate it with the verified caller. Retention is in server memory and ends when the server restarts. The `delegation.after_call_seconds` default is two days.

## Steer a Session

Send an append with a `content` string of up to 500 tokens. Set `delegation_id` to `null` in Responses mode. In client mode, set it to the relevant announced ID or `null` for general session context.

| Event | Effect |
| --- | --- |
| `session.instructions.append` | Adds an instruction and interrupts active speech so the frontend can respond to the change. |
| `session.thinking.append` | Adds silent context and clears delayed acknowledgements. |
| `session.commentary.append` | Gives the frontend something to say when the caller is idle. |

On LiveKit, `session.input_audio.mute` discards queued audio at the gateway input. Send `session.input_audio.unmute` to resume.

## Settings

### Session Settings

The following settings apply to a live call.

- **Voice.** The deployment uses its configured text-to-speech (TTS) voice for built-in voice names. Set `audio.output.voice` to `{"id": "<voice id>"}` to select a voice from the deployed TTS service. An unknown ID falls back to the default.
- **Acknowledgement.** Set `delegation.acknowledgement_delay_ms` from 0 to 800 ms. The default is 0. A caller interruption or a result can suppress a pending acknowledgement.
- **Backend.** Send a `session.update` with a `delegation.responses` patch to change settings for later work. Open work keeps its settings until its next `response.create`. The `llm` and `llm-agent` adapters use Chat Completions or Responses according to the model's `api` in [`services.yaml`](../../services.yaml). Provider support determines which hosted tools and generation settings take effect. The harness runs its own model. Check `responses_validation_failed` for settings that the chosen backend rejects.

### Server Settings

Set operator limits in [`examples_registry.yaml`](../../examples_registry.yaml). For Pipecat, use `pipecat.examples.frontend-backend-live.live.settings`. For LiveKit, use `livekit.examples.frontend-backend-live.live`. Restart the gateway to apply changes.

| Key | Default | Purpose |
| --- | --- | --- |
| `max_sessions` | `8` | Concurrent voice sessions. |
| `max_session_seconds` | `1800` | Maximum duration of a call in seconds. |
| `max_appends_per_minute` | `64` | Combined limit for instruction, thinking, and commentary appends per call. |
| `max_delegate_rounds` | `2` | Concurrent `POST /v1/live/delegate` requests. |
| `ice_urls` | `[]` | Additional ICE server URLs for WebRTC. |
| `allowed_hosts` | `[]` | Additional host names, without ports, for a token-free deployment. |

The LiveKit frontend uses settings under `livekit.examples.frontend-backend-live.frontend.cascade`. Set `memory.context_tokens` for the context budget, `delegation.app_wait_seconds` for the app-wait notice delay, and `speech.pause_check_in_seconds` for the check-in delay while speech is paused. Set either delay to `null` to disable its notice.

To use optional Audio or Text Decision models for new Pipecat or LiveKit sessions, follow [Frontend/Backend Live Decision Models](configure-services.md#frontendbackend-live-decision-models).

## Errors and Limits

- A speech service or frontend model that is still starting can return `server_error`. Retry after the service is ready.
- LiveKit reports voice service failures as `info` notices with code `pipeline_error` while the session stays open. If a service failure ends the session, the gateway sends an `error` event and closes with `connection_lost`.
- If an interruption leaves a Writer draft with no words recorded as played, the frontend can use the original backend result after handling the next caller turn. If generation ends early after words are recorded, the frontend keeps those words and holds the original result until the next caller input. If playback is interrupted after generation completes, the frontend can resume unplayed wording that still applies.
- If the LiveKit Writer fails before playback starts, the frontend can read the ready result when its source delegation includes the latest caller and application input.
- If a retryable text-to-speech error persists after the SDK's retries on a queued backend reply, the LiveKit gateway makes one more synthesis attempt. It resumes using the synchronized playback transcript when available. You can hear a brief overlap at the cut. If the extra attempt also fails with a retryable error after part of the original reply played, the remaining answer stays available for your next turn. Permanent errors and failed recovery with no earlier playback follow the normal service error path.
- WebSocket JSON events and WebRTC setup requests are capped at 1 MiB. The standalone LiveKit gateway disables WebSocket message compression. An oversized WebSocket event can close the connection before the gateway parses the JSON. Bad session settings return a structured error.
- The frontend and backend keep bounded context. A handoff prioritizes the latest caller turn and relevant playback when it selects recent history. Set the Pipecat frontend budget with `frontend.cascade.memory.context_tokens` under the example's `config` block. For LiveKit, refer to the frontend budget in [Server Settings](#server-settings). The backend uses `core.delegation.context_tokens`. [Tune Pipeline Performance](tune-pipeline-performance.md)
- On Pipecat, the gateway records each sentence after synthesis completes and the transport accepts its audio. WebSocket sessions require a successful send on the primary socket. With stitched synthesis, the gateway applies these checks to the full line.
- LiveKit uses the SDK's playback-synchronized transcript to carry spoken text across interruptions.

For route refusals, backend validation errors, or missing audio, refer to [Frontend/Backend Live Troubleshooting](../06-troubleshooting.md#frontendbackend-live).
