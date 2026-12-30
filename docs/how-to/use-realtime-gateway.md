# Use the OpenAI Realtime–Compatible Gateway

Connect your application to `WS /v1/realtime` on Pipecat or LiveKit with an OpenAI Realtime software development kit (SDK) or a raw WebSocket. Both runtimes use automatic speech recognition (ASR), large language model (LLM) inference, and text-to-speech (TTS) to run voice sessions. Both support application-executed functions and use the generally available (GA) Realtime event dialect by default.

## Start the Gateway

Choose a runtime below. Both standalone runners serve `WS /v1/realtime` and `GET /health`. For NVIDIA Cloud, create `.env` if it is missing and set `SERVICE_RECIPE=cloud` and `NVIDIA_API_KEY`. Configure access control, quotas, and rate limits at the deployment layer.

Values in the process environment take precedence over `.env`. The file supplies values the launcher environment leaves unset.

### Pipecat

Run the following commands from the repository root. For other service selections, refer to [Configure Services](configure-services.md).

```bash
uv sync --locked
uv run nva-pipecat --realtime-only
```

The regular Pipecat app serves the same Realtime route alongside the browser and `WS /api/ws`. Both modes use the same example and service selection, TLS settings, and worker options. The default address uses TLS at `wss://localhost:7860/v1/realtime`. For a local plain-WebSocket test, set `PIPELINE_TLS=false` and bind to `127.0.0.1`.

### LiveKit

Run the following command from the repository root to start a headless LiveKit Agents cascade.

```bash
uv run --locked --no-default-groups --group livekit nva-livekit-realtime
```

The default address is `ws://127.0.0.1:7862/v1/realtime`. Pass `--ssl-certfile` and `--ssl-keyfile` together to use TLS and connect over `wss://`. Use `--host` and `--port` to select the listening address. Each invocation runs one server worker. Your client sends media directly over the Realtime WebSocket.

The runner uses the `livekit.frontend_services` catalog in [`examples_registry.yaml`](../../examples_registry.yaml). Select `SERVICE_RECIPE=cloud`, `server`, or `single-gpu` and make the corresponding model services reachable from the runner. `LLM_SERVICE`, `ASR_SERVICE`, and `TTS_SERVICE` choose keys from the service catalog for the recipe. Refer to [Configure Models](../../src/nemotron_voice_agent/livekit/examples/generic_assistant/README.md#configure-models).

### Runtime Capabilities

Choose a runtime that supports the media, playback controls, and session settings your application needs.

| Capability | Pipecat | LiveKit |
| --- | --- | --- |
| Output modality | Audio with transcript | Audio with transcript, or text only with `output_modalities: ["text"]` |
| Audio input | Server voice activity detection (VAD) | Server VAD, or manual commit with `audio.input.turn_detection: null` |
| Playback cuts | Report a cutoff for a published assistant audio item. Generic Assistant and Multilingual Assistant with HTTP chat completions also support model history edits. | Report a cutoff for a published assistant audio item and update model history in audio sessions. |
| Seeded conversation history | Append user and assistant text. Omni Assistant also accepts a user audio item. | Append user and assistant text. |
| [Reasoning summary events](#receive-provider-reasoning-summaries) | Opt in on Generic Assistant or Multilingual Assistant with a compatible HTTP model provider. | Opt in with a compatible HTTP model provider. |
| Functions | Client functions on Generic Assistant and Multilingual Assistant with an HTTP chat completions LLM. Selected prompts can also enable catalog tools. | Client functions using the deployment's HTTP chat completions LLM. |
| Model and prompt selection | Deployment configuration, `session.nvidia` catalog keys, `prompt.id`, and `instructions` | Deployment service catalog and `instructions` |
| Live configuration | You can update voice and PCM settings. Change PCM sample rates between responses. | You can update supported session settings between responses. |

Reconnect to change registered client functions on either runtime. For Frontend/Backend Live, connect to `/v1/live` using the [Live gateway guide](use-live-gateway.md). For incremental text from Pipecat to the model sidecar, refer to [Configure Streaming Input](configure-llm.md#deployment-tuning-parameters).

## Connect with the OpenAI Python SDK

Run the following Python example to connect to a plain WebSocket on loopback. For Pipecat, start `PIPELINE_TLS=false uv run nva-pipecat --realtime-only --host 127.0.0.1`. For LiveKit, use the command above and set `OPENAI_REALTIME_WS_BASE=ws://127.0.0.1:7862/v1` when you run the client.

```python
import asyncio
import os

from openai import AsyncOpenAI


async def main():
    client = AsyncOpenAI(
        api_key="unused",  # suitable only for an unsecured local deployment
        websocket_base_url=os.getenv("OPENAI_REALTIME_WS_BASE", "ws://127.0.0.1:7860/v1"),
    )
    async with client.realtime.connect(model="nvidia/nemotron-voice-agent") as conn:
        assert (await conn.recv()).type == "session.created"
        await conn.send({"type": "session.update", "session": {"type": "realtime"}})
        assert (await conn.recv()).type == "session.updated"


asyncio.run(main())
```

Wait for `session.updated` before sending conversation items or audio. A rejected update returns an `error`. Correct the configuration and send another `session.update` while the socket remains open.

By default, both gateways use one 60 s deadline for waits during startup, starting after they send `session.created`. Retries share that deadline. An update already being processed can finish after the deadline.

LiveKit closes after 32 rejected startup events. Pipecat counts malformed or unsupported events separately from failed `session.update` attempts and closes when either count reaches 32 by default. On Pipecat, `REALTIME_SESSION_UPDATE_TIMEOUT_SECS` and `REALTIME_MAX_REJECTED_EVENTS` configure these limits, with minimum values of 5 s and 1 event. When a startup deadline or rejection limit closes the socket, the close code is `1008`. Reconnect and send `session.update` again.

A `services_not_ready` error means the gateway could not prepare a configured service. Check the deployment logs and retry the update after the service becomes ready. If a Pipecat pipeline fails after `session.updated`, the gateway sends a correlated `runtime_error` and closes the socket with code `1011`. Reconnect to start a new session.

LiveKit closes the WebSocket with code `1013` when it cannot keep up with incoming events. Reconnect to start a new session and send input events more slowly.

### Optional Session Overrides

Send a `session.update` event to override supported session settings. The following fields work on both runtimes.

```json
{
  "type": "session.update",
  "session": {
    "type": "realtime",
    "instructions": "Be brief.",
    "temperature": 0.8,
    "audio": {
      "input": {
        "format": { "type": "audio/pcm", "rate": 24000 },
        "turn_detection": { "type": "server_vad" }
      },
      "output": {
        "format": { "type": "audio/pcm", "rate": 24000 },
        "voice": "Magpie-Multilingual.EN-US.Aria"
      }
    }
  }
}
```

On LiveKit, send `{"type":"session.update","session":{"type":"realtime","output_modalities":["text"]}}` for text output. For manual audio turns on LiveKit, set `audio.input.turn_detection` to `null` in `session.update`. Append PCM, send `input_audio_buffer.commit`, wait for `input_audio_buffer.committed` and the input transcription, then send `response.create`.

## Call Functions in Your Application

Use a configured HTTP chat completions LLM. In Pipecat, select Generic Assistant or Multilingual Assistant. For a catalog model that supports both endpoints, set `session.nvidia.llm_id` to its catalog ID and `session.nvidia.llm_streaming` to `false` to use HTTP chat completions. Provide function schemas in the initial `session.update`. The following event registers a read-only application function.

```json
{
  "type": "session.update",
  "session": {
    "type": "realtime",
    "tool_choice": "auto",
    "parallel_tool_calls": false,
    "tools": [
      {
        "type": "function",
        "name": "get_order_status",
        "description": "Look up the status of an order by ID.",
        "parameters": {
          "type": "object",
          "properties": {
            "order_id": {
              "type": "string",
              "description": "The case-sensitive order ID, such as 'A-1001'. Preserve the exact letter case."
            }
          },
          "required": ["order_id"]
        }
      }
    ]
  }
}
```

You can register up to 128 tools in 256 KiB of JSON. Use names of 1 to 64 ASCII letters, digits, underscores, or hyphens. Every name must be unique within the session. On Pipecat, it must also differ from the selected prompt's catalog tool names. If you include `parameters.required`, use an array of property names. An empty array is valid. With client functions, set `tool_choice` to `auto` or `none`. Invalid schemas and unavailable client-tool capabilities return `invalid_session` so you can correct the update. The gateway echoes accepted schemas in `session.updated`. You can include the same schemas in later updates. Start a new session to change them.

The gateway uses your registered tool schemas in model requests, even when the provider's extra request parameters specify tools. On LiveKit, the gateway filters `tools`, `tool_choice`, and `parallel_tool_calls` out of provider extras, including for fields you leave unset in the session.

Set `parallel_tool_calls` to `false` to allow at most one call per model completion. Omit the field to keep the provider's default behavior. A model completion that violates the selected tool policy fails with `provider_tool_policy_violation` before its calls are published or executed. Pipecat Generic Assistant and Multilingual Assistant set `parallel_tool_calls` at session startup.

To trigger the function, speak a request such as "Check order A-1001" or create a user text item and then send `{"type": "response.create"}`. The following event supplies the request as text.

```json
{
  "type": "conversation.item.create",
  "item": {
    "type": "message",
    "role": "user",
    "content": [{ "type": "input_text", "text": "Check order A-1001." }]
  }
}
```

One response can request several functions. Read each completed call's `name`, JSON-encoded `arguments`, and `call_id` from `response.function_call_arguments.done`. Use the schema descriptions to specify exact argument formats. Your application validates the decoded arguments before dispatching a registered function. Return a string result of up to 1 MiB for each completed `call_id`. The following event returns a JSON object encoded as a string.

```json
{
  "type": "conversation.item.create",
  "item": {
    "type": "function_call_output",
    "call_id": "call_abc123",
    "output": "{\"status\":\"shipped\"}"
  }
}
```

Wait for the calling response's `response.done` and submit all its client tool outputs before sending `{"type": "response.create"}` for the follow-up. The gateway waits for accepted outputs to reach the model context before starting the follow-up. It accepts one output per call. It rejects unknown, duplicate, or late outputs and outputs for calls that were already cancelled. If you request a follow-up while an output is still missing, the gateway returns `tool_output_pending`.

The gateway keeps accepted results for the next model request if the calling response takes longer to finish, is cancelled, or fails.

A cancelled response includes a function call in `response.done.response.output` if the gateway sent its `response.output_item.added` event. A listed call has status `completed` if the gateway sent `response.function_call_arguments.done`, and `incomplete` otherwise.

The client tool deadline limits how long you have to submit an output after the gateway sends `response.function_call_arguments.done`. It defaults to 120 s on both runtimes. Set `REALTIME_CLIENT_TOOL_TIMEOUT_SECONDS` on the server to change it. Values below 1 s use 1 s. After the calling response ends, the gateway can use a timeout result for a call that received no output by the deadline.

If the gateway cannot apply a result to the model context, it sends `client_tool_context_unavailable` or `client_tool_context_timeout` and closes the WebSocket with code `1011`. Reconnect to start a new session.

Pipecat catalog tools run on the server. Inspect them through `session.nvidia.server_tools`, `nvidia.tool.started`, and `nvidia.tool.completed`. Send `function_call_output` only for a client-executed function.

With HTTP chat completions, Pipecat Generic Assistant and Multilingual Assistant allow up to 8 automatic catalog tool rounds in one response. The gateway reports `server_tool_round_limit` if the model requests another round.
With Generic Assistant and Streaming Input, an automatic catalog tool follow-up keeps the response ID of the turn that requested the tool.
Late catalog tool results from a cancelled response do not start another automatic reply. If a late result arrives during another tool round, the active response continues when its own tool results are ready. In Pipecat, a recoverable catalog tool error can be followed by a `completed` response when the model delivers a spoken reply.

## Field Map

The gateway maps the following session fields to the cascade.

| OpenAI field | Gateway behavior |
| --- | --- |
| `instructions` | Set the model instructions with a string. |
| `voice` / `audio.output.voice` | Select the TTS voice. On Pipecat, an unknown voice falls back to the default. On LiveKit, use a voice that your TTS service offers. |
| `tools` | Register client functions on the supported runtimes and examples. |
| `tool_choice` | Use `auto` or `none` when the session has client functions. |
| `parallel_tool_calls` | Set a boolean. `false` limits each model completion to one tool call. On Pipecat, set this at startup with Generic Assistant or Multilingual Assistant and an HTTP chat completions LLM. |
| `max_output_tokens` | Use a positive integer. LiveKit accepts integers from 1 to 4,096. Use `"inf"` to leave the limit to the deployment. |
| `temperature` | Pipecat accepts a finite nonnegative number. LiveKit accepts a number from 0 to 2. Both gateways echo an accepted value in `session.updated`. |
| `prompt.id` | Select a Pipecat catalog prompt. On LiveKit, set `instructions` directly. |
| `model` | Session events report `nvidia/nemotron-voice-agent`. The deployment configuration selects the language model. |
| `audio.*.format` / rate | Set the PCM format and sample rate on the wire. |
| `audio.input.turn_detection` | Pipecat accepts `{"type":"server_vad"}`. LiveKit accepts `null` for manual commit, or `server_vad` with optional `create_response` and `interrupt_response` flags. Other VAD tuning fields return `invalid_session`. |
| `audio.input.transcription` | The runtime's configured ASR supplies transcription. The selector does not choose a different speech model. |
| `output_modalities` / `modalities` | Pipecat uses audio output. LiveKit accepts `["audio"]` or `["text"]`. |

On supported HTTP chat completions paths, an explicit temperature or token limit takes precedence over conflicting provider extras. On Pipecat, set these overrides in the initial `session.update`. They configure the Speaker in Vision Assistant Subagents and the Talker model service in Frontend/Backend Live. Leave these fields unset to use the deployment's defaults.

Transcription selectors accept `null` or an object. For non-null selector fields, use strings for `model`, `language`, and `prompt`, and arrays of strings for `keywords` and `languages`. Use `minimal`, `low`, `medium`, `high`, or `xhigh` for `delay`. Invalid values return `invalid_session` and you can correct the update on the same connection.

### Pipecat NVIDIA-Specific Session Fields

The Pipecat gateway uses the deployment's example selection. Generic Assistant defaults to `generic_assistant_without_tools` for Realtime sessions. To enable the built-in server tools, set `prompt.id` to `generic_assistant` in the initial `session.update`. For registry overrides and fallback order, refer to [Changing the Default Prompt](configure-prompts.md#changing-the-default-prompt).

If you omit the catalog prompt ID or supply an unknown ID, the gateway uses the selected example's configured Realtime default when available. If the example has no Realtime override, the gateway uses its regular configured default when available.

The gateway reports the resolved default prompt in `session.created`. An initial update reports the same `nvidia.prompt_key` in `session.updated` when it keeps the example, prompt, and speech recognition settings.

When an initial `session.update` selects a catalog prompt, an unknown ID sends a correlated `error` event with code `unknown_prompt_id`. The gateway also sends this warning when it replaces a requested prompt that requires unavailable speaker labels. In that case, it prefers a Realtime default that works without speaker labels. The following `session.updated` reports the actual fallback in `nvidia.prompt_key` and in `prompt.id` if supplied. Custom `instructions` supply the prompt contents directly.

Use `session.nvidia` for the following Nemotron-only catalog and routing keys: `pipeline_mode`, `llm_id`, `asr_id`, `tts_id`, `asr_language_code`, `model_id`, `extra_params`, ASR/TTS `*_model`, and `tts_synthesis_mode`.

The public session object also exposes the selected prompt's catalog tools as read-only `nvidia.server_tools`.

Prefer OpenAI fields for prompt and generation settings: use `prompt.id`, `instructions`, `temperature`, and `max_output_tokens`. Do not put `tts_voice_id`, `system_prompt`, `max_tokens`, or `temperature` under `nvidia`.

Select services by catalog ID. The server resolves their endpoints from its catalog and ignores client-supplied `base_url`, `asr_server`, `tts_server`, and `*_function_id`.

The public service selection in `session.updated` contains catalog IDs.

Changing `tts_id` / `tts_model` at connect time re-lists voices for that TTS selection only when that routing key is not already cached (same catalog path as RTVI `GET /api/tts-config`), then re-resolves `voice` against the cached list.

## Receive Provider Reasoning Summaries

If your HTTP model provider supplies a public summary in `choices[0].delta.reasoning_summary`, you can receive it as NVIDIA extension events. In Pipecat, use Generic Assistant or Multilingual Assistant with HTTP chat completions. LiveKit also supports the HTTP path.

Set the boolean `session.nvidia.reasoning_events` to `true` in the initial `session.update`. The setting defaults to `false`. When enabled, the gateway echoes `nvidia.reasoning_events: true` in `session.updated`. Reconnect to change it. Configure any model thinking controls separately. An opt-in on an unsupported Pipecat path or a non-boolean value returns `invalid_session`.

```json
{
  "type": "session.update",
  "session": {
    "type": "realtime",
    "nvidia": { "reasoning_events": true }
  }
}
```

Read these events as JSON. They arrive after `response.created` and travel separately from the visible reply. Use `response_id` to identify the response and append the `delta` strings for each `reasoning_id`. If a response includes multiple model requests, each can produce a separate summary.

```json
{
  "type": "nvidia.reasoning.delta",
  "response_id": "resp_123",
  "reasoning_id": "rsum_123",
  "delta": "Checked the requested date."
}
```

The gateway sends `nvidia.reasoning.done` for a completed summary after it validates the provider's terminal outcome.

```json
{
  "type": "nvidia.reasoning.done",
  "response_id": "resp_123",
  "reasoning_id": "rsum_123"
}
```

Use `response.done` to clear any open summary if the response ends with cancellation or failure. The gateway uses only the dedicated public summary field. Requests to providers without that field follow the normal response lifecycle.

## Seed Conversation History

Send prior messages with `conversation.item.create` in chronological order. Start after `session.updated` and wait for any welcome response to finish. Send `response.create` separately when you want the model to reply.

Both runtimes accept `input_text` in a user message. For assistant history, send `output_text`, `input_text`, or the legacy `text` part. The gateway acknowledges assistant text as `output_text`. The legacy `text` part is also accepted for a user message. The following event appends a prior assistant reply.

```json
{
  "type": "conversation.item.create",
  "item": {
    "type": "message",
    "role": "assistant",
    "content": [{ "type": "output_text", "text": "Your appointment is on Friday." }]
  }
}
```

On Pipecat Omni Assistant, you can append a user message with a single `input_audio` part. Set its `audio` field to Base64-encoded, mono, 16-bit PCM at the negotiated input sample rate. The decoded limit is 1,920,000 bytes per item. You can include a `transcript` string in the part. The audio part in the acknowledgment contains its type and the transcript metadata.

The gateway adds the audio item directly to model history for the next `response.create`. To send audio for a new voice turn, use [the input audio buffer](#audio).

## Realtime API Reference (v1)

### Client Events

Send a JSON object in a WebSocket text frame or as UTF-8 in a binary frame. Invalid UTF-8 returns `invalid_frame`. Send a corrected event to continue.

An unpaired Unicode surrogate in user text returns `invalid_item`. An unpaired surrogate in session instructions or tool schemas returns `invalid_session`. Correct the field and resend the event on the same connection.

Clients can send the following events.

| Event | Notes |
|-------|--------|
| `session.update` | Configure the session before sending other events. Retry recoverable errors within the startup limits. |
| `input_audio_buffer.append` | Send a Base64 PCM chunk. |
| `input_audio_buffer.commit` | For a manual LiveKit turn, set `audio.input.turn_detection` to `null` before using this event. LiveKit returns `unsupported_audio_commit` if server VAD is enabled. A commit with an empty buffer returns `input_audio_buffer_commit_empty`. |
| `input_audio_buffer.clear` | Discard uncommitted input audio. Wait for `input_audio_buffer.cleared` before sending the next utterance. |
| `conversation.item.create` | [Seed conversation history](#seed-conversation-history) or submit the result of an outstanding client function with `function_call_output`. |
| `conversation.item.truncate` | Record where your client stopped playing an assistant audio item. Refer to [Report a Playback Cut](#report-a-playback-cut). |
| `response.create` | Start a model turn. Omit `response` or send `{}`. If a response is already active when the gateway tries to start the turn, it returns `conversation_already_has_active_response`. Wait for that response's `response.done` before retrying. |
| `response.cancel` | Cancel the active response. If you send `response_id`, use the ID from its `response.created` event. A malformed ID or a mismatch with the active response returns `invalid_value` with `error.param` set to `response_id`. An idle cancellation returns `response_cancel_not_active`. |

For `conversation.item.create`, omit `previous_item_id` or set it to `null`. A non-null value returns `unsupported_item`. Invalid text parts return `invalid_item`. Unsupported audio history returns `unsupported_item`. Invalid PCM returns `invalid_audio`, and audio above the item limit returns `input_buffer_overflow`. An error rejects the entire item.

Conversation item delete/retrieve operations are not supported. There are no response-level instruction, tool, modality, audio, or generation overrides.

### Server Events

The gateway can emit the following events.

| Event | Notes |
|-------|--------|
| `session.created` / `session.updated` | Session object with supported Realtime settings. Pipecat also includes NVIDIA catalog selections. |
| `error` | Request or pipeline failure. When the client supplied a correlation ID, the error includes it in `error.event_id`. |
| `input_audio_buffer.*` | Server VAD speech, commit, and clear events. |
| `conversation.item.added` / `conversation.item.done` | GA item lifecycle for messages, function calls, and function outputs. |
| `conversation.item.truncated` | Successful playback cut. The event returns the item ID, content index, and cutoff in milliseconds. |
| `conversation.item.input_audio_transcription.*` | Input transcription or a transcription failure for the associated item. |
| `response.function_call_arguments.delta` / `response.function_call_arguments.done` | Arguments and call ID for client-executed functions. |
| `response.*` | Response, audio, and transcript events. LiveKit text output uses `response.output_text.*`. |
| `nvidia.tool.started` / `nvidia.tool.completed` | Observation of internally executed Pipecat catalog tools. |
| `nvidia.reasoning.delta` / `nvidia.reasoning.done` | [Provider reasoning summaries](#receive-provider-reasoning-summaries) for sessions that enable them. |

In GA, `conversation.item.added`, `conversation.item.done`, and `input_audio_buffer.committed` use `previous_item_id` to report the preceding item. In Beta, `conversation.item.created` and `input_audio_buffer.committed` report it. The first item reports `null`. Events for the same item report the same predecessor.

Each connection receives one event dialect. If your Pipecat client listens for legacy events such as `response.audio.delta`, request the Beta dialect or switch to GA event names. GA clients receive `response.output_audio.*` and `response.output_audio_transcript.*`.

To use Beta, send the `OpenAI-Beta: realtime=v1` header. In browser WebSockets, offer both `realtime` and `openai-beta.realtime-v1` as subprotocols. The gateway selects `realtime` and sends Beta events. Beta uses `conversation.item.created`, `response.audio.*`, `response.audio_transcript.*`, and `audio` or `text` for assistant content inside items.

In a Beta `session.update`, set `modalities` to `["audio", "text"]` for audio with its transcript, or `["text"]` for text-only replies on LiveKit. Use `max_response_output_tokens` to set the output token limit.

LiveKit Beta session events also report the PCM format, selected voice, transcription selector, and turn-detection mode in the legacy audio fields.

### Pipecat Response Metrics

Pipecat reports LLM token counts for each response in the standard
`response.done.response.usage` fields, including `total_tokens`, `input_tokens`,
`output_tokens`, and supported input and output token details.

The gateway records available ASR, LLM, TTS, VAD, and end-to-end timing samples
as compact JSON in the standard string metadata entry
`response.done.response.metadata.nvidia_metrics`. Native voice-turn latency can
span multiple responses. After a tool call, latency for the original utterance
can appear on the later response that delivers the spoken reply.

### Audio

- Send mono PCM16 (`audio/pcm` or `pcm16`) over WebSocket at 8, 16, 24, or 48 kHz. The client rate defaults to 24 kHz. The gateway acknowledges a PCM format as `audio/pcm` with the negotiated rate and resamples between the wire and pipeline rates.
- On Pipecat, wait for `response.done` before changing the input or output sample rate. A rate change during an active response returns `invalid_session` with `error.param` set to `session.audio.input.format.rate` or `session.audio.output.format.rate`. The gateway uses the previously negotiated rates after rejection. Updates that repeat those rates are accepted.
- Use `server_vad` for automatic turn detection. Both runtimes use their configured VAD settings. LiveKit accepts `create_response` and `interrupt_response` as behavior toggles. Threshold, silence, and other tuning fields return `invalid_session`.

On LiveKit, clearing uncommitted input also discards any pending transcription for the cleared turn.

In Pipecat Frontend/Backend Live and Vision Assistant Subagents, clearing the input buffer also discards transcripts buffered for uncommitted audio. Completed transcripts remain in the conversation. If a clear resets a Pipecat cascade's speech recognizer before a committed item's final transcript is available, the gateway sends `conversation.item.input_audio_transcription.failed` with code `input_audio_buffer_cleared`. When Omni Assistant transcribes committed audio in the model, a pending transcript can still arrive under its original item ID.

### Report a Playback Cut

Send `conversation.item.truncate` when you stop playback. Set `content_index` to `0` and use the published assistant audio item's ID. Use `item_id` from `response.content_part.added` for an audio part or from an audio delta. You can also use `id` on an audio item in `response.done.response.output`.

Set `audio_end_ms` to the whole milliseconds your client played from the start of the item. Use `0` if playback never started. The cutoff must be within the delivered audio. After the gateway acknowledges a cutoff, you can keep it or shorten it.

If an audio response ends before the gateway sends its first audio part, wait for `response.done`. Use the published assistant item's `id` to report a cutoff of `0`. You can find that item in `response.output_item.added`, `conversation.item.added` (GA), or `conversation.item.created` (Beta).

The following event records 320 ms of played audio.

```json
{
  "type": "conversation.item.truncate",
  "item_id": "item_abc123",
  "content_index": 0,
  "audio_end_ms": 320
}
```

The gateway acknowledges the cutoff with `conversation.item.truncated`. When the cutoff depends on an audio part announcement or audio delta that is still being sent, the gateway waits for that WebSocket write before validating the cutoff.

A cut to the active audio item cancels its response and discards any speech still queued for that item. The item's final response events precede the cutoff acknowledgment. You can send the cutoff after the response completes or is cancelled. Cutting an older item leaves the current response active.

LiveKit audio sessions and Pipecat Generic Assistant and Multilingual Assistant with HTTP chat completions can apply playback cuts to model history. In those sessions, the gateway removes the item's transcript from future model requests after an active interruption or a partial or zero cutoff. The transcript lacks word-level playback timing. Tool calls and results remain in the conversation history.

### Session Lifecycle Notes

- On Pipecat, start your first turn after `session.updated` if the welcome message is disabled. If a greeting starts, wait for its `response.done` before sending audio, text, or `response.create`. A successful cancellation ends the greeting with status `cancelled`.
- Completed spoken turns send queued audio before `response.done`. Use `response_id`, `item_id`, and `output_index` to correlate the audio, transcript, and function events with their items.
- LiveKit stops generating speech on interruption and waits briefly for an in-flight response announcement before sending terminal events. Pipecat applies this wait to client function announcements during cancellation. If the gateway cannot confirm the announcement write in time, it closes the WebSocket with code `1011`. Reconnect to start a new session.
- With HTTP model endpoints, Pipecat Realtime drops queued audio and transcripts from cancelled responses in Generic Assistant, Multilingual Assistant, Omni Assistant, and the Vision Assistant Subagents Speaker path. Generic Assistant also supports this behavior with Streaming Input. The gateway drops late output even after the next response starts.
- Correlate each committed input item with its transcription by item ID. Pipecat can send `conversation.item.input_audio_transcription.failed` when a turn ends without a final transcript. Its server VAD input times come from the input sample count.
- For manual commits and server VAD, LiveKit waits for speech recognition to finish the turn. If recognition restarts during the turn, LiveKit keeps the transcript segments it has finalized. If the wait times out, the gateway uses the transcript it has received and discards late results from that turn.
- A model turn that ends normally without output sends `response.done` with status `failed` and `status_details.error.code` set to `empty_llm_response`. Punctuation by itself counts as empty in audio mode. A deliberate silent reply in Pipecat Generic Assistant or a Frontend/Backend Live delegation that defers speech can complete without immediate audio. A successful tool-only turn can also complete and includes its function call items.
- When the provider reports a token limit or content filter, `response.done` uses status `incomplete` with `status_details.reason` set to `max_output_tokens` or `content_filter`. The gateway discards pending tool calls from those turns. Pipecat also handles these outcomes from the Frontend/Backend Live routing call, the Omni Assistant HTTP model, the Vision Assistant Subagents Speaker, and the Generic Assistant Streaming Input sidecar.
- For an incomplete Frontend/Backend Live routing call, the gateway preserves speech you already received and suppresses fallback delegation.
- A non-empty `response.create.response` returns `unsupported_response_override`. Set supported behavior through the session.

### Model Response Deadlines

With HTTP chat completions, LiveKit and Pipecat Generic Assistant and Multilingual Assistant allow 20 s for the first model output and 15 s between output updates. If you enable summary events, the gateway renews the model output deadline after sending each `nvidia.reasoning.delta`. The gateway allows up to 2 s to read trailing usage after the model reports its terminal outcome. The gateway keeps the reported outcome if this window expires or the provider sends malformed usage in the terminal update or later.

If the model misses an output deadline, `response.done` reports `failed` with `status_details.error.code` set to `provider_timeout`. The code is `provider_stream_incomplete` for a missing or unsupported terminal outcome. It also covers a tool-only outcome without calls, an invalid call index, or a call missing its argument JSON. After either error, you can start another turn on the same connection. The gateway preserves text or audio you already received.

After Pipecat closes a session due to a model credential rejection, update the configured credential and reconnect.

### Speech Synthesis Deadlines

Set `TTS_STOP_FRAME_TIMEOUT_S` to control how long an idle synthesis context stays open in Pipecat Generic Assistant and Multilingual Assistant Realtime sessions. The default is 3 s, and values below 1 s use 1 s.

LiveKit uses the SDK's existing connection timeout, which defaults to 10 s, to wait for the first audio after an NVIDIA Speech synthesis request begins. Each packet that contains audio resets the timer. Interrupting the response cancels its active synthesis request.

If speech synthesis fails during a response, `response.done` reports `failed` with `status_details.error.code` set to `provider_error`. Audio you already received remains available for playback. LiveKit omits the failed response's transcript from subsequent model requests, including when you received some audio. Published function calls and their submitted results remain in the conversation history.

If `response.done` reports `provider_error`, check the gateway logs for details about the upstream failure.

## Test a Connection

For a live Pipecat SDK check, set `RUN_REALTIME_COMPAT=1` and run `uv run pytest tests/integration/pipecat/test_realtime_openai_sdk_compat.py -v`. For setup, refer to the [Pipecat integration tests](../../tests/integration/pipecat/README.md).

For LiveKit, use the SDK example above and exercise text, audio, and a tool call against your configured services. Run `uv run pytest tests/unit/livekit/test_realtime_adapter.py tests/unit/livekit/test_realtime_gateway.py -v` for the [LiveKit adapter](../../tests/unit/livekit/test_realtime_adapter.py) and [SDK loopback tests](../../tests/unit/livekit/test_realtime_gateway.py) with controlled services.
