# Use the OpenAI Realtime–Compatible Gateway

## Goals

`WS /v1/realtime` lets OpenAI Realtime–shaped clients (SDK or raw WebSocket) talk to this blueprint without a separate Realtime model stack. This guide applies to the Pipecat examples (`nva-pipecat`).

- **Wire compatibility** — Accept and emit OpenAI Realtime JSON events (GA names, plus pre-GA aliases where OpenAI renamed them).
- **Same pipelines as the UI** — Drive the cascaded ASR → LLM → TTS pipelines already used by `WS /api/ws` (Pipecat RTVI).
- **Nemotron config surface** — Map Realtime session fields that translate onto the cascade; expose NVIDIA-only knobs under `session.nvidia`.

This is a protocol gateway on the Pipecat app server, not a drop-in clone of the hosted OpenAI Realtime endpoint. It is separate from the [Live gateway](use-live-gateway.md) and from [Streaming Input](configure-llm.md#deployment-tuning-parameters), which sends text to an LLM sidecar.

## How This Differs from OpenAI Realtime

The following table compares the hosted OpenAI Realtime service with this protocol gateway.

| | OpenAI Realtime | This gateway |
|--|-----------------|--------------|
| Runtime | Hosted multimodal Realtime models | Cascaded Nemotron ASR → LLM → TTS |
| URL | OpenAI Realtime WebSocket | `WS /v1/realtime` on this server |
| Voices | OpenAI voice names (`alloy`, …) | Magpie / catalog voice ids (unknown ids warn and fall back to catalog default) |
| `session.model` | Selects a Realtime model | Echoed only; does not select the pipeline |
| Tools | Client-registered schemas + model-native calling | Client tools on pipelines that declare `realtime_client_tools`; server catalog tools run internally |
| Welcome | Client-driven | Optional Nemotron welcome gate (RTVI parity): client text / `response.create` rejected until first assistant `response.done` |
| Turn detection | Several modes and tunable VAD | Server VAD only; no push-to-talk or VAD tuning |
| Live `session.update` | Broad session mutation | Voice and PCM updates only; turn mode is immutable |
| Transport | WebSocket, WebRTC, PCM16, and G.711 | WebSocket PCM16 only |

Invalid session configuration that would break audio (bad PCM format or rate, unsupported turn detection, or text-only output) returns a Realtime `error` and **keeps the socket open** for retry. Invalid `session.tools` also returns `invalid_session`. Other fields that do not translate to the cascade are ignored.

The server exposes the following WebSocket endpoints.

| Path | Protocol |
|------|----------|
| `WS /api/ws` | Pipecat RTVI |
| `WS /v1/realtime` | OpenAI Realtime–shaped WebSocket |

## Connect with the OpenAI Python SDK

Use the following example to connect to a local server that has TLS disabled.

```python
import asyncio
from openai import AsyncOpenAI


async def main():
    client = AsyncOpenAI(
        api_key="unused",  # suitable only for an unsecured local deployment
        websocket_base_url="ws://127.0.0.1:7860/v1",
    )
    async with client.realtime.connect() as conn:
        assert (await conn.recv()).type == "session.created"
        await conn.send({"type": "session.update", "session": {"type": "realtime"}})
        print(await conn.recv())  # session.updated


asyncio.run(main())
```

Use `ws://` when `PIPELINE_TLS=false`; otherwise `wss://`.

### Authenticate

Set `REALTIME_API_KEY` to require a deployment master key. A client then sends it as `Authorization: Bearer <key>`, which the OpenAI SDKs do from `api_key=`. The gateway compares it in constant time and closes a handshake with a missing or wrong key with WebSocket code `1008` before it accepts the connection. When `REALTIME_API_KEY` is unset the endpoint is open, which suits only an isolated local deployment.

The key is for server-side clients. A browser cannot set the `Authorization` header and must not hold the key, so a browser client needs a trusted proxy that adds it. Authorization beyond this key, quotas, and rate limits remain deployment-layer responsibilities.

A Realtime session that waits on an unresponsive LLM endpoint re-issues the request once after `REALTIME_LLM_RETRY_TIMEOUT_SECS` (default `15`) without output. This applies only to Realtime sessions on an HTTP LLM endpoint.

### Optional Session Overrides

Send a `session.update` event to override supported session settings.

```json
{
  "type": "session.update",
  "session": {
    "type": "realtime",
    "instructions": "Be brief.",
    "voice": "Magpie-Multilingual.EN-US.Aria",
    "temperature": 0.8,
    "audio": {
      "input": {
        "format": { "type": "audio/pcm", "rate": 24000 },
        "turn_detection": { "type": "server_vad" },
        "transcription": { "model": "client-selector-is-ignored" }
      },
      "output": { "format": { "type": "audio/pcm", "rate": 24000 } }
    },
    "nvidia": { "pipeline_mode": "generic-assistant" }
  }
}
```

Catalog tools run inside the server and appear through `session.nvidia.server_tools` and the observational `nvidia.tool.started` and `nvidia.tool.completed` events. To run tools in your client, refer to [Client Tools](#client-tools).

### Client Tools

Register client-executed function tools through `session.tools`. The LLM receives them alongside the session's catalog tools. The server does not run client tools. Instead, it sends each call to the client and waits for the result.

The gateway accepts client tools only when the selected pipeline lists `realtime_client_tools` under `capabilities` in `examples_registry.yaml`. Only `generic-assistant` declares it. Other pipelines reject a non-empty `session.tools` with an `invalid_session` error.

The gateway validates `session.tools` against the following rules:

- Each tool uses the Realtime shape `{"type": "function", "name", "description", "parameters"}` or the Chat Completions shape `{"type": "function", "function": {...}}`.
- Each name matches `^[A-Za-z0-9_-]{1,64}$` and is unique. A name cannot match a tool in `session.nvidia.server_tools`.
- `parameters` is a JSON Schema object with `"type": "object"`. An omitted `parameters` defaults to an empty object schema.
- The list holds at most 128 tools and 256 KiB of JSON.
- `tool_choice` is `auto` or `none`. A forced choice (`required` or a named function) would make every reply call a tool, so it returns `invalid_session` while client tools are set.

Invalid tools return an `invalid_session` error and keep the socket open. `session.created` and `session.updated` echo the normalized tools in the Realtime shape. `session.tools` is not a live field. After handoff, resending identical tools is accepted, but changed tools return `unsupported_live_session_update`. Reconnect to change them. Client tools need an HTTP LLM endpoint; a session that selects the streaming-input LLM fails to start.

The following `session.update` registers one client tool.

```json
{
  "type": "session.update",
  "session": {
    "type": "realtime",
    "tools": [
      {
        "type": "function",
        "name": "get_order_status",
        "description": "Look up an order by id.",
        "parameters": {
          "type": "object",
          "properties": { "order_id": { "type": "string" } },
          "required": ["order_id"]
        }
      }
    ]
  }
}
```

When the LLM calls a client tool, the gateway emits a `function_call` output item through `response.output_item.added`, `conversation.item.created`, `response.function_call_arguments.delta`, `response.function_call_arguments.done`, and `response.output_item.done`. The `response.function_call_arguments.done` event carries the call.

```json
{
  "type": "response.function_call_arguments.done",
  "response_id": "resp_...",
  "item_id": "item_...",
  "output_index": 0,
  "call_id": "call_abc123",
  "name": "get_order_status",
  "arguments": "{\"order_id\": \"A-1001\"}"
}
```

If the response contains only client tool calls, `response.done` follows when the LLM finishes, with status `completed`, and its `output` lists the `function_call` items. If the model also speaks, `response.done` follows the speech and lists the assistant message before the `function_call` items.

Run the tool, then return its result with a `function_call_output` item. `output` must be a string of at most 1 MiB. The LLM receives it exactly as sent.

```json
{
  "type": "conversation.item.create",
  "item": {
    "type": "function_call_output",
    "call_id": "call_abc123",
    "output": "{\"status\": \"shipped\"}"
  }
}
```

The gateway acknowledges the output with `conversation.item.created` for a `function_call_output` item. As in OpenAI Realtime, the gateway does not continue automatically. Send `response.create` to get the follow-up response. You can send it right after the output: the gateway starts the response once the output is in the LLM context.

```json
{ "type": "response.create" }
```

A call stays open until the client answers it. A barge-in or a new user turn does not cancel it. A call closes in the following cases:

- The client sends its `function_call_output`.
- No output arrives within `REALTIME_CLIENT_TOOL_TIMEOUT_SECONDS` (default `120`). The LLM then receives a timeout result.
- The response that made the call is cancelled or fails.

The gateway returns the following errors:

| Situation | Error code |
|-----------|------------|
| `function_call_output` when the session registered no client tools | `unsupported_item` |
| Missing or unknown `call_id`, or an `output` that is missing, not a string, or larger than 1 MiB | `invalid_item` |
| A second output for the same call | `duplicate_tool_output` |
| An output after the call timed out | `client_tool_timeout` |
| An output for a call whose response was cancelled or failed | `client_tool_call_cancelled` |
| `response.create` while a call of a finished response has no output | `tool_output_pending` |
| `response.create` when an accepted output does not reach the LLM context within 5 seconds | `client_tool_context_timeout` |

## Field Map

OpenAI top-level fields map onto the cascade when they have a Nemotron equivalent.

| OpenAI field | Maps to |
|--------------|---------|
| `instructions` | `prompt_content` (system / prompt text for the cascade) |
| `voice` / `audio.output.voice` | `tts_voice_id` (soft-validated against TTS catalog; unknown → default) |
| `tools` | client-executed tools offered to the LLM alongside catalog tools (catalog tools are selected through `prompt.id` or `prompt_key`) |
| `tool_choice` | `tool_choice` (applies when catalog or client tools are enabled; `auto` or `none` with client tools) |
| `max_output_tokens` | `max_tokens` |
| `temperature` | LLM `temperature` |
| `prompt.id` | `prompt_key` |
| `model` | echoed as `session.model`; does not select the pipeline |
| `audio.*.format` / rate | transport resample |
| `audio.input.turn_detection` | must be `{ "type": "server_vad" }`; `null` and other modes are rejected |
| `audio.input.transcription` | selector accepted; requested model ignored because pipeline ASR supplies transcription events |
| `output_modalities` / `modalities` | must include audio; a requested text modality is a compatibility no-op and does not enable multimodal output |

Defaults when omitted: `pipeline_mode=generic-assistant`, `prompt_key=generic_assistant_without_tools`.

`session.model` reports the connect URL's `?model=` value, or a later non-empty `session.model`. Without either, it reports `nvidia/nemotron-voice-agent`.

### NVIDIA-Specific Session Fields

Use `session.nvidia` for the following Nemotron-only catalog and routing keys: `pipeline_mode`, `llm_id`, `asr_id`, `tts_id`, `asr_language_code`, `model_id`, `extra_params`, ASR/TTS `*_model`, and `tts_synthesis_mode`.

The public session object also exposes the selected prompt's catalog tools as read-only `nvidia.server_tools`.

Prefer OpenAI fields for prompt and generation settings: use `prompt.id`, `instructions`, `temperature`, and `max_output_tokens`. Do not put `tts_voice_id`, `system_prompt`, `max_tokens`, or `temperature` under `nvidia`.

Do **not** send `base_url`, `asr_server`, `tts_server`, or `*_function_id` under `nvidia` — those are ignored. Endpoints resolve from the selected catalog service IDs only to prevent client-controlled SSRF.

Public `session.updated` echoes catalog IDs only, without internal ASR/TTS endpoints or function IDs.

Changing `tts_id` / `tts_model` at connect time re-lists voices for that TTS selection only when that routing key is not already cached (same catalog path as RTVI `GET /api/tts-config`), then re-resolves `voice` against the cached list.

## Realtime API Reference (v1)

### Client → Server

Clients can send the following events.

| Event | Notes |
|-------|--------|
| `session.update` | Configure session; required before pipeline handoff. Invalid audio/modality config → `error`, socket stays open. |
| `input_audio_buffer.append` | Base64 PCM chunk |
| `input_audio_buffer.commit` | Accepted as a compatibility no-op in server-VAD mode; automatic commit follows `speech_stopped` |
| `input_audio_buffer.clear` | Reset client buffer accounting and emit `input_audio_buffer.cleared`; audio already streamed to VAD cannot be withdrawn |
| `conversation.item.create` | User text items, and `function_call_output` items for client tools |
| `conversation.item.truncate` | Barge-in while a response is in progress. Idle truncate is ignored. Does not emit `conversation.item.truncated`. |
| `response.create` | Start a model turn. The gateway emits `response.created` immediately; assistant item events follow when the reply first has speakable text or audio. Empty `response: {}` is accepted; non-empty per-response overrides are rejected. |
| `response.cancel` | Cancel the in-progress response. Without an active response, the gateway returns an `error` with code `response_cancel_not_active`. Cancellation is ignored while a committed voice turn's reply is still being prepared. This exception ends when a new voice turn starts. |

Conversation item delete/retrieve operations are not supported. There are no response-level instruction, tool, modality, audio, or generation overrides.

### Server → Client

The gateway can emit the following events.

| Event | Notes |
|-------|--------|
| `session.created` / `session.updated` | Session object (OpenAI-shaped + optional `nvidia`) |
| `error` | Realtime-shaped error; common codes include `invalid_session`, `services_not_ready`, `unsupported_live_session_update`, `unsupported_response_override`, `item_rejected_pre_intro`, `response_create_rejected_pre_intro`, `conversation_already_has_active_response`, `response_cancel_not_active`, `invalid_item`, `unsupported_item`, `invalid_truncate`, and `pipeline_error`, plus the [client tool codes](#client-tools) |
| `input_audio_buffer.*` | Server-VAD speech / commit / clear events |
| `conversation.item.*` | Item created; cascaded ASR input transcription. `conversation.item.truncated` is not emitted. |
| `response.*` | Response lifecycle, audio, audio-transcript, and client function-call events. `response.done` includes standard token `usage` plus response-scoped NVIDIA timing metadata when available. |
| `nvidia.tool.started` / `nvidia.tool.completed` | Observation of internally executed catalog tools |

GA clients receive `response.output_audio.*` and `response.output_audio_transcript.*`. Clients that negotiate the beta dialect receive the corresponding `response.audio.*` and `response.audio_transcript.*` names. Audio content parts do not emit `response.output_text.*`.

### Response Metrics

Pipecat LLM token accounting is mapped to the standard
`response.done.response.usage` fields: `total_tokens`, `input_tokens`,
`output_tokens`, and supported input/output token details.

The Realtime schema has no standard ASR, LLM, TTS, VAD, or end-to-end latency
fields. The gateway therefore serializes those response-scoped values as
compact JSON in the standard string metadata entry
`response.done.response.metadata.nvidia_metrics`. It does not add a custom
top-level event type or duplicate these values in `session.nvidia`.

### Audio

- WebSocket PCM16 only (`audio/pcm` / `pcm16`); rates: 8 / 16 / 24 / 48 kHz. WebRTC and G.711 are not supported.
- Server VAD is required. `turn_detection: null` (push-to-talk) and non-`server_vad` modes are rejected; VAD threshold, silence duration, prefix padding, and similar tuning are not implemented.
- Default client rate is 24 kHz; resampled to/from pipeline 16 kHz.

### Session Lifecycle Notes

- Welcome enabled (RTVI parity): client text and `response.create` are rejected until the first assistant `response.done`. The gateway accepts `input_audio_buffer.append`, but the pipeline mutes user speech until the greeting finishes. Set `ENABLE_WELCOME_MESSAGE=false` (or `welcome_message: false` in `examples_registry.yaml`) for client-driven sessions.
- The gateway answers an accepted `response.create` with only `response.created`. The assistant item events (`conversation.item.created`, `response.output_item.added`, and `response.content_part.added`) follow when the reply first has speakable text or audio. For a server-VAD turn, `response.created` arrives together with those item events.
- A client-requested reply with no speakable output emits no assistant item events. Examples include empty, whitespace-only, or punctuation-only replies, and tool rounds that finish without a spoken answer. After its LLM and tool work finishes, including any requested follow-up LLM run, the response emits `response.done` with an empty `output` list. The status is `completed`, `failed` when the LLM request fails, or `cancelled` after `response.cancel` or barge-in. A failed LLM request also produces an `error` event with code `pipeline_error`. A server-VAD turn whose reply has no speakable output emits no response events.
- Spoken turns complete after the output transport drains all queued TTS audio; only then does the gateway emit `response.done`.
- Post-handoff `session.update` is narrow: voice and audio-format/rate updates apply live. Input-transcription selector updates are compatibility no-ops. The server-VAD turn mode is immutable; other changes return `unsupported_live_session_update`.
- Pipeline ASR emits `conversation.item.input_audio_transcription.*` regardless of the accepted transcription selector; its requested model is ignored.
- In a spoken response, `response.output_audio.delta` events precede `response.output_audio.done`, `response.output_audio_transcript.done`, `response.content_part.done`, `response.output_item.done`, and finally `response.done`.
- Each server-VAD turn uses one item id and sample-based timestamps. The wire order is `speech_started`, `speech_stopped`, `committed`, `conversation.item.created`, and transcription completion.
- Pipeline barge-in (`InterruptionFrame`) cancels the active Realtime response even when `TTSStopped` never arrives.
- Non-empty `response.create.response` overrides return `unsupported_response_override`; omit the field or send `{}`.

Run `RUN_REALTIME_COMPAT=1 uv run pytest tests/integration/pipecat/test_realtime_openai_sdk_compat.py -v` for a live check. Refer to [`tests/integration/pipecat/README.md`](../../tests/integration/pipecat/README.md) for setup.
