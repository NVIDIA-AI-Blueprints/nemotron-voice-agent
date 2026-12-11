# Tune Pipeline Performance

This section covers pipeline configurations for optimizing the performance and user experience of the Nemotron Voice Agent. It applies to the Pipecat examples (`nva-pipecat`).

- [Smart Turn Detection](#smart-turn-detection)
- [Chat History Limit](#chat-history-limit)
- [Audio Output Buffering](#audio-output-buffering)
- [Uvicorn Worker Scaling](#uvicorn-worker-scaling)
- [ASR Stream Capacity and Input Batching](#asr-stream-capacity-and-input-batching)
- [Transport Selection](#transport-selection)

## Smart Turn Detection

By default the cascaded pipeline uses Pipecat's ML-based [**Smart Turn**](https://docs.pipecat.ai/api-reference/server/utilities/turn-detection/smart-turn-overview) detection to decide when the user has finished speaking, so the agent replies promptly without cutting the user off. [Silero VAD](https://docs.pipecat.ai/server/utilities/audio/silero-vad-analyzer) (`stop_secs=0.2`) detects the pause, and the Smart Turn model then judges whether the turn is actually complete. If the model still has not finalized after the Smart Turn silence fallback (default **1.0 s**, `SMART_TURN_STOP_SECS`), the turn completes anyway (fallback).

> The [Frontend/Backend Live example](../../src/nemotron_voice_agent/pipecat/examples/frontend_backend_live/README.md#configuration) sets its own turn detection in `frontend.cascade.speech` of its settings, the `config` block of its `examples_registry.yaml` entry: `vad_start_seconds` (0.12 s of speech marks the caller as speaking and starts their turn while the bot is silent), `vad_stop_seconds`, `turn_silence_seconds`, and `interrupt_min_words` (the words that start the caller's turn while the bot speaks). The variables in this section do not apply to it. For how its turns start and end, refer to [Turns and Interruptions](../../src/nemotron_voice_agent/pipecat/examples/frontend_backend_live/README.md#turns-and-interruptions).

### How It Works

1. The user speaks, and ASR emits interim transcripts as audio streams in.
2. Silero VAD detects a pause in speech.
3. NVIDIA ASR independently finalizes after its configured 320 ms trailing-silence endpoint and emits a finalized transcript.
4. The Smart Turn model analyzes the recent audio and classifies the turn as **complete** or **incomplete**. If it is incomplete but silence continues past the Smart Turn stop threshold (default 1.0 s, `SMART_TURN_STOP_SECS`), the turn completes anyway (fallback).
5. Once the turn is complete, Pipecat's stock turn analyzer strategy closes it immediately if a finalized transcript is available. Otherwise, it closes the turn after the speech-to-text (STT) safety-net timeout, provided some transcript text has arrived. The transcript goes to the LLM, and TTS streams the reply back.

ASR endpointing is not triggered directly by the Silero VAD-stop frame. This
keeps ASR finalization independent from the acoustic pause signal used by
Smart Turn.

### Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `USE_SILERO_VAD_TURN_DETECTION` | `false` | Keep `false` for Smart Turn. Set `true` to disable it and use pure Silero VAD end-of-utterance detection instead. |
| `SILERO_VAD_STOP_SECS` | `0.5`, or `0.8` with single-GPU Transcribe | Silence (seconds) before end-of-utterance in pure-VAD mode, including Transcribe. |
| `SMART_TURN_STOP_SECS` | `1.0` | Smart Turn silence fallback (seconds) before the turn completes without a `COMPLETE` classification. Applies **only** in Smart Turn mode (`USE_SILERO_VAD_TURN_DETECTION=false`). |

The Generic and Multilingual Assistants always use pure Silero VAD with Nemotron 3.5 Transcribe, regardless of `USE_SILERO_VAD_TURN_DETECTION`.

> On the Smart Turn path, a fixed `0.2 s` Silero VAD pause (`stop_secs=0.2`) first detects the silence. The Smart Turn model then gets up to the configured fallback period (default `1.0 s`, `SMART_TURN_STOP_SECS`) to finalize the turn. Only `SILERO_VAD_STOP_SECS` is ignored in Smart Turn mode. The `generic-assistant/server-perf` profile forces pure Silero VAD (`USE_SILERO_VAD_TURN_DETECTION=true`, `SILERO_VAD_STOP_SECS=0.5`) for lower-overhead load testing.

### Key Components

| Component | Purpose |
|-----------|---------|
| [`SileroVADAnalyzer`](https://docs.pipecat.ai/server/utilities/audio/silero-vad-analyzer) | Voice activity detection with a configurable silence threshold |
| [Smart Turn](https://docs.pipecat.ai/api-reference/server/utilities/turn-detection/smart-turn-overview) (default) | ML end-of-utterance detection for natural turn-taking (`LocalSmartTurnAnalyzerV3`, fallback `stop_secs` default `1.0`, `SMART_TURN_STOP_SECS`) |
| `SpeechTimeoutUserTurnStopStrategy` | End-of-turn strategy used **only** in pure-VAD mode. Ends the turn on a VAD silence timeout instead of the Smart Turn model |

The [Omni examples](../../src/nemotron_voice_agent/pipecat/examples/omni_assistant/README.md) run ASR inside the model, so no upstream `TranscriptionFrame` exists when Smart Turn completes. They use Pipecat's `TurnAnalyzerUserTurnStopStrategy` with `wait_for_transcript=False` and a `VADUserTurnStartStrategy`. This setting lets the same [Smart Turn](https://docs.pipecat.ai/api-reference/server/utilities/turn-detection/smart-turn-overview) model (`LocalSmartTurnAnalyzerV3`, fallback `stop_secs` default `1.0`, `SMART_TURN_STOP_SECS`) finalize the audio-only turn without waiting for a transcript.

## Chat History Limit

Every turn appends to the LLM's context. Left unbounded, that context keeps growing, which raises latency (more tokens to process means a higher time-to-first-token), increases cost, and eventually overflows the model's context window. For real-time voice, a small, bounded context is what keeps replies fast. Pipecat manages history through its [context aggregators](https://docs.pipecat.ai/guides/learn/context-management) and built-in [context summarization](https://docs.pipecat.ai/pipecat/fundamentals/context-summarization). The examples wire a **turn-count** window (`CHAT_HISTORY_RECENT_TURNS`) on top for a predictable per-turn budget.

We use context summarization logic for our examples to always **pin the initial prompt / system messages** loaded at session start. Nemotron's chat template carries the assistant instructions and tool definitions in the *user* section, so those must stay verbatim. Evicting them (as a token-based window might) would degrade tool-calling and persona. Only the older **conversational** turns are trimmed, and the handling differs by example:

- **Generic** and **Multilingual** assistants **summarize** older history: once the conversation grows past the recent window, the older turns are condensed into a single pinned summary message (an additional LLM call after the turn), and the most recent `CHAT_HISTORY_RECENT_TURNS` turns are kept verbatim.
- **Frontend/Backend Live** does not read `CHAT_HISTORY_RECENT_TURNS`. Its talker keeps a token budget, `frontend.cascade.memory.context_tokens` in the example's settings, and drops the oldest turns, never the prompt, after the history passes the `compact_at` share of that budget. The backend's history budget is the core's `delegation.context_tokens`. For details, refer to [Use the Live Gateway → Errors and Limits](use-live-gateway.md#errors-and-limits).

### Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `CHAT_HISTORY_RECENT_TURNS` | `10` (Generic / Multilingual) | Most recent non-prompt turns kept before older history is summarized |

```bash
# Override the per-example default (applies to whichever example is running, except Frontend/Backend Live)
CHAT_HISTORY_RECENT_TURNS=10
```

### How It Works

When the message count exceeds `CHAT_HISTORY_RECENT_TURNS`:

1. Initial prompt messages loaded at session start are always preserved.
2. The most recent `CHAT_HISTORY_RECENT_TURNS` turns are kept verbatim.
3. Older non-prompt turns are **summarized into one pinned summary message** (Generic / Multilingual).

### Recommendations

| Use Case | Value |
|----------|-------|
| Standard conversations | `10`–`20` |
| Multilingual mode | `5-10` |

## Audio Output Buffering

`AUDIO_OUT_10MS_CHUNKS` sets how many 10 ms audio frames the server batches per outbound send (the output buffer depth). The default is `5` (50 ms) for WebRTC and `10` (100 ms) for WebSocket.

```bash
# In .env: override the transport default
AUDIO_OUT_10MS_CHUNKS=10
```

- **WebRTC, `5` (50 ms):** lowest latency.
- **WebSocket, `10` (100 ms):** smoother over a plain stream.
- **High concurrency, `10`–`40` (100–400 ms):** prevents glitches under load.

**Why buffer, and why more for WebSocket.** WebRTC ships its own jitter buffer and paces media for you, so a small buffer stays glitch-free at low latency. A raw WebSocket stream has no media-layer jitter buffer (frames ride a plain TCP connection), so under network jitter or many concurrent sessions, too-small chunks starve the client and you hear gaps or crackle. A larger buffer absorbs that variance, trading a little added latency for stable playback. Raise it further as concurrency grows.

**Telephony / server-side: send in bursts.** When the consumer is a telephony gateway (SIP/PSTN) or another server that does its own buffering and pacing, real-time chunking on our side only adds latency. Use a custom transport to send audio as soon as it is generated, and let the downstream handle playout timing.

**Barge-in trade-off.** Buffering works against fast barge-in: when the user interrupts, audio already queued downstream keeps playing until it drains, so the bot talks over the user for up to the buffer's duration. The bigger the buffer, the longer that tail. For low barge-in latency with a large buffer, the client must **flush its playback queue** on interruption (drop the buffered audio) rather than play it out. Custom and telephony clients (typically on the WebSocket path) should implement this flush.

## Uvicorn Worker Scaling

`UVICORN_WORKERS` controls how many `uvicorn` worker processes accept incoming sessions.

```bash
# .env or container env
UVICORN_WORKERS=<workers>
```

Keep `UVICORN_WORKERS=1` for local development or a personal assistant. For cloud deployments and scaling experiments, use a higher value. For the recommended scaling deployment shape and its companion tuning values, see [Reproducing the recommended scaling setup](../../benchmarking_tools/scaling-perf/README.md#reproducing-the-recommended-scaling-setup).

When `UVICORN_WORKERS > 1`, **session-config-based WebRTC and WebSocket flows are disabled** because that state is process-local. For multi-worker deployments, use one of these patterns:

- keep a **single worker** if you depend on per-process session config
- use **sticky routing** so a session stays on the same worker
- move session state into **shared storage**

### Balance sessions across workers

With `UVICORN_WORKERS > 1`, all workers wait on one listening socket and the worker that wakes first takes the next connection, so a few workers can end up with most sessions. `NVA_WORKER_BALANCE=1` makes a worker take a new connection only while it holds the fewest sessions of all live workers, so the first sessions go one per worker and the load then grows evenly.

```bash
# .env or container env
UVICORN_WORKERS=<workers>
NVA_WORKER_BALANCE=1
```

It is off by default and does nothing with one worker. Turning it on runs the server on the standard asyncio event loop instead of uvloop. Compare it with running several single-worker replicas behind a load balancer before relying on it.

## ASR Stream Capacity and Input Batching

The Generic and Multilingual Assistants read each session's streaming ASR results on a dedicated `nva-asr-stream` thread pool in every `uvicorn` worker. Each active session holds one of those threads for its whole lifetime. Keeping them off the event loop's default executor stops a worker full of sessions from starving the service readiness checks that run before a WebSocket is accepted. Without that separation, a worker that already held 32 sessions could reject new connections with `Health check timed out` even though every model was healthy.

Two settings control the pool:

```bash
# .env or container env
NVA_ASR_MAX_STREAMS_PER_WORKER=64   # default 64
NVA_ASR_INPUT_BATCH_MS=0            # default 0 (off)
```

- `NVA_ASR_MAX_STREAMS_PER_WORKER` is the most `/api/ws` sessions that one worker process admits for the Generic and Multilingual Assistants, which read ASR through the isolated reader. A worker at the limit refuses the connection with HTTP 503 before accepting it. Where the server cannot send an HTTP response, it accepts the socket and closes it at once with WebSocket code `1013` (try again later), so a load balancer can retry another replica. A refused session keeps its stored configuration, so a retry with the same `session_id` still finds it. The limit is per `uvicorn` worker process; with `UVICORN_WORKERS=N`, the container admits up to `N` times this value. WebRTC sessions do not use this check.
- `NVA_ASR_INPUT_BATCH_MS` groups the 16 kHz input audio into messages of this length before it is sent to the streaming ASR server. The default of `0` forwards each input frame as it arrives, which is about 32 ms of audio per message. The ASR model processes audio in 160 ms chunks, so `160` sends one message instead of five and reduces per-message CPU cost in the Pipecat worker. A trailing partial batch is sent after one batch period, so batching adds at most that much delay to the end of an utterance. Measure ASR time to first byte and end-to-end latency on your own hardware before enabling it.

## Transport Selection

The server supports both WebRTC and WebSocket transports simultaneously on different endpoints:

| Transport | Endpoint | Best For |
|-----------|----------|----------|
| **WebRTC** | `POST /api/offer` | Production voice interactions, lowest latency |
| **WebSocket** | `WS /api/ws` | Telephony / server-side integrations, testing, firewall-restricted environments, simpler deployments |

**For telephony (SIP/PSTN) and server-to-server use cases, use the WebSocket endpoint.** It streams raw audio frames you can bridge to a gateway or another service. WebRTC is best for direct browser clients, where its built-in jitter buffering and NAT traversal give the lowest latency.

### Choosing which transports are exposed

Both transports are exposed by default and the browser UI picks one. To restrict the server to a single transport, set `pipecat.transports` in [`examples_registry.yaml`](../../examples_registry.yaml) or override it at runtime with the `TRANSPORT_SELECTION` environment variable (the env var wins):

| Value | Exposes |
|-------|---------|
| `all` (default) | WebRTC and WebSocket |
| `webrtc` | WebRTC only |
| `websocket` | WebSocket only |

```bash
# .env: e.g. expose only WebSocket for a telephony / server-side deployment
TRANSPORT_SELECTION=websocket
```
