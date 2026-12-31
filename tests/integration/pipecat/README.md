# Integration and Live Tests

These tests talk to a **running** voice-agent server. They are **not** part of
CI (`pytest tests/unit/pipecat`).

## OpenAI Realtime Compatibility

The integration test covers the following behavior against `WS /v1/realtime`:

1. Multiple turns with the OpenAI Python SDK and GA Realtime events.
2. Session fields, Magpie voice selection, the welcome gate, and recoverable
   errors for unsupported session and response fields.
3. Client function registration with an HTTP LLM endpoint.

The [stubbed Realtime loopback tests](../../unit/pipecat/test_realtime_generic_e2e.py)
cover client function output and the next response separately.

Run the [response lifecycle tests](../../unit/pipecat/test_realtime_response_lifecycle.py)
and [audio handoff tests](../../unit/pipecat/test_realtime_audio_handoff.py) for
controlled response completion, cancellation, and input boundaries. The
[playback history test](../../unit/pipecat/test_realtime_playback_history.py)
checks that a playback cut changes the history in the next model request.

Use the [shared model stream tests](../../unit/core/test_realtime_provider_stream.py)
for provider deadlines and tool policy. The [route tests](../../unit/pipecat/test_server_routes.py)
cover Pipecat startup errors.

Run Generic Assistant with `ENABLE_WELCOME_MESSAGE=true` for the commands below.
The suite waits for a spoken greeting and checks that the gateway gates requests
while the greeting plays. The tests can also connect to the same route on an
API-only app started with `uv run nva-pipecat --realtime-only`.
For the active example, expected media formats, and client function setup, refer
to [Use the Realtime Gateway](../../../docs/how-to/use-realtime-gateway.md).

Set `OPENAI_REALTIME_TEST_VOICE` in the test process to a voice offered by your
configured TTS service. The tests default to `Magpie-Multilingual.EN-US.Aria`.
For local NeMo-Speech.cpp with the Magpie `John` voice, use
`OPENAI_REALTIME_TEST_VOICE=John` when running pytest.

```bash
# Plain HTTP (recommended for local integration):
# Option A — set in .env then recreate:
#   PIPELINE_TLS=false
#   ENABLE_WELCOME_MESSAGE=true
# Option B — one-shot compose override:
printf '%s\n' 'services:' '  generic-assistant:' '    environment:' '      PIPELINE_TLS: "false"' \
  '      ENABLE_WELCOME_MESSAGE: "true"' > /tmp/nva-tls-off.yml
PIPELINE_TLS=false docker compose -f docker-compose.yml -f /tmp/nva-tls-off.yml \
  --profile generic-assistant up -d --force-recreate generic-assistant

OPENAI_REALTIME_WS_BASE=ws://127.0.0.1:7860/v1 RUN_REALTIME_COMPAT=1 \
  uv run pytest tests/integration/pipecat/test_realtime_openai_sdk_compat.py -v -s

# TLS docker default (self-signed; browsers often fail wss without trusting the cert):
RUN_REALTIME_COMPAT=1 OPENAI_REALTIME_WS_BASE=wss://127.0.0.1:7860/v1 \
  uv run pytest tests/integration/pipecat/test_realtime_openai_sdk_compat.py -v -s
```
