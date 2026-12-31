# Frontend/Backend Live on LiveKit

The Bluebird Cafe room and the standalone Live gateway share a LiveKit Agents voice pipeline. The Talker can reply directly, delegate a request, or wait. The backend does the delegated work, and the Writer uses the conversation and ready results to word the reply.

## Default Models

[`examples_registry.yaml`](../../../../../examples_registry.yaml) selects defaults for each recipe from [`services.yaml`](../../../../../services.yaml).

| Profile | Speech Recognition | Talker and Writer | Direct Backend Worker | Text-to-Speech |
| --- | --- | --- | --- | --- |
| Cloud | Nemotron ASR Streaming English | Nemotron 3.5 Lightning 30B A3B | Nemotron 3.5 Super VL 120B A12B | Magpie TTS Multilingual |
| Server | Nemotron ASR Streaming English NIM | Nemotron 3.5 Super VL 120B A12B NIM | Nemotron 3.5 Super VL 120B A12B NIM | Magpie TTS Multilingual NIM |
| Single GPU | Nemotron Speech Streaming English 0.6B through NeMo-Speech.cpp | Nemotron 3.5 Lightning 30B A3B through vLLM | Nemotron 3.5 Lightning 30B A3B through vLLM | Magpie TTS Multilingual through NeMo-Speech.cpp |

Reasoning is off for the Talker and Writer and on for the backend Worker by default.

## Running the Example

### Try Bluebird Cafe

1. Choose a LiveKit recipe and enable the [Café room scenario](../generic_assistant/README.md#frontendbackend-café) before starting it.
2. Open the LiveKit UI at `http://localhost:3000/`. Select **Bluebird Cafe** in the **PROMPT** list, then select **Connect**.
3. Ask for the menu after the greeting. Expect a spoken reply and a **Backend task** card with the menu. Add an item to the cart and say “Place my order” to try checkout. The café keeps orders in memory.
4. Select **Disconnect** to end the session.

For phone calls, [map a number to the Café scenario](../generic_assistant/SIP.md#4-map-a-number-to-a-use-case).

### Connect an Application

Set `SERVICE_RECIPE` to `cloud`, `server`, or `single-gpu` in `.env`, along with `LIVE_API_TOKEN` and your model credentials. For recipe settings, local model setup, and client examples, refer to the [LiveKit gateway instructions](../../../../../docs/how-to/use-live-gateway.md#livekit).

To run the gateway on the host, use this command from the repository root.

```bash
uv run --env-file .env --no-default-groups --group livekit \
  nva-livekit-gateway --host 127.0.0.1 --port 7861
```

The gateway serves `/v1/live` sessions over WebSocket and WebRTC.

## Configuration

Edit `livekit.examples.frontend-backend-live` in the example registry.

| Key | What It Controls |
| --- | --- |
| `services` | The available model and speech service slots. |
| `llm_defaults` | The default Talker and Writer model for each recipe. |
| `backend_llm_defaults` | The default direct backend model for each recipe. |
| `frontend.cascade.decision_models` | Optional Audio Decision for turn endings and Text Decision for caller routing. Set `text.mode: route` to choose whether to wait, speak, or delegate during backend work. Follow [Enable a Decision Model](../../../../../docs/how-to/configure-services.md#enable-a-decision-model) for Café rooms and the Live gateway. |
| `core` and `cafe_core` | The delegation settings for standalone gateway sessions and Café rooms, respectively. |

NeMo Fabric workers use `models.default.model` from their [Fabric runtime profile](../../../../../docs/how-to/connect-an-agent-harness.md#connect-through-nemo-fabric).

To customize the instructions, refer to the [shared Frontend/Backend Live prompt catalog](../../../../../docs/how-to/configure-prompts.md#frontendbackend-live-prompt-catalog).

## Code Layout

[`pipeline.py`](pipeline.py) builds the LiveKit voice pipeline for both paths. [`gateway.py`](gateway.py) mounts the standalone Live API, and [`room.py`](room.py) registers the Café scenario. Both use the [shared delegation engine](../../../core/delegation/README.md).
