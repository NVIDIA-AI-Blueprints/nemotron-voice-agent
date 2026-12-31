# Configure Services

The Nemotron Voice Agent keeps every built-in LLM, ASR, and TTS service in one catalog, [`services.yaml`](../../services.yaml), at the repository root. Each example picks the services it offers under `pipecat.examples.<example>.services` or `livekit.examples.<example>.services` in [`examples_registry.yaml`](../../examples_registry.yaml). Editable knobs, such as reasoning on/off and the reasoning budget, live in [`settings.yaml`](../../settings.yaml).

This guide covers the **mechanics**: how the catalog is laid out, how the active recipe selects entries, and how to extend it. For the differences in the LiveKit example, refer to [Use the Catalog with LiveKit](#use-the-catalog-with-livekit).

## Required Credentials

Set the keys for your recipe in the repository's `.env`.

| Recipe family | Required `.env` key |
| --- | --- |
| Cloud (`<example>`) | `NVIDIA_API_KEY` |
| Server (`<example>/server`) | `NVIDIA_API_KEY` |
| Performance Server (`generic-assistant/server-perf`) | `NVIDIA_API_KEY` |
| Single-GPU (`<example>/single-gpu`) | `HF_TOKEN` |
| Dynamo (`<example>/dynamo`) | `NVIDIA_API_KEY` for the speech NIMs and `HF_TOKEN` for the Lightning weights |

The LiveKit profiles `generic-assistant-livekit`, `generic-assistant-livekit/server`, and `generic-assistant-livekit/single-gpu` use the same keys as Cloud, Server, and Single-GPU.

For Server, Performance Server, and Dynamo, run `docker login nvcr.io` before `up`. The stock Single-GPU recipe uses `HF_TOKEN` for Hugging Face downloads.

When you supply `NVIDIA_API_KEY`, Pipecat lists NVIDIA Cloud entries alongside the available self-hosted services. Performance Server uses the same catalog for benchmarking and disables browser session setup. LiveKit uses built-in NVIDIA Cloud endpoints only in its Cloud recipe.

## Catalog Layout

`services.yaml` has one section per self-hosted stack:

- `server`: NIM sidecars used by `*/server` and `generic-assistant/server-perf`.
- `single-gpu`: vLLM and NeMo-Speech.cpp used by `*/single-gpu`.

NVIDIA Cloud serves the same NIMs as `server`, so there is no separate cloud section. A `server` entry that is also hosted on NVIDIA Cloud carries an `nvcf` key with only the fields that differ on the cloud. `server` becomes `grpc.nvcf.nvidia.com:443` for speech and `base_url` becomes `https://integrate.api.nvidia.com/v1` for LLMs. Entries without `nvcf` are self-hosted only.

```yaml
server:
  asr:
    nemotron-asr-streaming-english:
      name: "Nemotron ASR Streaming English"
      server: "nemotron-asr-streaming-english:50052"
      model: "cache-aware-parakeet-rnnt-en-US-asr-streaming-sortformer"
      nvcf:
        function_id: "bb0837de-8c7b-481f-9ec8-ef5663e9c1fa"
        model: "nemotron-asr-streaming"
  llm:
    nemotron-lightning:
      name: "Nemotron 3.5 Lightning 30B A3B"
      model_id: "nvidia/nemotron-3.5-lightning-30b-a3b"
      base_url: "http://nvidia-llm:8000/v1"
      extra_params: '{"extra_body":{"repetition_penalty":1.05}}'
      settings: nemotron-nim
      nvcf: {}
```

## How the Active Recipe Selects Entries

Most Pipecat Compose app services set `SERVICE_RECIPE` to `cloud`, `server`, or `single-gpu`. The Dynamo services (`generic-assistant-dynamo` and `multilingual-assistant-dynamo`) and host-native runs (`uv run nva-pipecat`) read this setting from the environment, including the repository's `.env`. They default to `auto`. When switching from Cloud to Dynamo, remove `SERVICE_RECIPE=cloud` from `.env` to restore automatic detection. With an explicit recipe, Pipecat skips detection and continues checking service status.

In `auto`, Pipecat probes the `server` and `single-gpu` endpoints in parallel and caches reachability results for 5 seconds. It selects the section with the most reachable entries, preferring `server` on a tie. If a slot in that section has no reachable entries, Pipecat keeps all entries in that slot so the session readiness check can report the unavailable service.

For host-native runs with local models, start only the named model services so Compose does not also launch an app on the same port. The following table shows which entries each recipe lists.

| `SERVICE_RECIPE` | Self-hosted entries | NVIDIA Cloud entries |
| --- | --- | --- |
| `auto` (unset) | Reachable entries per slot in the detected section. If none in a slot are reachable, all entries in that slot. If no endpoint in either section is reachable, no self-hosted entries when `NVIDIA_API_KEY` is set, or the example's `server` entries otherwise. | `server` entries with `nvcf`, when `NVIDIA_API_KEY` is set |
| `cloud` | none | `server` entries with `nvcf`, when `NVIDIA_API_KEY` is set |
| `server` | `server` section | `server` entries with `nvcf`, when `NVIDIA_API_KEY` is set |
| `single-gpu` | `single-gpu` section | `server` entries with `nvcf`, when `NVIDIA_API_KEY` is set |

`NVIDIA_API_KEY` counts as set only when it is a real key. Empty, unset, and the Compose placeholder `not-needed` hide NVIDIA Cloud entries. With an explicit recipe, the catalog lists every entry of the section except hidden offline ones. The backend checks the selected services when a session starts and reports a clear error when one is not running.

## Per-Example Services and Defaults

Each Pipecat example lists the catalog keys it offers per slot under `pipecat.examples.<example>.services` in `examples_registry.yaml`. The LiveKit example reads `livekit.examples.<example>.services`, as [Use the Catalog with LiveKit](#use-the-catalog-with-livekit) describes. The slot order is the UI order, and the list order is the order inside each slot. A slot reads the catalog category of the same name. To add a slot that reuses another category, map it under `categories`. The first key that is available for the active recipe becomes the default, with self-hosted entries preferred over NVIDIA Cloud.

```yaml
pipecat:
  examples:
    multilingual-assistant:
      services:
        llm: [nemotron-lightning, nemotron-super]
        asr: [nemotron-asr-streaming-multilingual, parakeet-rnnt]
        tts: [magpie-multilingual-tts, chatterbox-multilingual-tts, magpie-zeroshot-tts]
```

On `server` and `single-gpu`, the multilingual ASR default is the self-hosted `nemotron-asr-streaming-multilingual`. On `cloud`, that key has no `nvcf`, so the default becomes `parakeet-rnnt`. To change a default, move the key to the front of its list.

The [Examples table](../../README.md#-examples) links to each example README. Each README lists the models selected for every supported profile.

## Use the Catalog with LiveKit

The Generic Assistant on LiveKit reads the same `services.yaml` entries and the same `SERVICE_RECIPE` values (`cloud`, `server`, and `single-gpu`). Each agent service in [`docker/livekit/docker-compose.yaml`](../../docker/livekit/docker-compose.yaml) sets its recipe. The example has no `auto` recipe, and an unset `SERVICE_RECIPE` means `cloud`. The Cloud recipe offers only entries with an `nvcf` key.

The defaults are the first keys of each slot under `livekit.examples.generic-assistant.services` in `examples_registry.yaml`. To pick another catalog key, set `LLM_SERVICE`, `ASR_SERVICE`, or `TTS_SERVICE` in `.env`, and then recreate the agent service. These variables set the defaults. The **SERVICES** tab of the example's web UI changes the services and their `settings.yaml` settings for a session, and adds custom endpoints when `LIVEKIT_UI_CUSTOM_ENDPOINTS=1` turns them on, as [Services Tab](../../src/nemotron_voice_agent/livekit/examples/generic_assistant/README.md#services-tab) describes. The example does not support ASR entries that use the Transcribe HTTP API, such as `nemotron-transcribe`. For the commands and the Server and Single GPU sidecar setup, refer to [Configure Models](../../src/nemotron_voice_agent/livekit/examples/generic_assistant/README.md#configure-models) in the LiveKit example README.

## Switching Services in the UI

In Pipecat, the **Services** tab lists the active recipe's entries for the example. Click an entry to make it the active selection for that category. Each self-hosted card shows its endpoint's status: **Starting…** while it loads, **Ready** once its HTTP readiness check or TCP port probe passes, and **Error** if it goes offline after the app server has seen it, until it is ready again. A TCP probe confirms the port is open, not that the model is loaded. Offline entries that the app server has never seen are hidden, unless that would leave the slot empty. In that case they show **Not running**. Until you click an entry, the first visible one is used, so a scaled-down Lightning does not stay the default. An entry you clicked stays selected while its card is visible, including when it shows **Starting…** or **Error**. Click another entry to change it. Statuses refresh every five seconds with any `SERVICE_RECIPE`, so a sidecar started later appears without a page refresh. Selections and settings last for the browser tab: they survive disconnect and reconnect, and a page refresh resets them to the example's server defaults. Custom services added through the UI live in browser localStorage, so they survive a refresh.

## Editable Settings

An entry with `settings: <profile>` shows the controls of that `settings.yaml` profile inside the service's card in the Services tab. Click the card to expand them. Values are kept per example, per slot, and per service, so they survive switching between Self-hosted and NVIDIA Cloud. Numbers with `min` and `max` render as a slider with a value box, other numbers as a value box, enums as a dropdown, and booleans as a toggle. The backend validates each value against its `type` or `options` and falls back to the default for invalid or missing values. It clamps a number outside `min`/`max` to the nearest bound. It then writes the value at `path`: inside `extra_params` for an LLM entry, or into the ASR or TTS entry field of that name, such as `synthesis_mode`. `path` defaults to the setting name, so only nested fields set it. A setting with `requires` is sent only while that setting is true. A setting with `below` stays at least `reserve` under the named setting while that setting is set. When that leaves less than its `min`, the backend turns its `requires` setting off, and the Services tab shows that setting as off.

```yaml
x-llm: &llm
  temperature: &temperature {label: "Temperature", type: float, min: 0.0, max: 1.0}
  top_p: {label: "Top P", type: float, min: 0.01, max: 1.0}
  max_tokens: {label: "Max Tokens", type: int, min: 1, max: 16384}
  seed: {label: "Seed", type: int, min: 0}
  enable_thinking:
    label: "Reasoning"
    type: bool
    default: false
    path: extra_body.chat_template_kwargs.enable_thinking

x-reasoning-budget: &reasoning-budget
  label: "Reasoning Budget"
  type: int
  default: 16384
  min: 128
  max: 32768
  requires: enable_thinking
  below: max_tokens
  reserve: 64

nemotron-nim: &nim
  <<: *llm
  reasoning_budget:
    <<: *reasoning-budget
    path: extra_body.reasoning_budget
```

A setting's default comes from, in order: the example's `settings` for that slot and service in `examples_registry.yaml`, a value already at `path` in the entry's `extra_params`, then the profile's `default`. A setting without any default, such as `temperature`, shows `Auto` and is sent only when the user sets it, so the model or pipeline default applies otherwise. Defaults apply even when the client sends no settings, so direct API clients get the same request as the UI.

NIM and vLLM name the budget differently (`reasoning_budget` and `thinking_token_budget`), so each serving engine has its own profile. When NVIDIA Cloud needs a different profile than the self-hosted endpoint, set `settings` inside the entry's `nvcf` block. For example, the Bolt E4B entry uses `nemotron-bolt-4b` for its NIM and vLLM endpoints, which read `thinking_token_budget`, and `nvcf: {settings: nemotron-bolt-4b-nvcf}` for NVIDIA Cloud, which reads `reasoning_budget`. Keys that start with `x-` are shared YAML anchors, not profiles. Supported types are `bool`, `int`, `float`, and `enum`.

The Frontend/Backend Live backend LLM uses the `thinker-llm` slot. It reads the same `llm` entries as the talker through `categories`, and the registry sets its defaults:

```yaml
pipecat:
  examples:
    frontend-backend-live:
      services:
        llm: [nemotron-lightning]
        thinker-llm: [nemotron-super, nemotron-lightning]
      categories:
        thinker-llm: llm
      settings:
        thinker-llm:
          nemotron-super:
            temperature: 0.0
            max_tokens: 4096
            enable_thinking: true
          nemotron-lightning:
            temperature: 0.7
            max_tokens: 4096
            enable_thinking: true
            reasoning_budget: 256
```

## Frontend/Backend Live Decision Models

Frontend/Backend Live can use Dialog-DCN-1 to detect when a caller finishes speaking and Nemotron Decision 8B to classify a completed caller turn. Both features default to off and require a Server or Single GPU recipe. The settings apply to new Pipecat browser sessions, LiveKit Café rooms, and Live gateway sessions over WebSocket or WebRTC on either framework.

### Enable a Decision Model

1. In [`examples_registry.yaml`](../../examples_registry.yaml), open your framework's `frontend-backend-live` entry. For Pipecat, use `config.frontend.cascade.decision_models`. For LiveKit, use `frontend.cascade.decision_models`.
2. Set `audio.enabled` to `true` for Audio Decision. Set `text.mode` to `route` to let Text Decision choose what the frontend does after the caller finishes speaking. To observe its choices before enabling routing, start with `shadow`. You can enable the two services independently.

   ```yaml
   decision_models:
     audio:
       enabled: true
     text:
       mode: route
   ```

3. Start the chosen sidecar. If you run the app through Compose, use the same project name, including any `-p` option.

   - For Audio Decision, add the `audio-decisions` profile to your Server or Single GPU recipe. Replace `<recipe>` with your active recipe name.

     ```bash
     docker compose --profile <recipe> --profile audio-decisions up -d dialog-dcn
     ```

   - For the [Text Decision sidecar](../../docker/sidecars/docker-compose.nemotron35-decision.yaml), add the `nemotron-35-decision-single-gpu` profile to your Single GPU recipe.

     ```bash
     docker compose --profile <recipe> --profile nemotron-35-decision-single-gpu \
       up -d nemotron-35-decision-vllm
     ```

4. After the sidecar is healthy, restart the app and start a new session. Plan for additional GPU 0 memory when you start the stock sidecars.

To use a different self-hosted endpoint, set `audio.service` or `text.service` to its catalog key. Use a Dialog-DCN endpoint for Audio Decision and a compatible `/v1/systemone` endpoint for Text Decision. Put the entry in the same `server` or `single-gpu` section as your app's other local services. With `SERVICE_RECIPE=auto`, Pipecat selects that section using those other services. A host-native Pipecat deployment maps the stock catalog addresses to their published ports.

For a LiveKit gateway running on the host, point `SERVICES_PATH` at your [copied service catalog](use-live-gateway.md#run-with-local-models). Set the selected `audio-decisions` entry's `base_url` to `http://127.0.0.1:8610`. Set the `text-decisions` entry's `base_url` to `http://127.0.0.1:18006/v1`. Use the address that the gateway can reach if the decision service runs on another host.

### Tune and Disable the Models

If a decision model's selected catalog entry or slot is missing or blank in `services.yaml`, the session uses that model's fallback. The other decision model still runs if it is enabled and its service is ready.

- **Audio Decision.** Set `audio.threshold` to tune the probability that triggers an end-of-turn decision. If omitted, the frontend uses the service entry's threshold, which is `0.8` for the stock entry. If the decision service is unavailable at session setup, the frontend uses its normal turn detector.
- **Text Decision.** Set `text.threshold` to the required confidence and `text.timeout_seconds` to a positive, finite number of seconds. The defaults are `0.95` and `0.3` s. The Talker takes over when the classifier returns an uncertain choice or the service fails.
- **Turn a model off.** Set `audio.enabled` to `false` or `text.mode` to `"off"`. To disable both for the deployment, set `DISABLED_SERVICE_SLOTS=audio-decisions,text-decisions`. Use a single slot name to disable just that model. For Compose, set the variable in `.env` and recreate the app container. For host-native runs, set it in the app environment and restart the app. The setting applies to new sessions. Manage the sidecar containers separately through Compose.

### Choose a Text Decision Mode

The following modes control how the frontend uses the classifier's choice.

| `text.mode` | Behavior |
| --- | --- |
| `route` | Choose `wait`, `speak`, or `delegate` using the finished caller turn, recent conversation, and current work state. This includes turns during active backend work. A `talker` choice uses the regular Talker route. |
| `shadow` | Log classifier choices while the Talker routes the conversation. Compare `text_decision.scored` and `text_decision.talker` in the logs. |
| `backchannel` | Stay quiet on a high-confidence acknowledgment when no work or reply is pending. The Talker handles other turns. |
| `off` | Use the Talker for all routing. This is the default. |

After Text Decision selects `speak` or `delegate` in `route` mode, the Talker words the reply or acknowledgment for that action. The Writer presents backend results.

The frontend uses the regular Talker route for grouped caller turns and while speech is paused. If the wording for a selected `speak` is unusable before any speech goes out, the frontend can retry with the regular Talker once while the turn is current.

If work changes before the frontend speaks a selected reply or hands off a selected request, it can use the regular Talker route with the updated state.

The Talker response format is configured separately from Text Decision. Both frameworks support JSON with or without a schema. Pipecat also supports experimental tool calling through its [Talker style](../../src/nemotron_voice_agent/pipecat/examples/frontend_backend_live/README.md#talker-style) setting.

## Adding a Self-Hosted Service

To configure a specific local model, check its Docker Compose file under [`docker/sidecars/`](../../docker/sidecars/) for the **service name**, **port**, and the **profile** that launches it, then point a catalog entry at that endpoint. For example, Nemotron ASR Streaming (English) is defined in [`docker/sidecars/docker-compose.nemotron-asr.yaml`](../../docker/sidecars/docker-compose.nemotron-asr.yaml):

```yaml
services:
  nemotron-asr-streaming-english:
    image: nvcr.io/nim/nvidia/nemotron-asr-streaming:1.5.0
    profiles:
      - generic-assistant/server
      - frontend-backend-live/server
    ports:
      - "50152:50052"   # host:container (gRPC)
    environment:
      NIM_TAGS_SELECTOR: type=en-US,mode=str
```

The matching entry under `server` points at that Compose service name and **container** port (`50052`). For host-native runs, the backend rewrites it to the published host port automatically. Here `nemotron-asr-streaming-english:50052` becomes `localhost:50152`.

Every speech sidecar publishes its own host ports, so alternatives can run side by side and the Services tab switches between them. A gRPC speech sidecar needs unused host ports in its Compose file and a matching row in `LOCAL_SPEECH_PORTS` in [`src/nemotron_voice_agent/pipecat/runtime/utils.py`](../../src/nemotron_voice_agent/pipecat/runtime/utils.py), which drives both the host rewrite and the readiness check. HTTP-only speech sidecars use `_HOST_RUNTIME_PORT_OVERRIDES` for the host port and `health_path` on their catalog entry for readiness, as LLMs do.

| Sidecar | gRPC host port | HTTP host port |
| --- | --- | --- |
| `nemotron-asr-streaming-english` | `50152` | `9001` |
| `nemotron-asr-streaming-multilingual` | `50252` | `9101` |
| `parakeet-ctc-asr` | `50352` | `9201` |
| `parakeet-rnnt-asr` | `50452` | `9301` |
| `nemotron-transcribe` | — | `9002` |
| `magpie-multilingual-tts-service` | `50151` | `9000` |
| `chatterbox-tts-service` | `50251` | `9100` |
| `magpie-zeroshot-tts-service` | `50351` | `9200` |

When two containers serve the same model for different profiles, give them the same Compose network alias so one catalog entry covers both. Every NeMo-Speech.cpp ASR variant answers on `nemo-speech-asr`, every NeMo-Speech.cpp TTS container answers on `nemo-speech`, and both single-GPU Lightning containers answer on `nvidia-llm-vllm`.

To run models locally for a **new example**, add your example's profile (for example `my-example/server`) to the relevant service(s) under `docker/sidecars/`, add the app service with `SERVICE_RECIPE` in `docker/pipecat/docker-compose.yaml`, and list the catalog keys under `pipecat.examples.<example>.services` in `examples_registry.yaml`. Refer to [Deployment Profiles](../01-getting-started.md#docker-based-deployment) for the profile list.

## Adding an NVIDIA Cloud Service

Add `nvcf` to the matching `server` entry. Refresh the browser for host-run development, or restart the app container. `services.yaml` is bind-mounted.

```yaml
server:
  tts:
    my-custom-tts:
      name: "My Custom TTS"
      server: "my-custom-tts-service:50051"
      voice_id: "Magpie-Multilingual.EN-US.Aria"
      model: "magpie-tts-multilingual"
      synthesis_mode: stitched
      nvcf:
        function_id: "<NVCF_FUNCTION_ID>"
```

```yaml
server:
  llm:
    my-custom-llm:
      name: "My Custom LLM"
      model_id: "org/model-name"
      base_url: "http://my-custom-llm:8000/v1"
      supported_languages: [en, de]
      nvcf: {}
```

`supported_languages` is optional LLM capability metadata for the multilingual assistant. When present, the UI offers only session locales whose base language appears in the list. Omit it for a custom LLM when its language capabilities are unknown; this preserves unrestricted, backward-compatible behavior. An explicitly empty list permits no session locales.

`health_path` is an optional self-hosted LLM field with the serving engine's readiness path, such as `/v1/health/ready` for NIM or `/health` for vLLM. Before a session starts, the backend checks it on the `base_url` host and port, and reports a stopped or loading LLM instead of connecting. Entries without it skip the check.

ASR entries can set `speaker_diarization_supported: true` to show the **Diarization** control in the UI, and `speaker_diarization_max_speakers` to cap the speaker count. For details, refer to [Enable Speaker Labels](enable-speaker-labels.md).

`streaming_url` is an optional self-hosted LLM field that points at an OpenAI Realtime text session WebSocket. The Services tab shows a **Streaming Input** toggle for it when the example lists `streaming_input` under `capabilities`. For details, refer to [Configure LLM](configure-llm.md).

## Frontend/Backend Live Backend Endpoints

For the Live backend model, `api` defaults to `chat-completions`. Keep that default for the bundled NIM and vLLM recipes and for model profiles that require a reasoning budget or seed. Backend requests to the Responses API do not carry those two settings.

Use `api: openai-responses` with an endpoint that honors `parallel_tool_calls: false`, streams the round's events, and reports output cutoffs with `response.incomplete`. The worker's default timeout is 45 seconds for the first event and 30 seconds between events. You can configure these limits under `core.backend.llm` or `core.backend.llm-agent.worker`.

A top-level `api` on a `server` entry also applies to its NVIDIA Cloud variant. Set `api` inside `nvcf` to override it for that variant. The backend uses `NVIDIA_API_KEY` by default. For a catalog endpoint with its own credentials, set `api_key_env` to the name of the variable that holds the key.
