# Generic Assistant on LiveKit

The Generic Assistant on LiveKit is a Nemotron voice agent built on the [LiveKit Agents](https://docs.livekit.io/agents/) framework. By default, NVIDIA models run the three steps of the pipeline. Nemotron automatic speech recognition (ASR) turns your speech into text, a Nemotron large language model (LLM) writes the reply and calls tools, and Magpie text-to-speech (TTS) speaks it. You can choose other models, as [Configure Models](#configure-models) describes. LiveKit orchestrates the pipeline with voice activity detection, interruption (barge-in), and tool calls. Its WebRTC server carries the audio between the client and the agent in real time.

A web UI shows live transcripts and tool calls. Its **SERVICES** tab chooses the LLM, ASR, and TTS [services](#services-tab) for a session. Its **PROMPTS** tab holds the [sample use cases](#sample-use-cases) and your custom prompts. Its **TOOLS** tab shows the tools of the chosen use case. You can also choose a [voice](#voice-selection). The same agent can also answer phone calls. An optional [Session Initiation Protocol (SIP)](#phone-calls-sip) service connects a phone number, or a contact-center platform, to the agent, and each number can map to a different use case. Run the pipeline on NVIDIA Cloud (NVCF), or on your own GPU, with one of the [deployment profiles](#deployment-profiles).

## How It Works

The assistant is a cascade, in which each stage hands its output to the next. The ASR, LLM, and TTS services run on NVIDIA Cloud or in local sidecars, depending on the profile, as the following diagram shows.

![Architecture of the LiveKit example: the browser UI or a phone connects to the LiveKit server, and the agent worker runs VAD, ASR, LLM, TTS, and the use-case tools](images/architecture.svg)

Each stage has the following role:

1. **Client.** The browser sends your microphone audio to a LiveKit room over WebRTC, and plays the agent's audio. With the optional [SIP service](#phone-calls-sip), a phone caller joins the same kind of room, and the rest of the cascade is the same.
2. **VAD.** The Silero VAD model detects when you start and stop speaking.
3. **ASR.** The ASR model turns your speech into text while you talk.
4. **LLM.** The LLM writes the reply and calls the tools of the selected use case.
5. **TTS.** The TTS model speaks the reply as it streams in.
6. **Barge-in.** The VAD keeps listening while the agent speaks. If you talk over it, the agent stops, and your new speech becomes the next turn.

## Deployment Profiles

The profiles match the three modes of the repository's Pipecat examples. Choose one for your hardware. The `livekit` section of [`examples_registry.yaml`](../../../../../examples_registry.yaml) lists the services of this example. The first entry of each slot is the default, and the `LLM_SERVICE`, `ASR_SERVICE`, and `TTS_SERVICE` variables pick another catalog key from the root [`services.yaml`](../../../../../services.yaml). The following table lists the profiles and their default models.

| Profile | Compose profile | Hardware | Credentials | ASR | LLM | TTS |
| --- | --- | --- | --- | --- | --- | --- |
| Cloud | `generic-assistant-livekit` | No local GPU | `NVIDIA_API_KEY` | Nemotron ASR Streaming English | Nemotron 3.5 Lightning 30B A3B | Magpie TTS Multilingual |
| Server | `generic-assistant-livekit/server` | Workstation | `NVIDIA_API_KEY` and an NGC login | Nemotron ASR Streaming English NIM | Nemotron 3.5 Lightning 30B A3B NIM | Magpie TTS Multilingual NIM |
| Single GPU | `generic-assistant-livekit/single-gpu` | Compatible GPU workstation; not validated on DGX Spark or Jetson Thor | `HF_TOKEN` | Nemotron Speech Streaming English 0.6B through NeMo-Speech.cpp | Nemotron 3.5 Lightning 30B A3B through vLLM | Magpie TTS Multilingual through NeMo-Speech.cpp |

The Server profile does not support DGX Spark or Jetson Thor. The Pipecat hardware guidance in [Getting Started](../../../../../docs/01-getting-started.md) does not establish LiveKit support on those devices. To use other models, refer to [Configure Models](#configure-models).

The profiles get their model files as follows:

- **Cloud:** None. The models run on NVIDIA-hosted endpoints.
- **Server:** The official NVIDIA NIM containers download their models from NGC at first start. The first run can take 30 to 60 minutes.
- **Single GPU:** Two NeMo-Speech.cpp sidecars load small GGUF files, one for ASR and one for TTS. A script downloads the speech files (under 1 GB each) from Hugging Face. vLLM downloads the LLM (about 21.6 GB) at first start.

## Prerequisites

Complete the prerequisites in the [Getting Started guide](../../../../../docs/01-getting-started.md). This example needs the following software and credentials:

- **Docker with Docker Compose 2.24.4 or newer.** Check the version with `docker compose version`. The Cloud profile needs no GPU.
- **Git**, to clone the repository.
- **An NVIDIA GPU and Docker GPU support** for the Single GPU and Server profiles. Install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), and verify that `nvidia-smi` works inside a container. The Single GPU profile also needs NVIDIA driver 580.x or newer for NeMo-Speech.cpp.
- **Python 3, [`uv`](https://docs.astral.sh/uv/), and `curl` or `wget`** for the Single GPU speech download and Silero voice activity detection (VAD) model build. If you use the Hugging Face `hf` CLI without `uv`, install `gguf==0.19.0` and `numpy==2.2.6` for `python3`.

The credentials depend on the profile:

- **Cloud:** Set `NVIDIA_API_KEY`. Get a key from the [NVIDIA API Catalog](https://build.nvidia.com/).
- **Server:** Set `NVIDIA_API_KEY` to an NGC personal API key with the NGC Catalog service enabled, because the NIM images and models come from NGC. Refer to the [NGC Getting Started Guide](https://docs.nvidia.com/ngc/ngc-overview/index.html#registering-activating-ngc-account).
- **Single GPU:** Set `HF_TOKEN` only. Create a token with read access in your [Hugging Face settings](https://huggingface.co/settings/tokens).
- **Hume Audio Decision Model (optional, any profile):** Set `HUME_API_KEY`. Refer to [Audio Decision Model](#audio-decision-model).

For the Server and Single GPU profiles, use a machine that is not running other model servers, and check the following:

- **Memory:** Stop other model containers before starting a local recipe.
- **Ports:** These host ports must be free: 7880 to 7882 (LiveKit), 3000 (UI), 9000, 9001, 50151, 50152, and 18000 (Server), or 50051, 50052, and 18000 (Single GPU).
- **Pipecat:** Do not run a Pipecat recipe on the same machine at the same time.

## Run the Example

Run every command from the repository root.

1. Create `.env` only if it does not exist:

   ```bash
   test -f .env || cp .env.example .env
   ```

2. Set the credentials for your profile in `.env`. For optional LiveKit settings, refer to [`.env.example`](../../../../../.env.example).
3. [Log in to the NGC registry](../../../../../docs/01-getting-started.md#log-in-to-the-ngc-registry) for Server only.

4. Download speech weights for Single-GPU only. Run the script as your user, not with `sudo`. DGX Spark and Jetson Thor are not validated for this LiveKit recipe.

   ```bash
   bash scripts/download-nemo-speech-models.sh
   ```

   If the script warns that it could not build the Silero VAD model, resolve the warning and rerun the script before starting the recipe. The `livekit-nemo-speech-asr` sidecar requires `vad/silero-v6.2.0.gguf` in the speech model directory.

5. Start one recipe with the helper. Replace `<mode>` with `cloud`, `server`, or `single-gpu` from the table.

   ```bash
   src/nemotron_voice_agent/livekit/examples/generic_assistant/run.sh up <mode>
   ```

   Each profile starts the following app service and sidecars. Every profile also starts `livekit-init`, which writes the LiveKit credentials and exits, and then `livekit-server` and `livekit-ui`:

   | Helper Mode | Compose Profile | Agent Service | Model Sidecars |
   | --- | --- | --- | --- |
   | `cloud` | `generic-assistant-livekit` | `livekit-agent` | none (cloud NVCF) |
   | `server` | `generic-assistant-livekit/server` | `livekit-agent-server` | `livekit-nvidia-llm`, `livekit-nemotron-asr`, `livekit-magpie-tts` |
   | `single-gpu` | `generic-assistant-livekit/single-gpu` | `livekit-agent-single-gpu` | `livekit-nvidia-llm-vllm`, `livekit-nemo-speech-asr`, `livekit-nemo-speech` (TTS) |

   > The sidecars extend the definitions in `docker/sidecars/`. The agent shares the network namespace of `livekit-server`. If you recreate `livekit-server`, run the same `up` command again.

   > After you update the repository, run `docker compose --profile <profile> up -d --build` once. The `up` command reuses an existing image, so without `--build` the agent and the UI run the new source with the old Python dependencies and the old browser client, and can fail at startup.

   The [helper](run.sh) checks prerequisites and waits for the sidecars and agent registration. With plain Compose, use `docker compose --profile <profile> up -d` instead, then run the helper's `wait <mode>` command. Phone calls use a separate, optional [Linux SIP setup](SIP.md).

6. Wait for `Ready to connect`. The first startup can take time to download and load models. If you interrupt the wait with Ctrl+C, the containers keep running. Resume with `src/nemotron_voice_agent/livekit/examples/generic_assistant/run.sh wait <mode>`.
7. Open `http://localhost:3000/` on the Docker host. For another computer, follow [Remote Browser Access](#remote-browser-access). Before you connect, **DEFAULT PIPELINE** shows the deployment's default models.
8. Select **Connect**.
9. Allow microphone access if prompted.
10. Ask a question. Expect a spoken reply from the agent. **PIPELINE IN USE** shows the models the agent reports for your session.
11. Select **Disconnect** to leave the room.
12. Stop the recipe with the mode you started:

    ```bash
    src/nemotron_voice_agent/livekit/examples/generic_assistant/run.sh down <mode>
    ```

    For plain Compose, use `docker compose --profile <profile> down`. To remove LiveKit volumes too, refer to [Cleanup](#cleanup).

## Configuration

The following table lists the main files in this example.

| Path | Role |
| --- | --- |
| `agent.py` | LiveKit agent worker: ASR, LLM, and TTS, with the use case chosen in the UI |
| `audio_decisions.py` | The Audio Decision Model presets, and asks Hume Audio Decisions the session's questions about the user's audio on each turn |
| `config.py` | Resolves the ASR, LLM, and TTS endpoints from the shared service catalog |
| `prompts.yaml` | Prompt catalog. Each use case in `scenarios.py` reads one entry |
| `scenarios.py` | Use cases, each of which pairs a prompt from `prompts.yaml` with its own tools |
| `tools.py` | Plain helpers (date, time, and weather) behind the generic assistant's tools |
| `tool_wrapper.py` | Turns plain functions into LiveKit tools that report their calls to the web UI |
| `voices.py` | Discovers the TTS voices that a speech server offers, for the voice selector |
| `session.py` | Validates the session choices that the UI sends with the join token |
| `service_state.py` | Holds the services, their health, and the voices that the agent worker publishes for the UI server |
| `ui_server.py` | Serves the built web UI, the `/services`, `/prompts`, `/tools`, and `/voices` data, and a LiveKit join token at `POST /token` |
| `run.sh` | Starts, checks, and cleans up the profiles, and sets up SIP |
| `sip_setup.py` | Provisions the optional phone (SIP) integration through `run.sh sip-setup` and `run.sh sip-network` |

The web UI is a React client in [`clients/livekit/`](../../../../../clients/livekit/). The image builds it, so run the `up` command of your profile again after you change it. To work on it with hot reload against a running UI server, run `cd clients/livekit && npm ci && npm run dev`. The Vite server sends the data endpoints to `LIVEKIT_UI_SERVER`, which defaults to `http://127.0.0.1:3000`. Check a change with `npm run lint`, `npm test` (Node.js 22.18 or newer), and `npm run build`.

To change the prompts or add a use case, refer to [Sample Use Cases](#sample-use-cases). To record session audio for debugging, refer to [Enable the Audio Recorder](../../../../../docs/how-to/enable-audio-recorder.md#livekit-generic-assistant).

### Configure Models

The agent reads the repository's [`services.yaml`](../../../../../services.yaml) catalog, which the Pipecat examples also use. To use a different model, set one or more of these variables in `.env`:

```bash
LLM_SERVICE=nemotron-bolt-4b
ASR_SERVICE=nemotron-asr-streaming-english
TTS_SERVICE=magpie-multilingual-tts
```

Then recreate the agent of your profile (`livekit-agent`, `livekit-agent-server`, or `livekit-agent-single-gpu`). For example, this command recreates the Cloud agent:

```bash
docker compose \
  --profile generic-assistant-livekit up -d --force-recreate livekit-agent
```

To list the keys that each profile accepts, with the defaults marked, run this command from the repository root:

```bash
uv run python -m nemotron_voice_agent.livekit.examples.generic_assistant.config single-gpu   # or: cloud, server. Omit to list all
```

The profiles accept these entries:

- **Cloud:** Any listed entry works without other setup.
- **Server and Single GPU:** The entry's sidecar must be running, and [`docker/livekit/docker-compose.yaml`](../../../../../docker/livekit/docker-compose.yaml) starts only the defaults. To run another model locally, add its sidecar from `docker/sidecars/` with `extends`, and give it a network alias that matches the hostname in `services.yaml`.
- **New models:** Add an entry to `services.yaml`, and then select it.
- **Not supported:** ASR entries that use the Transcribe HTTP API, such as `nemotron-transcribe`, do not work. The LiveKit NVIDIA plugin speaks Riva gRPC.

### Services Tab

The variables in [Configure Models](#configure-models) set the default of each slot. The **SERVICES** tab changes the services for a session, and it is locked while a session runs. It works as follows:

- **Choose:** The **LLM Services**, **ASR Services**, and **TTS Services** lists show the entries that the profile offers. Select a card to use it for the next session.
- **Settings:** The catalog LLM cards and the Single GPU ASR card show **Parameters** when you expand them. The LLM cards offer settings from [`settings.yaml`](../../../../../settings.yaml), such as **Temperature**, **Top P**, **Max Tokens**, and **Reasoning**. The Single GPU ASR card offers one setting, **Punctuation**. The TTS cards have no **Parameters**, because this example applies no TTS settings.
- **Custom endpoint:** Custom endpoints are off by default, because the agent connects to any address that a user of the page enters, including addresses inside your network. To turn them on, set `LIVEKIT_UI_CUSTOM_ENDPOINTS=1` in `.env`, and then recreate the UI and agent services. Turn them on only when trusted users alone can reach the UI. Then select **+** to add one. An LLM needs an `http://` or `https://` **Server URL** and a **Model ID**, and it accepts a JSON object in **Extra params JSON (optional)**. An ASR or TTS service needs a gRPC `host:port` address without a scheme. Neither address can contain a user name or password. Only an `https://` URL on NVIDIA's API host, or an NVIDIA gRPC host with a **Function ID**, receives `NVIDIA_API_KEY`. The browser keeps custom endpoints in `localStorage`, except **Extra params JSON**, which lasts until the page reloads. The UI server rejects an unusable endpoint when you connect, and the UI shows the reason.
- **Health:** The agent worker checks each self-hosted service every 10 seconds, and the card shows **Ready**, **Starting…**, or **Not running**. NVIDIA Cloud entries are not checked. A self-hosted entry that is not running is hidden, unless no entry of its slot runs.

If the agent cannot use a choice, it uses the deployment defaults, and the conversation shows an error. If a chosen service is no longer offered when you connect, the session uses the default of that slot without an error.

## Sample Use Cases

The **PROMPT** list in the left panel selects the agent's prompt and tools. Choose one before you connect. It stays fixed for the session, and the generic assistant is the default. The **PROMPTS** tab shows the use cases under **Default Prompts**, and the **TOOLS** tab marks the tools of the chosen use case as **Enabled**. The following table lists the use cases.

| Use case | What it does | Try saying |
| --- | --- | --- |
| Generic assistant | Date, time, and live weather | "What is the weather in Paris?" |
| Insurance claims | Summit Auto Insurance: look up a policy, file a claim, and check a claim | "I was in a fender bender yesterday, my policy is AUT-1001." |
| Clinic booking | Riverside Family Clinic: find open slots, and book and cancel appointments | "I would like to see a dermatologist this week." |
| Bank assistant | Harbor Bank: verify a PIN (demo PIN 1234), then balances, transactions, transfers, and a lost card | "What is my checking balance?" |

The insurance, clinic, and bank data is fictional and held in memory for one session. Apart from Hume when the Audio Decision Model is Hume, only the weather lookup calls an outside service (Open-Meteo, which needs no key). Each tool call shows in the transcript panel. To add a use case, add an entry to `prompts.yaml`, write its tool functions in `scenarios.py`, and register it in `USE_CASES`. LiveKit builds each tool schema from the type hints and the docstring `Args:` section.

To write your own prompt, select **+** in the **PROMPTS** tab, and enter a key and the prompt content, up to 8000 characters. The browser keeps the prompt in `localStorage`, and the **PROMPT** list offers it under its key. A custom prompt runs without tools. It also has no fixed opening line, so the LLM writes a short greeting that follows your prompt.

## Audio Decision Model

The **SERVICES** tab offers an Audio Decision Model after TTS: **Hume** or **None**. With Hume, each turn of any use case also sends your audio to the [Hume Audio Decisions API](https://dev.hume.ai/audio-decisions/docs/overview) through the [LiveKit Hume plugin](https://github.com/livekit/agents/tree/main/livekit-plugins/livekit-plugins-hume), with questions about it. Each answer estimates how a panel of listeners would respond. Questions use the [Hume primitives](https://dev.hume.ai/audio-decisions/docs/primitives) that the LiveKit Hume plugin sends:

| Primitive | Asks | The answer gives |
| --- | --- | --- |
| `noul` | Whether something is true of the audio | The share of listeners who would answer yes, from 0 to 1 |
| `choice` | Which of 2 to 20 unordered options applies | Each option's share, the likeliest option, and how much listeners would agree |
| `score` | Where the audio falls on 2 to 10 ordered levels, lowest first | Each level's share, the mean level, and how much listeners would agree |

Hume starts from one of five presets, which `audio_decision_presets` in `prompts.yaml` defines:

| Preset | Questions | Audio that Hume hears |
| --- | --- | --- |
| Emotion (default) | One `noul` for each core emotion: joy, anger, sadness, disgust, surprise, fear, and neutral | The whole turn, up to Hume's limit of 5 minutes, because expression needs the whole turn |
| Noise | `noise` (`noul`): "Is there noise behind the speaker?" | The last 5 seconds of the turn, because noise in the channel is clear from a few seconds |
| Language | `language` (`choice`): "Which language is spoken?", English or Spanish | The whole turn, because a short reply carries little of the language |
| Speaking rate | `speaking_rate` (`score`): "How fast does the speaker talk?", from Very slow to Very fast | The whole turn, because the rate is an average over the turn |
| Create your own | None: you add your own before you connect | The whole turn |

In the **SERVICES** tab, you can edit everything but the preset's name. Under **Parameters**, **Only the end of each turn** makes Hume hear only the last **Seconds heard** of each turn, 1 to 300, and off, the whole turn. The Noise preset starts on with 5 seconds, and any preset can switch. **Yes/no threshold, %** sets the percentage of listeners saying yes, 0 to 100, at which a `noul` answer reaches the LLM. It starts at 60. **Choice and score agreement, %** sets how much listeners must agree, Hume's `confidence`, 0 to 100, for a `choice` or `score` answer to reach the LLM. It starts at 30. Hume recommends no fixed values, so raise either one if the tags carry answers that are too faint to act on, and lower it if clear answers are missing. You can also edit the context, questions, and guidance, and add questions of any supported primitive, up to Hume's limit of 20 per request. Each question has an ID of lowercase letters, digits, and `_`, its type, its instructions, and the options of a `choice` or the levels of a `score`. The context, up to 1000 characters, describes the recording, such as the setting or who is speaking. **Reset to preset** restores the preset's own values, which also need a **Save**. The guidance, up to 2000 characters, tells the LLM how to act on the answers, and the agent adds it to the use case's prompt. Select **Save** to apply your changes, or **Discard** to drop them. Sessions use the saved values, and the browser keeps them in `localStorage`, per preset. In `prompts.yaml`, questions use Hume's own format, so a question from Hume's documentation can be pasted as is.

To try it:

1. Create a key in your [Hume API key settings](https://cloud.hume.ai/settings/organization/api-keys). Your Hume organization needs Audio Decisions access, which you can request through the [Hume contact form](https://www.hume.ai/contact-form).
2. Set `HUME_API_KEY` in `.env`, and run the `up` command of your profile again. All three profiles pass it to the agent, because Hume is a hosted API.
3. In the **SERVICES** tab, keep **Hume** selected, choose a preset, and then select **Connect**.

With `HUME_API_KEY` set, Hume with the Emotion preset is the default, also for phone calls. Without it, the default is None, and the Hume card shows `HUME_API_KEY not set`. The **DEFAULT PIPELINE** panel shows the default, and **PIPELINE IN USE** shows the session's choice.

Hume adds to the use case's prompt the questions it asks, and how to act on the answers. Before a reply, the agent puts the clear answers in front of your message, labeled with the preset's `tag` in `prompts.yaml`, or its name without one (`Audio` for Create your own), so the LLM reads how you sounded along with what you said. For example, `I am very happy` said in a sad voice reaches the LLM as `[Emotion: sadness 99%] I am very happy`. A `noul` answer shows the share of listeners who would say yes, a `choice` answer its likeliest option and that option's share, and a `score` answer its mean level, as in `frustration 82%, tone warm 54%, naturalness 2.9 of 4`. A `noul` answer is clear at the session's threshold or above. A preset's `threshold` in `prompts.yaml` sets where it starts, and without one it is 0.6 (`DEFAULT_THRESHOLD` in `audio_decisions.py`). A `choice` or `score` answer is clear when its confidence, how much listeners would agree, is at the session's agreement or above. A preset's `agreement` sets where it starts, and without one it is 0.3 (`DEFAULT_AGREEMENT`). A turn without a clear answer gets no tag. The tag stays in the conversation history, so later replies still know how each earlier turn sounded, and the prompt tells the LLM never to quote it. The transcript panel shows your words without the tag, and below them the two highest `noul` answers and every `choice` and `score` answer of each reading, whether or not they reached the LLM, for example `Hume: anger 71% · tone warm 54% · naturalness 2.9 of 4`.

The reply waits up to 2 seconds after you stop speaking for Hume's answer. To answer within that limit, the agent sends each clip to Hume when you stop speaking, before LiveKit decides whether the speech is a turn, so Hume can receive speech that never becomes one, such as a cough or speech while the agent cannot be interrupted. The agent drops the answer for such speech, so it never reaches the LLM or the transcript. When Hume does not answer in time or the request fails, your message gets no tag, and the agent log records the reason. HTTP 401 means a wrong `HUME_API_KEY`, and HTTP 403 means that the organization lacks Audio Decisions access. Preemptive generation is off with Hume, because a reply that starts early would not include the tag.

## Voice Selection

The **Voice** list shows the voices that the TTS server offers. Choose a voice before you connect, or change it during the session. The agent uses the new voice from its next reply and says a short sample. The list works as follows:

- **Discovery:** The agent worker asks each running TTS server for its voices. It asks a server that has not answered every 10 seconds, and asks every server again every five minutes. The list shows the voices of the TTS entry that the **SERVICES** tab selects. A custom TTS endpoint has no list, and the UI shows its **Voice ID** or `Server default`.
- **Language and default:** The list shows voices for the catalog entry's language (`en-US` by default). The default voice is Sofia when the TTS server lists her. Otherwise, it is the `voice_id` in `services.yaml`. For more information, refer to [Configure TTS](../../../../../docs/how-to/configure-tts.md#voices--emotions). The Pipecat examples keep using `voice_id`.
- **Validation:** The UI server and the agent ignore any voice that the server did not list.

## Remote Browser Access

WebRTC is always on. The LiveKit server carries the audio, with UDP on port 7882 and TCP on port 7881 as the fallback. By default, the UI and the LiveKit ports listen on `127.0.0.1`, and LiveKit advertises `LIVEKIT_NODE_IP` (default `127.0.0.1`). The browser must therefore run on the Docker machine or reach it through a tunnel. Browsers also allow the microphone only on `localhost` or HTTPS.

Run `run.sh tunnel` on the laptop and keep it open. It forwards the UI, signaling, and LiveKit TCP media ports, and it stops with an error if a local port is busy. Then open `http://localhost:3000/`. If the laptop does not have this folder, run the plain `ssh` command in the comment instead:

```bash
src/nemotron_voice_agent/livekit/examples/generic_assistant/run.sh tunnel <user>@<host>
# or: ssh -N -L 3000:127.0.0.1:3000 -L 7880:127.0.0.1:7880 -L 7881:127.0.0.1:7881 <user>@<host>
```

To start the tunnel with a plain `ssh -N <host>`, add the forwards to your SSH config on the laptop:

```text
Host spark
  HostName <host>
  User <user>
  LocalForward 3000 127.0.0.1:3000
  LocalForward 7880 127.0.0.1:7880
  LocalForward 7881 127.0.0.1:7881
```

SSH cannot forward UDP, so media falls back to TCP port 7881. To use the example from another machine without a tunnel, set `LIVEKIT_NODE_IP` (the host's LAN address), `LIVEKIT_BIND=0.0.0.0`, and `LIVEKIT_UI_BIND=0.0.0.0` in `.env`, and open the UI at the host's address. Media then flows directly over UDP port 7882. Open the host firewall for 3000/tcp, 7880/tcp, 7881/tcp, and 7882/udp, to your network only. This path uses plain HTTP, so join tokens, and any login you add, cross the network unencrypted. Use the SSH tunnel, or put Transport Layer Security (TLS) in front, on any network that you do not fully trust. A browser exposes the microphone only on HTTPS or `localhost`. A plain-HTTP address therefore needs your browser's insecure-origin setting for that address (in Chrome, `chrome://flags/#unsafely-treat-insecure-origin-as-secure`). On macOS, the browser also needs access under **System Settings** > **Privacy & Security** > **Local Network**. To find which media path a call used, open `chrome://webrtc-internals` before you connect.

For a demo over the internet, point a domain at the server and run an HTTPS reverse proxy that sends `/rtc` to LiveKit and everything else to the UI. The following example uses [Caddy](https://caddyserver.com/):

```text
<your-domain> {
    @livekit path /rtc /rtc/*
    reverse_proxy @livekit 127.0.0.1:7880
    reverse_proxy 127.0.0.1:3000
}
```

Open 80/tcp and 443/tcp for the proxy, and 7881/tcp and 7882/udp for audio, from any source. Then set the following variables in `.env`, and restart with the same `run.sh up` options that you started with:

```bash
LIVEKIT_UI_USERNAME=<username>                    # basic login, for testing
LIVEKIT_UI_PASSWORD=<password>
LIVEKIT_BIND=0.0.0.0                              # the audio ports must be reachable
LIVEKIT_NODE_IP=<the server's public IP address>  # the address LiveKit gives browsers for audio
LIVEKIT_PUBLIC_WS_URL=wss://<your-domain>         # where the page finds LiveKit signaling
```

This setup is for testing only. The login is basic authentication, and it is not production authentication. Set both login variables, because a username without a password locks everyone out. If the public address changes, update `LIVEKIT_NODE_IP` and restart.

This example does not include a Traversal Using Relays around NAT (TURN) relay. A client-server voice session has no peer-to-peer path to relay, and LiveKit falls back to TCP on port 7881 when UDP is blocked. A network that also blocks that port needs a relay over TLS on port 443. LiveKit's built-in TURN server provides one, but this example does not enable it. For more information, refer to the [LiveKit ports and firewall documentation](https://docs.livekit.io/home/self-hosting/ports-firewall/). The Pipecat examples have a separate relay, defined in [`docker/sidecars/docker-compose.coturn.yaml`](../../../../../docker/sidecars/docker-compose.coturn.yaml). For details, refer to [Enable the TURN Server](../../../../../docs/how-to/enable-turn-server.md).

The defaults keep the example private to the machine that runs it:

- **The UI server mints join tokens without authentication** unless you set `LIVEKIT_UI_USERNAME` and `LIVEKIT_UI_PASSWORD`. Each session starts an agent that uses your model quota. Keep the UI on `127.0.0.1` (`LIVEKIT_UI_BIND`) unless the network is trusted.
- **LiveKit ports 7880 to 7882 also bind to `127.0.0.1`.** `LIVEKIT_BIND=0.0.0.0` opens them. Join tokens still require the LiveKit secret.
- **SIP is off by default.** It uses host networking and opens ports to your network. Follow the [SIP guide](SIP.md) before you expose it.
- **Credentials reach only the containers that use them.** Only the cloud agent receives `NVIDIA_API_KEY`, and no application container receives `HF_TOKEN`. Every agent receives `HUME_API_KEY`, because any profile can use the Hume Audio Decision Model.
- **The Hume Audio Decision Model sends your audio to a third party.** Each turn sends your audio to Hume: the whole turn, up to 5 minutes, or its last 5 seconds, by preset. With None, no audio goes to Hume.

## Phone Calls (SIP)

The example can also answer phone calls. `run.sh up <profile> --sip` adds Redis and the open source [LiveKit SIP](https://docs.livekit.io/sip/) service. Redis is published on `127.0.0.1` only, and it keeps the number mappings in a volume that survives restarts. `run.sh sip-setup` maps a phone number to a use case, so each number can be a different line. The web UI then shows the number in the **PHONE** panel. SIP needs a Linux host that your SIP provider can reach. It listens on port 5060 and on UDP ports 10000 to 10100 of that host, so the network setup is manual and restricted to the provider's addresses. The provider-neutral [SIP guide](SIP.md) covers the network setup, IP allowlisting for your SIP trunk provider, testing, and troubleshooting, with a Twilio example.

## Cleanup

Use these commands to inspect, stop, and clean up the example:

```bash
src/nemotron_voice_agent/livekit/examples/generic_assistant/run.sh ps                 # show containers
src/nemotron_voice_agent/livekit/examples/generic_assistant/run.sh down single-gpu    # stop a profile
src/nemotron_voice_agent/livekit/examples/generic_assistant/run.sh clean single-gpu   # stop and delete the LiveKit volumes, after a confirmation
src/nemotron_voice_agent/livekit/examples/generic_assistant/run.sh clean --image -y   # all profiles, also remove the image, no prompt
```

`down` removes the containers and the network, including the optional SIP and Redis containers. It then confirms that no container of the example remains. `clean` stops the given profile, or all profiles when you omit it. It then removes the LiveKit volumes (`livekit_state` and `livekit_redis`), which all three profiles share. The next start forgets the phone numbers that `sip-setup` mapped. It also generates new LiveKit credentials, unless you set `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` in `.env`. `--image` also removes the example image, which the next start rebuilds. The plain commands are `docker compose --profile <profile> --profile generic-assistant-livekit/sip down`, `docker volume rm nemotron-voice-agent_livekit_state nemotron-voice-agent_livekit_redis`, and `docker image rm generic-assistant-livekit:latest`. Do not run `down -v`. The Compose project is shared with the Pipecat examples, so `-v` also deletes their model caches.

Cleanup never removes the NIM model caches, the downloaded weights (`~/.cache/huggingface` and `models/nemo-speech`), or the pulled sidecar images, because the Pipecat examples and other applications share them. `run.sh up` stops a different running profile for you. With plain Compose, run `down` for the old profile first, or its containers keep their ports.

## Tips and Best Practices

Follow these practices:

- **Run one deployment at a time.** `run.sh up` stops a different running LiveKit profile. Do not run a Pipecat recipe on the same machine at the same time.
- **Keep the example private.** Keep the UI and the LiveKit ports on `127.0.0.1`, and use the SSH tunnel from another computer. Refer to [Remote Browser Access](#remote-browser-access).
- **Keep the shared volumes.** Use `run.sh clean` instead of `docker compose down -v`, which also deletes the model caches of the Pipecat examples. Refer to [Cleanup](#cleanup).

## Troubleshooting

Check the agent log first with `src/nemotron_voice_agent/livekit/examples/generic_assistant/run.sh logs <profile> agent`. The following list covers common symptoms:

- **Transcripts appear but the agent does not answer (Cloud):** The hosted LLM is probably rate limited. The log shows `429 Too Many Requests`, and the UI shows a warning. Wait a minute, or choose another model, for example `LLM_SERVICE=nemotron-bolt-4b`.
- **`LLM was busy. Retrying.` in the transcript panel:** A call failed briefly, and LiveKit retried it. The conversation continues. A rate-limited call shows `(rate limited, HTTP 429)` in the note, and an ASR or TTS failure shows `STT` or `TTS` instead of `LLM`.
- **The UI shows `No voices available for this TTS server`:** The TTS server has not answered yet. A hosted endpoint can take up to 30 seconds when cold, and a local sidecar answers after it loads its models.
- **`port is already allocated`:** Another container holds a host port. Refer to [Prerequisites](#prerequisites) and [Cleanup](#cleanup).

For phone calls, refer to [Troubleshooting](SIP.md#troubleshooting) in the SIP guide. For general failure modes, refer to the [Troubleshooting guide](../../../../../docs/06-troubleshooting.md).
