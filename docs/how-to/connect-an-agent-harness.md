# Connect an Agent Harness

The [Frontend/Backend Live example](../../src/nemotron_voice_agent/pipecat/examples/frontend_backend_live/README.md) can run delegated work on an agent that you operate. The `harness` backend supports NVIDIA NeMo Fabric and the Agent Client Protocol (ACP). For ACP, use standard input and output (stdio) to start a local agent or WebSocket to connect to a running deployment.

## Connect through NeMo Fabric

Install the NeMo Fabric SDK in the Voice Agent environment.

```bash
uv sync --locked --group fabric
```

Include `--group fabric` in your `uv run` command alongside the groups for your frontend. For example, add it to the [LiveKit gateway command](use-live-gateway.md#livekit).

For a container deployment, add `--group fabric` to both `uv sync` commands in the Dockerfile for your frontend. Keep `pipecat` and `harness` in the [Pipecat Dockerfile](../../docker/pipecat/Dockerfile). Keep `livekit` in the [LiveKit Dockerfile](../../docker/livekit/Dockerfile). From the repository root, rebuild your selected [Compose recipe](../01-getting-started.md#docker-based-deployment) by adding `--build` to its `docker compose up` command.

Both gateways validate the profile with the Fabric SDK. LiveKit validates at startup. Pipecat validates before reporting the Fabric model or accepting a Responses session that uses Fabric. If validation fails, correct the field named in the server diagnostic and restart the gateway.

Install the selected agent and its Fabric adapter in the worker environment. When a local Python adapter requires different dependencies from the Voice Agent, install it in a separate Python environment. Set `ADAPTER_PYTHON` in the Voice Agent process environment to the absolute path to that environment's Python interpreter. For a local worker in a container deployment, make that interpreter available inside the app container and set `ADAPTER_PYTHON` in the app service's environment.

For the Hermes example below, follow the [Fabric Hermes installation guide](https://docs.nvidia.com/nemo/fabric/integrations/harness-integrations/hermes-agent). Use a separate environment with Python 3.14, Hermes Agent v0.22.7 with the `mcp` extra, and `nemo-fabric-adapters-hermes==0.8.0`.

Merge the following `core` settings into `pipecat.examples.frontend-backend-live.config` or `livekit.examples.frontend-backend-live` in [`examples_registry.yaml`](../../examples_registry.yaml). For the Pipecat browser bot, use `config.ui_bot.core` within its example entry. For the LiveKit browser and SIP café, use `cafe_core` within its example entry. Restart the Voice Agent after editing the configuration.

When switching from ACP to Fabric, remove any `env` and `pass_env` entries from the harness block. These settings apply to ACP over stdio.

```yaml
core:
  delegation:
    result_format: speak_display
  backend:
    adapter: harness
    harness:
      protocol: fabric
      runtime_label: fabric
      fabric:
        retain_history: true
        harness:
          adapter_id: nvidia.fabric.hermes
        environment:
          provider: local
        models:
          default:
            provider: custom
            model: nvidia/nemotron-3.5-lightning-30b-a3b
            base_url: https://integrate.api.nvidia.com/v1
            api_key_env: NVIDIA_API_KEY
        tools:
          enabled: [mcp-fbl]
```

Hermes normally uses `"auto"` to decide when to defer tool discovery. If it fails to discover an app tool, set `fabric.harness.settings.tools.tool_search.enabled` to `"off"` to present the selected tool schemas directly. Test both modes with your app's own tool list before choosing.

Use a model and endpoint available to your worker. Set the environment variable named by `api_key_env` in the runtime's environment. The Voice Agent still uses the model service selected by `core.backend.slot` for direct model calls, including result repair. Keep that service configured for your deployment.

Local Fabric workers inherit the Voice Agent process environment. Use `fabric.environment.env_names` to forward named variables to the adapter context. For local Fabric, start the Voice Agent in a dedicated process environment with only the variables you intend the worker to inherit. To isolate the worker from the Voice Agent process, [attach an OpenShell sandbox](#attach-an-openshell-sandbox). Refer to [NeMo Fabric environment settings](https://docs.nvidia.com/nemo/fabric/sdk/configure-agents#set-environment-values-or-forward-them-by-name).

### Choose a Fabric Adapter and Model

Set `fabric.harness.adapter_id` to the installed adapter's ID, or set `fabric.workflow.target_id` to a registered workflow's ID. Install the matching adapter and its agent runtime. Set any adapter-specific `settings` under `harness` or `workflow`. For descriptors outside Fabric's installed catalog, set `fabric.discovery.local_paths` to their absolute directories on the Voice Agent host.

Choose an adapter that accepts model settings, replacement system instructions, and a streamable HTTP Model Context Protocol (MCP) server with an authorization header. By the end of its first invocation, the runtime must list the tools on the authenticated bridge or call a tool that Core granted it. Use the selected adapter's supported tool settings and authentication method. Refer to the [NeMo Fabric 0.8 adapter guides](https://github.com/NVIDIA/NeMo-Fabric/tree/v0.8.0/adapters).

Match the model endpoint to the adapter's protocol. The Hermes example uses OpenAI Chat Completions. For a custom Codex endpoint, use OpenAI Responses. For a custom Claude Code endpoint, use Anthropic Messages. In either custom profile, set `models.default.base_url` and `models.default.api_key_env`. For native authentication, follow the adapter's setup and make its credential store or environment variables available to the worker.

Place additional model fields where the adapter documents them, such as alongside `provider` under `models.default`. Fabric passes those fields to the selected adapter for validation.

Fabric planning checks the descriptor and configuration. The Hermes example provides the local setup. For another adapter that passes planning, verify runtime startup, model authentication, and app-tool access in staging.

Set `fabric.retain_history: true` only if the target retains earlier conversation prompts across invocations. The Hermes example enables this setting so the Voice Agent can send only new context when it reuses a session. The default is `false`, which lets the Voice Agent supply its bounded conversation history on follow-ups.

For a custom target, put the caller-facing result in the SDK's `output.response` field. With `speak_display`, return an object like the following as `output`.

```json
{
  "response": {
    "speak": "Your reservation is at seven.",
    "display": null
  }
}
```

The Voice Agent reads `response` as the answer. Other output fields remain adapter metadata. If a successful invocation produces no usable answer, check the Voice Agent debug logs for a diagnostic about `output.response`.

Each runtime receives its granted app tools through Core's authenticated MCP bridge. `tools.enabled: [mcp-fbl]` selects that server in Hermes. Configure native tools using the selected adapter's permissions and run the worker with only the credentials and filesystem access it needs.

Hermes Agent v0.22.7 can replace an unrecognized tool name with a similar available name before sending the call. The app receives the selected name through the MCP bridge. Enforce your app's approval rules for state changes in the tool implementation.

For local Fabric, omit `backend.harness.bridge` to let the Voice Agent choose and advertise an available loopback port for each bridge. To override an inherited fixed bridge, set `bind` to `"127.0.0.1:0"` and `advertise` to `null`. If you use fixed addresses, assign each bridge a distinct listening address and a corresponding advertised URL.

### Attach an OpenShell Sandbox

Use a pre-provisioned OpenShell sandbox that runs the Fabric control server and contains the chosen adapter and agent. Install the Fabric OpenShell provider on the Voice Agent host. The host SDK also needs to discover the selected adapter descriptor. Refer to [Run in OpenShell](https://docs.nvidia.com/nemo/fabric/getting-started/quickstart/openshell) for provider and task image setup.

Set the following fields under `core.backend.harness.fabric`.

- `environment.provider` and `environment.control_location` select `openshell` and `in_env_control`.
- `environment.workspace` is an absolute path inside the sandbox.
- `environment.connection` selects the provider's gateway and workspace.
- `environment.settings.image` and `environment.settings.command` must match the existing sandbox's image and startup command.
- `attach.sandbox_name` and `attach.sandbox_id` identify the existing sandbox.

Set `core.backend.harness.bridge.bind` to a private interface and port the sandbox can reach. Set `core.backend.harness.bridge.advertise` to its reachable URL. Across hosts, use HTTPS or an encrypted private tunnel to protect the bridge's bearer token in transit. Permit access to the bridge and model endpoint through the sandbox network policy.

Each LiveKit café room uses its own bridge. With a shared fixed port setting, serve one café room at a time per network namespace. To serve rooms concurrently, give each room worker a separate network namespace and its own reachable bridge address. A standalone LiveKit gateway shares one bridge across its `/v1/live` Responses sessions.

Within one Voice Agent server process, runtimes for the same sandbox start one at a time. A new runtime waits for stops already in progress in that sandbox. If OpenShell cannot stop a runtime because an invocation is active, the Voice Agent waits for that invocation to finish before retrying the stop.

If OpenShell attachment fails before runtime startup, the Voice Agent releases the reserved slot so later work can retry the attachment. When no other work uses the attachment, the Voice Agent releases it after the runtime stops or Fabric confirms cleanup after a failed start. The same release rule applies when Fabric confirms that a rejected start created no runtime.

The sandbox owner manages the sandbox lifecycle. Verify compatibility with the selected OpenShell provider and, for NemoClaw-managed sandboxes, the specific NemoClaw release before deploying.

### Verify a Fabric Deployment

In staging, run a [Responses delegation](use-live-gateway.md#server-delegation) that calls an app tool. Verify that the answer reflects the tool result. Send a correction during active work, cancel another turn, and check a follow-up.

When you correct active work, the Voice Agent blocks new app tool calls from the current invocation and requests cancellation through Fabric. After the invocation ends and pending tool calls settle, the Voice Agent sends the correction in a new invocation. If Fabric leaves the original invocation running and confirms that cancellation did not start, the Voice Agent can wait within that invocation's remaining turn budget.

The Voice Agent can reuse a ready native session when the adapter retains conversation history. If Fabric reports that cancellation blocked the session, the Voice Agent uses a fresh session for the next eligible invocation. An explicit request to stop work uses the configured stop timeout.

When Fabric reports a retryable runtime stop error, the Voice Agent automatically retries the stop with a delay between attempts. This applies after a partial startup failure and when a runtime finishes starting after the startup deadline.

When the Fabric client closes, it waits up to `core.backend.harness.stop_grace_seconds` for cleanup to finish. If that wait expires, the client reports cleanup as unconfirmed. The Voice Agent keeps the runtime slot and work files until Fabric confirms cleanup, then releases the reservation and removes the files.

## Deploy Hermes

1. Install [Hermes v2026.9.24 (0.21.5)](https://github.com/NousResearch/hermes-agent/releases/tag/v2026.9.24)
   with the `acp` and `mcp` extras in its own environment. The Hermes adapter uses ACP `messageId` to
   identify model replies. Run `hermes acp --check` and look for `Hermes ACP check OK`.
2. Give the voice agent a dedicated Hermes home through `HERMES_HOME`. Hermes defaults to `~/.hermes`. Hermes reads its model credentials from that home's `.env`. Set the model in `config.yaml` to the `backend.model` value from Live's `GET /v1/live/info`.
3. Set `SOUL.md` in that home to a short identity such as “You work behind a voice assistant. Follow the project instructions and give callers concise, factual updates.” Hermes adds this identity alongside the instructions for each job.

This example uses Nemotron 3.5 Lightning on NVIDIA Cloud with `NVIDIA_API_KEY` in the Hermes home. Use the model, endpoint, and context length of your deployment.

```yaml
model:
  provider: nvidia
  default: nvidia/nemotron-3.5-lightning-30b-a3b
  base_url: https://integrate.api.nvidia.com/v1
  context_length: 131072
platform_toolsets:
  acp: [no_mcp]
tools:
  tool_search: {enabled: "off"}
agent:
  coding_context: "off"
  task_completion_guidance: false
  parallel_tool_call_guidance: false
  tool_use_enforcement: false
  execution_guidance: false
memory:
  memory_enabled: false
  user_profile_enabled: false
auxiliary:
  title_generation: {enabled: false}
  background_review: {enabled: false}
auth:
  adopt_external_logins: false
timeouts:
  mcp:
    tool_call: 3600
```

Keep the home free of shared Model Context Protocol (MCP) servers and disable native tools that callers should not be able to use. Live supplies each agent session with its list of app tools through the MCP bridge. Treat the Hermes home as conversation data, including its `state.db` and request dumps in `sessions/`.

## Connect over Stdio

For a host-native Voice Agent server, install the ACP and MCP dependencies with `uv sync --group harness`. The stock app image includes these dependencies. Use [WebSocket](#connect-over-websocket) with that image, or build an image that includes Hermes for stdio.

In the `pipecat.examples.frontend-backend-live` entry of [`examples_registry.yaml`](../../examples_registry.yaml), merge these settings into the existing `config` block and restart the app.

```yaml
config:
  core:
    delegation:
      result_format: speak_display
    backend:
      adapter: harness
```

The shipped `core.backend.harness` block starts `hermes acp`. Put `hermes` on the server's `PATH` or set `core.backend.harness.command` to the full command. Export `HERMES_HOME` in the server environment if you use a custom location. The default allowlist includes `HERMES_HOME`. If you set a custom `core.backend.harness.pass_env` list, include any variables you need to forward.

## Connect over WebSocket

Run your own ACP WebSocket endpoint and merge this excerpt into the example's `config` block. The WebSocket endpoint connects the server to Hermes. The MCP bridge lets Hermes call back into the server.

```yaml
config:
  core:
    delegation:
      result_format: speak_display
    backend:
      adapter: harness
      harness:
        agent: hermes
        transport: websocket
        url: ws://hermes.internal:8790/acp
        work_root: /var/lib/delegation-core/harness
        bridge:
          bind: "0.0.0.0:8791"
          advertise: "http://voice-agent.internal:8791"
```

- **Share the work directory.** Mount `work_root` at the same absolute path on both sides. Hermes reads each session's instructions from `.hermes.md` in that directory tree. Run Hermes as the same user as the Voice Agent server or as root so it can read the private session folders.
- **Make the bridge reachable.** Set `advertise` to the URL Hermes can reach. If a client sends an HTTP `Origin` header, its scheme, host, and port must match the bridge URL. Use a non-loopback bind address if Hermes reaches it through a host name. A loopback bind can reject the host name with HTTP 421. In Docker Compose, publish the port on host loopback only if Hermes runs on the host, for example `127.0.0.1:8791:8791`. Across hosts, use `wss://` and `https://` or an encrypted private tunnel. Restrict access to the ACP endpoint to the Voice Agent server.
- **Manage the remote process.** If you wrap `hermes acp`, start a process per connection with `HERMES_ACP_SKIP_CONFIGURED_MCP=1`. Reserve stdout for ACP JSON and relay one line per WebSocket text frame. Close the socket when the process exits, and end the process when the socket closes.

## Verify the Connection

Run a [Responses delegation](use-live-gateway.md#server-delegation) that calls an app function. Verify that the client receives the tool call and a final answer based on its result.

For WebSocket, check the Hermes log for `configured working directory does not exist` if the agent ignores the job instructions. [Troubleshooting](../06-troubleshooting.md#frontendbackend-live)

The Hermes v2026.9.24 ACP server can report an executor failure as `end_turn`. If Hermes has already streamed reply text with a `messageId`, Live can treat that partial text as a completed answer. For production, use a build that reports failures and cancellations as distinct protocol outcomes. In staging, simulate a model runtime failure after reply streaming begins and verify that Live reports failure without presenting the partial reply as complete. [Hermes failure handling](https://github.com/NousResearch/hermes-agent/blob/v2026.9.24/acp_adapter/server.py#L783-L796)

`core.backend.harness.max_running` defaults to 3 workers per call. The Hermes adapter defaults to 4 concurrent turns per process, including turns waiting for a tool result. Set `max_running: 1` for a single worker. Keep `max_running` within `turns_per_process`. Refer to [harness settings](../../src/nemotron_voice_agent/core/delegation/backend/harness/settings.py) for timeouts and other defaults.

If a stop reaches `stop_timeout_seconds` while a native session is opening, Live reports the stop as unconfirmed. The harness holds the reserved runtime slot through session startup and cleanup.

The repository UI bot uses its own `ui_bot.core` settings. To use the harness there too, set `ui_bot.core.backend.adapter: harness` and configure `ui_bot.core.backend.harness.bridge` with a port separate from Live's. Run one UI bot session at a time with that bridge.

## Connect Another ACP Agent

Set `core.backend.harness.agent: acp` and supply its `command` for stdio or its `url` for WebSocket. The plain ACP adapter includes instructions in the first prompt. Your agent needs to accept an HTTP MCP server and its authorization header in `session/new`, list its tools before the first prompt, and use its own model credentials. Core declines ACP permission requests. Configure the agent to call the bridge without prompting for permission.

An agent with custom instruction files, tool events, or terminal outcomes can subclass [`AcpAgent`](../../src/nemotron_voice_agent/core/delegation/backend/harness/acp/agent.py). Register it in [`AGENTS`](../../src/nemotron_voice_agent/core/delegation/backend/harness/acp/agents.py) and select it through `core.backend.harness.agent`.

## Limits

- The harness runs the model and request settings configured in the deployed agent. Set output limits and reasoning settings there. Live bridges app function tools.
- Stock Hermes can load its own native tools. Core uses the configured backend large language model (LLM) for control-only and read-only verification turns when the agent cannot enforce the required tool restrictions. Check `backend.restricted_execution` in `GET /v1/live/info`.
- For corrected input, the ACP adapters let tool calls already in flight settle, cancel the old prompt if it is still active, and send the correction. They reuse a session when safe. For routing and result handling, refer to the [Delegation Core](../../src/nemotron_voice_agent/core/delegation/README.md).
