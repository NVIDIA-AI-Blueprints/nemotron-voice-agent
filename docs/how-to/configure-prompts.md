# Configure Prompts

You can customize your voice agent's personality, behavior, and response format using system prompts. This guide covers Pipecat prompt presets and the Frontend/Backend Live prompt catalog shared by Pipecat and LiveKit.

## Switching / Adding Prompts via the UI

Use the **Prompt** dropdown before connecting to choose the preset for your next browser session.

You can add custom prompts directly from the UI's **Prompts** tab without editing any files or restarting the server. Custom prompts added in the UI are stored in the browser's localStorage, so they persist for that browser/profile and origin only.

> **Note:** Not every prompt is editable in every example. In multi-agent examples like the Omni Subagents example, only the top-level session prompt is switchable from the UI. The per-agent prompts (defined under `agent_prompts:` in the example's `prompts.yaml`) are bound to their agent and are not selectable or editable in the UI. To change those, edit the example's `prompts.yaml` and redeploy.

## Available Prompt Presets

Prompt presets are defined per example. The Generic Cascaded example currently provides the presets below (the active default is set by `defaults.prompt` in `examples_registry.yaml`).

| Prompt Key | Description |
|------------|-------------|
| `generic_assistant` | Generic voice assistant with tool support and a single-sentence response format. |
| `generic_assistant_without_tools` | Generic voice assistant without tool access and with a single-sentence response format. |
| `multi_speaker_assistant` | Listens to up to eight speakers and answers only when called by name (Nemotron or assistant). Requires speaker labels. Refer to [Enable Speaker Labels](enable-speaker-labels.md). |
| `flowershop` | Flora persona for the GreenForce Garden flower-shop scenario with strict flow rules. |

## Changing the Default Prompt

Set the per-example default with `defaults.prompt` in `examples_registry.yaml`. As a fallback (when that key is not one of the active example's prompt keys in `prompts.yaml`), the entry marked `default: true` is used, otherwise the first entry.

```yaml
my_prompt:
  default: true
  description: "Your prompt description"
  content: |
    ...
```

Set `defaults.realtime_prompt` to a single preset key in `examples_registry.yaml` to choose the initial prompt for an example on Pipecat's Realtime gateway. If you omit it, the gateway uses the first entry in `defaults.prompt`. When neither setting supplies a key, the gateway checks `PROMPT_SELECTOR` before using the catalog default. If the selected key does not name a preset, the gateway uses the preset marked `default: true` or the first valid preset.

For a preset that requires speaker labels, enable diarization and select an ASR service that supports it. Otherwise, the gateway uses the example's default prompt. Refer to [Enable Speaker Labels](enable-speaker-labels.md) for the requirements.

## Adding Built-In Prompts via `prompts.yaml`

To make a prompt available as a built-in option for all users of an example, add an entry to that example's `prompts.yaml`, such as [`src/nemotron_voice_agent/pipecat/examples/generic/prompts.yaml`](../../src/nemotron_voice_agent/pipecat/examples/generic/prompts.yaml). The client loads built-in prompts for the active example. Refresh open browser tabs after editing YAML.

```yaml
my_custom_prompt:
  description: "Your prompt description"
  content: |
    Your system prompt here...
    Define personality, rules, and response format.
```

## Frontend/Backend Live Prompt Catalog

In the Pipecat UI, the **Prompts** tab shows the configured prompt sections in request order for the Talker, Writer, backend worker, and conductor when enabled. It labels where the request includes runtime context such as conversation history, work status, and tool results.

The Talker receives recent conversation, a work summary, and any caller input awaiting a routing decision, in that order. The work summary groups tasks by request and distinguishes active work from results awaiting speech.

Built-in presets share speaking instructions between the Talker and Writer. Put the Talker's preset-specific delegation rules under `agent_prompts.Routing.<preset>`. Say which requests need a fresh check and which can use an earlier reply.

The Writer receives caller turns and played assistant words as conversation history. Pending work, unfinished wording, and ready results appear separately. The Writer returns one plain-text reply.

In the Pipecat UI, open an editable section before connecting and select **Edit**, then **Save**. Saved edits apply to new sessions for this example in the same browser. If a section appears in several calls, the edit applies to each call. Select **Reset** to restore the section’s built-in text. Edit the YAML to change the server defaults.

Both frameworks use the [shared Live prompt catalog](../../src/nemotron_voice_agent/core/fbl_prompts.yaml) by default. On Pipecat, the `prompt_catalog` key in the [example registry](../../examples_registry.yaml) sets the default for the **Prompts** tab and the runtime. On either framework, set `PROMPT_FILE_PATH` to supply a different full catalog. Include the required `Cascade`, `Lines`, and `Core` entries and tool schemas.

On Pipecat and LiveKit, each new Live session loads one catalog for the Talker and Writer. Start a new session to pick up frontend prompt edits. An active session keeps its loaded catalog. Restart the Pipecat server after editing Core entries or the default backend prompt.

When an older catalog defines `Cascade.json_rules` and omits `Cascade.writer_rules`, the Writer uses the built-in plain-text rule.

`Cascade.routing_json_rules` defines the Talker's `speech` for direct replies and `lead_in` for handoff acknowledgments. Customize acknowledgment guidance in `Cascade.call_hints.lead_in`.

Use `{text}` in `Cascade.writer_notes.unfinished` for unplayed wording. In a custom `Cascade.writer_notes.earlier_results` template, use `{results}` to pass the full earlier unplayed results to the Writer. The string forms `{results!s}`, `{results:s}`, and `{results!s:s}` also preserve the full text.

The server checks Writer note and work summary templates when it loads the catalog. Use supported placeholders and double the braces for literal `{` or `}` characters.

For Pipecat browser sessions, use a custom UI prompt to supply application instructions for Talker and Writer calls. For Live sessions, use `session.instructions`. Include speaking style and a short description of what to delegate, such as checking availability or changing a booking. In Responses mode, put business rules in `delegation.responses.instructions` and function schemas in `delegation.responses.tools`. Apply disclosure rules to both sides because the frontend can speak a current backend result as written if rewording fails. For session updates, refer to [Live Session Settings](use-live-gateway.md#session-settings).

On Pipecat, the experimental `tools` talker style requires `Cascade.tool_frame_before`, `tool_routing`, `tool_rules`, and the `tools.delegate` and `tools.wait` schemas. Reconnectable calls also need the `Cascade.attachment_note` template with its plain `{text}` placeholder. Refer to [Talker Style](../../src/nemotron_voice_agent/pipecat/examples/frontend_backend_live/README.md#talker-style) and [Resume a Dropped WebSocket Call](use-live-gateway.md#resume-a-dropped-websocket-call).

## Best Practices for Voice Prompts

Use the following practices when writing voice prompts:

- Keep responses concise (1-2 sentences).
- Avoid special characters like `*`, `-`, `/` in output.
- Avoid bullet points or numbered lists (breaks voice flow).
- Define clear output format for structured data.
- Use plain text only.
