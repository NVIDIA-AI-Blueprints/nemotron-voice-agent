# Delegation Core

The delegation core runs backend work for Frontend/Backend calls on Pipecat and LiveKit. Its interaction manager (IM) assigns caller input, tracks tasks and tool results, and streams Responses events. The frontend owns the voice pipeline and records what played. The core keeps conversation and execution records in memory.

Use [`LocalResponsesClient`](api/local.py) to call the core in process. Include a conversation ID to keep task state across requests. Omit it to run a stateless request. For network clients, refer to [Use the Live Gateway](../../../../docs/how-to/use-live-gateway.md).

## Build and Configure the Core

[`build_core`](app.py) takes the core settings, model endpoint resolver, and backend defaults. The Live gateway uses one core per process and a conversation per session in Responses mode. The Pipecat browser bot builds its own core for each session using the `ui_bot.core` overrides.

In [`examples_registry.yaml`](../../../../examples_registry.yaml), `shared.frontend-backend-live` defines YAML anchors for backend model choices and settings, base Core settings, and Café overrides.

To override settings for one runtime, edit the `core` block under `pipecat.examples.frontend-backend-live.config` or `livekit.examples.frontend-backend-live`, then restart the server. For the LiveKit browser and SIP café, use `livekit.examples.frontend-backend-live.cafe_core`. [`CoreSettings`](config.py) defines the available keys and defaults. Backend instructions and Core text live under `agent_prompts.Backend` and `agent_prompts.Core` in [`fbl_prompts.yaml`](../fbl_prompts.yaml). For setup, refer to [Choose a Backend Adapter](../../pipecat/examples/frontend_backend_live/README.md#choose-a-backend-adapter) and [Connect an Agent Harness](../../../../docs/how-to/connect-an-agent-harness.md).

To suggest alternate ID formats after failed lookups, configure `core.backend.app_output_steps.shape_hints` with both `not_found_pattern`, a regular expression that matches the lookup error, and `hint`, a message template containing `{value}` for the suggested ID. This optional step leaves the recorded tool result intact.

In stateful sessions, Core reserves the work-tool names `cancel_work`, `set_work_state`, `caller_message`, `resolve_questions`, `show`, and `continue_after_call`. Stateless requests can use app functions named `cancel_work` or `set_work_state`. Workers use Core's lifecycle controls with single-worker or rule-based routing. With multi-worker model-based routing, the conductor uses `stop`, `pause`, and `resume` actions. The result format controls availability of `show`, and the conversation and adapter settings control availability of `continue_after_call`.

## Complete Routing Decisions

The single-worker rule places new input on the newest open work or an eligible continuation. With more than one worker slot, the `llm-agent` and `harness` adapters use a model conductor. The conductor sends one `submit_decision` covering its assigned inputs. One decision can combine the following actions.

| Action | Purpose |
| --- | --- |
| `start` | Start one or more focused tasks. A task can continue prior work or verify a recorded outcome with approved read-only tools. |
| `steer` | Apply a caller update to the selected tasks or continue an eligible task. |
| `stop` | Block new effects and request a stop for selected work. Use `scope: all` to include all eligible work and earlier queued requests. |
| `pause`, `resume` | Change the state of a task while keeping its history and open questions. |
| `caller_message` | Ask a routing question or request a status update from the selected task records. |

A routing question asks only what the conductor needs to choose an action or target. The frontend presents it using the session's speaking instructions. Workers ask for the details they need to carry out their assigned tasks.

One decision can pause a dinner booking and update a movie lookup. Workers receive their assignment and relevant conversation. When several jobs share one caller line, the conductor can give each worker the wording it needs. Core validates the line's message ID and sequence.

Route a caller message with attachments as a whole to one eligible worker. Responses providers receive images and files, Chat Completions providers receive images with URLs, and harness workers receive a text transcript.

Before admitting work, Core checks input coverage, targets, and capacity. It rejects giving the whole caller line to one worker when another start or update uses that line. Required worker input must fit `core.delegation.context_tokens`. Core can omit summaries of other work. The conductor can correct a refused plan within the same turn. Core can retry an incomplete decision once if it applied no actions. With the harness, that retry also covers a turn that ends without attempting a correction.

If newer input replaces a native planning turn that could have reached the model, the harness opens a fresh conductor session with the current routing context.

## Tool Calls and Delivery

- Core can hold a new app call while the frontend routes a completed caller turn or Core places newer input. When Core cannot confirm delivery of caller input, it blocks new app calls for that task and its continuation. Calls can resume after the worker applies that input or a newer one.
- After a stop, Core blocks new effects and records the outcomes of calls already in flight. For conductor stops, Core provides the confirmed scope for the spoken reply. Resuming paused work requires available capacity and settled activity.
- Each `caller_message` question has a stable ID. To resolve it, the worker passes a newer applied caller input reference to `resolve_questions`. For question timing and screen details, refer to [Server Delegation](../../../../docs/how-to/use-live-gateway.md#server-delegation).
- Each task keeps its own history, input, and tool ownership even when several tasks contribute to one response. A continuation can carry playback from its selected predecessor tasks. Core retains compact tool receipts when full tool history falls outside the worker's context budget. A worker request requires space for those receipts. Refer to the [gateway guide](../../../../docs/how-to/use-live-gateway.md) for returning function results and using reconnect.

## Usage Observations

For direct model calls, `backend.provider_attempt.ended` records usage per logical provider attempt, including failed or incomplete attempts. For native calls, use the latest `harness.invocation.usage` observation per invocation ID. Worker and conductor summaries can repeat those observations.

Count reported counters for input, output, reasoning, and cache usage. Missing counters stay unknown. A cumulative native snapshot gives per-invocation usage only when the runtime identifies a comparable counter scope.

## Extend the Core

Use the [backend port](backend/port.py) for worker input, tool admission, and results. Implement `ContextualToolSource` when a server tool needs recorded playback and caller turn evidence for its own approval checks. The IM owns routing and task records. Each adapter owns model calls and worker sessions. Keep Agent Client Protocol (ACP) behavior specific to an agent in its agent class.

| Component | Registry |
| --- | --- |
| Backend adapter | `ADAPTERS` in [`backend/adapters.py`](backend/adapters.py) |
| Model provider | `BACKENDS` in [`backend/providers/__init__.py`](backend/providers/__init__.py) |
| Server tool source | `TOOL_SOURCES` in [`backend/tools/__init__.py`](backend/tools/__init__.py) |
| App output step | `APP_OUTPUT_STEPS` in [`backend/output_steps.py`](backend/output_steps.py) |
| Harness protocol | `PROTOCOLS` in [`backend/harness/protocol.py`](backend/harness/protocol.py) |
| ACP agent | `AGENTS` in [`backend/harness/acp/agents.py`](backend/harness/acp/agents.py) |
