# Phase 3: Gap Analysis Loop

Validate each example's pipeline against the new API. Loop until zero breaking gaps.

```text
spawn agents (1/example + cross-cut) → collect/triage → gaps>0 ? fix & loop : done
```

## Step 1: Spawn validation agents (parallel, pass N)

Each agent: resolve uncertainty via the `pipecat-docs` MCP (`search_daily_knowledge_sources`) before reporting,
and cite the `source_url`.

**Per-example** (`generic`, `multilingual`, `omni_assistant`, `vision_assistant_subagents`,
`frontend_backend_live`):

> Validate the **{example}** pipeline against the new Pipecat API.
> A. Trace `pipeline.py`: services → VAD/turn → context aggregator → custom processors → `Pipeline` →
> `PipelineWorker(PipelineParams)` → transport/serializer (server.py) → runner, plus prewarm, audio recorder,
> RTVI messages, observers.
> B. Per symbol, check the import path, class/constructor/`*Settings` names and types, frame names and payload
> fields in `process_frame`/`push_frame`, `FrameProcessor` lifecycle and direction, turn/VAD/smart-turn params,
> `Pipeline`/`PipelineWorker`/`PipelineParams` args, and transport/serializer/runner arg types.
> C. Frame & RTVI consumption chains: producer and consumer agree on the new shape, and RTVI matches `clients/pipecat/`.
> D. Example-specific: `omni_assistant` (smart-turn, user-mute, multimodal), `vision_assistant_subagents` (its
> companion-package symbols resolve to their new home per the change inventory, either the companion API or
> in-core `pipecat.*`),
> `multilingual` (processor and ASR/TTS settings), `frontend_backend_live` (turn strategies in `media/turns.py`,
> the talker's LLM service hooks in `talker.py` and its handlers in `tool_handlers.py`, the tools style's hand-off in
> `ToolReply` (`talker.py`) and `HandOffs.after_response` (`handoffs.py`), which rely on how Pipecat's OpenAI service
> parses streamed tool calls and starts their handlers, the aggregator events in `voice.py`, the media processors in
> `media/`, the Live sessions' transports and runner in `adapter/pipeline_host.py`, the WebSocket serializer in
> `adapter/serializer.py`, and `LivePeer` and its `CONNECTION_MEMBERS` in `adapter/connection.py`), and dead code.
> E. Report `✅ PASS: {what}` or `❌ GAP: {what} — repo has X, new uses Y — File:Symbol`.

**Cross-cutting** (one agent): shared plumbing (`src/nemotron_voice_agent/pipecat/shared/`), `src/nemotron_voice_agent/pipecat/runtime/server.py` wiring,
`Nvidia{LLM,STT,TTS}Service`+`*Settings`, `turns.*`+`audio.turn.smart_turn.*`, all `frames.frames` imports,
extras + every dependency change (bump/rename/removed-if-folded-in) in `pyproject.toml`/`uv.lock`, dead imports
(`ruff` F401/F811). Explicitly validate `NvidiaWordTTSService` and the custom Omni multimodal service against
their upgraded parent classes, including overridden lifecycle methods, settings, emitted frames, and private
compatibility contracts. Report PASS/GAP.

**Client** (one agent): every `@pipecat-ai/*` import in `clients/pipecat/src/**` resolves, RTVI usage (events, messages,
providers/hooks, transport setup) matches the renamed client APIs from the notes, and `clients/pipecat/package.json` versions
are RTVI-compatible with the target server. Report PASS/GAP.

## Step 2: Triage

Deduplicate, classify BREAKING (import/runtime error, wrong behavior) vs NON-BREAKING (advisory), and count breaking.

## Step 3: Fix or loop

- Breaking > 0: fix each (read → change → trace propagation across callers/consumers/examples), log, re-run
  Step 1 for affected examples + cross-cutting.
- Breaking == 0: report advisories, generate deliverables.

## Step 4: Static & test gates

```bash
# Import smoke (real paths)
uv run python -c "import nemotron_voice_agent.pipecat.runtime.server"
uv run python -c "from nemotron_voice_agent.pipecat.examples.generic import pipeline; from nemotron_voice_agent.pipecat.examples.multilingual import pipeline"
uv run python -c "from nemotron_voice_agent.pipecat.examples.omni_assistant import pipeline"
uv run python -c "from nemotron_voice_agent.pipecat.examples.vision_assistant_subagents import pipeline"
uv run python -c "from nemotron_voice_agent.pipecat.examples.frontend_backend_live import pipeline"
# Lint (CI parity)
uv run ruff format --check . && uv run ruff check .
# Tests
set +e; uv run pytest tests/unit/pipecat -x -q > /tmp/pytest.log 2>&1; status=$?; head -100 /tmp/pytest.log; exit $status
# Client (CI parity) — tsc catches RTVI API renames, eslint catches the rest
cd clients/pipecat && npm ci && npm run lint && npm run build
```

`ImportError`/`AttributeError` or a client `tsc`/`eslint` error = missed gap → feed back into the loop. Test
failure → source bug (fix source, re-run gap analysis) vs plumbing (fix test). Optional skill self-check if
`nv-base` present:
`nv-base validate skills --no-llm --no-dedup --checks schema,pii,code-integrity,unicode,quality,lint`.

## Pass strategy

Pass 1 covers all examples, cross-cutting, and client. Pass 2 covers surfaces with gaps. Pass 3+ covers the rest. Then import
smoke → lint → tests → client build. Max 5 code passes + 3 test cycles, else escalate.

## Deliverables

1. **Gap report**: passes, gaps found/fixed/advisories, per-example + cross-cutting + client status, advisory list.
2. **Changelog** `CHANGELOG.md`: record the Pipecat version change, dependency decisions, removed or
   renamed APIs, and user-visible metric or protocol changes under the target release. Do not add a
   separate upgrade changelog.
