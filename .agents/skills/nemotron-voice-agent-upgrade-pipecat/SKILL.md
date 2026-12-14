---
name: nemotron-voice-agent-upgrade-pipecat
description: Upgrade the Nemotron Voice Agent to a new Pipecat (pipecat-ai) version. Use when bumping pipecat-ai or the Pipecat browser client packages, or migrating this repository's pipelines to changed Pipecat APIs. Reads release notes for every release in range, diffs old vs new, discovers every example pipeline and Pipecat call site, implements changes, then runs multi-agent gap analysis until clean. Not for deploying the stack or changing `.env`, catalogs, or prompts (use nemotron-voice-agent-deploy), or for bumping non-Pipecat dependencies.
license: CC-BY-4.0 AND Apache-2.0
metadata:
  version: "2.4.0"
  author: NVIDIA Voice Agent Team <nemotron-voice-agent@nvidia.com>
  tags: [upgrade, migration, pipecat, voice-agent, nemotron]
---

# Pipecat Version Upgrade for Nemotron Voice Agent

Autonomously migrate this repo to a new `pipecat-ai` version. Repo root is the working directory.

## When to Use This Skill

Use this skill to migrate this repository to a new `pipecat-ai` version. It reads the release notes for every release in range, diffs old vs new across the Python (`pyproject.toml`/`uv.lock`) and client (`clients/pipecat/package.json`) surfaces, updates every example pipeline and Pipecat call site in lockstep, and runs the gap-analysis loop until validation is clean.

Do not use this skill to deploy the stack or change `.env`, catalogs, or prompts (use `nemotron-voice-agent-deploy`), or to bump non-Pipecat dependencies.

## Invocation

```text
/nemotron-voice-agent-upgrade-pipecat new=<target> [old=<source>]
```

- **`new`** (required): target `pipecat-ai` version. PyPI version (`1.5.0`), local pipecat checkout path
  (full diff), git tag (`v1.5.0`), or docs URL (`https://docs.pipecat.ai/`, least complete).
- **`old`** (optional): current version. A version string enables CHANGELOG/git diff. Omit to auto-detect from
  `pyproject.toml` (`pipecat-ai[...]==X.Y.Z`) + `uv.lock`.

The only input is the `pipecat-ai` version. Latest version and release notes come from the canonical
**<https://github.com/pipecat-ai/pipecat/releases>**. The skill scans BOTH dependency surfaces for every Pipecat
package and reads each one's own release notes:

- **Server (Python)** in `pyproject.toml`/`uv.lock`: every `pipecat*` dependency (for example, `pipecat-ai-subagents`,
  `pipecat-ai-flows`, …).
- **Client (npm)** in `clients/pipecat/package.json`: every `@pipecat-ai/*` dependency (for example, `client-js`, `client-react`,
  `*-transport`, …).

Extras and every dependency change are derived from these notes and the lockfiles. Nothing about specific
packages is hardcoded here.

## Phases (run in order)

1. **Explore & Discover**: [workflows/01-explore-discover.md](workflows/01-explore-discover.md). Read release
   notes for every release in range, analyze against the repo, confirm with source diff + per-example scan.
2. **Plan & Implement**: [workflows/02-plan-implement.md](workflows/02-plan-implement.md).
3. **Gap Analysis Loop**: [workflows/03-gap-analysis-loop.md](workflows/03-gap-analysis-loop.md).
4. **Deploy & Validate**: [workflows/04-deploy-validate.md](workflows/04-deploy-validate.md).

## Pipecat Docs MCP

For ANY Pipecat uncertainty (signature, moved module, intended usage, migration path), query the
`pipecat-docs` MCP tool `search_daily_knowledge_sources` (backed by <https://daily-docs.mcp.kapa.ai>) instead of
guessing. Pass one complete sentence as `query` and cite the returned `source_url` in the change log. For exact
signatures, trust the actual installed or new source. Use the MCP for intent and migration guidance.

## Principles

- **Release-notes-driven (hard gate)**: read the `pipecat-ai` release notes + CHANGELOG for EVERY release in
  range, plus each `pipecat*` subpackage's own notes, before doing anything else. Do not start the diff, the
  plan, or any edit until this is done and recorded. Most missed migrations come from skipping this. The source
  diff only confirms and completes the notes.
- **Dependencies follow the notes, not assumptions**: discover the repo's current Pipecat-related dependencies
  from `pyproject.toml`/`uv.lock`, then let the `pipecat-ai` notes dictate what happens to each: bumped,
  renamed, newly required, or folded into core (dependency removed + imports migrated). Never hardcode or assume
  a companion package stays separate, stays present, or co-versions.
- **Discovery-first**: never assume module paths, frame names, service constructors, or processor APIs. Scan
  the installed package and new source. Pipecat reorganizes its module tree between versions.
- **Generic**: works for any transition. Discover changes and hardcode nothing.
- **Examples are the unit of work**: 5 examples (`generic`, `multilingual`, `omni_assistant`,
  `vision_assistant_subagents`, `frontend_backend_live`), each with its own `pipeline.py`. One
  agent per example + one cross-cutting agent for `src/nemotron_voice_agent/pipecat/shared/` and `src/nemotron_voice_agent/pipecat/runtime/server.py`.
- **Custom service subclasses require parent-API review**: explicitly inspect
  `src/nemotron_voice_agent/pipecat/shared/nvidia_word_tts.py` (`NvidiaWordTTSService`) and `SubagentsSpeakerVisionService` in
  `src/nemotron_voice_agent/pipecat/examples/vision_assistant_subagents/subagents/speaker/agent.py`, which subclasses Pipecat's
  `NvidiaLLMService`. Diff their upstream parent services before validating overrides, lifecycle methods,
  settings, frames, and private compatibility contracts.
- **Server + client move together (RTVI contract)**: the RTVI wire protocol couples the Python server to the
  `@pipecat-ai/*` client packages, so they must be upgraded in lockstep. Bump `clients/pipecat/package.json` to versions
  compatible with the target `pipecat-ai`, migrate `clients/pipecat/src/` RTVI usage (renamed events/messages), and gate
  on `npm` lint+build. Discover the client packages and do not assume which exist.
- **Iterative convergence**: gap analysis loops until a pass finds zero gaps.
- **Validation gates**: `uv sync`, import smoke tests, `ruff`, `pytest`, Compose deploy. Human input only for
  plan confirmation and review.
