# A100 Slurm (pyxis/enroot) scaling harness

Scripts used for the OCI A100 scaling sweeps. They assume a workspace `W` on a shared filesystem with `images/*.sqsh` (asr, tts, llm, haproxy NIM images), `cache/{asr,tts,llm}`, a uv `venv/` built from this repo, `dataset/` and `exp/` (this repo). **Edit `W` at the top of each script.** The NGC key is read from `~/.config/enroot/.credentials` and never printed.

- `auto.sh`: waits for three 8-GPU node holds (`a100-A/B/C`), starts ASR x4 + TTS x4 (one at a time) + LLM x4 (TP2) + HAProxy, then runs the sweeps.
- `svc.sh`: starts one container step inside a job (needs `--container-env` so NIM env vars win over image defaults).
- `make_haproxy.py`: HAProxy config (leastconn) for ASR/TTS/LLM; `TTS_BACKENDS=host:port,...` for TTS on several nodes.
- `app_stack.sh`: N single-worker replicas on ports 7901..79NN (the 16x1 layout; here behind no proxy, the sweep targets 7860 via HAProxy config).
- `sweep_diag.sh`: concurrency sweep for one layout (`bal128`, `def128`, `r16x1`) with `NVA_PERF_DIAGNOSTICS=1`; the load generator runs on a separate node. Analyse with `../diagnostics/`.
