#!/bin/bash
# Runs N single-worker Pipecat replicas natively on this node (ports 7901..79NN). Env: N (default 16), BATCH (ASR input batch ms, default 0).
set -u
W=/lustre/fsw/portfolios/nemotron/projects/nemotron_speech_chat/users/geereddysath/scaling-a100
N=${N:-16}; BATCH=${BATCH:-0}
LOG=${LOG:-$W/logs/app}; mkdir -p "$LOG"
export PYTHONPATH=$W/exp/src
cd $W/exp
read CERT KEY < <($W/venv/bin/python -c "
from pathlib import Path
from nemotron_voice_agent.pipecat.runtime.utils import ensure_self_signed_cert as e
c,k=e(Path('$W/certs')); print(c,k)")
for i in $(seq 1 $N); do
  env SERVICE_RECIPE=server EXAMPLE_SELECTION=generic-assistant PIPELINE_TLS=true UVICORN_WORKERS=1 \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    USE_SILERO_VAD_TURN_DETECTION=true SILERO_VAD_STOP_SECS=0.5 AUDIO_OUT_10MS_CHUNKS=40 ENABLE_WELCOME_MESSAGE=false \
    NVA_ASR_INPUT_BATCH_MS=$BATCH \
    $W/venv/bin/nva-pipecat --host 127.0.0.1 --port $((7900+i)) --tls-cert "$CERT" --tls-key "$KEY" \
    > "$LOG/app-$i.log" 2>&1 &
done
echo "started $N replicas"
wait
