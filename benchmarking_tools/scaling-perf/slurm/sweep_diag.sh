#!/bin/bash
# Concurrency sweep with glitch diagnostics. Run on the login node: A= B= C= LAYOUT=bal128|def128|r16x1 LEVELS="8 32 64" TAG=name ./sweep_diag.sh
# App + HAProxy + LLM on job B, load generator alone on job C (so the generator never competes with the app for CPUs).
set -u
W=/lustre/fsw/portfolios/nemotron/projects/nemotron_speech_chat/users/geereddysath/scaling-a100
: "${B:?}"; : "${C:?}"; LAYOUT=${LAYOUT:-bal128}; LEVELS=${LEVELS:-"8 32 64 128 192 250"}; SECS=${SECS:-120}; TAG=${TAG:-diag1}; BATCH=${BATCH:-0}; DIAG=${DIAG:-1}; LOADGEN=${LOADGEN:-remote}
R=$W/results/$TAG; mkdir -p $R
NODE_B=$(squeue -h -j $B -o %N); IP_B=$(getent hosts $NODE_B | awk '{print $1}')
sr() { job=$1; shift; srun -A nemotron_speech_chat --jobid=$job --overlap -N1 -n1 "$@"; }
ENVC="PATH=$W/tools/bin:$W/venv/bin:\$PATH UV_PROJECT_ENVIRONMENT=$W/venv PYTHONPATH=$W/exp/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
sr $B -c 2 --mem=4G bash -c "python3 $W/sampler.py $R/samples-B.jsonl" > /dev/null 2>&1 & SAMP=$!
for lv in $LEVELS; do
  name=$LAYOUT-$lv-$LOADGEN-d$DIAG; d=$R/$name; mkdir -p $d/diag-server $d/diag-client $d/app; chmod 777 $d/diag-server $d/diag-client
  if [ "$DIAG" = 1 ]; then DAPP="NVA_PERF_DIAGNOSTICS=1 NVA_PERF_DIAGNOSTICS_DIR=$d/diag-server"; DCLI="NVA_PERF_DIAGNOSTICS=1 NVA_PERF_DIAGNOSTICS_DIR=$d/diag-client"; else DAPP="NVA_PERF_DIAGNOSTICS=0"; DCLI="NVA_PERF_DIAGNOSTICS=0"; fi
  case $LAYOUT in
    r16x1) PORT=7860; HP=7916
      srun_app="env N=16 BATCH=$BATCH LOG=$d/app $DAPP bash $W/app_stack.sh" ;;
    *) PORT=7870; HP=7870; n=${LAYOUT//[a-z]/}; fl=""; [ "${LAYOUT:0:3}" = bal ] && fl="NVA_WORKER_BALANCE=1"
      srun_app="env $ENVC SERVICE_RECIPE=server EXAMPLE_SELECTION=generic-assistant PIPELINE_TLS=true USE_SILERO_VAD_TURN_DETECTION=true SILERO_VAD_STOP_SECS=0.5 AUDIO_OUT_10MS_CHUNKS=40 ENABLE_WELCOME_MESSAGE=false NVA_ASR_INPUT_BATCH_MS=$BATCH UVICORN_WORKERS=$n $fl $DAPP bash -c 'ulimit -n 1048576; cd $W/exp; read CERT KEY < <($W/venv/bin/python -c \"from pathlib import Path; from nemotron_voice_agent.pipecat.runtime.utils import ensure_self_signed_cert as e; c,k=e(Path(\\\"$W/certs\\\")); print(c,k)\"); exec $W/venv/bin/nva-pipecat --host 0.0.0.0 --port 7870 --tls-cert \$CERT --tls-key \$KEY'" ;;
  esac
  sr $B -c 100 --mem=200G bash -c "$srun_app" > $d/app/app.log 2>&1 & APP=$!
  for i in $(seq 1 120); do c=$(sr $B -c 1 bash -c "curl -sk -m 3 -o /dev/null -w %{http_code} https://127.0.0.1:$HP/health" 2>/dev/null); [ "$c" = 200 ] && break; sleep 3; done
  echo "$(date -u +%T) $name app health=$c" >> $R/progress.log
  echo "$(date -u +%T) start $name clients=$lv" >> $R/progress.log
  if [ "$LOADGEN" = local ]; then LJ=$B; LH=127.0.0.1; LC=48; else LJ=$C; LH=$IP_B; LC=64; fi
  for j in $B $C; do sr $j -c 1 bash -c "grep -E '^Tcp:' /proc/net/snmp" > $d/tcp-$j-before.txt 2>/dev/null; done
  sr $LJ -c $LC --mem=100G bash -c "env $ENVC $DCLI bash -c 'ulimit -n 1048576; cd $W/exp/benchmarking_tools/scaling-perf; ./simulate_concurrency.sh --host $LH --port $PORT --insecure --skip-bot-intro --no-save-audio --client-start-delay 0.1 --clients $lv --test-duration $SECS --dataset-dir $W/dataset --output-dir $d'" > $d/command.log 2>&1
  for j in $B $C; do sr $j -c 1 bash -c "grep -E '^Tcp:' /proc/net/snmp" > $d/tcp-$j-after.txt 2>/dev/null; done
  echo "$(date -u +%T) end $name" >> $R/progress.log
  kill $APP 2>/dev/null; sr $B -c 1 bash -c "pkill -u \$USER -f 'venv/bin/(nva-pipecat|python)'" >/dev/null 2>&1; sleep 8
done
kill $SAMP 2>/dev/null; echo done >> $R/progress.log
