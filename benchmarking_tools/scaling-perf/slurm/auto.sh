#!/bin/bash
# Wait for the three node holds, bring up ASR x4 / TTS x4 / LLM x4 behind HAProxy, then run the diagnostic sweeps. Run with nohup on the login node.
set -u
W=/lustre/fsw/portfolios/nemotron/projects/nemotron_speech_chat/users/geereddysath/scaling-a100
cd $W; mkdir -p logs
jid() { squeue -h -u $USER -n $1 -t R -o %i | head -1; }
while true; do A=$(jid a100-A); B=$(jid a100-B); C=$(jid a100-C); [ -n "$A" ] && [ -n "$B" ] && [ -n "$C" ] && break; sleep 20; done
echo "$(date -u +%T) nodes up A=$A B=$B C=$C"
NA=$(squeue -h -j $A -o %N); NB=$(squeue -h -j $B -o %N); NC=$(squeue -h -j $C -o %N)
IPA=$(getent hosts $NA | awk '{print $1}'); IPC=$(getent hosts $NC | awk '{print $1}')
export LOG=$W/logs/auto-$A-$B-$C; mkdir -p $LOG
ready() { # job url
  for i in $(seq 1 180); do c=$(srun -A nemotron_speech_chat --jobid=$1 --overlap -N1 -n1 -c 1 curl -s -m 3 -o /dev/null -w %{http_code} $2 2>/dev/null); [ "$c" = 200 ] && return 0; sleep 10; done; return 1; }
ASR_ENV="NIM_TAGS_SELECTOR=type=en-US,mode=str,batch_size=128"
for k in 1 2 3 4; do o=$((100*(k-1)))
  JOBID=$A ./svc.sh asr$k asr 1 4 100G "$W/cache/asr:/opt/nim/.cache" "NIM_HTTP_API_PORT=$((9161+o)) NIM_GRPC_API_PORT=$((50162+o)) NIM_HTTP_TRITON_PORT=$((8002+o)) NIM_GRPC_TRITON_PORT=$((8001+o)) NIM_TRITON_METRICS_PORT=$((8000+o)) $ASR_ENV" bash /opt/nim/start_server.sh
done
export EXTRA_CONTAINER_ENV=NIM_PASSTHROUGH_ARGS NIM_PASSTHROUGH_ARGS="--served-model-name nvidia/nemotron-3.5-lightning-30b-a3b --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3 --max-num-seqs 256"
LLM_ENV="NIM_MODEL_PROFILE=vllm-bf16-tp2-pp1-35.0 NIM_KVCACHE_PERCENT=0.6 NIM_MAX_MODEL_LEN=32768"
for k in 1 2 3 4; do o=$((100*(k-1)))
  JOBID=$B ./svc.sh llm$k llm 2 16 400G "$W/cache/llm:/opt/nim/.cache" "NIM_SERVER_PORT=$((18101+o)) NIM_HEALTH_PORT=$((18101+o)) NIM_BACKEND_PORT=$((18110+o)) $LLM_ENV" bash /opt/nim/start_server.sh
done
unset EXTRA_CONTAINER_ENV NIM_PASSTHROUGH_ARGS
# TTS instances start one at a time (they race for fixed handshake ports otherwise).
n=0
for spec in "$A:$IPA:1" "$A:$IPA:2" "$A:$IPA:3" "$A:$IPA:4" "$C:$IPC:1" "$C:$IPC:2" "$C:$IPC:3" "$C:$IPC:4"; do IFS=: read job ip k <<< "$spec"; n=$((n+1)); o=$((100*(k-1)))
  JOBID=$job ./svc.sh tts$n tts 1 4 100G "$W/cache/tts:/opt/nim/.cache" "NIM_HTTP_API_PORT=$((9301+o)) NIM_GRPC_API_PORT=$((50361+o)) NIM_TAGS_SELECTOR=batch_size=128 NEMOTRON_SPEECH_BACKEND_PORT=$((11001+o)) NIM_ENABLE_MPS=0" bash /opt/nim/start_server.sh
  ready $job http://127.0.0.1:$((9301+o))/v1/health/ready || echo "tts$n not ready"
  echo "$(date -u +%T) tts$n ready"
done
TTS_BACKENDS=$IPA:9301,$IPA:9401,$IPA:9501,$IPA:9601,$IPC:9301,$IPC:9401,$IPC:9501,$IPC:9601 python3 make_haproxy.py $IPA 4 8 4 16 && cp haproxy-multi.cfg $W/haproxy-multi.cfg
JOBID=$B SVC_OVERLAP=1 ./svc.sh haproxy haproxy 0 4 8G "$W:/cfg:ro" "" haproxy -f /cfg/haproxy-multi.cfg
for i in $(seq 1 150); do
  r=$(srun -A nemotron_speech_chat --jobid=$B --overlap -N1 -n1 --gres=gpu:0 bash -c 'for u in 9001 9700 18000; do curl -s -m 3 -o /dev/null -w "%{http_code} " http://127.0.0.1:$u/v1/health/ready; done' 2>/dev/null)
  echo "$(date -u +%T) asr/tts/llm via proxy: $r"; [ "$r" = "200 200 200 " ] && break; sleep 10
done
echo "$(date -u +%T) stack ready"
# Phase 1: where do the delivery stalls come from? 2x2 (generator remote/local x diagnostics on/off), then Phase 2: 8 TTS at high load.
for lg in remote local; do for dg in 1 0; do
  A=$A B=$B C=$C LAYOUT=bal128 LEVELS="8 32" SECS=90 LOADGEN=$lg DIAG=$dg TAG=diag2 ./sweep_diag.sh
done; done
A=$A B=$B C=$C LAYOUT=bal128 LEVELS="192 250" LOADGEN=remote DIAG=1 TAG=diag2 ./sweep_diag.sh
echo "$(date -u +%T) ALL DONE"
