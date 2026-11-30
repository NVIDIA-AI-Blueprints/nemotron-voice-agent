#!/bin/bash
# Usage: svc.sh NAME IMAGE GPUS CPUS MEM MOUNTS "ENV1=a ENV2=b,c" CMD...
# Starts one container step inside job $JOBID and logs to $LOG/NAME.log. The NGC key is read from the
# enroot credentials file and is never printed.
set -u
W=/lustre/fsw/portfolios/nemotron/projects/nemotron_speech_chat/users/geereddysath/scaling-a100
JOB=${SLURM_JOB_ID:-${JOBID:?set JOBID}}
LOG=${LOG:-$W/logs/stack-$JOB}; mkdir -p "$LOG"
name=$1 image=$2 gpus=$3 cpus=$4 mem=$5 mounts=$6 envs=$7; shift 7
export NGC_API_KEY=$(awk '/machine nvcr.io/{print $NF}' ~/.config/enroot/.credentials)
names=NGC_API_KEY
for kv in $envs; do export "$kv"; names="$names,${kv%%=*}"; done
gres=(); [ "$gpus" != 0 ] && gres=(--gres=gpu:$gpus)
mode=--exact; [ "${SVC_OVERLAP:-0}" = 1 ] && mode=--overlap
nohup srun -A nemotron_speech_chat --jobid=$JOB $mode -N1 -n1 -c $cpus --mem=$mem "${gres[@]}" \
  --container-image=$W/images/$image.sqsh --container-mounts="$mounts" --container-writable \
  --container-env="$names${EXTRA_CONTAINER_ENV:+,$EXTRA_CONTAINER_ENV}" --export=ALL "$@" > "$LOG/$name.log" 2>&1 &
echo "started $name pid=$! log=$LOG/$name.log"
