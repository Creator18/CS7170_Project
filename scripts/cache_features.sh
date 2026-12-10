#!/bin/bash
# Two-stage feature cache. Usage:
#   decode, one CPU task per line of LIST ("<session> <who>"):
#     sbatch -J cs7170-dec -p short -c 4 --mem=16G -t 01:00:00 --array=1-110%50 \
#       -o $CS7170_ROOT/logs/dec_%A_%a.out cache_features.sh decode LIST
#   encode, one GPU:
#     sbatch -J cs7170-enc -p gpu-short --gres=gpu:h200:1 -c 8 --mem=64G -t 02:00:00 \
#       -o $CS7170_ROOT/logs/enc_%j.out cache_features.sh encode
set -euo pipefail
S=${CS7170_ROOT:-/scratch/$USER/cs7170}  # data root on the cluster
export HF_HOME=$S/hf XDG_CACHE_HOME=$S/cache HF_HUB_OFFLINE=1
cd $S
PY="envs/cs7170/bin/python -I code/cache_features.py"
if [ "$1" = decode ]; then
  read RID WHO < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$2")
  shift 2
  $PY decode --root comind/v1 --sensors runs/sensors --frames runs/feats/frames --rid "$RID" --who "$WHO" "$@"
else
  shift
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  $PY encode --frames runs/feats/frames --out runs/feats/siglip2 "$@"
fi
