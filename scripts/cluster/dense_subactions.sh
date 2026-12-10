#!/bin/bash
# Dense sub-action labels (Qwen3-VL-8B) on one GPU. Usage:
#   sbatch -J cs7170-dense -p gpu --gres=gpu:1 --exclude=d1025,<your busy nodes> -c 8 --mem=64G -t 08:00:00 \
#     -o $CS7170_ROOT/logs/dense_%j.out dense_subactions.sh SESSIONS [OUT] [extra args, e.g. --limit 40]
set -euo pipefail
S=${CS7170_ROOT:-/scratch/$USER/cs7170}  # data root on the cluster
export HF_HOME=$S/hf XDG_CACHE_HOME=$S/cache HF_HUB_OFFLINE=1
SESS=$1
OUT=${2:-$S/runs/dense/qwen8b}
shift 2 || shift || true
cd $S
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
envs/cs7170/bin/python -I code/dense_subactions.py --root comind/v1 --map labels/recipes/session_dish.json \
  --graphs labels/recipes/graphs --sessions "$SESS" --out "$OUT" "$@"
