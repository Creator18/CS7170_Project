#!/bin/bash
#SBATCH --account=cs7170.202710
# Blind on the gesture items, same settings as the mc_v2 blind runs.
set -euo pipefail
source /scratch/$USER/cs7170/jobs/gesture_common.sh
cd $Z
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -I code/blind_llm.py --items $G/items.jsonl --graphs $GRAPHS --out $G/blind --splits $GS --batch 8
