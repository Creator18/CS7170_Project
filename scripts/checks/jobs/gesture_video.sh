#!/bin/bash
#SBATCH --account=cs7170.202710
# Zero-shot video on the gesture items, same settings as mc_v2 video_w32 (--px 320 --batch 2). Resumes from partial.jsonl.
set -euo pipefail
source /scratch/$USER/cs7170/jobs/gesture_common.sh
cd $Z
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -I code/blind_llm.py --items $G/items.jsonl --graphs $GRAPHS --frames $G/frames_w32 \
  --px 320 --batch 2 --out $G/video_w32 --splits $GS
