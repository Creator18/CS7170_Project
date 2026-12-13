#!/bin/bash
#SBATCH --account=cs7170.202710
# Zero-shot video on the train items, same settings as code/video_zeroshot.sh (dev+test): --px 320 --batch 2.
# Resubmitting with the same arguments resumes from partial.jsonl.
set -euo pipefail
source /scratch/$USER/cs7170/jobs/common.sh
cd $Z
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 300 &
$PY -I code/blind_llm.py --items $ITEMS --graphs $GRAPHS --frames runs/mc_v2_train/frames_w32_train \
  --px 320 --batch 2 --out runs/mc_v2_train/video_w32_train --splits train
kill %1 || true
