#!/bin/bash
#SBATCH --account=cs7170.202710
# Smoke: 6 gesture items through frames (window ends at cue completion: --gap 0), blind and video.
set -euo pipefail
source /scratch/$USER/cs7170/jobs/gesture_common.sh
cd $Z
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -I code/extract_frames.py --items $G/smoke_items.jsonl --videos $S/comind/v1/recordings \
  --out $G/smoke/frames_w32 --splits $GS --frames 32 --fps 1.0 --gap 0 --size 448 --workers 4
$PY -I code/blind_llm.py --items $G/smoke_items.jsonl --graphs $GRAPHS --out $G/smoke/blind --splits $GS --batch 8
$PY -I code/blind_llm.py --items $G/smoke_items.jsonl --graphs $GRAPHS --frames $G/smoke/frames_w32 \
  --px 320 --batch 2 --out $G/smoke/video_w32 --splits $GS
