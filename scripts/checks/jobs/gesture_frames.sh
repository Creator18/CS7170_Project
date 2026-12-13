#!/bin/bash
#SBATCH --account=cs7170.202710
# Frames for all gesture items: 32 frames, 1 fps, 448 px as mc_v2, window ending at cue completion (--gap 0).
# Skips frames already written, so a resubmit resumes.
set -euo pipefail
source /scratch/$USER/cs7170/jobs/gesture_common.sh
cd $Z
$PY -I code/extract_frames.py --items $G/items.jsonl --videos $S/comind/v1/recordings \
  --out $G/frames_w32 --splits $GS --frames 32 --fps 1.0 --gap 0 --size 448 --workers 8
