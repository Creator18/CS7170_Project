#!/bin/bash
#SBATCH --account=cs7170.202710
# Frames for the train items, same settings as runs/mc_v2/frames_w32 (dev+test): 32 frames, 1 fps, 1 s gap, 448 px.
set -euo pipefail
source /scratch/$USER/cs7170/jobs/common.sh
cd $Z
$PY -I code/extract_frames.py --items $ITEMS --videos $S/comind/v1/recordings \
  --out runs/mc_v2_train/frames_w32_train --splits train --frames 32 --fps 1.0 --gap 1.0 --size 448 --workers 16
