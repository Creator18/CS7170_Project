#!/bin/bash
#SBATCH --account=cs7170.202710
# Blind on the train items, same settings as the dev+test blind run (confirmed by blind_repro.sh).
set -euo pipefail
source /scratch/$USER/cs7170/jobs/common.sh
cd $Z
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -I code/blind_llm.py --items $ITEMS --graphs $GRAPHS --out runs/mc_v2_train/blind_train --splits train --batch 8
