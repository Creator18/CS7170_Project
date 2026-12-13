#!/bin/bash
#SBATCH --account=cs7170.202710
#SBATCH --job-name=two-checks
#SBATCH --partition=short
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH --time=0:30:00
#SBATCH --output=logs/two_checks_%j.out
set -e
M=$CS7170_ROOT/project/repo/runs/mc_v2
R=/scratch/$USER/cs7170
cd $R
python3 -I ~/cs7170_checks/gesture/gesture_did.py --items runs/gesture/items.jsonl --blind runs/gesture/blind/predictions.jsonl \
  --video runs/gesture/video_w32/predictions.jsonl --out ~/cs7170_checks/gesture/did_report.txt
cd ~/cs7170_checks/zs_vs_novideo
python3 -I zs_vs_novideo.py --plan-dir ../test --items $M/items.jsonl --cv $R/cv --cv-runs $R/runs/cv --grid $R/runs/train \
  --zeroshot $R/runs/mc_v2_train/video_w32_train/predictions.jsonl --zeroshot $M/video_w32/predictions.jsonl --out zs_vs_novideo.txt
