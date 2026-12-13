#!/bin/bash
# Dev only. 1) no_video vs zero-shot video per seed. 2) combine seeds for main and no_video, then compare.
set -uo pipefail
R=/scratch/$USER/cs7170/runs/train
S=$CS7170_ROOT
ZS=$S/project/repo/runs/mc_v2/video_w32/predictions.jsonl
O=~/cs7170_checks/grid_dev; mkdir -p $O/combined
cd ~/cs7170_checks
python3 --version
for s in 0 1 2; do
  echo; echo "=== seed $s: A = no_video, B = zero-shot video (dev)"
  python3 -I same_vs_changed.py --items $S/runs/mc_v2/items.jsonl --a $R/no_video/seed$s/pred_dev.jsonl \
    --b $ZS --names no_video,zeroshot --splits dev --tests paired_tests.py --out $O/no_video_vs_zeroshot_seed$s.txt | tail -n +5
done
for c in main no_video; do
  echo; echo "=== combine $c seeds 0-2 (dev)"
  python3 -I combine_seeds.py --out $O/combined/${c}_pred_dev.jsonl $R/$c/seed{0,1,2}/pred_dev.jsonl | tee $O/combined/${c}_combine_log.txt
done
echo; echo "=== combined: A = main, B = no_video (dev)"
python3 -I same_vs_changed.py --items $S/runs/mc_v2/items.jsonl --a $O/combined/main_pred_dev.jsonl \
  --b $O/combined/no_video_pred_dev.jsonl --names main3,no_video3 --splits dev --tests paired_tests.py \
  --out $O/main_vs_no_video_combined.txt | tail -n +5
