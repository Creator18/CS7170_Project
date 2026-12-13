#!/bin/bash
# Dev only. collect_runs.py rows are filtered to split == dev before printing; test rows are never shown.
# Then same_vs_changed.py on dev: main vs no_video, main vs no_history, main vs zero-shot video, per seed.
set -uo pipefail
R=/scratch/$USER/cs7170/runs/train
S=$CS7170_ROOT
ZS=$S/project/repo/runs/mc_v2/video_w32/predictions.jsonl
O=~/cs7170_checks/grid_dev; mkdir -p $O
cd ~/CS7170_Project
$S/envs/cs7170/bin/python -I scripts/collect_runs.py $R | awk "NR==1 || \$2==\"dev\"" | tee $O/collect_dev.txt
cd ~/cs7170_checks
for s in 0 1 2; do
  for other in no_video no_history; do
    echo; echo "=== seed $s: A = main, B = $other (dev)"
    python3 -I same_vs_changed.py --items $S/runs/mc_v2/items.jsonl --a $R/main/seed$s/pred_dev.jsonl \
      --b $R/$other/seed$s/pred_dev.jsonl --names main,$other --splits dev --tests paired_tests.py \
      --out $O/main_vs_${other}_seed$s.txt | tail -n +5
  done
  echo; echo "=== seed $s: A = main, B = zero-shot video (dev)"
  python3 -I same_vs_changed.py --items $S/runs/mc_v2/items.jsonl --a $R/main/seed$s/pred_dev.jsonl \
    --b $ZS --names main,zeroshot --splits dev --tests paired_tests.py --out $O/main_vs_zeroshot_seed$s.txt | tail -n +5
done
