#!/bin/bash
# Dev only, per sweep: collect_runs.py rows filtered to split == dev, then seed-combined main vs no_video.
set -uo pipefail
S=$CS7170_ROOT; Z=/scratch/$USER/cs7170/runs
cd ~/cs7170_checks
for sw in ${SWEEPS:-gap5 gap15 gap60 dim128_layers2 dropout04_wd01 progress_weight2}; do
  O=~/cs7170_checks/sweeps/$sw; mkdir -p $O
  echo; echo "##### $sw: $(ls $Z/$sw/*/seed*/summary.json 2>/dev/null | wc -l) of 6 runs done"
  (cd ~/CS7170_Project && $S/envs/cs7170/bin/python -I scripts/collect_runs.py $Z/$sw) | awk "NR==1 || \$2==\"dev\"" | tee $O/collect_dev.txt
  for c in main no_video; do
    python3 -I combine_seeds.py --out $O/${c}_pred_dev.jsonl $Z/$sw/$c/seed{0,1,2}/pred_dev.jsonl | sed "s/^/$c: /"
  done
  python3 -I same_vs_changed.py --items $S/runs/mc_v2/items.jsonl --a $O/main_pred_dev.jsonl --b $O/no_video_pred_dev.jsonl \
    --names main3,no_video3 --splits dev --tests paired_tests.py --out $O/main_vs_no_video_combined.txt | tail -n +5
done
