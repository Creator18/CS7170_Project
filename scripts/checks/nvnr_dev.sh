#!/bin/bash
# Dev only, given mode: novideo_norecipe (no_video + --no-recipe) vs the grid no_recipe, seeds combined.
set -uo pipefail
S=$CS7170_ROOT; Z=/scratch/$USER/cs7170/runs; O=~/cs7170_checks/sweeps/novideo_norecipe; mkdir -p $O
cd ~/cs7170_checks
echo "##### novideo_norecipe: $(ls $Z/novideo_norecipe/*/seed*/summary.json | wc -l) of 3 runs done"
(cd ~/CS7170_Project && $S/envs/cs7170/bin/python -I scripts/collect_runs.py $Z/novideo_norecipe) | awk "NR==1 || \$2==\"dev\"" | tee $O/collect_dev.txt
python3 -I combine_seeds.py --out $O/novideo_norecipe_pred_dev.jsonl $Z/novideo_norecipe/no_video/seed{0,1,2}/pred_dev.jsonl | sed "s/^/novideo_norecipe: /"
python3 -I combine_seeds.py --out $O/no_recipe_pred_dev.jsonl $Z/train/no_recipe/seed{0,1,2}/pred_dev.jsonl | sed "s/^/no_recipe: /"
python3 -I same_vs_changed.py --items $S/runs/mc_v2/items.jsonl --a $O/no_recipe_pred_dev.jsonl --b $O/novideo_norecipe_pred_dev.jsonl \
  --names no_recipe3,nv_nr3 --splits dev --tests paired_tests.py --out $O/no_recipe_vs_novideo_norecipe_combined.txt | tail -n +5
