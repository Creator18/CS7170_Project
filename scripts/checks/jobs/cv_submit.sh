#!/bin/bash
# Submit dish-grouped 5-fold CV runs of train_intent.py (read-only use of the repo checkout and CS7170_ROOT).
# Usage: OUT=... CONFIGS="..." FOLDS="0 1 2 3 4" SEEDS="0 1 2" EXTRA="" DEP="" bash cv_submit.sh
set -euo pipefail
SHARE=${CS7170_ROOT:?set CS7170_ROOT to the shared project folder}
HERE=$HOME/CS7170_Project/scripts
CV=/scratch/$USER/cs7170/cv
OUT=${OUT:-/scratch/$USER/cs7170/runs/cv}
CONFIGS=${CONFIGS:-"main no_video no_recipe novideo_norecipe"}
FOLDS=${FOLDS:-"0 1 2 3 4"}; SEEDS=${SEEDS:-"0 1 2"}
declare -A FLAGS=([main]="" [no_video]="--no-video" [no_recipe]="--no-recipe" [novideo_norecipe]="--no-video --no-recipe")
mkdir -p "$OUT/logs"; LIST="$OUT/tasks.txt"; : > "$LIST"
for c in $CONFIGS; do for k in $FOLDS; do for s in $SEEDS; do echo "$c $k $s ${FLAGS[$c]}" >> "$LIST"; done; done; done
N=$(wc -l < "$LIST"); echo "$N runs -> $OUT"
sbatch --account=cs7170.202710 -p courses-gpu --exclude="c[2184-2195]" --gres=gpu:1 -c 8 --mem=48G -t 02:00:00 \
  ${DEP:+--dependency=$DEP} -J cs7170-cv --array=1-"$N" -o "$OUT/logs/%A_%a.out" \
  --export=ALL,SHARE="$SHARE",HERE="$HERE",CV="$CV",OUT="$OUT",LIST="$LIST",EXTRA="${EXTRA:-}" \
  --wrap 'set -e; read -r name fold seed flags <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST")"
          cd "$SHARE"; export HF_HOME="$SHARE/hf" HF_HUB_OFFLINE=1
          d="$OUT/$name/fold$fold/seed$seed"; [ -f "$d/summary.json" ] && { echo "done already: $d"; exit 0; }
          "$SHARE/envs/cs7170/bin/python" -I "$HERE/train_intent.py" --seed "$seed" $flags $EXTRA \
            --items "$CV/fold$fold/mc_items.jsonl" --tf-items "$CV/fold$fold/tf_items.jsonl" --feats runs/feats/siglip2 \
            --dense runs/dense/qwen8b --sensors runs/sensors --graphs labels/recipes/graphs \
            --imap labels/recipes/instruction_map --text-cache runs/text_emb.npz --out "$d"'
