#!/bin/bash
# Submit the CS 7170 experiment grid: every config in configs.txt x 3 seeds, one Slurm array task each.
#   bash scripts/cluster/run_experiments.sh                 # all configs, seeds 0-2, on courses-gpu
#   PART=gpu bash scripts/cluster/run_experiments.sh        # another partition
#   CONFIGS="main no_motion" bash scripts/cluster/run_experiments.sh
#   EXTRA="--epochs 1" SEEDS=0 CONFIGS=main bash scripts/cluster/run_experiments.sh   # quick check
# Outputs: $OUT/<config>/seed<k>/ (summary.json, log.jsonl, predictions). Reads data from CS7170_ROOT and code from this checkout.
set -euo pipefail
SHARE=${CS7170_ROOT:-/scratch/$USER/cs7170}  # data root: features, labels, env (can be a teammate's shared folder)
HERE=$(cd "$(dirname "$0")/.." && pwd)  # scripts/ of this checkout
OUT=${OUT:-/scratch/$USER/cs7170/runs/train}
PART=${PART:-courses-gpu}
SEEDS=${SEEDS:-"0 1 2"}
mkdir -p "$OUT" "$OUT/logs"
LIST="$OUT/tasks.txt"
: > "$LIST"
while read -r name flags; do
  [ -z "$name" ] && continue
  if [ -n "${CONFIGS:-}" ] && ! [[ " $CONFIGS " == *" $name "* ]]; then continue; fi
  for s in $SEEDS; do echo "$name $s $flags" >> "$LIST"; done
done < "$HERE/cluster/configs.txt"
N=$(wc -l < "$LIST")
echo "$N runs -> $OUT"
sbatch --account=cs7170.202710 -p "$PART" --gres=gpu:1 -c 8 --mem=48G -t 02:00:00 \
  -J cs7170-train --array=1-"$N" -o "$OUT/logs/%A_%a.out" \
  --export=ALL,SHARE="$SHARE",HERE="$HERE",OUT="$OUT",LIST="$LIST",EXTRA="${EXTRA:-}" \
  --wrap 'set -e; read -r name seed flags <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST")"
          cd "$SHARE"; export HF_HOME="$SHARE/hf" HF_HUB_OFFLINE=1
          d="$OUT/$name/seed$seed"; [ -f "$d/summary.json" ] && { echo "done already: $d"; exit 0; }
          "$SHARE/envs/cs7170/bin/python" -I "$HERE/train_intent.py" --seed "$seed" $flags $EXTRA \
            --items runs/mc_v2/items.jsonl --tf-items runs/tf_v1/items.jsonl --feats runs/feats/siglip2 \
            --dense runs/dense/qwen8b --sensors runs/sensors --graphs labels/recipes/graphs \
            --imap labels/recipes/instruction_map --text-cache runs/text_emb.npz --out "$d"'
