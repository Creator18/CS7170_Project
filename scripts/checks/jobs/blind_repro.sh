#!/bin/bash
#SBATCH --account=cs7170.202710
# Gate: rerun blind on dev+test with batch 8 (the scorer default when the original blind run was made;
# its command line was not saved) and compare with runs/mc_v2/blind. Passes when every differing prediction
# is on a question whose top two scores tie to 3 decimals in the reference run and the new run, and both
# predictions are among the tied options. Exit 1 otherwise, which keeps the train jobs (afterok) from starting.
# Writes to a fresh folder (r2) so the first attempt (blind_devtest, 3 tie flips) is kept and not resumed.
set -euo pipefail
source /scratch/$USER/cs7170/jobs/common.sh
cd $Z
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -I code/blind_llm.py --items $ITEMS --graphs $GRAPHS --out runs/mc_v2_repro/blind_devtest_r2 --splits dev,test --batch 8
$PY -I - <<'PY'
import json, os
ref = {json.loads(l)["item_id"]: json.loads(l) for l in open(os.path.expandvars("$CS7170_ROOT/project/repo/runs/mc_v2/blind/predictions.jsonl"))}
new = {json.loads(l)["item_id"]: json.loads(l) for l in open(os.path.expandvars("/scratch/$USER/cs7170/runs/mc_v2_repro/blind_devtest_r2/predictions.jsonl"))}
assert set(ref) == set(new), "item sets differ"
def tied(scores):
    top = max(scores.values())
    return {o for o, v in scores.items() if v == top}
n = ties = other = 0
for i in ref:
    for f in ("step", "action", "object"):
        if f not in ref[i]:
            continue
        n += 1
        a, b = ref[i][f], new[i][f]
        if a["pred"] == b["pred"]:
            continue
        ta, tb = tied(a["scores"]), tied(b["scores"])
        if len(ta) > 1 and len(tb) > 1 and {a["pred"], b["pred"]} <= (ta & tb):
            ties += 1
            sp = ref[i]["split"]; print("  tie flip:", i, sp, f, "correct", a["correct"], "->", b["correct"])
        else:
            other += 1
            print("  NOT a tie:", i, ref[i]["split"], f)
print(f"compared {n} questions on {len(ref)} items: {ties} differ on exact 3-decimal ties, {other} other differences")
raise SystemExit(1 if other else 0)
PY
