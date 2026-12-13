"""collect_runs.py's table for one chosen split (collect_runs.py itself only reads dev, test, test_inferred).
Same keys, mean and population SD over seeds, in %. Prints only the requested split.
    python3 -I collect_split.py RUN_ROOT dev_inferred
"""
import json
import statistics
import sys
from pathlib import Path

root, split = Path(sys.argv[1]), sys.argv[2]
keys = ["step", "action", "object", "all", "step_wrong_blocked", "step_r5", "object_r5", "dish_r1", "dish_prior_r1",
        "started_auroc", "active_auroc", "offrecipe_auroc"]
rows, absent = {}, set()
for f in sorted(root.glob("*/seed*/summary.json")):
    s = json.loads(f.read_text())
    cfg = f.parent.parent.name
    if split in s:
        rows.setdefault(cfg, []).append(s[split])
    else:
        absent.add(cfg)
print("config split n_seeds " + " ".join(keys))
for cfg, runs in sorted(rows.items()):
    cells = []
    for k in keys:
        v = [r[k] for r in runs if isinstance(r.get(k), (int, float)) and r[k] == r[k]]
        cells.append(f"{100 * statistics.mean(v):.1f}±{100 * statistics.pstdev(v):.1f}" if v else "-")
    print(cfg, split, len(runs), " ".join(cells))
if absent:
    print(f"no '{split}' in summary.json for: {', '.join(sorted(absent))}")
