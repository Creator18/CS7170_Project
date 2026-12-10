"""Collect summary.json files under a run root into one table: mean and SD over seeds per config.
    python -I scripts/collect_runs.py RUN_ROOT
"""
import json, sys
from pathlib import Path
import numpy as np
root = Path(sys.argv[1])
keys = ["step", "action", "object", "all", "step_wrong_blocked", "step_r5", "object_r5", "dish_r1", "dish_prior_r1",
        "started_auroc", "active_auroc", "offrecipe_auroc"]
rows = {}
for f in sorted(root.glob("*/seed*/summary.json")):
    s = json.loads(f.read_text())
    for split in ("dev", "test", "test_inferred"):
        if split in s:
            rows.setdefault((f.parent.parent.name, split), []).append(s[split])
print("config split n_seeds " + " ".join(keys))
for (cfg, split), runs in sorted(rows.items()):
    cells = []
    for k in keys:
        v = [r[k] for r in runs if isinstance(r.get(k), (int, float))]
        cells.append(f"{100 * np.mean(v):.1f}±{100 * np.std(v):.1f}" if v else "-")
    print(cfg, split, len(runs), " ".join(cells))
