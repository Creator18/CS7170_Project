"""Exploratory. Step accuracy, same and changed: zero-shot video (blind_llm.py, video_w32) vs trained no_video,
paired, on the 42 reliable sessions. no_video predictions: CV held-out (pred_test.jsonl of each fold, seeds
combined with test_plan_analysis.combine) for the 31 pool sessions; grid runs seed-combined (pred_test.jsonl)
for the 11 test sessions. Grouping from runs/mc_v2/items.jsonl. Methods from test_plan_analysis.compare
(exact session sign-flip, exact McNemar, session bootstrap CI 10,000 / seed 7170). Diff = zero-shot minus no_video.
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

ap = argparse.ArgumentParser()
for k in ("plan-dir", "items", "cv", "cv-runs", "grid", "out"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--zeroshot", action="append", required=True)
a = ap.parse_args()
sys.path.insert(0, a.plan_dir)
import test_plan_analysis as T  # noqa: E402

opt = SimpleNamespace(boot=10000, boot_seed=7170)
items = {}
for line in open(a.items, encoding="utf-8"):
    it = json.loads(line)
    items[it["item_id"]] = it
log, NV, src = [], {}, {}
for k in range(5):
    ids = []
    for line in open(os.path.join(a.cv, f"fold{k}", "mc_items.jsonl"), encoding="utf-8"):
        it = json.loads(line)
        if it["split"] == "test":
            ids.append(it["item_id"])
    P = T.combine([os.path.join(a.cv_runs, "no_video", f"fold{k}", f"seed{s}", "pred_test.jsonl") for s in range(3)], log)
    for i in ids:
        if i in P:
            NV[i] = P[i]
            src[i] = f"cv{k}"
G = T.combine([os.path.join(a.grid, "no_video", f"seed{s}", "pred_test.jsonl") for s in range(3)], log)
for i, it in items.items():
    if it["split"] == "test" and i in G:
        if i in NV:
            sys.exit(f"overlap {i}")
        NV[i] = G[i]
        src[i] = "grid test"
ZS = {}
for p in a.zeroshot:
    for i, r in T.read_jsonl(p).items():
        if i in items:
            ZS[i] = T.zeroshot_right(r, items[i])
sub = {i: items[i] for i in NV if i in ZS}
miss = [i for i in NV if i not in ZS]
pool_s = {items[i]["recording_id"] for i in sub if src[i] != "grid test"}
test_s = {items[i]["recording_id"] for i in sub if src[i] == "grid test"}
out = ["Exploratory. A = zero-shot video_w32, B = trained no_video (CV held-out for pool sessions, grid for test).",
       f"no_video items {len(NV)}, with zero-shot {len(sub)} (missing zero-shot {len(miss)}), sessions "
       f"{len(pool_s | test_s)} (pool {len(pool_s)}, test {len(test_s)})",
       "seed combining: " + "; ".join(sorted({x.split(" combined by ")[1] for x in log if "combined by" in x})), ""]
for tag, keep in (("all 42", lambda s: True), ("pool 31 (CV)", lambda s: s != "grid test"),
                  ("test 11 (grid)", lambda s: s == "grid test")):
    S = {i: it for i, it in sub.items() if keep(src[i])}
    out.append(f"== {tag}")
    for g in ("same", "changed", "all"):
        r = T.compare("zero-shot vs no_video", ZS, NV, S, "step", g, opt)
        out.append("  " + T.fmt(r) + f"  [exact: sign-flip {r['p']:.2g}, McNemar {r['p_mc']:.2g}]")
    out.append("")
open(a.out, "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
