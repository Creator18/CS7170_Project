"""Read the dish-grouped CV as docs/test_plan.md says. Prints counts and numbers only.

Per fold, seeds are combined (test_plan_analysis.combine) on that fold's held-out predictions (pred_test.jsonl,
which in the fold files is the CV held-out set), then pooled over folds: each pool session is held out once.
Grouping (same / changed) comes from the fold's items, which carry the same `previous` as runs/mc_v2.
Comparisons: no_recipe vs novideo_norecipe and main vs no_video, step, same and changed, on all pool sessions
and without the original dev sessions. Also main's step accuracy per session for dev, test and each fold.
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan-dir", required=True, help="folder with test_plan_analysis.py and paired_tests.py")
    ap.add_argument("--cv", required=True, help="fold item files: CV/fold<k>/mc_items.jsonl")
    ap.add_argument("--runs", required=True, help="CV runs: RUNS/<config>/fold<k>/seed<s>")
    ap.add_argument("--items", required=True, help="runs/mc_v2/items.jsonl (original splits)")
    ap.add_argument("--grid", required=True, help="grid runs: GRID/main/seed<s>")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.plan_dir)
    import test_plan_analysis as T
    opt = SimpleNamespace(boot=10000, boot_seed=7170)
    orig = {}
    for l in open(a.items):
        it = json.loads(l)
        orig[it["recording_id"]] = it["split"]
    out, log = [], []
    P = {c: {} for c in ("main", "no_video", "no_recipe", "novideo_norecipe")}
    items, fold_of = {}, {}
    for k in range(5):
        for l in open(os.path.join(a.cv, f"fold{k}", "mc_items.jsonl")):
            it = json.loads(l)
            if it["split"] == "test":
                items[it["item_id"]] = it
                fold_of[it["recording_id"]] = k
        for c in P:
            log.append(f"{c} fold {k}:")
            P[c].update(T.combine([os.path.join(a.runs, c, f"fold{k}", f"seed{s}", "pred_test.jsonl") for s in range(3)], log))
    nsess = len(fold_of)
    out.append(f"CV held-out pooled over 5 folds: {len(items)} items, {nsess} sessions "
               f"({sum(orig[r] == 'dev' for r in fold_of)} original dev, {sum(orig[r] == 'train' for r in fold_of)} original train)")
    out.append("seed combining: " + "; ".join(sorted({x.split(' combined by ')[1] for x in log if 'combined by' in x})))
    for name, keep in (("all pool sessions", lambda r: True), ("without the original dev sessions", lambda r: orig[r] != "dev")):
        sub = {i: it for i, it in items.items() if keep(it["recording_id"])}
        out.append("")
        out.append(f"== {name}: {len({it['recording_id'] for it in sub.values()})} sessions")
        for lab, A, B in (("no_recipe vs novideo_norecipe", "no_recipe", "novideo_norecipe"), ("main vs no_video", "main", "no_video")):
            for g in ("same", "changed"):
                r = T.compare(lab, P[A], P[B], sub, "step", g, opt)
                out.append("  " + T.fmt(r))
    out.append("")
    out.append("main, step accuracy per session (seed-combined):")

    def per_session(pred, its, tag):
        acc = {}
        for i, it in its.items():
            if "step" in it["questions"] and i in pred and "step" in pred[i]:
                x = acc.setdefault(it["recording_id"], [0, 0])
                x[0] += pred[i]["step"]
                x[1] += 1
        vals = sorted(100 * r / n for r, n in acc.values())
        tot_r, tot_n = sum(r for r, _ in acc.values()), sum(n for _, n in acc.values())
        out.append(f"  {tag:<16} sessions {len(acc):>2}, pooled {100 * tot_r / tot_n:5.1f}% of {tot_n:>3}; per session: "
                   + ", ".join(f"{v:.0f}% ({n})" for v, (_, n) in zip(vals, sorted(acc.values(), key=lambda x: x[0] / x[1]))))
        out.append(f"  {'':<16} range {vals[0]:.0f} to {vals[-1]:.0f}%, median {vals[len(vals) // 2] if len(vals) % 2 else (vals[len(vals) // 2 - 1] + vals[len(vals) // 2]) / 2:.0f}%")

    for split in ("dev", "test"):
        its = {}
        for l in open(a.items):
            it = json.loads(l)
            if it["split"] == split:
                its[it["item_id"]] = it
        pred = T.combine([os.path.join(a.grid, "main", f"seed{s}", f"pred_{split}.jsonl") for s in range(3)], [])
        per_session(pred, its, f"grid {split}")
    for k in range(5):
        its = {i: it for i, it in items.items() if fold_of[it["recording_id"]] == k}
        per_session(P["main"], its, f"CV fold {k}")
    per_session(P["main"], items, "CV all folds")
    text = "\n".join(out)
    print(text)
    open(a.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
