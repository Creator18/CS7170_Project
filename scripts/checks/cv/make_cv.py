"""5-fold cross-validation item files, grouped by dish, from train + dev only (test items are dropped).

Pool: reliable train and dev sessions. The unreliable-speaker sessions (make_split.py NOT_TESTABLE) are
always train. Dishes of the pool are shuffled (numpy default_rng(7170)) and assigned greedily, largest
first by item count, to the fold with the fewest items. For fold k: held-out = fold k's dishes (split
"test" in the fold's files, scored as the CV held-out set); dev = DEV_DISHES dishes drawn (default_rng(7170 + k))
from the other folds; train = the rest plus the unreliable sessions. Writes OUT/fold<k>/{mc_items.jsonl,
tf_items.jsonl, roles.json}. Prints counts only.

    python3 -I make_cv.py --root $CS7170_ROOT --make-split make_split.py --out CV_DIR
"""
import argparse
import ast
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

K, DEV_DISHES = 5, 3


def not_testable(path):
    for n in ast.walk(ast.parse(Path(path).read_text())):
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "NOT_TESTABLE" for t in n.targets):
            return set(ast.literal_eval(n.value))
    raise SystemExit("NOT_TESTABLE not found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--make-split", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bad = not_testable(a.make_split)
    root = Path(a.root)
    mc = [json.loads(l) for l in open(root / "runs/mc_v2/items.jsonl") if l.strip()]
    tf = [json.loads(l) for l in open(root / "runs/tf_v1/items.jsonl") if l.strip()]
    mc = [it for it in mc if it["split"] in ("train", "dev")]
    tf = [t for t in tf if t["split"] in ("train", "dev")]
    unrel = sorted({it["recording_id"] for it in mc if it["recording_id"][:8] in bad})
    pool = defaultdict(set)
    n_items = defaultdict(int)
    for it in mc:
        if it["recording_id"][:8] not in bad:
            pool[it["dish_id"]].add(it["recording_id"])
            n_items[it["dish_id"]] += 1
    if {it["dish_id"] for it in mc if it["recording_id"] in unrel} & set(pool):
        raise SystemExit("an unreliable session shares a dish with the pool")
    dishes = sorted(pool)
    np.random.default_rng(7170).shuffle(dishes)
    dishes.sort(key=lambda d: -n_items[d])  # stable: ties keep the shuffled order
    fold_of, load = {}, [0] * K
    for d in dishes:
        k = min(range(K), key=lambda j: (load[j], j))
        fold_of[d] = k
        load[k] += n_items[d]
    print(f"pool: {sum(len(v) for v in pool.values())} sessions, {len(pool)} dishes, {sum(n_items.values())} items; "
          f"always train: {len(unrel)} unreliable sessions; test items dropped")
    out = Path(a.out)
    for k in range(K):
        held = sorted(d for d in pool if fold_of[d] == k)
        rest = sorted(d for d in pool if fold_of[d] != k)
        dev = sorted(np.random.default_rng(7170 + k).choice(rest, DEV_DISHES, replace=False).tolist())
        role = {}
        for d in pool:
            r = "test" if d in held else "dev" if d in dev else "train"
            for rid in pool[d]:
                role[rid] = r
        for rid in unrel:
            role[rid] = "train"
        fd = out / f"fold{k}"
        fd.mkdir(parents=True, exist_ok=True)
        cnt = defaultdict(lambda: [0, 0])
        with open(fd / "mc_items.jsonl", "w") as f:
            for it in mc:
                it = dict(it, split=role[it["recording_id"]])
                cnt[it["split"]][1] += 1
                f.write(json.dumps(it) + "\n")
        with open(fd / "tf_items.jsonl", "w") as f:
            for t in tf:
                if t["recording_id"] in role:
                    f.write(json.dumps(dict(t, split=role[t["recording_id"]])) + "\n")
        for rid, r in role.items():
            cnt[r][0] += 1
        (fd / "roles.json").write_text(json.dumps({"held_out_dishes": held, "dev_dishes": dev,
                                                   "sessions": dict(sorted(role.items()))}, indent=1))
        print(f"fold {k}: " + ", ".join(f"{r} {cnt[r][0]} sessions / {cnt[r][1]} items"
                                       for r in ("train", "dev", "test")))


if __name__ == "__main__":
    main()
