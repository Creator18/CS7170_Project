"""Post-hoc, exploratory: two cheap fixes on existing predictions, no training.

1. combine  the trained model's option scores (seed-combined, mean logits) with the zero-shot video
            model's option scores: log_softmax(trained) + w * log_softmax(zero-shot), w chosen on dev.
2. prereq   for the step question, penalise options whose recipe prerequisites the model itself thinks
            have not started: score + lam * sum(log p_started(prerequisite)), using the trained model's
            predicted progress (never the labels). lam chosen on dev; lam = inf is the hard rule
            (prerequisite p_started < 0.5 rules the option out).
Both are chosen on dev only and then scored once on test, with exact McNemar and an exact session sign-flip
test (item-weighted) against each part alone.

    python -I scripts/posthoc_combine.py --items runs/mc_v2/items.jsonl --graphs labels/recipes/graphs \\
        --trained 'RUN/main/seed*' --zeroshot ZS1.jsonl,ZS2.jsonl
"""
import argparse
import glob
import itertools
import json
import math
import random
from collections import defaultdict
from pathlib import Path

FIELDS = ("step", "action", "object")
KEY = {"step": "step_id", "action": "action", "object": "object"}


def lsm(v):
    m = max(v)
    z = math.log(sum(math.exp(x - m) for x in v)) + m
    return [x - z for x in v]


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def signflip(d):
    d = [x for x in d if x]
    if not d:
        return 1.0
    obs = abs(sum(d))
    if len(d) <= 20:
        return sum(abs(sum(s * x for s, x in zip(sg, d))) >= obs for sg in itertools.product((1, -1), repeat=len(d))) / 2 ** len(d)
    rng = random.Random(7170)
    return (sum(abs(sum(rng.choice((1, -1)) * x for x in d)) >= obs for _ in range(100000)) + 1) / 100001


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--graphs", required=True)
    ap.add_argument("--trained", required=True, help="glob of seed folders with pred_dev.jsonl and pred_test.jsonl")
    ap.add_argument("--zeroshot", required=True, help="comma list of zero-shot predictions.jsonl files")
    a = ap.parse_args()
    items = {json.loads(l)["item_id"]: json.loads(l) for l in open(a.items)}
    graphs = {}
    zs = {}
    for p in a.zeroshot.split(","):
        for l in open(p):
            r = json.loads(l)
            zs[r["item_id"]] = r
    seeds = sorted(glob.glob(a.trained))
    T = defaultdict(lambda: {"logits": defaultdict(list), "started": []})
    for sd in seeds:
        for split in ("dev", "test"):
            for l in open(Path(sd) / f"pred_{split}.jsonl"):
                r = json.loads(l)
                for f in FIELDS:
                    if f in r:
                        T[r["item_id"]]["logits"][f].append(r[f]["logits"])
                if "progress" in r:
                    T[r["item_id"]]["started"].append(r["progress"]["started"])

    def parts(i, f):
        it = items[i]
        q = it["questions"][f]
        tr = lsm([sum(x) / len(x) for x in zip(*T[i]["logits"][f])])
        z = zs[i][f]["scores"]
        zl = lsm([z[o] for o in q["options"]])
        pen = [0.0] * len(q["options"])
        hard = [False] * len(q["options"])
        if f == "step" and T[i]["started"]:
            d = it["dish_id"]
            if d not in graphs:
                graphs[d] = json.load(open(Path(a.graphs) / f"{d}.json"))
            steps = graphs[d]["steps"]
            idx = {s["step_id"]: k for k, s in enumerate(steps)}
            ps = [sum(x) / len(x) for x in zip(*T[i]["started"])]
            for k, o in enumerate(q["options"]):
                if o in idx:
                    req = [idx[r] for r in steps[idx[o]]["requires"] if r in idx]
                    pen[k] = sum(math.log(max(ps[j], 1e-4)) for j in req)
                    hard[k] = any(ps[j] < 0.5 for j in req)
        return tr, zl, pen, hard, q["answer_index"]

    def pick(i, f, w, lam):
        tr, zl, pen, hard, y = parts(i, f)
        sc = [t + w * z for t, z in zip(tr, zl)]
        if lam == "hard":
            if not all(hard):
                sc = [s if not h else -1e9 for s, h in zip(sc, hard)]
        elif lam:
            sc = [s + lam * p for s, p in zip(sc, pen)]
        return max(range(len(sc)), key=sc.__getitem__) == y

    def ids(split, f):
        return [i for i, it in items.items() if it["split"] == split and f in it["questions"]
                and i in zs and f in zs[i] and i in T and T[i]["logits"][f]]

    W = [0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 1000]
    L = [0, 0.1, 0.25, 0.5, 1, 2, 5, "hard"]
    print(f"trained seeds: {len(seeds)}; zero-shot records: {len(zs)}")
    for f in FIELDS:
        dv, ts = ids("dev", f), ids("test", f)
        acc = lambda S, w, l: sum(pick(i, f, w, l) for i in S) / len(S)  # noqa: E731
        lams = L if f == "step" else [0]
        grid = {(w, l): acc(dv, w, l) for w in W for l in lams}
        best_w = max(W, key=lambda w: (grid[(w, 0)], -w))  # ties: smaller weight
        best_wl = max(grid, key=lambda k: (grid[k], -k[0], k[1] != "hard" and -(k[1] or 0)))
        best_l = max(lams, key=lambda l: (grid[(0, l)], l != "hard" and -(l or 0)))
        conds = {"trained": (0, 0), "zero-shot": (1000, 0), f"combined w={best_w}": (best_w, 0)}
        if f == "step":
            conds[f"prereq lam={best_l}"] = (0, best_l)
            conds[f"combined+prereq w={best_wl[0]} lam={best_wl[1]}"] = best_wl
        print(f"\n== {f}: dev {len(dv)} items, test {len(ts)} items in {len({items[i]['recording_id'] for i in ts})} sessions")
        res = {}
        for name, (w, l) in conds.items():
            res[name] = {i: pick(i, f, w, l) for i in ts}
            print(f"  {name:36s} dev {100 * acc(dv, w, l):5.1f}   test {100 * sum(res[name].values()) / len(ts):5.1f}")
        for name in list(conds)[2:]:
            for base in ("trained", "zero-shot"):
                A, B = res[name], res[base]
                b = sum(A[i] and not B[i] for i in ts)
                c = sum(B[i] and not A[i] for i in ts)
                ses = defaultdict(int)
                for i in ts:
                    ses[items[i]["recording_id"]] += int(A[i]) - int(B[i])
                print(f"    {name} vs {base}: {100 * (b - c) / len(ts):+.1f} pts, McNemar {b}:{c} p {mcnemar(b, c):.3f},"
                      f" sign-flip p {signflip(list(ses.values())):.3f}")


if __name__ == "__main__":
    main()
