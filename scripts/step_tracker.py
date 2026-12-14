"""Exploratory: a training-light "which step is happening now" tracker from the dense VLM labels, used to answer
the step question, alone and combined with the trained and zero-shot models.

The dense labels (dense_subactions.py) come from Qwen3-VL watching each person's own video every 2 s with the
TRUE recipe in the prompt (no speech). Using them as an input is therefore a given-recipe condition, like the
trained model's "given" mode, not a speech oracle. Only windows that end before the cutoff (minus --gap) are used.

Per item and per answer option (a recipe step), features from both people's windows:
  now, recent   share of step-labelled windows on this step in the last 20 s / --recent s
  count         log(1 + windows on this step so far); done = at least --min-dense windows
  prereq_done   share of the step's prerequisites that are done (1 if none)
  after_current the step requires the step most labelled in the last --recent s
  ing_recent    share of windows in the last --recent s whose handled object matches one of the step's
                ingredients or equipment (word overlap); ing_ever the same over the whole session so far
  ing_new       the step's ingredients matched recently but never before the last --recent s
A conditional logit over the 5 options is fitted on TRAIN items, chosen on dev, scored on test once.

--loso: leave-one-session-out over ALL sessions (exploratory, post-hoc). For each session the logit is fitted on
every other session's items (l2 fixed by --l2) and scores the held-out session; the result is compared with the
zero-shot model on every shared item, with McNemar and a session sign-flip over all sessions.

    python -I scripts/step_tracker.py --items runs/mc_v2/items.jsonl --dense runs/dense/qwen8b \\
        --graphs labels/recipes/graphs --trained 'RUN/main/seed*' --zeroshot ZS.jsonl
"""
import argparse
import glob
import itertools
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

STOP = {"the", "and", "with", "for", "of", "a", "an", "in", "or", "to", "on", "some", "fresh", "large", "small",
        "chopped", "sliced", "diced", "minced", "ground", "dried", "whole", "pan", "bowl"}
FEATS = ["now", "recent", "count", "done", "prereq_done", "after_current", "ing_recent", "ing_ever", "ing_new"]


def words(s):
    return {w.rstrip("s") for w in re.findall(r"[a-z]+", (s or "").lower()) if len(w) > 2 and w not in STOP}


def lsm(v):
    v = np.asarray(v, float)
    m = v.max()
    return v - (m + math.log(np.exp(v - m).sum()))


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


def load_windows(dense, rid):
    out = []
    for w in ("leader", "helper"):
        p = Path(dense) / f"{rid}_{w}.jsonl"
        if p.exists():
            for line in p.read_text().splitlines():
                r = json.loads(line)
                if r.get("label"):
                    out.append((r["t0"], r["t1"], r["label"].get("step") or 0, words(r["label"].get("object"))))
    return out


def features(it, g, wins, a):
    steps = g["steps"]
    idx = {s["step_id"]: k for k, s in enumerate(steps)}
    names = {i["id"]: i["name"] for i in g.get("ingredients", []) + g.get("equipment", [])}
    sw = [set().union(*[words(names.get(x, "")) for x in s.get("ingredients", []) + s.get("equipment", [])])
          for s in steps]
    t = it["cutoff_time"] - a.gap
    past = [w for w in wins if w[1] <= t]
    S = len(steps)
    cnt, rec, now = np.zeros(S), np.zeros(S), np.zeros(S)
    for t0, t1, st, ob in past:
        if 1 <= st <= S:
            cnt[st - 1] += 1
            if t1 > t - a.recent:
                rec[st - 1] += 1
            if t1 > t - 20:
                now[st - 1] += 1
    recent_objs = [ob for t0, t1, st, ob in past if t1 > t - a.recent]
    early_objs = [ob for t0, t1, st, ob in past if t1 <= t - a.recent]
    done = cnt >= a.min_dense
    cur = int(rec.argmax()) if rec.sum() else -1
    F = []
    for o in it["questions"]["step"]["options"]:
        if o not in idx:
            F.append([0.0] * len(FEATS))
            continue
        k = idx[o]
        req = [idx[r] for r in steps[k]["requires"] if r in idx]
        ir = sum(bool(ob & sw[k]) for ob in recent_objs) / max(1, len(recent_objs))
        ie = sum(bool(ob & sw[k]) for ob in early_objs + recent_objs) / max(1, len(early_objs) + len(recent_objs))
        before = any(ob & sw[k] for ob in early_objs)
        F.append([now[k] / max(1, now.sum()), rec[k] / max(1, rec.sum()), math.log1p(cnt[k]), float(done[k]),
                  float(np.mean([done[j] for j in req])) if req else 1.0, float(cur >= 0 and cur in req),
                  ir, ie, float(ir > 0 and not before)])
    return np.array(F, float)


def fit(X, Y, l2, iters=3000, lr=0.1):
    """Conditional logit: X (n, 5, f), Y (n,) answer index. Features standardised inside."""
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    Z = (X - mu) / sd
    w = np.zeros(X.shape[-1])
    for _ in range(iters):
        s = Z @ w
        p = np.exp(s - s.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        grad = np.einsum("nk,nkf->f", p, Z) - Z[np.arange(len(Y)), Y].sum(0)
        w -= lr * (grad / len(Y) + l2 * w)
    return lambda X_: ((X_ - mu) / sd) @ w, w / sd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--graphs", required=True)
    ap.add_argument("--trained", default=None, help="glob of seed folders with pred_dev.jsonl and pred_test.jsonl")
    ap.add_argument("--zeroshot", default=None, help="comma list of zero-shot predictions.jsonl")
    ap.add_argument("--gap", type=float, default=1.0)
    ap.add_argument("--recent", type=float, default=60.0)
    ap.add_argument("--min-dense", type=int, default=8)
    ap.add_argument("--features", default=",".join(FEATS), help="comma list, a subset of " + ",".join(FEATS))
    ap.add_argument("--out", default=None, help="write per-item tracker logits (jsonl)")
    ap.add_argument("--loso", action="store_true", help="leave-one-session-out over all sessions")
    ap.add_argument("--l2", type=float, default=0.01, help="l2 for --loso")
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.items)]
    items = [it for it in items if "step" in it["questions"]]
    graphs, wins = {}, {}
    X, Y, sp = [], [], []
    for it in items:
        d, rid = it["dish_id"], it["recording_id"]
        if d not in graphs:
            graphs[d] = json.load(open(Path(a.graphs) / f"{d}.json"))
        if rid not in wins:
            wins[rid] = load_windows(a.dense, rid)
        X.append(features(it, graphs[d], wins[rid], a))
        Y.append(it["questions"]["step"]["answer_index"])
        sp.append(it["split"])
    cols = [FEATS.index(f) for f in a.features.split(",")]
    X, Y, sp = np.stack(X)[:, :, cols], np.array(Y), np.array(sp)
    if a.loso:
        return loso(a, items, X, Y)
    tr, dv, ts = (sp == "train"), (sp == "dev"), (sp == "test")
    print(f"step items: train {tr.sum()}, dev {dv.sum()}, test {ts.sum()}")
    best = None
    for l2 in (0.0, 0.01, 0.1, 1.0):
        score, coef = fit(X[tr], Y[tr], l2)
        acc = {k: float((score(X[m]).argmax(1) == Y[m]).mean()) for k, m in (("train", tr), ("dev", dv))}
        print(f"  l2 {l2:<5} train {100 * acc['train']:.1f}  dev {100 * acc['dev']:.1f}")
        if best is None or acc["dev"] > best[0]:
            best = (acc["dev"], l2, score, coef)
    _, l2, score, coef = best
    print(f"chosen l2 {l2}; weights per raw feature unit: " + ", ".join(f"{f} {c:+.2f}" for f, c in zip([FEATS[c] for c in cols], coef)))
    S = score(X)
    ids = [it["item_id"] for it in items]
    if a.out:
        with open(a.out, "w") as f:
            for i, it in enumerate(items):
                f.write(json.dumps({"item_id": it["item_id"], "split": it["split"],
                                    "step": {"logits": [round(float(v), 4) for v in S[i]], "answer": int(Y[i]),
                                             "pred": int(S[i].argmax())}}) + "\n")
    # other sources, on the same items
    srcs = {"tracker": {ids[i]: lsm(S[i]) for i in range(len(ids))}}
    if a.trained:
        acc = defaultdict(list)
        for sd in sorted(glob.glob(a.trained)):
            for split in ("dev", "test"):
                for l in open(Path(sd) / f"pred_{split}.jsonl"):
                    r = json.loads(l)
                    if "step" in r:
                        acc[r["item_id"]].append(r["step"]["logits"])
        srcs["trained"] = {i: lsm(np.mean(v, 0)) for i, v in acc.items()}
    if a.zeroshot:
        byid = {it["item_id"]: it for it in items}
        z = {}
        for p in a.zeroshot.split(","):
            for l in open(p):
                r = json.loads(l)
                if r["item_id"] in byid and "step" in r:
                    z[r["item_id"]] = lsm([r["step"]["scores"][o] for o in byid[r["item_id"]]["questions"]["step"]["options"]])
        srcs["zero-shot"] = z
    yi = {ids[i]: int(Y[i]) for i in range(len(ids))}
    rid = {it["item_id"]: it["recording_id"] for it in items}
    common = {s: [i for i, x in zip(ids, sp) if x == s and all(i in v for v in srcs.values())] for s in ("dev", "test")}
    print(f"\nshared items: dev {len(common['dev'])}, test {len(common['test'])} "
          f"({len({rid[i] for i in common['test']})} sessions)")
    names = list(srcs)
    W = [0, 0.25, 0.5, 1, 2, 4]
    combos = {n: {m: (1.0 if m == n else 0.0) for m in names} for n in names}
    for r in range(2, len(names) + 1):
        for sub in itertools.combinations(names, r):
            grid = [dict(zip(sub, ws)) for ws in itertools.product(W, repeat=len(sub)) if all(ws)]

            def dacc(wd):
                return np.mean([max(range(5), key=lambda k: sum(wd[m] * srcs[m][i][k] for m in wd)) == yi[i]
                                for i in common["dev"]])
            bw = max(grid, key=lambda wd: (dacc(wd), -sum(wd.values())))
            combos[" + ".join(sub)] = {m: bw.get(m, 0.0) for m in names}
    right = {}
    for name, wd in combos.items():
        f = lambda i: max(range(5), key=lambda k: sum(wd[m] * srcs[m][i][k] for m in names if wd[m])) == yi[i]  # noqa: E731
        right[name] = {i: f(i) for i in common["dev"] + common["test"]}
        dva = np.mean([right[name][i] for i in common["dev"]])
        tsa = np.mean([right[name][i] for i in common["test"]])
        ws = ", ".join(f"{m} {wd[m]}" for m in names if wd[m]) if " + " in name else ""
        print(f"  {name:34s} dev {100 * dva:5.1f}   test {100 * tsa:5.1f}   {ws}")
    print("\npaired on test (McNemar exact; session sign-flip exact or 100000 draws):")
    pairs = [("tracker", "trained"), ("tracker", "zero-shot")] + \
            [(n, b) for n in combos if " + " in n for b in ("trained", "zero-shot") if b in names]
    for x, y in pairs:
        if x not in right or y not in right:
            continue
        A, B = right[x], right[y]
        T = common["test"]
        b = sum(A[i] and not B[i] for i in T)
        c = sum(B[i] and not A[i] for i in T)
        ses = defaultdict(int)
        for i in T:
            ses[rid[i]] += int(A[i]) - int(B[i])
        print(f"  {x} vs {y}: {100 * (b - c) / len(T):+.1f} pts, McNemar {b}:{c} p {mcnemar(b, c):.3f}, "
              f"sign-flip p {signflip(list(ses.values())):.3f}")


def loso(a, items, X, Y):
    rids = np.array([it["recording_id"] for it in items])
    S = np.zeros(Y.shape + (X.shape[1],))
    for r in sorted(set(rids)):
        m = rids == r
        score, _ = fit(X[~m], Y[~m], a.l2)
        S[m] = score(X[m])
    right_t = {it["item_id"]: bool(S[i].argmax() == Y[i]) for i, it in enumerate(items)}
    split = {it["item_id"]: it["split"] for it in items}
    rid = {it["item_id"]: it["recording_id"] for it in items}
    print(f"leave-one-session-out, l2 {a.l2}: {len(items)} step items, {len(set(rids))} sessions, "
          f"tracker {100 * np.mean(list(right_t.values())):.1f}%")
    for sp in ("train", "dev", "test"):
        v = [right_t[i] for i in right_t if split[i] == sp]
        print(f"  items from {sp:5s}: n {len(v):4d}  tracker {100 * np.mean(v):.1f}%")
    if a.out:
        with open(a.out, "w") as f:
            for i, it in enumerate(items):
                f.write(json.dumps({"item_id": it["item_id"], "split": it["split"],
                                    "step": {"logits": [round(float(v), 4) for v in S[i]], "answer": int(Y[i]),
                                             "pred": int(S[i].argmax())}}) + "\n")
    if not a.zeroshot:
        return
    byid = {it["item_id"]: it for it in items}
    right_z = {}
    for p in a.zeroshot.split(","):
        for l in open(p):
            r = json.loads(l)
            if r["item_id"] in byid and "step" in r:
                sc = [r["step"]["scores"][o] for o in byid[r["item_id"]]["questions"]["step"]["options"]]
                right_z[r["item_id"]] = int(np.argmax(sc)) == byid[r["item_id"]]["questions"]["step"]["answer_index"]
    for name, keep in (("all", lambda i: True), ("test only", lambda i: split[i] == "test"),
                       ("train+dev only", lambda i: split[i] != "test")):
        T = [i for i in right_t if i in right_z and keep(i)]
        b = sum(right_t[i] and not right_z[i] for i in T)
        c = sum(right_z[i] and not right_t[i] for i in T)
        ses = defaultdict(int)
        for i in T:
            ses[rid[i]] += int(right_t[i]) - int(right_z[i])
        print(f"  [{name}] n {len(T)}, {len(ses)} sessions: tracker {100 * np.mean([right_t[i] for i in T]):.1f}%  "
              f"zero-shot {100 * np.mean([right_z[i] for i in T]):.1f}%  diff {100 * (b - c) / len(T):+.1f} pts, "
              f"McNemar {b}:{c} p {mcnemar(b, c):.4f}, sign-flip p {signflip(list(ses.values())):.4f} "
              f"(tracker ahead in {sum(v > 0 for v in ses.values())}, behind in {sum(v < 0 for v in ses.values())})")


if __name__ == "__main__":
    main()
