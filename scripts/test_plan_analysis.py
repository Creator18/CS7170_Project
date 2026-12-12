"""Run the fixed sequence in docs/test_plan.md on one split (dev by default).

Inputs:
  --items     runs/mc_v2/items.jsonl (split, session, answers, previous instruction).
  --run NAME=DIR, for main, no_video, no_recipe and novideo_norecipe: a train_intent.py config folder with
              seed<k>/pred_<split>.jsonl (and pred_<split>_inferred.jsonl for main).
  --zeroshot  predictions.jsonl of the zero-shot Qwen3-VL video run (scripts/blind_llm.py).
  --dish-prior  optional JSONL {"item_id", "dish_prior_pred"}: the zero-shot prior's dish pick per item. Without
              it the dish hypothesis is reported from summary.json only and left untested.

Only files for the chosen split are opened; zero-shot records of other splits are dropped on reading.
Scoring test needs --split test and --confirm-test. Seeds are combined as in docs/test_plan.md. The bootstrap
resamples sessions with replacement (numpy default_rng(seed), restarted per comparison). Prints counts and
numbers only, and writes the same text to --out.

    python -I scripts/test_plan_analysis.py --items $CS7170_ROOT/runs/mc_v2/items.jsonl \\
        --run main=RUNS/train/main --run no_video=RUNS/train/no_video --run no_recipe=RUNS/train/no_recipe \\
        --run novideo_norecipe=RUNS/novideo_norecipe/no_video --zeroshot ZS/predictions.jsonl \\
        --split dev --out test_plan_dev.txt
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paired_tests import mcnemar_exact  # noqa: E402

FIELDS = ("step", "action", "object")
KEY = {"step": "step_id", "action": "action", "object": "object"}
NEED = ("main", "no_video", "no_recipe", "novideo_norecipe")


def read_jsonl(path, keep=None):
    out = {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            if keep is not None and r["item_id"] not in keep:
                continue
            if r["item_id"] in out:
                raise SystemExit(f"{path}:{n}: item {r['item_id']} appears twice")
            out[r["item_id"]] = r
    return out


def argmax(v):
    return max(range(len(v)), key=lambda i: (v[i], -i))


def vote(picks):
    c = Counter(picks)
    top = max(c.values())
    return next(p for p in picks if c[p] == top)


def combine(paths, log):
    """Seed-combined {item_id: {field: right, "dish": pick}} from per-seed pred files."""
    runs = [read_jsonl(p) for p in paths]
    ids = set(runs[0])
    if any(set(r) != ids for r in runs):
        raise SystemExit(f"seeds cover different items: {paths}")
    ok = all(argmax(r[i][f]["logits"]) == r[i][f]["pred"] for r in runs for i in ids for f in FIELDS if f in r[i])
    ok = ok and all(len({r[i][f]["answer"] for r in runs}) == 1 for i in ids for f in FIELDS if f in runs[0][i])
    log.append(f"  {len(paths)} seeds, {len(ids)} items, combined by {'mean logits' if ok else 'majority vote'}")
    out = {}
    for i in ids:
        rec = {}
        for f in FIELDS:
            if f not in runs[0][i]:
                continue
            qs = [r[i][f] for r in runs]
            if ok:
                p = argmax([sum(q["logits"][j] for q in qs) / len(qs) for j in range(len(qs[0]["logits"]))])
            else:
                p = vote([q["pred"] for q in qs])
            rec[f] = p == qs[0]["answer"]
        if all("dish_pred" in r[i] for r in runs):
            rec["dish"] = vote([r[i]["dish_pred"] for r in runs])
        out[i] = rec
    return out


def zeroshot_right(rec, it):
    out = {}
    for f in FIELDS:
        v = rec.get(f)
        if v is None:
            continue
        if isinstance(v, dict) and "correct" in v:
            out[f] = bool(v["correct"])
        else:
            p = v.get("pred") if isinstance(v, dict) else v
            out[f] = p == it["answer"][KEY[f]]
    return out


def group(it, f):
    """'same' or 'changed' for one question; for 'all three', changed if any question changed."""
    prev = it["previous"]
    if f == "all three":
        fs = [g for g in FIELDS if g in it["questions"]]
        return "same" if all(group(it, g) == "same" for g in fs) else "changed"
    return "same" if prev and prev.get(KEY[f]) == it["answer"][KEY[f]] else "changed"


def right(rec, f):
    if f == "all three":
        vals = [rec[g] for g in FIELDS if g in rec]
        return all(vals) if vals else None
    return rec.get(f)


def bootstrap(pairs, sessions, n_boot, seed):
    """pairs: list of (a_right, b_right); sessions: session id per pair. Returns diff, CI, p."""
    sess = sorted(set(sessions))
    idx = {s: k for k, s in enumerate(sess)}
    na, nb, nn = np.zeros(len(sess)), np.zeros(len(sess)), np.zeros(len(sess))
    for (a, b), s in zip(pairs, sessions):
        na[idx[s]] += a
        nb[idx[s]] += b
        nn[idx[s]] += 1
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(sess), size=(n_boot, len(sess)))
    tot = nn[draw].sum(1)
    d = (na[draw].sum(1) - nb[draw].sum(1)) / tot
    p = min(1.0, 2 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0))))
    return float(na.sum() - nb.sum()) / nn.sum(), np.percentile(d, [2.5, 97.5]), p, len(sess)


def compare(name, A, B, items, f, grp, a):
    pairs, sess = [], []
    for i, it in items.items():
        if f in FIELDS and f not in it["questions"]:
            continue
        if grp != "all" and group(it, f) != grp:
            continue
        ra, rb = right(A.get(i, {}), f), right(B.get(i, {}), f)
        if ra is None or rb is None:
            continue
        pairs.append((ra, rb))
        sess.append(it["recording_id"])
    if not pairs:
        return None
    diff, ci, p, ns = bootstrap(pairs, sess, a.boot, a.boot_seed)
    b_only = sum(1 for x, y in pairs if y and not x)
    a_only = sum(1 for x, y in pairs if x and not y)
    n = len(pairs)
    return {"name": name, "q": f, "grp": grp, "n": n, "sessions": ns,
            "acc_a": 100 * sum(x for x, _ in pairs) / n, "acc_b": 100 * sum(y for _, y in pairs) / n,
            "diff": 100 * diff, "ci": (100 * ci[0], 100 * ci[1]), "p": p,
            "a_only": a_only, "b_only": b_only, "p_mc": mcnemar_exact(b_only, a_only)}


def fmt(r):
    return (f"{r['name']:<36} {r['q']:<9} {r['grp']:<7} n {r['n']:>3} ({r['sessions']:>2} sess)  "
            f"{r['acc_a']:5.1f} vs {r['acc_b']:5.1f}  diff {r['diff']:+5.1f} [{r['ci'][0]:+5.1f}, {r['ci'][1]:+5.1f}]  "
            f"boot p {r['p']:.3f}  McNemar {r['a_only']}:{r['b_only']} p {r['p_mc']:.3f}")


def holm(ps, alpha):
    order = sorted(range(len(ps)), key=lambda k: ps[k])
    adj, run, reject, stop = [0.0] * len(ps), 0.0, [False] * len(ps), False
    for rank, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[k]))
        adj[k] = run
        if not stop and ps[k] <= alpha / (len(ps) - rank):
            reject[k] = True
        else:
            stop = True
    return adj, reject


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--run", action="append", default=[], help="NAME=DIR, for " + ", ".join(NEED))
    ap.add_argument("--zeroshot", required=True)
    ap.add_argument("--dish-prior")
    ap.add_argument("--split", default="dev", choices=("dev", "test"))
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--boot-seed", type=int, default=7170)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.split == "test" and not a.confirm_test:
        raise SystemExit("test is scored once: pass --confirm-test to run it")
    runs = dict(r.split("=", 1) for r in a.run)
    if set(runs) != set(NEED):
        raise SystemExit(f"--run needs exactly {', '.join(NEED)}")
    seeds = [int(s) for s in a.seeds.split(",")]

    items = {}
    with open(a.items, encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            if it["split"] == a.split:
                items[it["item_id"]] = it
    out = [f"test plan analysis, split {a.split}: {len(items)} items, "
           f"{len({it['recording_id'] for it in items.values()})} sessions; "
           f"bootstrap {a.boot} resamples, seed {a.boot_seed}"]
    if a.split == "dev":
        out.append("DEV REHEARSAL: dev chose this plan, so every number here is exploratory.")
    for f in FIELDS:
        c = Counter(group(it, f) for it in items.values() if f in it["questions"])
        out.append(f"  {f}: same {c['same']}, changed {c['changed']}")

    P = {}
    for name in NEED:
        out.append(f"{name}:")
        P[name] = combine([os.path.join(runs[name], f"seed{s}", f"pred_{a.split}.jsonl") for s in seeds], out)
    out.append("main, inferred recipe:")
    inf = combine([os.path.join(runs["main"], f"seed{s}", f"pred_{a.split}_inferred.jsonl") for s in seeds], out)
    zs = {i: zeroshot_right(r, items[i]) for i, r in read_jsonl(a.zeroshot, keep=set(items)).items()}
    out.append(f"zero-shot video: {len(zs)} items")

    out.append("")
    out.append("1. PRIMARY  (A = no_recipe, B = novideo_norecipe; two-sided, alpha "
               f"{a.alpha}, bootstrap p)")
    prim = compare("no_recipe vs novideo_norecipe", P["no_recipe"], P["novideo_norecipe"], items, "step",
                   "changed", a)
    out.append("  " + fmt(prim))
    passed = prim["p"] < a.alpha
    out.append(f"  primary {'PASSES' if passed else 'does not pass'}")

    fam = [
        ("main vs no_video", P["main"], P["no_video"], "same"),
        ("main vs no_video", P["main"], P["no_video"], "changed"),
        ("main vs zero-shot video", P["main"], zs, "same"),
        ("main vs zero-shot video", P["main"], zs, "changed"),
        ("no_recipe vs novideo_norecipe", P["no_recipe"], P["novideo_norecipe"], "same"),
    ]
    sec = [compare(n, A, B, items, "step", g, a) for n, A, B, g in fam]
    truth = {i: it["dish_id"] for i, it in items.items()}
    dish_model = {i: {"dish": r["dish"] == truth[i]} for i, r in inf.items() if "dish" in r}
    if a.dish_prior:
        prior = read_jsonl(a.dish_prior, keep=set(items))
        dish_prior = {i: {"dish": r["dish_prior_pred"] == truth[i]} for i, r in prior.items()}
        sec.append(compare("dish top-1: main inferred vs prior", dish_model, dish_prior, items, "dish", "all", a))
    out.append("")
    out.append("2. SECONDARY  (Holm within the family" + (", tested" if passed else
               "; the primary did not pass, so these are EXPLORATORY: raw p, no claims") + ")")
    adj, rej = holm([r["p"] for r in sec], a.alpha)
    for r, pa, rj in zip(sec, adj, rej):
        tail = f"  Holm p {pa:.3f} {'reject' if rj else 'keep'}" if passed else ""
        out.append("  " + fmt(r) + tail)
    if not a.dish_prior:
        out.append(f"  family incomplete: dish top-1 vs prior needs --dish-prior; Holm above is over {len(sec)}")
        sums = [json.load(open(os.path.join(runs["main"], f"seed{s}", "summary.json")))[f"{a.split}_inferred"]
                for s in seeds]
        out.append("  dish top-1 per seed (summary.json, not paired): model "
                   + " / ".join(f"{100 * s['dish_r1']:.1f}" for s in sums) + ", prior "
                   + " / ".join(f"{100 * s['dish_prior_r1']:.1f}" for s in sums))
    dm = [r["dish"] for r in dish_model.values()]
    out.append(f"  dish top-1, main seed-combined (majority vote): {100 * sum(dm) / len(dm):.1f}% of {len(dm)}")
    out.append("  main, inferred recipe, step accuracy (reported, not tested):")
    for g in ("same", "changed", "all"):
        v = [inf[i]["step"] for i, it in items.items() if i in inf and "step" in inf[i]
             and (g == "all" or group(it, "step") == g)]
        out.append(f"    {g:<7} {100 * sum(v) / len(v):5.1f}% of {len(v)}")

    out.append("")
    out.append("3. EXPLORATORY  (effect sizes, bootstrap intervals, raw p; no claims)")
    pairs = [("no_recipe vs novideo_norecipe", P["no_recipe"], P["novideo_norecipe"]),
             ("main vs no_video", P["main"], P["no_video"]), ("main vs zero-shot video", P["main"], zs)]
    for name, A, B in pairs:
        for f in ("action", "object", "all three"):
            for g in ("same", "changed"):
                r = compare(name, A, B, items, f, g, a)
                if r:
                    out.append("  " + fmt(r))
    out.append("  not yet run: items where both auditors agree the speaker is right (after the audit)")

    text = "\n".join(out)
    print(text)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
