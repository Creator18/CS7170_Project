"""Exploratory. Gesture item set, object question only, zero-shot blind vs video (blind_llm.py).
1. Per session with at least one gesture-only and one speech-only item:
   d_s = (video - blind object accuracy on gesture items) - (video - blind object accuracy on speech items).
   Statistic = sum of d_s; two-sided sign-flip over sessions, exact (DP over exact fractions) when the number
   of distinct totals stays under --cap, else Monte Carlo with --draws sign draws, seed 7170 (stated in output).
2. Object accuracy per cue type vs 20% chance: exact two-sided binomial over items, and a session bootstrap
   95% CI (10,000 resamples, seed 7170) as a check against clustering. Counts only.
"""
import argparse
import json
import math
from collections import defaultdict
from fractions import Fraction

import numpy as np

ap = argparse.ArgumentParser()
for k in ("items", "blind", "video", "out"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--cap", type=int, default=3_000_000)
ap.add_argument("--draws", type=int, default=1_000_000)
a = ap.parse_args()


def rd(p):
    return {r["item_id"]: r for r in map(json.loads, open(p, encoding="utf-8"))}


items, B, V = rd(a.items), rd(a.blind), rd(a.video)
out = []

acc = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))  # session -> cue -> [blind right, video right, n]
for i, it in items.items():
    x = acc[it["recording_id"]][it["cue"]]
    x[0] += bool(B[i]["object"]["correct"])
    x[1] += bool(V[i]["object"]["correct"])
    x[2] += 1
d = {}
for s, c in acc.items():
    if c["gesture"][2] and c["speech"][2]:
        g, sp = c["gesture"], c["speech"]
        d[s] = Fraction(g[1] - g[0], g[2]) - Fraction(sp[1] - sp[0], sp[2])
k, T = len(d), sum(d.values())
dist, exact = {Fraction(0): 1}, True
for x in d.values():
    nxt = defaultdict(int)
    for t, c in dist.items():
        nxt[t + x] += c
        nxt[t - x] += c
    dist = nxt
    if len(dist) > a.cap:
        exact = False
        break
if exact:
    p = sum(c for t, c in dist.items() if abs(t) >= abs(T)) / 2 ** k
    how = "exact over 2^k"
else:
    v = np.array([float(x) for x in d.values()])
    rng = np.random.default_rng(7170)
    hits, done = 0, 0
    while done < a.draws:
        m = min(100_000, a.draws - done)
        sg = rng.choice([-1.0, 1.0], size=(m, k))
        hits += int((np.abs(sg @ v) >= abs(float(T)) - 1e-12).sum())
        done += m
    p = (hits + 1) / (a.draws + 1)
    how = f"Monte Carlo, {a.draws} sign draws, seed 7170, p = (hits+1)/(draws+1)"
pos = sum(x > 0 for x in d.values())
neg = sum(x < 0 for x in d.values())
zero = sum(x == 0 for x in d.values())
gi = [i for i, it in items.items() if it["cue"] == "gesture" and it["recording_id"] in d]
si = [i for i, it in items.items() if it["cue"] == "speech" and it["recording_id"] in d]


def m(ids, P):
    return 100 * sum(bool(P[i]["object"]["correct"]) for i in ids) / len(ids)


out += ["1. Object, (video - blind | gesture-only) - (video - blind | speech-only), per session",
        f"   sessions with both cue types: k = {k} (of {len(acc)}); gesture items {len(gi)}, speech items {len(si)}",
        f"   pooled on these sessions: gesture blind {m(gi, B):.1f} video {m(gi, V):.1f} (diff {m(gi, V) - m(gi, B):+.1f}); "
        f"speech blind {m(si, B):.1f} video {m(si, V):.1f} (diff {m(si, V) - m(si, B):+.1f})",
        f"   mean d_s = {100 * float(T) / k:+.1f} points, median {100 * float(np.median([float(x) for x in d.values()])):+.1f}; "
        f"sessions d>0 {pos}, d<0 {neg}, d=0 {zero}",
        f"   sign-flip p = {p:.4g} ({how})", ""]


def binom_p(r, n, q=0.2):
    pr = [math.comb(n, j) * q ** j * (1 - q) ** (n - j) for j in range(n + 1)]
    return min(1.0, sum(x for x in pr if x <= pr[r] * (1 + 1e-7)))


out += ["2. Object accuracy vs 20% chance (5 options)",
        f"   {'cue':<15} {'model':<6} {'n':>4} {'sess':>4} {'acc':>6}  {'session-bootstrap 95% CI':<24} binomial p"]
for cue in ("speech", "gesture", "speech+gesture", "none", "all"):
    ids = [i for i, it in items.items() if cue == "all" or it["cue"] == cue]
    ss = sorted({items[i]["recording_id"] for i in ids})
    ix = {s: j for j, s in enumerate(ss)}
    for name, P in (("blind", B), ("video", V)):
        r_s, n_s = np.zeros(len(ss)), np.zeros(len(ss))
        for i in ids:
            r_s[ix[items[i]["recording_id"]]] += bool(P[i]["object"]["correct"])
            n_s[ix[items[i]["recording_id"]]] += 1
        rng = np.random.default_rng(7170)
        dr = rng.integers(0, len(ss), size=(10000, len(ss)))
        lo, hi = np.percentile(100 * r_s[dr].sum(1) / n_s[dr].sum(1), [2.5, 97.5])
        r, n = int(r_s.sum()), int(n_s.sum())
        out.append(f"   {cue:<15} {name:<6} {n:>4} {len(ss):>4} {100 * r / n:5.1f}%  [{lo:5.1f}, {hi:5.1f}]{'':<12} {binom_p(r, n):.3g}")
open(a.out, "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
