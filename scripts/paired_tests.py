"""Paired comparison of two runs on the same mc_v2 items: exact McNemar test per question and joint.

Reads two predictions.jsonl files written by scripts/blind_llm.py (A, then B), matches them by
item_id, and for each split (plus the listed splits pooled) and each question (step, action,
object, and "all three" = every question the item has answered correctly) counts the items right
only with B and right only with A. The p-value is the exact two-sided McNemar test, a binomial
test on the discordant items: p = min(1, 2 * P(X <= min(b, c))), X ~ Binomial(b + c, 1/2).

    python3 -I scripts/paired_tests.py runs/mc_v2/blind/predictions.jsonl runs/mc_v2/video_w32/predictions.jsonl
"""
import argparse
import json
from math import comb

FIELDS = ("step", "action", "object")


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["item_id"]] = r
    return out


def correct(rec):
    """Per-question correctness plus 'all three' (every question the item has)."""
    c = {f: rec[f]["correct"] for f in FIELDS if f in rec}
    c["all three"] = all(c.values())
    return c


def fmt_p(p):
    return f"{p:.2g}" if p >= 1e-4 else f"{p:.1e}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="predictions.jsonl of run A (e.g. blind)")
    ap.add_argument("b", help="predictions.jsonl of run B (e.g. video)")
    ap.add_argument("--splits", default="test,dev", help="splits to report one by one, then pooled")
    ap.add_argument("--names", default="A,B", help="labels for the two runs, e.g. blind,video")
    args = ap.parse_args()
    na, nb = args.names.split(",")
    A, B = load(args.a), load(args.b)
    only_a, only_b = sorted(set(A) - set(B)), sorted(set(B) - set(A))
    if only_a or only_b:
        print(f"unmatched items: {len(only_a)} only in {na}, {len(only_b)} only in {nb} (left out)")
    shared = sorted(set(A) & set(B))
    for i in shared:
        if A[i]["split"] != B[i]["split"]:
            raise SystemExit(f"{i}: split differs between the files")
    splits = args.splits.split(",")
    groups = [(s, {s}) for s in splits] + ([(" + ".join(splits[::-1]), set(splits))] if len(splits) > 1 else [])
    print(f"{'split':12} {'question':10} {'n':>4} {na + ' acc':>9} {nb + ' acc':>9} "
          f"{'only ' + nb:>12} {'only ' + na:>12} {'p':>8}")
    for name, members in groups:
        for q in FIELDS + ("all three",):
            n = a_ok = b_ok = only_b_n = only_a_n = 0
            for i in shared:
                if A[i]["split"] not in members:
                    continue
                ca, cb = correct(A[i]), correct(B[i])
                if q not in ca or q not in cb:
                    continue
                n += 1
                a_ok += ca[q]
                b_ok += cb[q]
                only_b_n += cb[q] and not ca[q]
                only_a_n += ca[q] and not cb[q]
            if n:
                print(f"{name:12} {q:10} {n:4} {a_ok / n:9.1%} {b_ok / n:9.1%} {only_b_n:12} {only_a_n:12} "
                      f"{fmt_p(mcnemar_exact(only_b_n, only_a_n)):>8}")


if __name__ == "__main__":
    main()
