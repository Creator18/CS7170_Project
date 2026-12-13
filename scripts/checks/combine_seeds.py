"""Combine per-seed train_intent.py predictions (pred_<split>.jsonl) into one predictions file.

First checks, for every seed, item and question, that argmax of the stored logits equals the stored pred
(first index wins on exact ties, as torch.argmax does), and that 'answer' agrees across seeds.
If every check passes, the combined pred is argmax of the logits averaged over seeds; otherwise a
majority vote over the seeds' preds (ties broken by the lowest seed's pred). Writes records with
item_id and {"pred", "answer"} per question, which same_vs_changed.py reads. Prints counts only.

    python3 -I combine_seeds.py --out combined/pred_dev.jsonl RUN/seed0/pred_dev.jsonl RUN/seed1/... RUN/seed2/...
"""
import argparse
import json
from collections import Counter

FIELDS = ("step", "action", "object")


def argmax(v):
    return max(range(len(v)), key=lambda i: (v[i], -i))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--force-vote", action="store_true")
    ap.add_argument("seeds", nargs="+")
    a = ap.parse_args()
    runs = [{(r := json.loads(l))["item_id"]: r for l in open(p, encoding="utf-8") if l.strip()} for p in a.seeds]
    ids = set(runs[0])
    if any(set(r) != ids for r in runs):
        raise SystemExit("seeds cover different items")
    n = mismatch = ties = answer_diff = 0
    for r in runs:
        for i in ids:
            for f in FIELDS:
                if f in r[i]:
                    q = r[i][f]
                    n += 1
                    mismatch += argmax(q["logits"]) != q["pred"]
                    ties += sorted(q["logits"])[-1] == sorted(q["logits"])[-2]
    for i in ids:
        for f in FIELDS:
            present = [f in r[i] for r in runs]
            if any(present) and not all(present):
                raise SystemExit(f"{i} {f}: question present in some seeds only")
            if all(present):
                answer_diff += len({r[i][f]["answer"] for r in runs}) > 1
    print(f"seed-questions checked {n}: argmax(logits) != pred in {mismatch}; exact top ties {ties}; "
          f"answer differs across seeds in {answer_diff}")
    use_mean = mismatch == 0 and answer_diff == 0 and not a.force_vote
    print("combining by", "mean logits" if use_mean else "majority vote")
    agree_all = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for i in sorted(ids):
            rec = {"item_id": i}
            for f in FIELDS:
                if f not in runs[0][i]:
                    continue
                qs = [r[i][f] for r in runs]
                if use_mean:
                    k = len(qs[0]["logits"])
                    mean = [sum(q["logits"][j] for q in qs) / len(qs) for j in range(k)]
                    p = argmax(mean)
                else:
                    c = Counter(q["pred"] for q in qs)
                    top = max(c.values())
                    p = next(q["pred"] for q in qs if c[q["pred"]] == top)
                agree_all += len({q["pred"] for q in qs}) == 1
                rec[f] = {"pred": p, "answer": qs[0]["answer"]}
            fo.write(json.dumps(rec) + "\n")
    print(f"items {len(ids)}; questions where all seeds agree: {agree_all}")


if __name__ == "__main__":
    main()
