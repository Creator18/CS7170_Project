"""Within-session split: the recipe (and kitchen) is known, the later video is not.

Every session's items are ordered by cutoff time; the earliest fraction goes to train, the next to dev and
the rest to test, so each test item comes after every train item of its own session. Items that share a
cutoff time stay together. Sessions with fewer than --min-items items go to train whole. During training,
train_intent.py samples its extra target-only windows of such a session only up to the last train cutoff.

    python -I scripts/make_within_split.py --items runs/mc_v2/items.jsonl --out runs/within/items.jsonl
"""
import argparse
import collections
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=float, default=0.55, help="fraction of each session's cutoffs for train")
    ap.add_argument("--dev", type=float, default=0.10, help="next fraction for dev; the rest is test")
    ap.add_argument("--min-items", type=int, default=4)
    a = ap.parse_args()
    items = [json.loads(line) for line in open(a.items)]
    by = collections.defaultdict(list)
    for it in items:
        by[it["recording_id"]].append(it)
    for rid, its in by.items():
        cuts = sorted({it["cutoff_time"] for it in its})
        if len(its) < a.min_items or len(cuts) < 3:
            role = {c: "train" for c in cuts}
        else:
            n_tr = max(1, round(a.train * len(cuts)))
            n_dv = max(1, round(a.dev * len(cuts)))
            n_tr = min(n_tr, len(cuts) - 2)
            role = {c: ("train" if k < n_tr else "dev" if k < n_tr + n_dv else "test") for k, c in enumerate(cuts)}
        for it in its:
            it["orig_split"] = it["split"]
            it["split"] = role[it["cutoff_time"]]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    n = collections.Counter(it["split"] for it in items)
    print(dict(n), f"{len(by)} sessions;",
          {k: len({it['recording_id'] for it in items if it['split'] == k}) for k in ("train", "dev", "test")},
          "sessions per split")


if __name__ == "__main__":
    main()
