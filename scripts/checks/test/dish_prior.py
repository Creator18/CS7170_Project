"""Zero-shot dish prior per item, as train_intent.py computes it (dish_prior_r1), for one split.

zvec = sum over views of the cumulative sum of L2-normalised full-frame SigLIP2 embeddings over the
history bins ending at or before (cutoff - gap), then L2-normalised. Dish embedding = normalise(normalise(
name) + normalise(mean of step texts)). Prior pick = argmax of zvec @ dish_emb. Prints counts only and
writes {"item_id", "dish_prior_pred"} per item.

    python3 -I dish_prior.py --root $CS7170_ROOT --split dev --out dish_prior_dev.jsonl
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

HZ, WHO = 2, ["leader", "helper"]


def binned(x, n):
    T = len(x)
    nb = (T + n - 1) // n
    cs = np.concatenate([np.zeros((1,) + x.shape[1:], np.float64), np.cumsum(x.astype(np.float64), 0)])
    lo = np.arange(nb) * n
    hi = np.minimum(lo + n, T)
    return (cs[hi] - cs[lo]) / (hi - lo).reshape((-1,) + (1,) * (x.ndim - 1))


def unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--gap", type=float, default=1.0)
    ap.add_argument("--hist-bin", type=float, default=10.0)
    ap.add_argument("--views", default="leader,helper")
    ap.add_argument("--out", required=True)
    ap.add_argument("--confirm-test", action="store_true")
    a = ap.parse_args()
    if a.split == "test" and not a.confirm_test:
        raise SystemExit("test needs --confirm-test")
    root = Path(a.root)
    z = np.load(root / "runs/text_emb.npz", allow_pickle=False)
    temb = dict(zip(z["s"].tolist(), z["e"]))
    graphs = {}
    for p in sorted((root / "labels/recipes/graphs").glob("*.json")):
        g = json.loads(p.read_text())
        graphs[g["dish_id"]] = g
    dishes = sorted(graphs)
    emb = np.stack([unit(unit(temb[graphs[d]["dish_name"]].astype(np.float32))
                         + unit(np.stack([temb[s["text"]] for s in graphs[d]["steps"]]).mean(0)))
                    for d in dishes]).astype(np.float32)
    items = [json.loads(l) for l in open(root / "runs/mc_v2/items.jsonl") if l.strip()]
    items = [it for it in items if it["split"] == a.split]
    feats = root / "runs/feats/siglip2"
    views = a.views.split(",")
    bin_n = int(a.hist_bin * HZ)
    zcum = {}
    for rid in sorted({it["recording_id"] for it in items}):
        if not all((feats / f"{rid}_{w}.npz").exists() for w in WHO):
            continue
        T = min(len(np.load(feats / f"{rid}_{w}.npz")["t"]) for w in WHO)
        for w in WHO:
            fz = np.load(feats / f"{rid}_{w}.npz")["full"][:T].astype(np.float32)
            fz /= np.linalg.norm(fz, axis=1, keepdims=True) + 1e-6
            zb = binned(fz, bin_n) * np.minimum(bin_n, T - np.arange((T + bin_n - 1) // bin_n) * bin_n)[:, None]
            zcum[rid, w] = np.concatenate([np.zeros((1, fz.shape[1])), np.cumsum(zb, 0)]).astype(np.float32)
    n = right = 0
    per = defaultdict(lambda: [0, 0])
    with open(a.out, "w") as fo:
        for it in items:
            rid = it["recording_id"]
            if (rid, WHO[0]) not in zcum:
                continue
            end_s = max(it["cutoff_time"] - a.gap, 0.5)
            nb = int(math.floor(end_s / a.hist_bin))
            v = sum(zcum[rid, w][min(nb, len(zcum[rid, w]) - 1)] for w in views)
            v = v / max(np.linalg.norm(v), 1e-12)
            pick = dishes[int(np.argmax(emb @ v))]
            ok = pick == it["dish_id"]
            n += 1
            right += ok
            per[rid][0] += ok
            per[rid][1] += 1
            fo.write(json.dumps({"item_id": it["item_id"], "dish_prior_pred": pick}) + "\n")
    print(f"{a.split}: {n} items, {len(per)} sessions, {len(dishes)} candidate dishes; prior top-1 {right}/{n} = {100 * right / n:.1f}%")
    for k, (rid, (r, m)) in enumerate(sorted(per.items())):
        print(f"  session {k + 1}: {r}/{m} = {100 * r / m:.1f}%")


if __name__ == "__main__":
    main()
