#!/usr/bin/env python3
"""
Pilot: does goal-conditioned surprise collapse into query relevance?

Implements docs/pilot-redundancy-collapse.md. Four scores per frame per
(video, question) pair, then per-pair Spearman rank correlations.

Stages, each cached so re-running is cheap:

    sample    stratified sample of videos from the NExT-QA test split
    features  decode frames, CLIP-encode, cache one .npz per video
    score     compute the four scores and per-pair correlations
    report    aggregate, stratified by question type

Run on one video first:

    python scripts/pilot_scores.py sample   --n 1 --seed 0
    python scripts/pilot_scores.py features
    python scripts/pilot_scores.py score
    python scripts/pilot_scores.py report

Then scale by re-running sample with --n 150. Nothing else changes.

IMPORTANT, see the note on projection degeneracy in `compute_scores`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PILOT = DATA / "pilot"
FEATS = PILOT / "feats"

BLIP_MODEL = "Salesforce/blip-itm-base-coco"

# NExT-QA fine-grained type codes grouped. TP has 93 test questions and is
# unusable as its own stratum, so it folds into temporal.
GROUP = {
    "CW": "causal", "CH": "causal",
    "TN": "temporal", "TP": "temporal", "TC": "temporal",
    "DB": "descriptive", "DC": "descriptive",
    "DL": "descriptive", "DO": "descriptive",
}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def load_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def pick_device(requested: str = "auto") -> str:
    import torch
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def l2(x: np.ndarray, axis: int = -1) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, 1e-8)


# --------------------------------------------------------------------------
# stage: sample
# --------------------------------------------------------------------------

def stage_sample(args):
    rows = load_csv(Path(args.annotations))

    if args.videos:
        wanted = set(args.videos.split(","))
        chosen = [v for v in wanted]
        missing = wanted - {r["video"] for r in rows}
        if missing:
            sys.exit(f"video ids not in annotations: {sorted(missing)}")
    else:
        # Stratify on the dominant question group per video so that
        # descriptive, at 16.4 percent of the split and 1.71 questions per
        # video, is not swamped by a random draw.
        by_video = defaultdict(list)
        for r in rows:
            by_video[r["video"]].append(r)

        buckets = defaultdict(list)
        for vid, qs in by_video.items():
            counts = defaultdict(int)
            for q in qs:
                counts[GROUP[q["type"]]] += 1
            dominant = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
            buckets[dominant].append(vid)

        rng = np.random.default_rng(args.seed)
        per = max(1, args.n // len(buckets))
        chosen = []
        for grp in sorted(buckets):
            pool = sorted(buckets[grp])
            take = min(per, len(pool))
            chosen += list(rng.choice(pool, size=take, replace=False))
        # top up to exactly n from whatever remains
        remaining = sorted(set(by_video) - set(chosen))
        if len(chosen) < args.n and remaining:
            extra = rng.choice(remaining, size=min(args.n - len(chosen), len(remaining)), replace=False)
            chosen += list(extra)
        chosen = chosen[: args.n]

    sel = [r for r in rows if r["video"] in set(chosen)]
    PILOT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "videos": sorted(set(chosen)),
        "pairs": [
            {
                "video": r["video"], "qid": r["qid"], "type": r["type"],
                "group": GROUP[r["type"]], "question": r["question"],
                "options": [r["a0"], r["a1"], r["a2"], r["a3"], r["a4"]],
                "answer": int(r["answer"]), "frame_count": int(r["frame_count"]),
            }
            for r in sel
        ],
        "annotations": str(args.annotations), "seed": args.seed,
    }
    (PILOT / "manifest.json").write_text(json.dumps(manifest, indent=1))

    grp_counts = defaultdict(int)
    for p in manifest["pairs"]:
        grp_counts[p["group"]] += 1
    print(f"videos {len(manifest['videos'])}  pairs {len(manifest['pairs'])}")
    print("  by group:", dict(sorted(grp_counts.items())))
    print(f"wrote {PILOT / 'manifest.json'}")


# --------------------------------------------------------------------------
# stage: features
# --------------------------------------------------------------------------

def find_video_file(video_id: str, roots: list[Path]) -> Path | None:
    for root in roots:
        if not root.exists():
            continue
        for ext in (".mp4", ".MP4", ".mkv", ".webm", ".avi"):
            hits = list(root.rglob(f"{video_id}{ext}"))
            if hits:
                return hits[0]
    return None


def extract_frames(path: Path, target_fps: float, min_frames: int, max_frames: int):
    """Uniform temporal subsample. Sequential read, no seeking, which is
    slower but far more reliable across codecs than CAP_PROP_POS_FRAMES."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None, None
    native = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if native > 0 and total > 0:
        want = int(round(total / native * target_fps))
    else:
        want = max_frames
    want = int(np.clip(want, min_frames, max_frames))

    frames, idx, keep = [], 0, None
    if total > 0:
        keep = set(np.linspace(0, total - 1, num=min(want, total)).round().astype(int).tolist())
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if keep is None or idx in keep:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()
    return frames, {"native_fps": native, "total_frames": total, "kept": len(frames)}


def stage_features(args):
    """BLIP-ITM. One vision pass per video for the question-independent
    signal, then one batched pass per (question, frames) for the conditioned
    signals. See docs/pilot-redundancy-collapse.md section 2b for why CLIP
    was replaced."""
    import torch
    from PIL import Image
    from transformers import BlipProcessor, BlipForImageTextRetrieval

    manifest = json.loads((PILOT / "manifest.json").read_text())
    roots = [Path(x) for x in args.video_roots.split(",")]
    FEATS.mkdir(parents=True, exist_ok=True)
    FRAMES = PILOT / "frames"; FRAMES.mkdir(parents=True, exist_ok=True)

    device = pick_device(args.device)
    print(f"device {device}  model {BLIP_MODEL}", flush=True)
    model = BlipForImageTextRetrieval.from_pretrained(BLIP_MODEL).to(device).eval()
    proc = BlipProcessor.from_pretrained(BLIP_MODEL)

    pairs_by_video = defaultdict(list)
    for pr in manifest["pairs"]:
        pairs_by_video[pr["video"]].append(pr)

    for i, vid in enumerate(manifest["videos"], 1):
        out = FEATS / f"{vid}.npz"
        if out.exists() and not args.overwrite:
            print(f"[{i}/{len(manifest['videos'])}] {vid} cached", flush=True); continue

        cache = FRAMES / f"{vid}.npy"
        if cache.exists():
            arr = np.load(cache)
        else:
            path = find_video_file(vid, roots)
            if path is None:
                print(f"[{i}/{len(manifest['videos'])}] {vid} NOT FOUND"); continue
            fr, meta = extract_frames(path, args.fps, args.min_frames, args.max_frames)
            if not fr:
                print(f"[{i}/{len(manifest['videos'])}] {vid} decode failed"); continue
            arr = np.stack([np.array(Image.fromarray(x).resize((384, 384))) for x in fr])
            np.save(cache, arr)
        imgs = [Image.fromarray(x) for x in arr]
        T = len(imgs)

        qs = pairs_by_video[vid]
        rel = np.zeros((len(qs), T), dtype=np.float32)
        P = None
        vis = None
        with torch.no_grad():
            for qi, pr in enumerate(qs):
                chunks_p = []
                for s in range(0, T, args.batch):
                    sl = imgs[s: s + args.batch]
                    enc = proc(images=sl, text=[pr["question"]] * len(sl),
                               return_tensors="pt", padding=True, truncation=True).to(device)
                    o = model(**enc, use_itm_head=True)
                    rel[qi, s: s + len(sl)] = o.itm_score.softmax(-1)[:, 1].float().cpu().numpy()
                    # conditioned vector: mean-pool question_embeds over text tokens
                    m = enc["attention_mask"].unsqueeze(-1).float()
                    pooled = (o.question_embeds.float() * m).sum(1) / m.sum(1)
                    chunks_p.append(pooled.cpu().numpy())
                    if vis is None or len(vis) < T:
                        v = o.last_hidden_state[:, 0].float().cpu().numpy()   # vision CLS
                        vis = v if vis is None else np.concatenate([vis, v], 0)
                pv = l2(np.concatenate(chunks_p, 0))
                P = pv[None] if P is None else np.concatenate([P, pv[None]], 0)
            vis = l2(vis[:T])

        np.savez_compressed(out, rel=rel, P=P.astype(np.float32), vis=vis.astype(np.float32),
                            qids=np.array([x["qid"] for x in qs]))
        print(f"[{i}/{len(manifest['videos'])}] {vid} frames {T} pairs {len(qs)} "
              f"rel_std {rel.std(axis=1).mean():.4f}", flush=True)


# --------------------------------------------------------------------------
# stage: score
# --------------------------------------------------------------------------

def compute_scores(rel, P, vis, ema_alpha):
    """
    rel  (T,)    BLIP-ITM match score, the relevance signal
    P    (T, d)  question-conditioned vector, pooled question_embeds
    vis  (T, d)  question-INDEPENDENT vision CLS, for unconditioned surprise

    Note on collinearity: P is 83 to 90 percent linearly explained by rel on
    levels, because the ITM head is a linear readout of it. That is measured
    on levels while the gcs scores below are norms of temporal DIFFERENCES,
    which suppress the shared smooth component. Whether it bites is settled by
    rho(gcs, rel), not by that R^2. See spec section 2b.
    """
    T = len(rel)
    _FP = dict(divide="ignore", over="ignore", invalid="ignore")
    eps = 1e-8

    S_rel = np.asarray(rel, dtype=float)

    # unconditioned surprise: constant-velocity extrapolation on the
    # question-independent visual trajectory
    S_gen = np.full(T, np.nan)
    if T >= 3:
        with np.errstate(**_FP):
            pred = 2.0 * vis[1:-1] - vis[:-2]
            num = np.sum(vis[2:] * pred, axis=1)
            den = np.linalg.norm(vis[2:], axis=1) * np.linalg.norm(pred, axis=1)
        S_gen[2:] = 1.0 - num / np.maximum(den, eps)

    S_gcs_L = np.full(T, np.nan)
    if T >= 3:
        S_gcs_L[2:] = np.linalg.norm(P[2:] - (2.0 * P[1:-1] - P[:-2]), axis=1)

    S_gcs_D = np.full(T, np.nan)
    if T >= 2:
        ema = P[0].copy()
        for t_ in range(1, T):
            S_gcs_D[t_] = np.linalg.norm(P[t_] - ema)
            ema = ema_alpha * P[t_] + (1.0 - ema_alpha) * ema

    return {"S_rel": S_rel, "S_gen": S_gen, "S_gcs_L": S_gcs_L, "S_gcs_D": S_gcs_D}


def stage_score(args):
    from scipy.stats import spearmanr

    manifest = json.loads((PILOT / "manifest.json").read_text())
    by_key = {(p["video"], p["qid"]): p for p in manifest["pairs"]}

    out_rows = []
    for vid in manifest["videos"]:
        f = FEATS / f"{vid}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        rel_all, P_all, vis, qids = z["rel"], z["P"], z["vis"], z["qids"]

        for qi, qid in enumerate(qids):
            meta = by_key.get((vid, str(qid)))
            if meta is None:
                continue
            s = compute_scores(rel_all[qi], P_all[qi], vis, args.ema_alpha)

            row = {"video": vid, "qid": str(qid), "type": meta["type"],
                   "group": meta["group"], "n_frames": int(len(vis))}
            for var in ("S_gcs_L", "S_gcs_D"):
                for other in ("S_rel", "S_gen"):
                    m = np.isfinite(s[var]) & np.isfinite(s[other])
                    if m.sum() >= args.min_frames_for_rho:
                        rho = spearmanr(s[var][m], s[other][m]).correlation
                    else:
                        rho = np.nan
                    row[f"rho__{var}__{other}"] = rho
            # sanity: are the two gcs variants even different from each other
            m = np.isfinite(s["S_gcs_L"]) & np.isfinite(s["S_gcs_D"])
            row["rho__S_gcs_L__S_gcs_D"] = (
                spearmanr(s["S_gcs_L"][m], s["S_gcs_D"][m]).correlation
                if m.sum() >= args.min_frames_for_rho else np.nan)
            # sanity: is relevance flat, which is the condition the whole
            # premise relies on for persistent-content questions
            row["std_S_rel"] = float(np.nanstd(s["S_rel"]))
            row["range_S_rel"] = float(np.nanmax(s["S_rel"]) - np.nanmin(s["S_rel"]))
            out_rows.append(row)

    import pandas as pd
    df = pd.DataFrame(out_rows)
    dest = PILOT / "scores_blip.csv"
    df.to_csv(dest, index=False)
    print(f"{len(df)} pairs scored, wrote {dest}")


# --------------------------------------------------------------------------
# stage: report
# --------------------------------------------------------------------------

def stage_report(args):
    import pandas as pd
    df = pd.read_csv(PILOT / "scores_blip.csv")
    cols = [c for c in df.columns if c.startswith("rho__")]

    def block(sub, label):
        print(f"\n--- {label}  (n={len(sub)}) ---")
        for c in cols:
            v = sub[c].dropna()
            if len(v) == 0:
                print(f"  {c:32s}  no data"); continue
            print(f"  {c:32s}  median {v.median():+.3f}  mean {v.mean():+.3f} "
                  f" IQR [{v.quantile(.25):+.3f}, {v.quantile(.75):+.3f}]")
        print(f"  {'S_rel std (flatness)':32s}  median {sub['std_S_rel'].median():.4f}")

    block(df, "ALL")
    for g in sorted(df["group"].dropna().unique()):
        block(df[df["group"] == g], g)

    print("\n--- pre-registered decision, docs/pilot-redundancy-collapse.md section 6 ---")
    for var in ("S_gcs_L", "S_gcs_D"):
        r_rel = df[f"rho__{var}__S_rel"].dropna().median()
        r_gen = df[f"rho__{var}__S_gen"].dropna().median()
        if np.isnan(r_rel) or np.isnan(r_gen):
            verdict = "no data"
        elif r_rel >= 0.85:
            verdict = "COLLAPSE into relevance"
        elif r_gen >= 0.85:
            verdict = "CONDITIONING INERT, check implementation"
        elif r_rel < 0.50 and r_gen < 0.70:
            verdict = "SEPARATION, proceed"
        else:
            verdict = "AMBIGUOUS, run section 7"
        print(f"  {var}: rho(rel)={r_rel:+.3f}  rho(gen)={r_gen:+.3f}  ->  {verdict}")


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample")
    s.add_argument("--annotations", default=str(DATA / "nextqa" / "test.csv"))
    s.add_argument("--n", type=int, default=150)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--videos", default="", help="comma-separated ids, overrides sampling")
    s.set_defaults(fn=stage_sample)

    f = sub.add_parser("features")
    f.add_argument("--video-roots", default=str(DATA / "NExTVideo") + "," + str(DATA))
    f.add_argument("--fps", type=float, default=1.0)
    f.add_argument("--min-frames", type=int, default=16)
    f.add_argument("--max-frames", type=int, default=256)
    f.add_argument("--batch", type=int, default=32)
    f.add_argument("--device", default="auto")
    f.add_argument("--overwrite", action="store_true")
    f.set_defaults(fn=stage_features)

    c = sub.add_parser("score")
    c.add_argument("--ema-alpha", type=float, default=0.3)
    c.add_argument("--min-frames-for-rho", type=int, default=8)
    c.set_defaults(fn=stage_score)

    r = sub.add_parser("report")
    r.set_defaults(fn=stage_report)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
