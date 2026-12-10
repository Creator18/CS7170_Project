"""Estimate the offset between the Aria device clock and a CoMind first-person video.

Head angular speed from MPS open_loop_trajectory.csv is cross-correlated with image motion
(phase-correlation shift between consecutive downscaled frames). Reports, per segment, the
offset `off` in  video_time = (tracking_timestamp_us - t0_us) / 1e6 + off,  t0 = first eye-gaze
timestamp, so segments across the session also show any drift.

    python -I scripts/clock_offset.py --rec RECDIR --who helper [--segments 4 --seg 240]
"""
import argparse
import csv
import json
from pathlib import Path

import av
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--rec", required=True)
ap.add_argument("--who", required=True)
ap.add_argument("--segments", type=int, default=4)
ap.add_argument("--seg", type=float, default=240.0)
ap.add_argument("--maxlag", type=float, default=3.0)
a = ap.parse_args()
rec = Path(a.rec)
mps = rec / f"mps_{a.who}_trimmed_vrs"
with open(mps / "eye_gaze/general_eye_gaze.csv") as f:
    next(f)
    t0 = int(f.readline().split(",")[0])
rows = csv.reader(open(mps / "slam/open_loop_trajectory.csv"))
head = next(rows)
ix = [head.index(f"angular_velocity_{c}_device") for c in "xyz"]
T, W = [], []
for k, r in enumerate(rows):
    if k % 10:          # 1 kHz -> 100 Hz
        continue
    T.append(int(r[0]))
    W.append([float(r[i]) for i in ix])
T = (np.array(T) - t0) / 1e6
w = np.linalg.norm(np.array(W), axis=1)

c = av.open(str(rec / f"mp4s/{a.who}_trimmed_sync.mp4"))
s = c.streams.video[0]
tb = s.time_base
dur = float(s.duration * tb)
fps = 30.0


def motion(t_start, t_end):
    c.seek(int(t_start / tb), stream=s, backward=True)
    ts, m, prev = [], [], None
    for f in c.decode(s):
        t = float(f.pts * tb)
        if t < t_start:
            continue
        if t > t_end:
            break
        g = f.to_ndarray(format="gray")[352:1056:4, 352:1056:4].astype(np.float32)
        g -= g.mean()
        if prev is not None:
            R = np.fft.fft2(g) * np.conj(np.fft.fft2(prev))
            r = np.abs(np.fft.ifft2(R / (np.abs(R) + 1e-6)))
            y, x = np.unravel_index(np.argmax(r), r.shape)
            y = y - r.shape[0] if y > r.shape[0] // 2 else y
            x = x - r.shape[1] if x > r.shape[1] // 2 else x
            ts.append(t)
            m.append(np.hypot(x, y))
        prev = g
    return np.array(ts), np.array(m)


out = []
starts = np.linspace(60, dur - a.seg - 60, a.segments)
for st in starts:
    tv, mv = motion(st, st + a.seg)
    mv = (mv - mv.mean()) / (mv.std() + 1e-9)
    lags = np.arange(-a.maxlag, a.maxlag + 1e-9, 1 / 100)
    best = []
    for L in lags:   # video = sensor + L  ->  sensor time = tv - L
        ws = np.interp(tv - L, T, w)
        ws = (ws - ws.mean()) / (ws.std() + 1e-9)
        best.append(float((ws * mv).mean()))
    best = np.array(best)
    k = int(best.argmax())
    out.append({"start": round(float(st), 1), "off": round(float(lags[k]), 3), "corr": round(float(best[k]), 3),
                "second": round(float(np.sort(best)[-30]), 3)})
    print(out[-1], flush=True)
print(json.dumps({"rec": rec.name, "who": a.who, "t0_us": t0, "segments": out}))
