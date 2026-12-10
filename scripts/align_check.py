"""Draw MPS hand landmarks on video frames at a few time offsets, to check the clock mapping by eye.

    python -I scripts/align_check.py --rec RECDIR --who leader --cal CAL.jsonl --out DIR [--offsets -0.5,0,0.5]
"""
import argparse
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from aria_geom import project_device_points, read_gaze, read_hands, rgb_calibration  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rec", required=True)
ap.add_argument("--who", default="leader")
ap.add_argument("--cal", required=True, help="file whose first line is the session's online_calibration.jsonl first line")
ap.add_argument("--out", required=True)
ap.add_argument("--offsets", default="-0.5,0,0.5")
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--upright", type=int, default=1)
a = ap.parse_args()
rec, out = Path(a.rec), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
mps = rec / f"mps_{a.who}_trimmed_vrs"
cal = rgb_calibration(open(a.cal).readline())
gts, *_ = read_gaze(mps / "eye_gaze/general_eye_gaze.csv")
t0 = gts[0]
ts, conf, L = read_hands(mps / "hand_tracking/hand_tracking_results.csv")
both = np.where((conf > 0.9).all(1))[0]
rng = np.random.default_rng(0)
# pick moments where the hands move fast, so a clock error shows as a visible miss
speed = np.zeros(len(ts))
speed[1:] = np.nan_to_num(np.linalg.norm(L[1:, :, 0] - L[:-1, :, 0], axis=-1).max(1))
cand = both[(speed[both] > np.quantile(speed[both], 0.8))]
# keep moments where at least one wrist projects well inside the frame, so the hand is visible
wuv = project_device_points(cal, L[cand][:, :, 0].reshape(-1, 3), upright=bool(a.upright)).reshape(-1, 2, 2)
cand = cand[(np.nan_to_num(wuv, nan=-1) > 300).all(-1).any(1) & (np.nan_to_num(wuv, nan=9999) < 1100).all(-1).any(1)]
pick = np.sort(rng.choice(cand, a.n, replace=False))
c = av.open(str(rec / f"mp4s/{a.who}_trimmed_sync.mp4"))
s = c.streams.video[0]
tb = s.time_base
offs = [float(x) for x in a.offsets.split(",")]
for i in pick:
    tv = (ts[i] - t0) / 1e6
    uv = project_device_points(cal, L[i].reshape(-1, 3), upright=bool(a.upright)).reshape(2, 22, 2)
    tiles = []
    for o in offs:
        want = tv + o  # frame shown if video_time = sensor_time + o
        c.seek(int(max(0, want - 1) / tb), stream=s, backward=True)
        img = None
        for f in c.decode(s):
            if float(f.pts * tb) >= want:
                img = f.to_image()
                break
        d = ImageDraw.Draw(img)
        for h, col in ((0, (0, 255, 0)), (1, (255, 0, 255))):
            for j, (x, y) in enumerate(uv[h]):
                if np.isfinite(x):
                    r = 14 if j == 0 else 6
                    d.ellipse([x - r, y - r, x + r, y + r], outline=col, width=3)
        d.text((10, 10), f"offset {o:+.2f}s", fill=(255, 255, 0))
        tiles.append(img.resize((560, 560)))
    W = Image.new("RGB", (560 * len(tiles), 560))
    for k, t in enumerate(tiles):
        W.paste(t, (560 * k, 0))
    W.save(out / f"{a.who}_{tv:07.1f}.jpg", quality=80)
    print(f"t={tv:.2f}s speed={speed[i]:.3f}")
