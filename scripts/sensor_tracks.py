"""Per-person sensor tracks on the video clock, from CoMind's Aria MPS outputs.

For each session and person, writes OUT/<session>_<who>.npz with, at `--hz` (default 2) on the
first-person video's clock:
  t                      video time (s)
  gaze_yaw, gaze_pitch   eye gaze direction in the central pupil frame (rad), NaN if missing
  gaze_depth             vergence depth (m)
  gaze_speed             angular gaze speed (rad/s), high = saccade, low = fixation
  hand_ok   (T,2)        left/right hand tracked with confidence > 0.5 (all False when the device
                         has no hand tracking in the release)
  wrist_uv  (T,2,2)      wrist position in the 1408x1408 video frame (px), NaN if not tracked
  wrist_in_view (T,2)    wrist projects inside the frame
  wrist_speed (T,2)      wrist speed in the device frame (m/s)
  head_ang_speed         head angular speed (rad/s), NaN when the device has no SLAM output
  head_lin_speed         head linear speed (m/s), NaN likewise
Clock: video_time = (tracking_timestamp_us - first_gaze_us) / 1e6 + offset, offset from
runs/clock_offsets.jsonl (scripts/clock_offset.py) or the median over devices when a device has
none. Calibration: the session's own RGB calibration, else another device's (approximate).

    python -I scripts/sensor_tracks.py --root comind/v1 --offsets runs/clock_offsets.jsonl --out runs/sensors
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from aria_geom import project_device_points, read_gaze, read_hands, rgb_calibration  # noqa: E402


def binned(t, x, grid, half):
    """Mean of x over samples within +-half of each grid time (x: (N,) or (N,k...)), NaN when none."""
    lo = np.searchsorted(t, grid - half)
    hi = np.searchsorted(t, grid + half)
    xs = np.nan_to_num(x, nan=0.0)
    ok = np.isfinite(x).astype(float)
    cs = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(xs, 0)])
    cn = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(ok, 0)])
    s, n = cs[hi] - cs[lo], cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def video_duration(path):
    import av
    c = av.open(str(path))
    s = c.streams.video[0]
    return float(s.duration * s.time_base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--offsets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hz", type=float, default=2.0)
    ap.add_argument("--sessions", default="", help="comma-separated ids (default: the train split)")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    offs = {}
    for l in open(a.offsets):
        d = json.loads(l)
        if d.get("segments"):
            good = [s["off"] for s in d["segments"] if s["corr"] > 0.5]
            if good:
                offs[(d["rec"], d["who"])] = float(np.median(good))
    default_off = float(np.median(list(offs.values())))
    print(f"clock offsets for {len(offs)} devices, median {default_off:+.3f} s used for the rest", flush=True)
    cals = sorted(root.glob("recordings/*/mps_*_trimmed_vrs/slam/online_calibration_first.jsonl"))
    fallback = rgb_calibration(open(cals[0]).readline())
    ids = a.sessions.split(",") if a.sessions else (root / "split/train.txt").read_text().split()
    log = []
    for rid in ids:
        for who in ("leader", "helper"):
            mps = root / "recordings" / rid / f"mps_{who}_trimmed_vrs"
            if not (mps / "eye_gaze/general_eye_gaze.csv").exists():
                log.append({"rec": rid, "who": who, "status": "no mps"})
                continue
            calp = mps / "slam/online_calibration_first.jsonl"
            cal = rgb_calibration(open(calp).readline()) if calp.exists() and calp.stat().st_size else fallback
            off = offs.get((rid, who), default_off)
            gts, yaw, pitch, depth = read_gaze(mps / "eye_gaze/general_eye_gaze.csv")
            t0 = gts[0]
            tg = (gts - t0) / 1e6 + off
            dur = video_duration(root / "recordings" / rid / f"mp4s/{who}_trimmed_sync.mp4")
            grid = np.arange(0, dur, 1 / a.hz)
            half = 0.5 / a.hz
            gs = np.full(len(tg), np.nan)
            dt = np.diff(tg)
            gs[1:] = np.hypot(np.diff(yaw), np.diff(pitch)) / np.where(dt > 0, dt, np.nan)
            rec = {"t": grid, "gaze_yaw": binned(tg, yaw, grid, half), "gaze_pitch": binned(tg, pitch, grid, half),
                   "gaze_depth": binned(tg, depth, grid, half), "gaze_speed": binned(tg, gs, grid, half)}
            hand_csv = mps / "hand_tracking/hand_tracking_results.csv"
            if hand_csv.exists():                 # some devices were released with eye gaze only
                hts, conf, L = read_hands(hand_csv)
                th = (hts - t0) / 1e6 + off
                ok = conf > 0.5
                W = L[:, :, 0].copy()             # wrist, device frame
                W[~ok] = np.nan
                uv = project_device_points(cal, W.reshape(-1, 3)).reshape(-1, 2, 2)
                inview = ((uv >= 0) & (uv < 1408)).all(-1) & np.isfinite(uv).all(-1)
                ws = np.full(W.shape[:2], np.nan)
                dth = np.diff(th)[:, None]
                ws[1:] = np.linalg.norm(np.diff(W, axis=0), axis=-1) / np.where(dth > 0, dth, np.nan)
                rec["hand_ok"] = binned(th, ok.astype(float), grid, half) > 0.5
                rec["wrist_uv"] = binned(th, uv, grid, half)
                rec["wrist_in_view"] = binned(th, inview.astype(float), grid, half) > 0.5
                rec["wrist_speed"] = binned(th, ws, grid, half)
            else:
                rec["hand_ok"] = rec["wrist_in_view"] = np.zeros((len(grid), 2), bool)
                rec["wrist_uv"] = np.full((len(grid), 2, 2), np.nan)
                rec["wrist_speed"] = np.full((len(grid), 2), np.nan)
            traj = mps / "slam/open_loop_trajectory.csv"
            if traj.exists():
                rows = csv.reader(open(traj))
                head = next(rows)
                iw = [head.index(f"angular_velocity_{c}_device") for c in "xyz"]
                iv = [head.index(f"device_linear_velocity_{c}_odometry") for c in "xyz"]
                T, A, V = [], [], []
                for k, r in enumerate(rows):
                    if k % 10 == 0:
                        T.append(int(r[0]))
                        A.append([float(r[i]) for i in iw])
                        V.append([float(r[i]) for i in iv])
                tt = (np.array(T) - t0) / 1e6 + off
                rec["head_ang_speed"] = binned(tt, np.linalg.norm(A, axis=1), grid, half)
                rec["head_lin_speed"] = binned(tt, np.linalg.norm(V, axis=1), grid, half)
            else:
                rec["head_ang_speed"] = rec["head_lin_speed"] = np.full(len(grid), np.nan)
            np.savez_compressed(out / f"{rid}_{who}.npz", **rec)
            log.append({"rec": rid, "who": who, "status": "ok", "offset": round(off, 3),
                        "offset_measured": (rid, who) in offs, "own_calibration": calp.exists() and calp.stat().st_size > 0,
                        "gaze_cover": round(float(np.isfinite(rec["gaze_yaw"]).mean()), 3),
                        "hand_cover": round(float(rec["hand_ok"].any(1).mean()), 3),
                        "hands": hand_csv.exists(), "head": traj.exists()})
            print(json.dumps(log[-1]), flush=True)
    (out / "summary.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))


if __name__ == "__main__":
    main()
