"""Small, dependency-free Aria geometry: RGB camera projection and MPS readers.

The CoMind first-person videos (*_trimmed_sync.mp4) are the Aria RGB stream at 1408x1408.
MPS outputs (eye gaze, hand tracking) are on the device clock in microseconds. The video's
first frame is the start of the trimmed recording, and a device whose recording is shorter
than its partner's is padded with frozen frames at the END of its video, so
video_time = (tracking_timestamp_us - t0_us) / 1e6 + offset, with t0 the first MPS timestamp
and offset checked with scripts/align_check.py.
"""
import csv
import json
import numpy as np


def quat_to_R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rgb_calibration(online_calibration_first_line):
    d = json.loads(online_calibration_first_line)
    c = next(c for c in d["CameraCalibrations"] if c["Label"] == "camera-rgb")
    assert c["Projection"]["Name"] == "FisheyeRadTanThinPrism", c["Projection"]["Name"]
    q = c["T_Device_Camera"]["UnitQuaternion"]
    R = quat_to_R(q[0], *q[1])
    t = np.array(c["T_Device_Camera"]["Translation"])
    return {"params": np.array(c["Projection"]["Params"]), "R": R, "t": t}


def project_device_points(cal, P, size=1408, upright=True):
    """Device-frame points (N,3) -> pixel (N,2) in the video frame, NaN when behind the camera."""
    P = np.atleast_2d(P)
    Pc = (P - cal["t"]) @ cal["R"]          # R^T (p - t), row vectors
    f, cx, cy = cal["params"][:3]
    k = cal["params"][3:9]
    p0, p1 = cal["params"][9:11]
    s = cal["params"][11:15]
    z = Pc[:, 2]
    a, b = Pc[:, 0] / z, Pc[:, 1] / z
    r = np.sqrt(a * a + b * b)
    th = np.arctan(r)
    th2 = th * th
    thd = th * (1 + th2 * (k[0] + th2 * (k[1] + th2 * (k[2] + th2 * (k[3] + th2 * (k[4] + th2 * k[5]))))))
    sc = np.where(r > 1e-9, thd / np.maximum(r, 1e-12), 1.0)
    u, v = a * sc, b * sc
    r2 = u * u + v * v
    r4 = r2 * r2
    du = p0 * (r2 + 2 * u * u) + 2 * p1 * u * v + s[0] * r2 + s[1] * r4
    dv = p1 * (r2 + 2 * v * v) + 2 * p0 * u * v + s[2] * r2 + s[3] * r4
    x = f * (u + du) + cx
    y = f * (v + dv) + cy
    out = np.stack([x, y], 1)
    out[z <= 0] = np.nan
    if upright:                               # raw Aria RGB is rotated 90 degrees; videos are shown upright
        out = np.stack([size - 1 - out[:, 1], out[:, 0]], 1)
    return out


def read_hands(path):
    """-> ts_us (N,), conf (N,2) left/right, points (N,2,22,3) device frame (index 0 the wrist pose,
    1..21 the landmarks), NaN when not tracked."""
    rows = csv.reader(open(path))
    head = next(rows)
    ix = {h: i for i, h in enumerate(head)}
    data = np.array([[float(x) for x in r] for r in rows])
    ts = data[:, 0].astype(np.int64)
    conf = np.stack([data[:, ix["left_tracking_confidence"]], data[:, ix["right_tracking_confidence"]]], 1)
    L = np.full((len(ts), 2, 22, 3), np.nan)
    for h, side in enumerate(("left", "right")):
        for c, ax in enumerate("xyz"):
            L[:, h, 0, c] = data[:, ix[f"t{ax}_{side}_device_wrist"]]
            for j in range(21):
                L[:, h, j + 1, c] = data[:, ix[f"t{ax}_{side}_landmark_{j}_device"]]
        L[conf[:, h] <= 0, h] = np.nan
    return ts, conf, L


def read_gaze(path):
    """-> ts_us (N,), yaw (N,) mean of the two eyes, pitch (N,), depth_m (N,), all CPF frame."""
    rows = csv.reader(open(path))
    head = next(rows)
    ix = {h: i for i, h in enumerate(head)}
    data = np.array([[float(r[ix[k]]) for k in ("tracking_timestamp_us", "left_yaw_rads_cpf", "right_yaw_rads_cpf",
                                                "pitch_rads_cpf", "depth_m")] for r in rows])
    return data[:, 0].astype(np.int64), (data[:, 1] + data[:, 2]) / 2, data[:, 3], data[:, 4]
