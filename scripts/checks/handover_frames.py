"""Pick clear CoMind handovers and save one 2x2 image per handover for checking left = leader by eye.

Layout of every image (fixed, so it is not printed on the image):
    top row     leader_trimmed_sync.mp4   at t - 1 s | at t
    bottom row  helper_trimmed_sync.mp4   at t - 1 s | at t
where t is the handover's end_time (CoMind's segment ends at the handover). The caption carries only
session, handover id and delivering_flow. picks.json records the times and the rule used.

"Clear" handover: not null, skip not set, flow ltr/rtl, 1 to 8 s long, and no other handover within
10 s of it. Two per session: the most isolated one, then the most isolated one at least 60 s away.

Needs ffmpeg on PATH (module load FFmpeg/7.1.1) and Pillow. Reads only; writes only under --out.

    python3 -I handover_frames.py --comind /scratch/.../comind/v1 --out ~/cs7170_checks/handover_frames \
        --sessions cdd2114f,806c599c,...
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W = 480  # each panel is W x W


def isolation(h, others):
    gaps = [abs(h["start_time"] - o["start_time"]) for o in others if o is not h]
    return min(gaps) if gaps else 1e9


def pick(hs):
    ok = [(k, h) for k, h in hs.items() if h and not h.get("skip") and h.get("delivering_flow") in ("ltr", "rtl")
          and 1.0 <= h["end_time"] - h["start_time"] <= 8.0]
    every = [h for h in hs.values() if h]
    strict = [(k, h) for k, h in ok if isolation(h, every) >= 10.0]
    if len(strict) < 2:  # fallback: any valid handover with a known flow, most isolated first (marked in picks.json)
        strict = [(k, h) for k, h in hs.items() if h and h.get("delivering_flow") in ("ltr", "rtl")]
        for _, h in strict:
            h["_fallback"] = True
    ok = strict
    ok.sort(key=lambda kh: -isolation(kh[1], every))
    out = ok[:1]
    for k, h in ok[1:]:
        if out and abs(h["end_time"] - out[0][1]["end_time"]) >= 60.0:
            out.append((k, h))
            break
    return out


def frame(video, t, tmp):
    p = Path(tmp) / f"f_{abs(hash((video, t)))}.jpg"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "1", "-ss", f"{max(t, 0):.3f}", "-i", video, "-frames:v", "1",
                    "-q:v", "3", str(p)], check=True)
    return Image.open(p).convert("RGB").resize((W, W))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comind", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sessions", required=True)
    a = ap.parse_args()
    root, out = Path(a.comind), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    H = json.loads((root / "annotations" / "dataset_handover_consolidated.json").read_text())["data"]
    font = ImageFont.load_default()
    picks = []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        for short in a.sessions.split(","):
            rid = next(r for r in H if r.startswith(short))
            vids = {v: str(root / "recordings" / rid / "mp4s" / f"{v}_trimmed_sync.mp4") for v in ("leader", "helper")}
            chosen = pick(H[rid])
            if len(chosen) < 2:
                print(f"{short}: only {len(chosen)} clear handovers")
            for key, h in chosen:
                t = h["end_time"]
                img = Image.new("RGB", (2 * W, 2 * W + 28), "white")
                for r, v in enumerate(("leader", "helper")):
                    for c, tt in enumerate((t - 1.0, t)):
                        img.paste(frame(vids[v], tt, tmp), (c * W, 28 + r * W))
                ImageDraw.Draw(img).text((8, 8), f"session {short}   handover {key}   flow {h['delivering_flow']}",
                                         fill="black", font=font)
                name = f"{short}_h{key}.jpg"
                img.save(out / name, quality=90)
                picks.append({"image": name, "session": short, "handover": key, "flow": h["delivering_flow"],
                              "t": round(t, 3), "t_minus_1": round(t - 1.0, 3),
                              "duration": round(h["end_time"] - h["start_time"], 3),
                              "fallback_pick": bool(h.get("_fallback")), "skip": bool(h.get("skip"))})
                print(f"{name} written")
    old = out / "picks.json"
    if old.exists():  # keep earlier picks from other sessions
        keep = [p for p in json.loads(old.read_text())["picks"] if p["session"] not in a.sessions.split(",")]
        picks = keep + picks
    (out / "picks.json").write_text(json.dumps({"layout": "top row leader video, bottom row helper video; "
                                                "left column t-1 s, right column t = handover end_time",
                                                "picks": picks}, indent=1))
    print(f"{len(picks)} images in {out}")


if __name__ == "__main__":
    main()
