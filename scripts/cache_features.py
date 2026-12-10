"""Cache frozen image features for every session's head-mounted videos, in two stages.

decode (CPU, one job per video): decodes the first-person video once at `--hz` (default 2), on the
  same time grid as the sensor tracks, and stores per step
    the whole frame, and a square crop centred on each projected wrist (left, right),
  each resized to `--px` and JPEG-encoded, in FRAMES/<session>_<who>.npz:
    t (T,)  wrist_valid (T,2)  jpg (N,) uint8 bytes  off (T,3,2) int64 start/end into jpg, -1 if absent
encode (GPU): runs a frozen SigLIP2 image encoder over those JPEGs and writes OUT/<session>_<who>.npz:
    t            (T,)          video time (s)
    full         (T,D)  fp16   pooled embedding of the full frame
    wrist        (T,2,D) fp16  pooled embedding of the left/right wrist crop, zeros when not valid
    wrist_valid  (T,2)  bool   wrist tracked and inside the frame
Items are cut from these arrays at training time, so any window length can be used later.

    python -I scripts/cache_features.py decode --root comind/v1 --sensors runs/sensors \
        --frames runs/feats/frames --rid <session> --who leader
    python -I scripts/cache_features.py encode --frames runs/feats/frames --out runs/feats/siglip2
"""
import argparse
import io
import time
from pathlib import Path

import numpy as np


def crop(im, uv, side):
    """Square crop of `side` px (in the 1408 frame) centred at uv, shifted to stay inside the image."""
    W = im.width
    s = side * W / 1408
    x = min(max(uv[0] * W / 1408 - s / 2, 0), W - s)
    y = min(max(uv[1] * W / 1408 - s / 2, 0), W - s)
    return im.crop((int(x), int(y), int(x + s), int(y + s)))


def decode(a):
    import av
    from PIL import Image
    dest = Path(a.frames) / f"{a.rid}_{a.who}.npz"
    if dest.exists() and not a.limit:
        print("skip", dest.name, flush=True)
        return
    vid = Path(a.root) / "recordings" / a.rid / f"mp4s/{a.who}_trimmed_sync.mp4"
    S = np.load(Path(a.sensors) / f"{a.rid}_{a.who}.npz")
    t = S["t"]
    if a.limit:
        t = t[t < a.limit]
    T = len(t)
    uv = S["wrist_uv"][:T]
    valid = S["wrist_in_view"][:T] & np.isfinite(uv).all(-1)
    off = np.full((T, 3, 2), -1, np.int64)
    chunks, pos = [], 0

    def put(im, i, k):
        nonlocal pos
        b = io.BytesIO()
        im.resize((a.px, a.px), Image.BICUBIC).save(b, "JPEG", quality=a.quality)
        b = b.getvalue()
        chunks.append(np.frombuffer(b, np.uint8))
        off[i, k] = (pos, pos + len(b))
        pos += len(b)

    t0 = time.time()
    c = av.open(str(vid))
    s = c.streams.video[0]
    s.thread_type = "AUTO"
    i = 0
    for f in c.decode(s):
        ft = float(f.pts * s.time_base)
        if i < T and ft >= t[i]:
            im = f.to_image()
            while i < T and ft >= t[i]:
                put(im, i, 2)
                for h in (0, 1):
                    if valid[i, h]:
                        put(crop(im, uv[i, h], a.crop), i, h)
                i += 1
        if i == T:
            break
    c.close()
    if i < T:
        print(f"warning: video ended at step {i} of {T}", flush=True)
        valid[i:] = False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, t=t, wrist_valid=valid, off=off, jpg=np.concatenate(chunks) if chunks else np.zeros(0, np.uint8))
    tmp.rename(dest)
    dt = time.time() - t0
    print(f"{a.rid} {a.who}: {T} steps, {int(valid.sum())} wrist crops, {pos / 1e6:.0f} MB, {dt:.0f} s", flush=True)


def encode(a):
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model, dtype=torch.float16).vision_model.cuda().eval()
    print("gpu", torch.cuda.get_device_name(0), "| model", a.model, flush=True)

    class DS(torch.utils.data.Dataset):
        def __init__(self, jpg, refs):
            self.jpg, self.refs = jpg, refs

        def __len__(self):
            return len(self.refs)

        def __getitem__(self, j):
            s, e = self.refs[j][2:]
            im = Image.open(io.BytesIO(self.jpg[s:e].tobytes())).convert("RGB")
            return proc(images=im, return_tensors="pt")["pixel_values"][0]

    files = sorted(Path(a.frames).glob("*.npz"))[a.shard::a.nshard]
    print(f"shard {a.shard}/{a.nshard}: {len(files)} videos", flush=True)
    for fp in files:
        dest = out / fp.name
        if dest.exists():
            continue
        t0 = time.time()
        F = np.load(fp)
        t, valid, off, jpg = F["t"], F["wrist_valid"], F["off"], F["jpg"]
        refs = [(i, k, *off[i, k]) for i in range(len(t)) for k in range(3) if off[i, k, 0] >= 0]
        dl = torch.utils.data.DataLoader(DS(jpg, refs), batch_size=a.batch, num_workers=a.workers)
        embs = []
        with torch.no_grad():
            for x in dl:
                embs.append(model(pixel_values=x.cuda().half()).pooler_output.float().cpu().numpy())
        E = np.concatenate(embs).astype(np.float16)
        full = np.zeros((len(t), E.shape[1]), np.float16)
        wrist = np.zeros((len(t), 2, E.shape[1]), np.float16)
        for (i, k, _, _), v in zip(refs, E):
            if k == 2:
                full[i] = v
            else:
                wrist[i, k] = v
        np.savez(dest, t=t, full=full, wrist=wrist, wrist_valid=valid)
        print(f"{fp.stem}: {len(refs)} images, {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decode")
    d.add_argument("--root", required=True)
    d.add_argument("--sensors", required=True)
    d.add_argument("--frames", required=True)
    d.add_argument("--rid", required=True)
    d.add_argument("--who", required=True, choices=["leader", "helper"])
    d.add_argument("--crop", type=int, default=400, help="wrist crop side in 1408-frame pixels")
    d.add_argument("--px", type=int, default=384, help="stored image side (SigLIP2 input size)")
    d.add_argument("--quality", type=int, default=90)
    d.add_argument("--limit", type=float, default=0, help="only the first N seconds (smoke test)")
    e = sub.add_parser("encode")
    e.add_argument("--frames", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--model", default="google/siglip2-so400m-patch14-384")
    e.add_argument("--batch", type=int, default=128)
    e.add_argument("--workers", type=int, default=8)
    e.add_argument("--shard", type=int, default=0, help="this job's index, for splitting the videos across jobs")
    e.add_argument("--nshard", type=int, default=1)
    a = ap.parse_args()
    decode(a) if a.cmd == "decode" else encode(a)


if __name__ == "__main__":
    main()
