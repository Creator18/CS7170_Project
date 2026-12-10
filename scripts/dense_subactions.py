"""Dense, model-made sub-action labels: what each person is doing every few seconds.

For each session and each person, the person's own head-mounted video is cut into windows
(default 2 s, 4 frames at 2 fps), and a vision-language model answers, for each window, in JSON:
verb (CoMind's verb set), object, recipe step, which hands are busy, and what they are looking at.
These are training targets only (never model inputs at test time), like every other label here.

    python -I scripts/dense_subactions.py --root comind/v1 --map session_dish.json --graphs labels/recipes/graphs \
        --sessions cdd2114f-... --out runs/dense/qwen8b --model Qwen/Qwen3-VL-8B-Instruct

Output: OUT/<session>_<who>.jsonl, one line per window {t0, t1, raw, label}, appended as it goes,
so a killed job resumes where it stopped.
"""
import argparse
import json
import re
import time
from pathlib import Path

VERBS = ["grab", "place", "pass", "receive", "open", "close", "add", "pour", "cut", "peel", "mix", "stir", "scoop",
         "wash", "turn on", "turn off", "press", "rotate", "move", "clean", "dispose", "reach", "walk", "wait",
         "look around", "other"]
LOOK = ["own hands", "partner", "stove", "counter or board", "sink", "fridge or cupboard", "recipe or phone", "other"]
HANDS = ["both busy", "one busy", "free"]


def prompt(role, dish, steps, win):
    lines = "\n".join(f"{i}. {s['text']}" for i, s in enumerate(steps, 1))
    return (f"These {len(win)} frames span {win[-1] - win[0] + 0.5:.0f} seconds from the head-mounted camera of the "
            f"{role} while two people cook {dish} together. The wearer's own hands, if visible, are at the bottom "
            f"of the frame.\n\nRecipe:\n{lines}\n\n"
            "Describe what the WEARER is doing in these seconds. Reply with only a JSON object with keys:\n"
            f'"verb": one of {json.dumps(VERBS)},\n'
            '"object": the main thing the wearer is handling or acting on, 1 to 3 words, or "none",\n'
            '"step": the number of the recipe step this belongs to, or 0 if none or unclear,\n'
            f'"hands": one of {json.dumps(HANDS)},\n'
            f'"looking_at": one of {json.dumps(LOOK)}.')


def parse(raw):
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    out = {"verb": d.get("verb") if d.get("verb") in VERBS else "other",
           "object": str(d.get("object", "none")).strip().lower()[:40],
           "step": d.get("step") if isinstance(d.get("step"), int) else 0,
           "hands": d.get("hands") if d.get("hands") in HANDS else None,
           "looking_at": d.get("looking_at") if d.get("looking_at") in LOOK else "other"}
    return out


def frames(path, fps, px):
    """Yield (t, PIL image) at `fps`, decoding the whole video once."""
    import av
    c = av.open(str(path))
    s = c.streams.video[0]
    s.thread_type = "AUTO"
    tb = s.time_base
    nxt = 0.0
    for f in c.decode(s):
        t = float(f.pts * tb)
        if t + 1e-6 >= nxt:
            yield nxt, f.to_image().resize((px, px))
            nxt += 1.0 / fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="CoMind v1 root with recordings/")
    ap.add_argument("--map", required=True, help="JSON {recording_id: dish_id}")
    ap.add_argument("--graphs", required=True)
    ap.add_argument("--sessions", required=True, help="comma-separated recording ids, or a file with one per line")
    ap.add_argument("--who", default="leader,helper")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--win", type=float, default=2.0)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--px", type=int, default=448)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=float, default=0, help="only the first N seconds (smoke test)")
    a = ap.parse_args()
    sess = Path(a.sessions).read_text().split() if Path(a.sessions).exists() else a.sessions.split(",")
    dish_of = json.loads(Path(a.map).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.video_utils import VideoMetadata
    proc = AutoProcessor.from_pretrained(a.model)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    print("gpu", torch.cuda.get_device_name(0), "| model", a.model, flush=True)
    per = int(round(a.win * a.fps))

    for rid in sess:
        g = json.loads((Path(a.graphs) / f"{dish_of[rid]}.json").read_text())
        for who in a.who.split(","):
            dest = out / f"{rid}_{who}.jsonl"
            done = set()
            if dest.exists():
                for l in dest.read_text().splitlines():
                    try:
                        done.add(round(json.loads(l)["t0"], 2))
                    except (json.JSONDecodeError, KeyError):
                        pass
            f = open(dest, "a", encoding="utf-8")
            t_start, n = time.time(), 0
            buf, wins = [], []

            def flush():
                nonlocal wins, n
                if not wins:
                    return
                texts, vids, metas = [], [], []
                for ts, ims in wins:
                    texts.append(proc.apply_chat_template(
                        [{"role": "user", "content": [{"type": "video"},
                                                      {"type": "text", "text": prompt(who, g["dish_name"], g["steps"], ts)}]}],
                        tokenize=False, add_generation_prompt=True))
                    vids.append(ims)
                    metas.append(VideoMetadata(total_num_frames=len(ims), fps=a.fps, width=a.px, height=a.px,
                                               frames_indices=list(range(len(ims)))))
                enc = proc(text=texts, videos=vids, video_metadata=metas, do_sample_frames=False,
                           size={"shortest_edge": 32 * 32, "longest_edge": per * a.px * a.px},
                           return_tensors="pt", padding=True).to("cuda")
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=80, do_sample=False)
                raws = proc.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                for (ts, _), raw in zip(wins, raws):
                    f.write(json.dumps({"t0": round(ts[0], 2), "t1": round(ts[0] + a.win, 2), "raw": raw,
                                        "label": parse(raw)}) + "\n")
                f.flush()
                n += len(wins)
                wins = []

            for t, im in frames(Path(a.root) / "recordings" / rid / f"mp4s/{who}_trimmed_sync.mp4", a.fps, a.px):
                if a.limit and t >= a.limit:
                    break
                buf.append((t, im))
                if len(buf) == per:
                    if round(buf[0][0], 2) not in done:
                        wins.append(([x[0] for x in buf], [x[1] for x in buf]))
                    buf = []
                    if len(wins) == a.batch:
                        flush()
                        if n % (a.batch * 20) == 0:
                            print(f"  {rid[:8]} {who} {n} windows, {n / (time.time() - t_start):.1f}/s", flush=True)
            flush()
            f.close()
            print(f"{rid[:8]} {who}: {n} new windows in {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
