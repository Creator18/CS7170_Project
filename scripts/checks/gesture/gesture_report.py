"""Gesture item set: blind vs zero-shot video accuracy by cue type, with paired tests. Prints counts only.

Reads runs/gesture/items.jsonl and the two blind_llm.py predictions.jsonl files. For each cue type (speech,
gesture, speech+gesture, none, all) and question (action, object, joint = both right): n, sessions, blind and
video accuracy, the frequency baseline (always the most common answer over all items), discordant counts,
exact McNemar p, and the exact session-level sign-flip p (as in scripts/test_plan_analysis.py).

    python3 -I gesture_report.py --items items.jsonl --blind blind/predictions.jsonl --video video_w32/predictions.jsonl \
        --tests paired_tests.py --out report.txt
"""
import argparse
import importlib.util
import json
from collections import Counter

CUES = ("speech", "gesture", "speech+gesture", "none", "all")
QS = ("action", "object", "joint")


def sign_flip(rows):
    d = Counter()
    for s, a, b in rows:
        d[s] += int(b) - int(a)
    dist = {0: 1}
    for x in d.values():
        nxt = Counter()
        for t, c in dist.items():
            nxt[t + x] += c
            nxt[t - x] += c
        dist = nxt
    obs = abs(sum(d.values()))
    return sum(c for t, c in dist.items() if abs(t) >= obs) / 2 ** len(d)


def main():
    ap = argparse.ArgumentParser()
    for k in ("items", "blind", "video", "tests", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("paired_tests", a.tests)
    pt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pt)
    items = {(i := json.loads(l))["item_id"]: i for l in open(a.items) if l.strip()}
    B, V = pt.load(a.blind), pt.load(a.video)
    freq = {q: Counter(i["answer"][q] for i in items.values()).most_common(1)[0][0] for q in ("action", "object")}
    out = [f"items {len(items)}; blind {len(B)}; video {len(V)}; both {len(set(B) & set(V))}",
           f"frequency baseline answers: action {freq['action']}, object (most common noun)", "",
           f"{'cue':<15} {'question':<7} {'n':>4} {'sess':>4} {'freq':>6} {'blind':>6} {'video':>6} {'v only':>6} {'b only':>6} "
           f"{'McNemar p':>9} {'sign-flip p':>11}"]
    for cue in CUES:
        ids = [i for i, it in items.items() if (cue == "all" or it["cue"] == cue) and i in B and i in V]
        if not ids:
            out.append(f"{cue:<15} (no items)")
            continue
        for q in QS:
            rows, fr = [], 0
            for i in ids:
                it = items[i]
                if q == "joint":
                    b = all(B[i][f]["correct"] for f in ("action", "object"))
                    v = all(V[i][f]["correct"] for f in ("action", "object"))
                    fr += all(it["answer"][f] == freq[f] for f in ("action", "object"))
                else:
                    b, v = B[i][q]["correct"], V[i][q]["correct"]
                    fr += it["answer"][q] == freq[q]
                rows.append((it["recording_id"], b, v))
            n = len(rows)
            vo = sum(1 for _, b, v in rows if v and not b)
            bo = sum(1 for _, b, v in rows if b and not v)
            out.append(f"{cue:<15} {q:<7} {n:>4} {len({r[0] for r in rows}):>4} {100 * fr / n:5.1f}% "
                       f"{100 * sum(r[1] for r in rows) / n:5.1f}% {100 * sum(r[2] for r in rows) / n:5.1f}% {vo:>6} {bo:>6} "
                       f"{pt.mcnemar_exact(vo, bo):>9.3g} {sign_flip(rows):>11.3g}")
    text = "\n".join(out)
    print(text)
    open(a.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
