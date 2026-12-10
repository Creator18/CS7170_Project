"""Score dense model-made sub-action labels against CoMind's human cued-action labels.

CoMind's cued actions (dataset_scoia_consolidated.json) give a verb and noun for an action that
begins at end_time. For each one, take the dense windows of each person that overlap
[end_time, end_time + span] and count a verb hit if any of them has the same verb (with a few
synonyms merged), and an object hit if the CoMind noun appears in the window's object text.
Both people are scored, so the numbers also show whose action CoMind labelled.

    python scripts/eval_dense_vs_comind.py --ann data/comind/v1/annotations --dense runs/dense/qwen8b
"""
import argparse
import collections
import json
from pathlib import Path

SAME = {"receive": "grab", "pass": "place", "stir": "mix", "whisk": "mix", "recieve": "grab", "move": "place"}


def norm(v):
    return SAME.get(v, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--span", type=float, default=2.0)
    a = ap.parse_args()
    sc = json.loads((Path(a.ann) / "dataset_scoia_consolidated.json").read_text())["data"]
    tot = collections.Counter()
    conf = collections.Counter()
    for p in sorted(Path(a.dense).glob("*_leader.jsonl")):
        rid = p.name[: -len("_leader.jsonl")]
        if rid not in sc:
            continue
        dense = {}
        for who in ("leader", "helper"):
            q = Path(a.dense) / f"{rid}_{who}.jsonl"
            dense[who] = [json.loads(l) for l in q.read_text().splitlines()] if q.exists() else []
        tmax = min(max((w["t1"] for w in d), default=0) for d in dense.values())
        for e in sc[rid].values():
            t = e["end_time"]
            if t + a.span > tmax or not e.get("verbs"):
                continue
            tot["events"] += 1
            for who, ws in dense.items():
                win = [w for w in ws if w["label"] and w["t1"] > t and w["t0"] < t + a.span]
                verbs = {norm(w["label"]["verb"]) for w in win}
                objs = " ".join(w["label"]["object"] for w in win)
                hv = any(norm(v) in verbs for v in e["verbs"])
                ho = any(n.lower() in objs for n in e.get("nouns", []))
                tot[f"{who} verb"] += hv
                tot[f"{who} object"] += ho
                tot[f"{who} both"] += hv and ho
                if who == "helper" and win:
                    conf[(norm(e["verbs"][0]), norm(win[0]["label"]["verb"]))] += 1
    n = tot["events"]
    print(f"{n} CoMind cued actions inside labelled time")
    for who in ("leader", "helper"):
        print(f"  {who:6}  verb {tot[f'{who} verb'] / max(n, 1):.1%}  object {tot[f'{who} object'] / max(n, 1):.1%}"
              f"  both {tot[f'{who} both'] / max(n, 1):.1%}")
    print("most common (CoMind verb, helper's first window verb):")
    for (x, y), c in conf.most_common(12):
        print(f"  {x:10} -> {y:10} {c}")


if __name__ == "__main__":
    main()
