"""Cue-type split for any two runs: accuracy by the CoMind cue type of each item's instruction, same vs changed.

Cue linking is cue_split.py's (the thought led to a CoMind-derived action, or triggers a CoMind event; the cue
type is that action's or event's cue_channels). Grouping is same_vs_changed.py's, per question ("all three" is
changed if any answer changed). Predictions are read with same_vs_changed.py, so any format it accepts works.
Exact McNemar p from paired_tests.py. Read-only; prints coverage and the table, writes it to --out.

    python3 -I cue_split_runs.py --repo REPO --items items.jsonl --a A.jsonl --b B.jsonl --names main,no_video \
        --splits dev --cues speech,speech+gesture --tests paired_tests.py --svc same_vs_changed.py --out FILE
"""
import argparse
import collections
import importlib.util
import json
from pathlib import Path


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    for k in ("repo", "items", "tests", "svc", "cue-split", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--names", default="A,B")
    ap.add_argument("--splits", default="dev")
    ap.add_argument("--cues", default="speech,speech+gesture")
    a = ap.parse_args()
    na, nb = a.names.split(",")
    pt, svc, cs = load_module("pt", a.tests), load_module("svc", a.svc), load_module("cs", a.cue_split)
    items = {json.loads(l)["item_id"]: json.loads(l) for l in open(a.items, encoding="utf-8")}
    A, B = svc.load_run(a.a), svc.load_run(a.b)
    shared = set(A) & set(B)

    cue = {}
    for p in (Path(a.repo) / "labels/thoughts").glob("*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        acts = {x["action_id"]: x for x in d["actions"]}
        by_thought = collections.defaultdict(set)
        for t in d["thoughts"]:
            for aid in t.get("led_to_action_ids") or []:
                if aid in acts and acts[aid].get("comind_ref"):
                    by_thought[t["thought_id"]].add(cs.cue_name((acts[aid].get("influence") or {}).get("cue_channels")))
        for e in d["coordination_events"]:
            tid = e["trigger"].get("thought_id")
            if tid:
                by_thought[tid].add(cs.cue_name(e.get("cue_channels")))
        for tid, s in by_thought.items():
            cue[(d["recording_id"], tid)] = s.pop() if len(s) == 1 else "mixed"

    splits = set(a.splits.split("+"))
    sel = [it for i, it in items.items() if i in shared and it["split"] in splits]
    for it in sel:
        it["_cue"] = cue.get((it["recording_id"], it["thought_id"]), "not linked")
    cov = collections.Counter(it["_cue"] for it in sel)
    lines = [f"A = {na}: {' '.join(a.a)}", f"B = {nb}: {' '.join(a.b)}",
             f"{a.splits} items in both runs: {len(sel)}; cue types: " + ", ".join(f"{c} {n}" for c, n in cov.most_common()),
             "", f"{'cue':15} {'question':10} {'group':8} {'n':>4} {na:>9} {nb:>9} {'only B':>6} {'only A':>6} {'p':>8} {'missing':>7}"]
    fields = tuple(svc.KEY)

    def group(it, q):
        if q == "all three":
            return "same" if all(group(it, f) == "same" for f in fields if f in it["questions"]) else "changed"
        prev = it["previous"]
        return "same" if prev is not None and prev[svc.KEY[q]] == it["answer"][svc.KEY[q]] else "changed"

    for c in a.cues.split(","):
        for q in ("step", "action", "object", "all three"):
            for g in ("same", "changed"):
                n = ok_a = ok_b = ob = oa = missing = 0
                for it in sel:
                    if it["_cue"] != c or (q != "all three" and q not in it["questions"]) or group(it, q) != g:
                        continue
                    qs = [f for f in fields if f in it["questions"]] if q == "all three" else [q]
                    ra = [svc.right(A[it["item_id"]], it, f) for f in qs]
                    rb = [svc.right(B[it["item_id"]], it, f) for f in qs]
                    if None in ra or None in rb:
                        missing += 1
                        continue
                    ca, cb = all(ra), all(rb)
                    n += 1
                    ok_a += ca
                    ok_b += cb
                    ob += cb and not ca
                    oa += ca and not cb
                if n or missing:
                    pa = f"{ok_a / n:9.1%}" if n else f"{'-':>9}"
                    pb = f"{ok_b / n:9.1%}" if n else f"{'-':>9}"
                    lines.append(f"{c:15} {q:10} {g:8} {n:4} {pa} {pb} {ob:6} {oa:6} "
                                 f"{pt.fmt_p(pt.mcnemar_exact(ob, oa)):>8} {missing:7}")
    text = "\n".join(lines) + "\n"
    Path(a.out).write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
