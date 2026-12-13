"""Link each mc_v2 item's instruction to a CoMind cue type, then split blind vs video by it.

An item's instruction is a leader thought (labels/thoughts). It is linked to CoMind when the thought
led to a CoMind-derived action (led_to_action_ids) or is named as the trigger thought of a CoMind
event. The cue type is that action's or event's cue_channels: speech, gesture, speech+gesture,
none (implicit) or unknown. Thoughts linked to several CoMind actions with different cue types are
'mixed'. Prints coverage per split, then (always computed; read it only if coverage is high)
accuracy by cue type for same and changed items (step grouping, as in same_vs_changed.py), with
exact McNemar p-values. Read-only.

    python3 -I cue_split.py --repo REPO --tests paired_tests.py --out cue_split.txt
"""
import argparse
import collections
import importlib.util
import json
from pathlib import Path

KEY = {"step": "step_id", "action": "action", "object": "object"}


def cue_name(ch):
    s = set(ch or [])
    if s == {"speech"}:
        return "speech"
    if s == {"gesture"}:
        return "gesture"
    if s == {"speech", "gesture"}:
        return "speech+gesture"
    if s == {"none"}:
        return "none"
    return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--tests", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    repo = Path(a.repo)
    spec = importlib.util.spec_from_file_location("paired_tests", a.tests)
    pt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pt)
    run = repo / "runs/mc_v2"
    items = [json.loads(l) for l in open(run / "items.jsonl", encoding="utf-8")]
    A, B = pt.load(run / "blind/predictions.jsonl"), pt.load(run / "video_w32/predictions.jsonl")

    cue = {}
    for p in (repo / "labels/thoughts").glob("*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        acts = {x["action_id"]: x for x in d["actions"]}
        by_thought = collections.defaultdict(set)
        for t in d["thoughts"]:
            for aid in t.get("led_to_action_ids") or []:
                if aid in acts and acts[aid].get("comind_ref"):
                    by_thought[t["thought_id"]].add(cue_name((acts[aid].get("influence") or {}).get("cue_channels")))
        for e in d["coordination_events"]:
            tid = e["trigger"].get("thought_id")
            if tid:
                by_thought[tid].add(cue_name(e.get("cue_channels")))
        for tid, s in by_thought.items():
            cue[(d["recording_id"], tid)] = s.pop() if len(s) == 1 else "mixed"

    out = []
    cov = collections.defaultdict(collections.Counter)
    for it in items:
        c = cue.get((it["recording_id"], it["thought_id"]), "not linked")
        it["_cue"] = c
        cov[it["split"]][c] += 1
    cats = ["speech", "gesture", "speech+gesture", "none", "unknown", "mixed", "not linked"]
    out.append("coverage (items whose instruction links to a CoMind cue)")
    out.append(f"{'split':6} {'n':>4} {'linked':>7} " + " ".join(f"{c:>14}" for c in cats))
    for s in ("train", "dev", "test"):
        n = sum(cov[s].values())
        linked = n - cov[s]["not linked"]
        out.append(f"{s:6} {n:4} {linked:4} ({linked / n:.0%}) " + " ".join(f"{cov[s][c]:14}" for c in cats))

    def group(it):
        prev = it["previous"]
        return "same" if prev is not None and it["answer"]["step_id"] is not None and prev["step_id"] == it["answer"]["step_id"] else "changed"

    out.append("\naccuracy by cue type (group = step same as previous instruction or not)")
    out.append(f"{'splits':9} {'cue':15} {'group':8} {'question':10} {'n':>4} {'blind':>7} {'video':>7} {'only vid':>8} {'only bl':>7} {'p':>8}")
    for name, members in (("test", {"test"}), ("dev+test", {"dev", "test"})):
        for c in cats:
            for g in ("same", "changed"):
                for q in ("step", "action", "object", "all three"):
                    n = ok_a = ok_b = ob = oa = 0
                    for it in items:
                        i = it["item_id"]
                        if it["split"] not in members or it["_cue"] != c or group(it) != g or i not in A or i not in B:
                            continue
                        if q != "all three" and q not in it["questions"]:
                            continue
                        ca, cb = pt.correct(A[i]), pt.correct(B[i])
                        n += 1
                        ok_a += ca[q]
                        ok_b += cb[q]
                        ob += cb[q] and not ca[q]
                        oa += ca[q] and not cb[q]
                    if n:
                        out.append(f"{name:9} {c:15} {g:8} {q:10} {n:4} {ok_a / n:7.1%} {ok_b / n:7.1%} {ob:8} {oa:7} "
                                   f"{pt.fmt_p(pt.mcnemar_exact(ob, oa)):>8}")
    text = "\n".join(out) + "\n"
    Path(a.out).write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
