"""same_vs_changed.py for the train items, with the 12 unreliable-speaker sessions (make_split.py's
NOT_TESTABLE) reported apart from the other 25 train sessions. Train only; dev+test are never read.

Grouping per question as in same_vs_changed.py: "same" = the answer equals the previous instruction's
answer for that field; first instruction of a session counts as changed; "all three" is changed if any
answer changed. Exact McNemar p from scripts/paired_tests.py. Read-only; writes the table to --out.

    python3 -I same_vs_changed_train.py --items items.jsonl --a blind_train/predictions.jsonl \
        --b video_w32_train/predictions.jsonl --tests paired_tests.py --make-split make_split.py --out FILE
"""
import argparse
import ast
import importlib.util
import json
from pathlib import Path

KEY = {"step": "step_id", "action": "action", "object": "object"}


def not_testable(path):
    """Read NOT_TESTABLE from make_split.py without running it."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "NOT_TESTABLE" for t in node.targets):
            return set(ast.literal_eval(node.value))
    raise SystemExit("NOT_TESTABLE not found")


def main():
    ap = argparse.ArgumentParser()
    for k in ("items", "a", "b", "tests", "make-split", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("paired_tests", a.tests)
    pt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pt)
    bad = not_testable(a.make_split)
    items = {}
    for l in open(a.items, encoding="utf-8"):
        it = json.loads(l)
        if it["split"] == "train":
            items[it["item_id"]] = it
    A, B = pt.load(a.a), pt.load(a.b)
    if any(r["split"] != "train" for r in list(A.values()) + list(B.values())):
        raise SystemExit("predictions contain non-train items")
    shared = sorted(set(A) & set(B) & set(items))
    sessions = {"unreliable": {it["recording_id"] for it in items.values() if it["recording_id"][:8] in bad},
                "reliable": {it["recording_id"] for it in items.values() if it["recording_id"][:8] not in bad}}

    def group(it, q):
        if q == "all three":
            return "same" if all(group(it, f) == "same" for f in KEY if f in it["questions"]) else "changed"
        prev = it["previous"]
        return "same" if prev is not None and prev[KEY[q]] == it["answer"][KEY[q]] else "changed"

    lines = [f"train items only. matched {len(shared)} of {len(items)}; sessions: reliable {len(sessions['reliable'])}, "
             f"unreliable {len(sessions['unreliable'])} ({', '.join(sorted(s[:8] for s in sessions['unreliable']))})", "",
             f"{'speakers':11} {'question':10} {'group':8} {'n':>4} {'no prev':>7} {'blind':>7} {'video':>7} "
             f"{'only vid':>8} {'only bl':>7} {'p':>8}"]
    for name in ("reliable", "unreliable", "all"):
        members = sessions["reliable"] | sessions["unreliable"] if name == "all" else sessions[name]
        for q in ("step", "action", "object", "all three"):
            for g in ("all", "same", "changed"):
                n = noprev = ok_a = ok_b = ob = oa = 0
                for i in shared:
                    it = items[i]
                    if it["recording_id"] not in members or (q != "all three" and q not in it["questions"]):
                        continue
                    if g != "all" and group(it, q) != g:
                        continue
                    ca, cb = pt.correct(A[i]), pt.correct(B[i])
                    n += 1
                    noprev += it["previous"] is None
                    ok_a += ca[q]
                    ok_b += cb[q]
                    ob += cb[q] and not ca[q]
                    oa += ca[q] and not cb[q]
                if n:
                    lines.append(f"{name:11} {q:10} {g:8} {n:4} {noprev:7} {ok_a / n:7.1%} {ok_b / n:7.1%} "
                                 f"{ob:8} {oa:7} {pt.fmt_p(pt.mcnemar_exact(ob, oa)):>8}")
    text = "\n".join(lines) + "\n"
    Path(a.out).write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
