"""Blind vs video accuracy, split by whether the answer repeats the previous instruction's answer.

For each mc_v2 item and question (step, action, object), "same" means the item's answer equals the
previous instruction's answer for that field (items.jsonl 'previous', the session's last earlier
instruction); otherwise "changed". The first instruction of a session has no previous one and
counts as changed (reported separately as 'no previous'). For "all three", an item is changed if
any of its questions' answers changed. p-values use the exact McNemar test from
scripts/paired_tests.py. Read-only; prints a table and writes it to --out.

    python3 -I same_vs_changed.py --items items.jsonl --a blind/predictions.jsonl --b video/predictions.jsonl \
        --tests paired_tests.py --out same_vs_changed.txt
"""
import argparse
import importlib.util
import json

KEY = {"step": "step_id", "action": "action", "object": "object"}


def main():
    ap = argparse.ArgumentParser()
    for k in ("items", "a", "b", "tests", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("paired_tests", a.tests)
    pt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pt)
    items = {json.loads(l)["item_id"]: json.loads(l) for l in open(a.items, encoding="utf-8")}
    A, B = pt.load(a.a), pt.load(a.b)
    shared = sorted(set(A) & set(B))

    def group(it, q):
        prev = it["previous"]
        if q == "all three":
            gs = [group(it, f) for f in KEY if f in it["questions"]]
            return "same" if all(g == "same" for g in gs) else "changed"
        if prev is None:
            return "changed"
        return "same" if prev[KEY[q]] == it["answer"][KEY[q]] else "changed"

    lines = [f"{'splits':10} {'question':10} {'group':8} {'n':>4} {'no prev':>7} {'blind':>7} {'video':>7} "
             f"{'only vid':>8} {'only bl':>7} {'p':>8}"]
    for name, members in (("test", {"test"}), ("dev+test", {"dev", "test"})):
        for q in ("step", "action", "object", "all three"):
            for g in ("same", "changed"):
                n = noprev = ok_a = ok_b = ob = oa = 0
                for i in shared:
                    it = items[i]
                    if it["split"] not in members or (q != "all three" and q not in it["questions"]):
                        continue
                    if group(it, q) != g:
                        continue
                    ca, cb = pt.correct(A[i]), pt.correct(B[i])
                    n += 1
                    noprev += it["previous"] is None
                    ok_a += ca[q]
                    ok_b += cb[q]
                    ob += cb[q] and not ca[q]
                    oa += ca[q] and not cb[q]
                if n:
                    lines.append(f"{name:10} {q:10} {g:8} {n:4} {noprev:7} {ok_a / n:7.1%} {ok_b / n:7.1%} "
                                 f"{ob:8} {oa:7} {pt.fmt_p(pt.mcnemar_exact(ob, oa)):>8}")
    text = "\n".join(lines) + "\n"
    open(a.out, "w", encoding="utf-8").write(text)
    print(text, end="")
    print(f"matched items: {len(shared)}; items file: {len(items)}")


if __name__ == "__main__":
    main()
