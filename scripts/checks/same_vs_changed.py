"""Compare two runs on mc_v2 items, split by whether the answer repeats the previous instruction's answer.

For each item and question (step, action, object), "same" means the item's answer equals the previous
instruction's answer for that field (items.jsonl 'previous', the session's last earlier instruction);
otherwise "changed". The first instruction of a session has no previous one and counts as changed
(also counted in 'no prev'). For "all three", an item is changed if any of its questions' answers
changed, and it is right only if every question it has is right. p-values use the exact McNemar test
from scripts/paired_tests.py. Read-only; prints a table and writes it to --out.

Predictions: any JSONL with one record per item and an "item_id". Each question is read from the record as
  {"step": {"correct": true, ...}}      correctness given (blind_llm.py), or
  {"step": {"pred": 2, "answer": 0}}    prediction and answer in the record (train_intent.py, option
                                         indices), compared with each other, or
  {"step": {"pred": "s9", ...}}         a prediction, compared with the item's answer, or
  {"step": "s9"}                         the prediction itself.
Predictions are compared with the answer's step_id, action or object. Split and grouping always come
from --items, never from the predictions. A run may be split over several files (e.g. pred_dev.jsonl
pred_test.jsonl); give them all after --a or --b. Questions missing from either run are left out and
counted.

    python3 -I same_vs_changed.py --items items.jsonl --a blind/predictions.jsonl --b video/predictions.jsonl \
        --tests paired_tests.py --out same_vs_changed.txt [--names blind,video] [--splits test,dev+test]
"""
import argparse
import importlib.util
import json

KEY = {"step": "step_id", "action": "action", "object": "object"}
FIELDS = tuple(KEY)


def load_run(paths):
    out = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                r = json.loads(line)
                if "item_id" not in r:
                    raise SystemExit(f"{p}:{n}: no item_id (keys: {sorted(r)})")
                if r["item_id"] in out:
                    raise SystemExit(f"{p}:{n}: item {r['item_id']} appears twice")
                out[r["item_id"]] = r
    return out


def right(rec, it, q):
    """True/False for one question, or None if the run has no answer for it."""
    v = rec.get(q)
    if v is None:
        return None
    if isinstance(v, dict):
        if "correct" in v:
            return bool(v["correct"])
        if "pred" in v and "answer" in v:  # train_intent.py: option indices
            return v["pred"] == v["answer"]
        if "pred" in v:
            v = v["pred"]
        else:
            raise SystemExit(f"item {it['item_id']} {q}: no 'correct' or 'pred' (keys: {sorted(v)})")
    return str(v) == str(it["answer"][KEY[q]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--a", nargs="+", required=True, help="run A predictions (one or more files)")
    ap.add_argument("--b", nargs="+", required=True, help="run B predictions (one or more files)")
    ap.add_argument("--tests", required=True, help="scripts/paired_tests.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", default="blind,video", help="column labels for A and B")
    ap.add_argument("--splits", default="test,dev+test",
                    help="comma list of split groups; join splits with + to pool them (e.g. test,dev,dev+test)")
    a = ap.parse_args()
    na, nb = a.names.split(",")
    spec = importlib.util.spec_from_file_location("paired_tests", a.tests)
    pt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pt)
    items = {json.loads(l)["item_id"]: json.loads(l) for l in open(a.items, encoding="utf-8")}
    A, B = load_run(a.a), load_run(a.b)
    unknown = (set(A) | set(B)) - set(items)
    if unknown:
        raise SystemExit(f"{len(unknown)} predicted items are not in --items, e.g. {sorted(unknown)[0]}")
    shared = sorted(set(A) & set(B))

    def group(it, q):
        if q == "all three":
            return "same" if all(group(it, f) == "same" for f in FIELDS if f in it["questions"]) else "changed"
        prev = it["previous"]
        return "same" if prev is not None and prev[KEY[q]] == it["answer"][KEY[q]] else "changed"

    def both(it, q):
        """(right in A, right in B), or None if either run lacks any question needed."""
        qs = [f for f in FIELDS if f in it["questions"]] if q == "all three" else [q]
        ra = [right(A[it["item_id"]], it, f) for f in qs]
        rb = [right(B[it["item_id"]], it, f) for f in qs]
        if None in ra or None in rb:
            return None
        return all(ra), all(rb)

    w = max(len(na), len(nb), 7)
    lines = [f"A = {na}: {' '.join(a.a)}", f"B = {nb}: {' '.join(a.b)}",
             f"items in A {len(A)}, in B {len(B)}, in both {len(shared)}", "",
             f"{'splits':10} {'question':10} {'group':8} {'n':>4} {'no prev':>7} {na:>{w}} {nb:>{w}} "
             f"{'only B':>6} {'only A':>6} {'p':>8} {'missing':>7}"]
    for name in a.splits.split(","):
        members = set(name.split("+"))
        for q in ("step", "action", "object", "all three"):
            for g in ("same", "changed"):
                n = noprev = ok_a = ok_b = ob = oa = missing = 0
                for i in shared:
                    it = items[i]
                    if it["split"] not in members or (q != "all three" and q not in it["questions"]):
                        continue
                    if group(it, q) != g:
                        continue
                    r = both(it, q)
                    if r is None:
                        missing += 1
                        continue
                    ca, cb = r
                    n += 1
                    noprev += it["previous"] is None
                    ok_a += ca
                    ok_b += cb
                    ob += cb and not ca
                    oa += ca and not cb
                if n or missing:
                    acc = (lambda k: f"{k / n:{w}.1%}") if n else (lambda k: f"{'-':>{w}}")
                    lines.append(f"{name:10} {q:10} {g:8} {n:4} {noprev:7} {acc(ok_a)} {acc(ok_b)} "
                                 f"{ob:6} {oa:6} {pt.fmt_p(pt.mcnemar_exact(ob, oa)):>8} {missing:7}")
    text = "\n".join(lines) + "\n"
    open(a.out, "w", encoding="utf-8").write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
