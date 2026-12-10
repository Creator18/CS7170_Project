"""Build true/false items for "predict the leader's next instruction" (tf_v1) from the mc_v2 items.

Every mc_v2 item gives pairs of statements about the same moment, one true and one false:
  step, action, object  one pair per question the item has: the true statement uses the answer, the
                        false one a distractor drawn at random (seeded) from that question's options,
                        so it is exactly as hard as the multiple-choice distractors
  whole                 one pair per item over all the fields it has: the false statement swaps one
                        field, chosen at random, for one of its distractors
A model sees one statement at a time, so a false whole-instruction statement cannot be spotted by
comparing it with the others (the mc_v1 failure). Labels are balanced 50/50 by construction.

Metrics (scored elsewhere): accuracy with the threshold chosen on dev, pair accuracy (both
statements of a pair right; chance 25%), and AUROC.

    python3 -I scripts/build_tf_items.py --mc runs/mc_v2/items.jsonl --graphs labels/recipes/graphs \\
        --out runs/tf_v1/items.jsonl
"""
import argparse
import collections
import json
import random
from pathlib import Path

SEED = 7171
FIELDS = ["step", "action", "object"]
ACTION_TEXT = {
    "fetch_or_hand": "fetch something or hand it over", "wash": "wash something", "peel": "peel something",
    "cut": "cut, chop or slice something", "grate": "grate something", "open_or_crack": "open a package or crack an egg",
    "add": "add or put something into or onto the food", "mix": "mix, stir or knead",
    "heat_control": "adjust the stove, oven or heat", "transfer": "move food to a plate or pot, drain or serve",
    "wait_or_stop": "wait, stop or be careful", "taste_or_check": "taste or check something",
    "clean_or_tidy": "clean or tidy up", "cook": "cook, fry, boil or bake a food",
    "cover_or_uncover": "put on or take off a lid or cover", "other": "something else"}


def statement(kind, v, step_text):
    if kind == "step":
        return f'The leader\'s next instruction will be about this recipe step: "{step_text[v["step"]]}".'
    if kind == "action":
        return f"The leader will next ask the helper to {ACTION_TEXT[v['action']]}."
    if kind == "object":
        return f"The leader's next instruction will be about: {v['object']}."
    parts = []
    if "action" in v:
        parts.append(f"ask the helper to {ACTION_TEXT[v['action']]}")
    if "object" in v:
        parts.append(f"involving {v['object']}")
    s = "The leader will next " + (", ".join(parts) if parts else "give an instruction")
    if "step" in v:
        s += f', as part of the recipe step "{step_text[v["step"]]}"'
    return s + "."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", default="runs/mc_v2/items.jsonl")
    ap.add_argument("--graphs", default="labels/recipes/graphs")
    ap.add_argument("--out", default="runs/tf_v1/items.jsonl")
    a = ap.parse_args()
    rng = random.Random(SEED)
    items = [json.loads(l) for l in Path(a.mc).read_text().splitlines() if l.strip()]
    step_text = {}
    for p in Path(a.graphs).glob("*.json"):
        g = json.loads(p.read_text())
        step_text[g["dish_id"]] = {s["step_id"]: s["text"] for s in g["steps"]}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = collections.Counter()
    with out.open("w", encoding="utf-8") as f:
        for it in items:
            qs = it["questions"]
            have = [k for k in FIELDS if k in qs]
            if not have:
                continue
            truth = {k: qs[k]["options"][qs[k]["answer_index"]] for k in have}
            wrong = {k: [o for i, o in enumerate(qs[k]["options"]) if i != qs[k]["answer_index"]] for k in have}
            pairs = [(k, {k: truth[k]}, {k: rng.choice(wrong[k])}) for k in have]
            swap = rng.choice(have)
            pairs.append(("whole", dict(truth), {**truth, swap: rng.choice(wrong[swap])}))
            for kind, tv, fv in pairs:
                pid = f"{it['item_id']}_{kind}"
                for label, v in ((True, tv), (False, fv)):
                    rec = {"tf_id": f"{pid}_{'T' if label else 'F'}", "pair_id": pid, "item_id": it["item_id"],
                           "recording_id": it["recording_id"], "split": it["split"], "dish_id": it["dish_id"],
                           "cutoff_time": it["cutoff_time"], "kind": kind, "label": label, "value": v,
                           "swapped": swap if kind == "whole" and not label else None,
                           "statement": statement(kind, v, step_text[it["dish_id"]])}
                    f.write(json.dumps(rec) + "\n")
                    counts[it["split"], kind] += 1
    for (sp, kind), n in sorted(counts.items()):
        print(f"{sp:6s} {kind:7s} {n:5d} statements ({n // 2} pairs)")


if __name__ == "__main__":
    main()
