"""Check generic sub-action scripts in labels/recipes/subactions/, one per recipe graph.

Each step of a recipe graph is broken into the visible movements a person makes to do it,
written from the recipe only (no recording), like the graphs themselves:
{
  "version": "0.1.0", "dish_id": "same as the graph", "source": "...",
  "fixtures": ["fridge", "stove", ...],
  "steps": {"s1": [{"verb": "open", "object": "fridge", "target": null,
                    "hands": "one", "look_at": "fridge", "cue": "fridge door swings open"}, ...]}
}
verb is from CoMind's verb set (plus a few), object and target are an ingredient or
equipment id from the graph or one of the listed fixtures, hands is one|two|none, look_at
is what the person's gaze is on, cue is a short visible description. Checks: every graph step
has 2 to 12 sub-actions, ids resolve, verbs in the set, no em dashes.

    python scripts/validate_subactions.py labels/recipes
"""
import argparse
import json
import sys
from pathlib import Path

VERBS = {"grab", "receive", "pass", "place", "open", "close", "add", "turn on", "turn off", "cut", "pour",
         "press", "move", "rotate", "scoop", "mix", "stir", "whisk", "peel", "grate", "crack", "spread", "wash",
         "dispose", "apply", "clean", "roll", "stretch", "flip", "wait", "reach", "look", "other"}
FIXTURES = {"fridge", "freezer", "stove", "oven", "sink", "tap", "cupboard", "drawer", "counter", "trash",
            "kettle", "microwave", "shelf", "dishwasher", "table", "plate rack", "partner"}
SA_KEYS = {"verb", "object", "target", "hands", "look_at", "cue"}


def check(graph, sub):
    errs = []
    if sub.get("dish_id") != graph["dish_id"]:
        errs.append("dish_id mismatch")
    fx = set(sub.get("fixtures", []))
    if fx - FIXTURES:
        errs.append(f"unknown fixtures {sorted(fx - FIXTURES)}")
    ids = {i["id"] for i in graph["ingredients"]} | {e["id"] for e in graph["equipment"]} | fx
    steps = {s["step_id"] for s in graph["steps"]}
    got = set(sub.get("steps", {}))
    if steps - got:
        errs.append(f"missing steps {sorted(steps - got)}")
    if got - steps:
        errs.append(f"unknown steps {sorted(got - steps)}")
    for sid, seq in sub.get("steps", {}).items():
        if not 2 <= len(seq) <= 12:
            errs.append(f"{sid}: {len(seq)} sub-actions")
        for k, a in enumerate(seq):
            w = f"{sid}[{k}]"
            if set(a) != SA_KEYS:
                errs.append(f"{w}: keys {sorted(set(a) ^ SA_KEYS)}")
                continue
            if a["verb"] not in VERBS:
                errs.append(f"{w}: verb {a['verb']!r}")
            for f in ("object", "target", "look_at"):
                if a[f] is not None and a[f] not in ids:
                    errs.append(f"{w}: {f} {a[f]!r} not in graph ids or fixtures")
            if a["object"] is None and a["verb"] not in {"wait", "look"}:
                errs.append(f"{w}: object is null")
            if a["hands"] not in {"one", "two", "none"}:
                errs.append(f"{w}: hands {a['hands']!r}")
            if not isinstance(a["cue"], str) or not a["cue"].strip():
                errs.append(f"{w}: empty cue")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recipes", help="labels/recipes, holding graphs/ and subactions/")
    root = Path(ap.parse_args().recipes)
    bad = n = 0
    for g in sorted((root / "graphs").glob("*.json")):
        p = root / "subactions" / g.name
        if not p.exists():
            print(f"{g.stem}: no sub-action file")
            bad += 1
            continue
        text = p.read_text(encoding="utf-8")
        errs = (["em dash"] if "\u2014" in text else []) + check(json.loads(g.read_text()), json.loads(text))
        n += sum(len(v) for v in json.loads(text).get("steps", {}).values())
        for e in errs:
            print(f"{g.stem}: {e}")
        bad += bool(errs)
    print(f"{bad} files with problems, {n} sub-actions")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
