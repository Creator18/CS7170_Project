"""Build the gesture item set: one item per CoMind cued event (dataset_scoia_consolidated.json), any cue type.

Each item asks blind_llm.py's two existing questions about the helper's annotated action:
  action  the CoMind verb mapped to blind_llm.py's action classes (VERB_CLASS below, from the class
          definitions in scripts/instruction_map.py), 5 distinct classes: the answer, the 3 classes most
          frequent over all cued events, then 1 random class
  object  the CoMind noun, 5 distinct nouns: the answer, 2 nouns of other cued events in the same session,
          1 ingredient or equipment name from the dish graph, 1 noun from any cued event
Jointly correct = both right (verb and noun). The window ends at the cue's completion (CoMind start_time,
"just after the cue is complete"); the helper's action starts at end_time. cutoff_time = start_time, so
extract_frames.py must run with --gap 0. split = the session's split in runs/mc_v2 (train, dev, test), or
"none" for sessions without mc_v2 items. No transcript or description text is copied. Prints counts only.

    python3 -I build_gesture_items.py --root $CS7170_ROOT --out runs/gesture/items.jsonl
"""
import argparse
import collections
import json
import random
import re
from pathlib import Path

SEED = 7170
ACTIONS = ["fetch_or_hand", "wash", "peel", "cut", "grate", "open_or_crack", "add", "mix", "heat_control",
           "transfer", "wait_or_stop", "taste_or_check", "clean_or_tidy", "cook", "cover_or_uncover", "other"]
CUE = {"A": "speech", "G": "gesture", "AG": "speech+gesture", "O": "none"}
VERB_CLASS = {
    "grab": "fetch_or_hand", "receive": "fetch_or_hand", "recieve": "fetch_or_hand", "pass": "fetch_or_hand",
    "reach": "fetch_or_hand", "open": "open_or_crack", "add": "add", "pour": "add", "apply": "add",
    "place": "transfer", "move": "transfer", "scoop": "transfer", "turn on": "heat_control",
    "turn off": "heat_control", "press": "heat_control", "rotate": "heat_control", "cut": "cut", "peel": "peel",
    "mix": "mix", "whisk": "mix", "roll": "other", "stretch": "other", "clean": "clean_or_tidy",
    "dispose": "clean_or_tidy", "close": "cover_or_uncover", "wait": "wait_or_stop", "step_aside": "wait_or_stop",
    "look": "taste_or_check", "other": "other"}


def norm(s):
    s = re.sub(r"^(the|a|an|some|more)\s+", "", (s or "").strip().lower().replace("_", " "))
    return re.sub(r"\s+", " ", s)


def take(rng, pool, k, exclude):
    pool = [p for p in dict.fromkeys(pool) if p not in exclude]
    rng.shuffle(pool)
    return pool[:k]


def question(rng, answer, tiers, field):
    chosen, src = [answer], ["answer"]
    for name, cands, k in tiers:
        for c in take(rng, cands, k, set(chosen)):
            chosen.append(c)
            src.append(name)
    for name, cands, _ in tiers:
        if len(chosen) >= 5:
            break
        for c in take(rng, cands, 5 - len(chosen), set(chosen)):
            chosen.append(c)
            src.append(name + "_fill")
    if len(chosen) < 5:
        return None
    order = list(range(5))
    rng.shuffle(order)
    return {"field": field, "options": [chosen[i] for i in order], "sources": [src[i] for i in order],
            "answer_index": order.index(0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    D = json.loads((root / "comind/v1/annotations/dataset_scoia_consolidated.json").read_text())["data"]
    dish_of = json.loads((root / "labels/recipes/session_dish.json").read_text())
    graphs = {}
    for p in sorted((root / "labels/recipes/graphs").glob("*.json")):
        g = json.loads(p.read_text())
        graphs[g["dish_id"]] = g
    split_of = {}
    for l in open(root / "runs/mc_v2/items.jsonl", encoding="utf-8"):
        it = json.loads(l)
        split_of[it["recording_id"]] = it["split"]
    ev = []
    for rid in sorted(D):
        for key in sorted(D[rid], key=lambda k: (D[rid][k] or {}).get("start_time", 0) if isinstance(D[rid][k], dict) else 0):
            e = D[rid][key]
            if isinstance(e, dict):
                ev.append((rid, key, e))
    unmapped = collections.Counter(e["verbs"][0] for _, _, e in ev if e["verbs"][0] not in VERB_CLASS)
    if unmapped:
        raise SystemExit(f"unmapped verbs: {dict(unmapped)}")
    freq = [c for c, _ in collections.Counter(VERB_CLASS[e["verbs"][0]] for _, _, e in ev).most_common()]
    all_nouns = sorted({norm(e["nouns"][0]) for _, _, e in ev})
    sess_nouns = collections.defaultdict(list)
    for rid, _, e in ev:
        sess_nouns[rid].append(norm(e["nouns"][0]))
    rng = random.Random(SEED)
    n_out, skipped = 0, collections.Counter()
    stats = collections.Counter()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for k, (rid, key, e) in enumerate(ev):
            dish = dish_of.get(rid)
            dish = dish if isinstance(dish, str) else (dish or {}).get("dish_id")
            if dish not in graphs:
                skipped["no dish graph"] += 1
                continue
            g = graphs[dish]
            verb, noun = e["verbs"][0], norm(e["nouns"][0])
            cls = VERB_CLASS[verb]
            gobj = [norm(x["name"]) for x in g.get("ingredients", []) + g.get("equipment", [])]
            qa = question(rng, cls, [("frequent", freq[:4], 3), ("random", ACTIONS, 1)], "action")
            qo = question(rng, noun, [("same_session", sess_nouns[rid], 2), ("dish_graph", gobj, 1),
                                      ("any_event", all_nouns, 1)], "object")
            if qa is None or qo is None:
                skipped["fewer than 5 options"] += 1
                continue
            t_cue, t_act = float(e["start_time"]), float(e["end_time"])
            item = {"item_id": f"{rid[:8]}_g{k:04d}", "recording_id": rid, "split": split_of.get(rid, "none"),
                    "dish_id": dish, "dish_name": g["dish_name"], "cutoff_time": round(t_cue, 3),
                    "cue": CUE[e["annot_type"]], "comind_key": key, "comind_verb": verb, "comind_noun": noun,
                    "action_start": round(t_act, 3), "cue_to_action_s": round(t_act - t_cue, 3),
                    "answer": {"action": cls, "object": noun}, "questions": {"action": qa, "object": qo}}
            f.write(json.dumps(item) + "\n")
            n_out += 1
            stats[(item["split"], item["cue"])] += 1
    print(f"cued events {len(ev)}; items {n_out}; skipped {dict(skipped)}")
    for s in ("train", "dev", "test", "none"):
        print(f"  {s:<5} " + ", ".join(f"{c} {stats[(s, c)]}" for c in CUE.values()))
    print("  action classes:", dict(collections.Counter(VERB_CLASS[e['verbs'][0]] for _, _, e in ev).most_common()))


if __name__ == "__main__":
    main()
