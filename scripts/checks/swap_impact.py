"""What would change if CoMind's left were the helper and right the leader? Read-only, counts only.

In scripts/comind_to_labels.py the side mapping (SIDE_TO_PERSON) is used for handovers only. Cued
actions are hard-coded as leader cue -> helper action, and transcripts and videos are chosen by
CoMind's own leader_/helper_ file names. So a swap changes, mechanically:

  seed and thought files  every handover event's actor and partner, its trigger person, and its
                          'pass' action's person_id and influence partner; persons[].comind_side
  thought links           how merge() attached a thought linked to a handover: to the pass action's
                          intention_thought_id (sender's own intention) or to its trigger thought_id
                          (partner's wish). Under a swap the sender flips, so the role flips or lapses
  split balance           make_split.py counts helper actions, so its per-part totals move
                          (the split itself stays fixed; it is never regenerated)

and, indirectly (the thoughts were written by a model that was shown each handover as
"<actor> passes <noun> to <partner>"), any thought linked to a handover may have had its speaker or
wording steered by the wrong direction. Items built on such thoughts are counted as "at risk".
Nothing in build_mc_items.py, extract_frames.py or blind_llm.py reads a side, so no item's answer,
cutoff or frames change mechanically.

    python3 -I swap_impact.py --project /path/to/CS7170_Project [--items runs/mc_v2/items.jsonl]
"""
import argparse
import collections
import json
from pathlib import Path

OTHER = {"leader": "helper", "helper": "leader"}
OWN = {"own_intention", "joint_intention"}


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def link_role(sender, owner, kind):
    """The role merge() in speech_to_thoughts.py gives a thought linked to a pass action."""
    if sender == owner:
        return "intention" if kind in OWN else "none"
    return "trigger"     # sender != owner, so the receiver (the influence partner) is the owner


def wish_consistent(sender, owner, kind):
    """A wish linked to a handover reads sensibly when the partner is the one passing."""
    return kind != "wish_for_partner" or sender != owner


def helper_stats(doc, swap):
    """make_split.py's per-session counts, with the handover pass actions optionally swapped."""
    leader_links = {a for t in doc["thoughts"] if t["person_id"] == "leader" for a in (t.get("led_to_action_ids") or [])}
    s = collections.Counter()
    for a in doc["actions"]:
        person = a["person_id"]
        if swap and a.get("comind_ref", {}).get("file") == "handover":
            person = OTHER[person]
        if person != "helper":
            continue
        ch = set((a.get("influence") or {}).get("cue_channels") or [])
        s["helper_actions"] += 1
        s["speech_only"] += ch == {"speech"}
        s["gesture"] += "gesture" in ch
        s["linked"] += a["action_id"] in leader_links
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, help="CS7170_Project checkout with labels/ and runs/ present")
    ap.add_argument("--items", default="runs/mc_v2/items.jsonl")
    a = ap.parse_args()
    root = Path(a.project)
    sp = load(root / "splits/thoughts_v1.json")
    part = {r: k for k in ("train", "dev", "test") for r in sp[k]}

    by = collections.defaultdict(collections.Counter)      # (split) -> counts
    trans = collections.defaultdict(collections.Counter)   # split -> (role before, role after)
    split_bal = {k: collections.Counter() for k in ("train", "dev", "test")}
    split_bal_sw = {k: collections.Counter() for k in ("train", "dev", "test")}
    risky_thoughts = {}                                    # (rid, thought_id) -> True
    seed_dir, th_dir = root / "labels/seed", root / "labels/thoughts"
    for p in sorted(th_dir.glob("*.json")):
        doc = load(p)
        rid = doc["recording_id"]
        k = part.get(rid, "none")
        by[k]["sessions"] += 1
        actions = {x["action_id"]: x for x in doc["actions"]}
        ho = [e for e in doc["coordination_events"] if e["type"] == "handover"]
        by[k]["handover_events_flip"] += len(ho)
        by[k]["pass_actions_flip_person"] += sum(1 for x in actions.values() if x.get("comind_ref", {}).get("file") == "handover")
        by[k]["handover_triggers_flip_person"] += sum(1 for e in ho if e["trigger"].get("person_id") in OTHER)
        by[k]["handover_receiver_initiated"] += sum(1 for e in ho if "receiver initiated" in e["trigger"]["description"])
        for t in doc["thoughts"]:
            linked = [actions[x] for x in t.get("led_to_action_ids") or []
                      if x in actions and actions[x].get("comind_ref", {}).get("file") == "handover"]
            if not linked:
                continue
            by[k]["thoughts_linked_to_handover"] += 1
            by[k][f"  of which {t['person_id']} {t['kind']}"] += 1
            for act in linked:
                s0 = act["person_id"]
                r0, r1 = link_role(s0, t["person_id"], t["kind"]), link_role(OTHER[s0], t["person_id"], t["kind"])
                trans[k][(r0, r1)] += 1
                if t["kind"] == "wish_for_partner":
                    by[k]["wish_links_sensible_now"] += wish_consistent(s0, t["person_id"], t["kind"])
                    by[k]["wish_links_sensible_if_swapped"] += wish_consistent(OTHER[s0], t["person_id"], t["kind"])
            risky_thoughts[(rid, t["thought_id"])] = True
        if k in split_bal:
            split_bal[k] += helper_stats(doc, False)
            split_bal_sw[k] += helper_stats(doc, True)
    n_seed = len(list(seed_dir.glob("*.json")))

    items_path = root / a.items
    item_rows = collections.defaultdict(collections.Counter)
    if items_path.exists():
        for line in items_path.open(encoding="utf-8"):
            it = json.loads(line)
            c = item_rows[it["split"]]
            c["items"] += 1
            c["answer_or_frames_change"] += 0
            if risky_thoughts.get((it["recording_id"], it["thought_id"])):
                c["at_risk_thought_linked_to_handover"] += 1
                c[f"  at risk with step question"] += "step" in it["questions"]

    print(f"seed files: {n_seed} (all would be regenerated); thought files: {sum(by[k]['sessions'] for k in by)}")
    keys = sorted({x for c in by.values() for x in c}, key=lambda s: (s.startswith("  "), s))
    print(f"\n{'':44} " + " ".join(f"{k:>7}" for k in ("train", "dev", "test", "none")))
    for key in keys:
        print(f"{key:44} " + " ".join(f"{by[k][key]:7}" for k in ("train", "dev", "test", "none")))
    print("\nlink role of handover-linked thoughts, before -> after a swap:")
    for k in ("train", "dev", "test"):
        print(f"  {k}: " + ", ".join(f"{r0}->{r1} {n}" for (r0, r1), n in sorted(trans[k].items())))
    print("\nmake_split balance (helper actions etc.), now -> swapped:")
    for k in ("train", "dev", "test"):
        print(f"  {k}: " + ", ".join(f"{m} {split_bal[k][m]}->{split_bal_sw[k][m]}"
                                     for m in ("helper_actions", "speech_only", "gesture", "linked")))
    if item_rows:
        print(f"\nmc_v2 items ({items_path.relative_to(root)}):")
        for k in ("train", "dev", "test"):
            c = item_rows[k]
            print(f"  {k}: {c['items']} items, answer/cutoff/frames change in {c['answer_or_frames_change']}, "
                  f"at risk {c['at_risk_thought_linked_to_handover']} "
                  f"(with a step question {c['  at risk with step question']})")
    else:
        print(f"\n{items_path} not found: item counts skipped")


if __name__ == "__main__":
    main()
