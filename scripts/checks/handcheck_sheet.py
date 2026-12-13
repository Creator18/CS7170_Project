"""Build a hand-check sheet for 50 mc_v2 test items: 25 whose step is the same as the previous
instruction's and 25 where it changed (only items with a step question), drawn with a fixed seed.

For each item the sheet shows the transcript lines from both microphones in [cutoff - 20 s,
cutoff + 10 s] (the instruction's own lines marked >>), the model-made thought, and the model-made
answers (step with its recipe text, action, object, match type). Reviewers mark each answer
correct / wrong / unclear. The same/changed group is NOT on the sheet, so reviewers are not primed;
it is in key.csv. Writes only under --out and prints counts only, never transcript text.

    python3 -I handcheck_sheet.py --repo REPO --comind COMIND --out ~/cs7170_checks/handcheck
"""
import argparse
import csv
import json
import random
from pathlib import Path

SEED, PER_GROUP, BEFORE, AFTER = 7170, 25, 20.0, 10.0


def mmss(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--comind", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    repo, comind, out = Path(a.repo), Path(a.comind), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    items = [json.loads(l) for l in open(repo / "runs/mc_v2/items.jsonl", encoding="utf-8")]
    pool = {"same": [], "changed": []}
    for it in items:
        if it["split"] != "test" or "step" not in it["questions"]:
            continue
        prev = it["previous"]
        g = "same" if prev is not None and prev["step_id"] == it["answer"]["step_id"] else "changed"
        pool[g].append(it)
    rng = random.Random(SEED)
    chosen = []
    for g in ("same", "changed"):
        pick = sorted(pool[g], key=lambda it: it["item_id"])
        rng.shuffle(pick)
        chosen += [(g, it) for it in pick[:PER_GROUP]]
    rng.shuffle(chosen)  # interleave groups so reviewers cannot infer them from order

    graphs = {}
    md = ["# Hand-check sheet: mc_v2 test labels", "",
          f"{len(chosen)} test items, seed {SEED}. Transcript window: {BEFORE:.0f} s before to {AFTER:.0f} s after the "
          "instruction starts, both microphones. Lines marked >> are the instruction itself. Speakers on each "
          "line are WhisperX labels, not reliable.", "",
          "For each answer, mark correct, wrong or unclear in the CSV (reviewer_1_*, reviewer_2_*). "
          "Judge against what the leader actually asked, not against the recipe.", ""]
    rows = []
    for k, (g, it) in enumerate(chosen, 1):
        rid = it["recording_id"]
        th = {t["thought_id"]: t for t in json.loads((repo / "labels/thoughts" / f"{rid}.json").read_text(encoding="utf-8"))["thoughts"]}
        t = th[it["thought_id"]]
        own = {(u["mic"], round(u["start_time"], 2)) for u in t["source"].get("utterances", [])}
        if it["dish_id"] not in graphs:
            graphs[it["dish_id"]] = {s["step_id"]: s for s in json.loads(
                (repo / "labels/recipes/graphs" / f"{it['dish_id']}.json").read_text(encoding="utf-8"))["steps"]}
        steps = graphs[it["dish_id"]]
        c = it["cutoff_time"]
        lines = []
        for mic in ("leader", "helper"):
            segs = json.loads((comind / "recordings" / rid / "transcripts" / f"{mic}_trimmed_sync_transcript.json")
                              .read_text(encoding="utf-8"))["segments"]
            for s in segs:
                text = (s.get("text") or "").strip()
                if text and s["end"] > c - BEFORE and s["start"] < c + AFTER:
                    mark = ">>" if (mic, round(s["start"], 2)) in own else "  "
                    lines.append((s["start"], f"{mark} [{mmss(s['start'])}] {mic} mic ({s.get('speaker') or '?'}): {text}"))
        lines.sort()
        ans = it["answer"]
        step_txt = steps[ans["step_id"]]["text"] if ans["step_id"] else ""
        rows.append({"n": k, "item_id": it["item_id"], "session": rid[:8], "dish": it["dish_name"],
                     "instruction_at": mmss(c), "transcript": "\n".join(l for _, l in lines),
                     "model_thought": t["text"], "step": f"{ans['step_id']}: {step_txt}", "match": it["match"],
                     "action": ans["action"], "object": ans["object"] or "",
                     "label_confidence": it["label_confidence"], "action_confidence": it["action_confidence"],
                     "reviewer_1_step": "", "reviewer_1_action": "", "reviewer_1_object": "",
                     "reviewer_2_step": "", "reviewer_2_action": "", "reviewer_2_object": "", "notes": ""})
        md += [f"## {k}. {it['item_id']} ({it['dish_name']}, at {mmss(c)})", "", "```"] + [l for _, l in lines] + ["```", "",
               f"- **model thought:** {t['text']}", f"- **step:** {ans['step_id']}: {step_txt} (match: {it['match']})",
               f"- **action:** {ans['action']}", f"- **object:** {ans['object'] or '(none)'}", ""]
    with open(out / "sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "sheet.md").write_text("\n".join(md), encoding="utf-8")
    with open(out / "key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["n", "item_id", "group"])
        for k, (g, it) in enumerate(chosen, 1):
            w.writerow([k, it["item_id"], g])
    print(f"pool: same {len(pool['same'])}, changed {len(pool['changed'])}; chosen {len(chosen)} "
          f"(same {sum(g == 'same' for g, _ in chosen)}, changed {sum(g == 'changed' for g, _ in chosen)}); "
          f"sessions {len({it['recording_id'] for _, it in chosen})}; "
          f"items with no marked instruction line {sum(1 for r in rows if '>>' not in r['transcript'])}")
    print(f"wrote {out / 'sheet.csv'}, {out / 'sheet.md'}, {out / 'key.csv'}")


if __name__ == "__main__":
    main()
