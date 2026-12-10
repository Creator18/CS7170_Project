"""Build a single-file web app for auditing the model-made labels by hand, split between two people.

Sections (each task is one card):
  instructions  every dev and test leader instruction plus a seeded sample of train ones: is it an
                instruction to the helper, is the paraphrase faithful, and are the step, action and
                object labels right (labels/recipes/instruction_map, labels/thoughts)
  dishes        the dish identified for each session, with the evidence (labels/recipes/dishes.json)
  recipes       each generic recipe graph: steps, order, prerequisites, ingredients (labels/recipes/graphs)
  thoughts      a seeded sample of the other speech-to-thought labels: kind, person, faithful paraphrase
  subactions    one seeded recipe step per dish with its generic sub-action script

Split: sessions are dealt to the two people so their workloads match; recipes and sub-action scripts
follow the session that uses the dish. `--overlap` sessions go to both, so agreement can be measured.
Transcript context comes from the CoMind transcripts. The output embeds transcript text, so it is a
private file: keep it out of the public repo (runs/ is git-ignored).

The page saves each person's answers in the browser (localStorage) as they go, exports CSV and JSON,
and imports JSON to continue on another machine.

    python3 -I scripts/make_audit_app.py --comind ../../../data/comind/v1 --out runs/audit/audit.html
"""
import argparse
import collections
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USERS = ["Angshuman Basu", "Zilu Zhou"]
ACTIONS = ["fetch_or_hand", "wash", "peel", "cut", "grate", "open_or_crack", "add", "mix", "heat_control",
           "transfer", "wait_or_stop", "taste_or_check", "clean_or_tidy", "cook", "cover_or_uncover", "other"]


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def transcript(comind, rid):
    """[(start, end, who, text)] from both mics, sorted."""
    out = []
    for who in ("leader", "helper"):
        p = Path(comind) / "recordings" / rid / "transcripts" / f"{who}_trimmed_sync_transcript.json"
        if p.exists():
            for s in load(p)["segments"]:
                t = s["text"].strip()
                if t:
                    out.append((round(s["start"], 1), round(s["end"], 1), who, t))
    return sorted(out)


def context(lines, t0, t1, before=40, after=12):
    return [{"t": a, "who": w, "text": x, "hit": not (b < t0 - 0.5 or a > t1 + 0.5)}
            for a, b, w, x in lines if b >= t0 - before and a <= t1 + after]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comind", required=True, help="CoMind v1 root (for transcripts)")
    ap.add_argument("--out", default="runs/audit/audit.html")
    ap.add_argument("--train-sample", type=int, default=85, help="train instructions to add to all dev and test")
    ap.add_argument("--thought-sample", type=int, default=80)
    ap.add_argument("--overlap", type=int, default=2, help="sessions given to both people")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    split = load(ROOT / "splits/thoughts_v1.json")
    split_of = {rid: s for s in ("train", "dev", "test") for rid in split[s]}
    dishes = {d["recording_id"]: d for d in load(ROOT / "labels/recipes/dishes.json")["sessions"]}
    graphs = {p.stem: load(p) for p in sorted((ROOT / "labels/recipes/graphs").glob("*.json"))}
    subs = {p.stem: load(p) for p in sorted((ROOT / "labels/recipes/subactions").glob("*.json"))}
    imaps = {p.stem: load(p) for p in sorted((ROOT / "labels/recipes/instruction_map").glob("*.json"))}
    thoughts = {p.stem: load(p) for p in sorted((ROOT / "labels/thoughts").glob("*.json"))}

    def names(g):
        return {i["id"]: i["name"] for i in g.get("ingredients", [])} | {e["id"]: e["name"] for e in g.get("equipment", [])}

    tasks = []
    lines_cache = {}

    def lines(rid):
        if rid not in lines_cache:
            lines_cache[rid] = transcript(a.comind, rid)
        return lines_cache[rid]

    # instructions: all dev/test, sample of train
    train_pool = []
    for rid, m in imaps.items():
        th = {t["thought_id"]: t for t in thoughts[rid]["thoughts"]} if rid in thoughts else {}
        dish = m["dish_id"]
        g = graphs.get(dish)
        nm = names(g) if g else {}
        for x in m["mappings"]:
            t = th.get(x["thought_id"], {})
            utts = (t.get("source") or {}).get("utterances") or []
            t0 = min([u["start_time"] for u in utts] or [x["time"]])
            t1 = max([u["end_time"] for u in utts] or [x["time"]])
            task = {"id": f"ins:{rid[:8]}:{x['thought_id']}", "section": "instructions", "rid": rid,
                    "split": split_of.get(rid, "?"), "dish": dish, "time": round(t0, 1),
                    "thought": t.get("text", ""), "speech": " / ".join(u["text"] for u in utts),
                    "label": {"step": x["step_id"], "match": x["match"], "off_graph": x["off_graph"],
                              "action": x["action"],
                              "object": nm.get(x["object_id"], x["object_text"]) if x.get("object_id") else x["object_text"],
                              "note": x.get("note", "")},
                    "context": context(lines(rid), t0, t1)}
            if task["split"] in ("dev", "test"):
                tasks.append(task)
            else:
                train_pool.append(task)
    rng.shuffle(train_pool)
    tasks += train_pool[:a.train_sample]

    # other thoughts: sample
    pool = []
    for rid, d in thoughts.items():
        for t in d["thoughts"]:
            if t["kind"] == "wish_for_partner" and t["person_id"] == "leader":
                continue
            utts = (t.get("source") or {}).get("utterances") or []
            if not utts:
                continue
            pool.append((rid, t, utts))
    rng.shuffle(pool)
    for rid, t, utts in pool[:a.thought_sample]:
        t0, t1 = min(u["start_time"] for u in utts), max(u["end_time"] for u in utts)
        tasks.append({"id": f"tho:{rid[:8]}:{t['thought_id']}", "section": "thoughts", "rid": rid,
                      "split": split_of.get(rid, "?"), "dish": dishes.get(rid, {}).get("dish_id"), "time": round(t0, 1),
                      "label": {"person": t["person_id"], "kind": t["kind"], "text": t["text"],
                                "about": t.get("about_person")},
                      "speech": " / ".join(u["text"] for u in utts), "context": context(lines(rid), t0, t1)})

    # dishes
    for rid, d in sorted(dishes.items()):
        tasks.append({"id": f"dis:{rid[:8]}", "section": "dishes", "rid": rid, "split": split_of.get(rid, "?"),
                      "dish": d.get("dish_id"), "time": 0,
                      "label": {"dish_name": d["dish_name"], "components": d.get("components", []),
                                "confidence": d.get("confidence"), "notes": d.get("notes", "")},
                      "evidence": [{"t": e.get("t"), "who": e.get("mic"), "text": e.get("quote", "")}
                                   for e in d.get("evidence", [])]})

    # recipes and sub-actions, per dish
    for dish, g in graphs.items():
        nm = names(g)
        tasks.append({"id": f"rec:{dish}", "section": "recipes", "dish": dish, "time": 0,
                      "label": {"dish_name": g["dish_name"], "components": g.get("components", []),
                                "steps": [{"id": s["step_id"], "kind": s.get("kind"), "text": s["text"],
                                           "requires": s.get("requires", []), "checkpoint": s.get("checkpoint", "")}
                                          for s in g["steps"]],
                                "ingredients": [f"{i['name']} ({i.get('amount', '')})".replace(" ()", "")
                                                for i in g.get("ingredients", [])],
                                "equipment": [e["name"] for e in g.get("equipment", [])]}})
        if dish in subs and subs[dish]["steps"]:
            sid = rng.choice(sorted(subs[dish]["steps"]))
            st = next(s for s in g["steps"] if s["step_id"] == sid)
            tasks.append({"id": f"sub:{dish}:{sid}", "section": "subactions", "dish": dish, "time": 0,
                          "label": {"dish_name": g["dish_name"], "step": sid, "step_text": st["text"],
                                    "subactions": [{**x, "object": nm.get(x["object"], x["object"]),
                                                    "target": nm.get(x.get("target"), x.get("target")),
                                                    "look_at": nm.get(x.get("look_at"), x.get("look_at"))}
                                                   for x in subs[dish]["steps"][sid]]}})

    # split: deal sessions by workload; overlap sessions go to both
    load_of = collections.Counter(t["rid"] for t in tasks if t.get("rid"))
    rids = sorted(load_of, key=lambda r: -load_of[r])
    shared = set(sorted(rids, key=lambda r: (split_of.get(r) != "test", r))[:a.overlap])
    owner, work = {}, [0, 0]
    for r in rids:
        if r in shared:
            owner[r] = [0, 1]
            continue
        k = 0 if work[0] <= work[1] else 1
        owner[r] = [k]
        work[k] += load_of[r]
    dish_owner = {}
    for r in sorted(owner):
        d = dishes.get(r, {}).get("dish_id")
        if d and d not in dish_owner:
            dish_owner[d] = owner[r]
    dwork = [0, 0]
    for t in tasks:
        if t.get("rid"):
            t["users"] = owner[t["rid"]]
    for t in tasks:
        if not t.get("rid"):
            o = dish_owner.get(t["dish"])
            if o is None or len(o) > 1:
                o = [0 if dwork[0] <= dwork[1] else 1]
            t["users"] = o
            dwork[o[0]] += 1
    order = {"instructions": 0, "dishes": 1, "recipes": 2, "thoughts": 3, "subactions": 4}
    tasks.sort(key=lambda t: (order[t["section"]], {"test": 0, "dev": 1}.get(t.get("split"), 2),
                              t.get("rid") or t["dish"], t["time"]))

    recipes = {d: {"name": g["dish_name"], "steps": [[s["step_id"], s["text"]] for s in g["steps"]]}
               for d, g in graphs.items()}
    data = {"users": USERS, "actions": ACTIONS, "recipes": recipes, "tasks": tasks,
            "kinds": ["own_intention", "joint_intention", "wish_for_partner", "belief", "question", "acknowledgement"]}
    per = collections.Counter((u, t["section"]) for t in tasks for u in t["users"])
    for u in (0, 1):
        print(USERS[u], {s: per[u, s] for s in order}, "total", sum(per[u, s] for s in order))
    print("shared sessions:", sorted(r[:8] for r in shared))

    html = (Path(__file__).parent / "audit_app.html").read_text(encoding="utf-8")
    html = html.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(out, f"{len(html) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
