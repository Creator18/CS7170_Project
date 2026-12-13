"""Which CoMind side is the leader? Two read-only checks. Prints counts only, never transcript text.

    fields  walk every JSON file under the CoMind root except transcripts and list each key path whose
            name or value mentions a side or role (left, right, leader, helper, side, role, bbox, view,
            ltr, rtl), with how many files carry it and its side/role-like values.
    vote    per session, vote on left = leader against left = helper from the transcripts.

The vote. Both glasses record both people, but a person's own microphone hears them best, so it
usually transcribes more of their words. Two kinds of moments are used:

  handover votes  handovers whose initiation_type includes "verbal": the initiator spoke just before
                  the handover. Count words on each mic in [start - 6 s, start + 1 s]. If the leader
                  mic has more, the initiator was the leader. initiator "left" + leader mic wins is a
                  vote for left = leader; "left" + helper mic wins is a vote for left = helper
                  (mirrored for "right"). Ties do not vote.
  control         cued actions with a speech cue (annot_type A or AG). CoMind's cue giver is the
                  leader, and these do not use sides, so the share of them where the leader mic has
                  more words measures how well the words-on-own-mic proxy works at all. If it is
                  near 50% in a session, that session's handover vote means little.

A session verdict needs at least --min-votes votes: "left=leader" at >= 70% agreement, "left=helper"
at <= 30%, otherwise "undecided".

    python3 -I side_check.py fields --comind $CS7170_ROOT/comind/v1
    python3 -I side_check.py vote   --comind $CS7170_ROOT/comind/v1 [--csv votes.csv]
"""
import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

KEY_RE = re.compile(r"left|right|leader|helper|side|role|bbox|view|ltr|rtl|initiat|flow", re.I)
VAL_RE = re.compile(r"^(left|right|leader|helper|ltr|rtl|l|r|h)$", re.I)
WIN_BEFORE, WIN_AFTER = 6.0, 1.0


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- fields

def walk(obj, path, hits, values):
    if isinstance(obj, dict):
        for k, v in obj.items():
            # session ids and event keys are data, not field names: collapse them
            seg = "<id>" if re.fullmatch(r"[0-9a-f-]{8,}|\d+", str(k)) else str(k)
            p = f"{path}.{seg}" if path else seg
            if KEY_RE.search(seg):
                hits.add(p)
                if isinstance(v, str) and VAL_RE.match(v.strip()):
                    values[p][v.strip()] += 1
                elif isinstance(v, list) and all(isinstance(x, str) for x in v):
                    for x in v:
                        if VAL_RE.match(x.strip()):
                            values[p][x.strip()] += 1
            walk(v, p, hits, values)
    elif isinstance(obj, list):
        for v in obj[:5000]:
            walk(v, path + "[]", hits, values)


def fields(a):
    root = Path(a.comind)
    per_path_files = collections.Counter()
    values = collections.defaultdict(collections.Counter)
    files = [p for p in root.rglob("*.json") if "transcript" not in p.name]
    for p in sorted(files):
        if p.stat().st_size > 400 << 20:
            print(f"skip (over 400 MiB): {p.relative_to(root)}")
            continue
        try:
            d = load(p)
        except Exception as e:  # not JSON, or not UTF-8
            print(f"skip (unreadable, {type(e).__name__}): {p.relative_to(root)}")
            continue
        hits = set()
        walk(d, "", hits, values)
        group = re.sub(r"recordings/[^/]+/", "recordings/<id>/", str(p.relative_to(root)))
        for h in hits:
            per_path_files[(group, h)] += 1
    # also list any non-JSON text docs that might describe the layout
    docs = [p for p in root.rglob("*") if p.suffix.lower() in {".md", ".txt", ".pdf", ".html", ".csv", ".yaml", ".yml"}
            and "transcript" not in p.name]
    print(f"scanned {len(files)} JSON files under {root}")
    print("\nkey paths naming a side or role (file group | key path | files | side/role values):")
    for (group, h), n in sorted(per_path_files.items()):
        vals = ", ".join(f"{k} {v}" for k, v in values[h].most_common(8))
        print(f"  {group} | {h} | {n} | {vals or '-'}")
    print(f"\nother text documents ({len(docs)}), check by hand for a stated layout:")
    for p in sorted(docs)[:200]:
        print("  ", p.relative_to(root))


# ----------------------------------------------------------------------------- vote

def words(segs, t0, t1):
    """Words on one mic inside [t0, t1]; segments partly inside count in proportion to overlap.
    Uses per-word times when WhisperX provides them."""
    n = 0.0
    for s in segs:
        if s["end"] <= t0 or s["start"] >= t1 or not (s.get("text") or "").strip():
            continue
        ws = s.get("words")
        if ws and all("start" in w and "end" in w for w in ws):
            n += sum(1 for w in ws if t0 <= (w["start"] + w["end"]) / 2 <= t1)
        else:
            k = len(s["text"].split())
            span = max(s["end"] - s["start"], 1e-6)
            n += k * (min(s["end"], t1) - max(s["start"], t0)) / span
    return n


def louder(tx, t0, t1, margin):
    """'leader', 'helper' or None (tie, or neither mic heard enough)."""
    l, h = words(tx["leader"], t0, t1), words(tx["helper"], t0, t1)
    if max(l, h) < 1 or abs(l - h) < margin:
        return None
    return "leader" if l > h else "helper"


def vote(a):
    root = Path(a.comind)
    ann = root / "annotations"
    H = load(ann / "dataset_handover_consolidated.json")["data"]
    S = load(ann / "dataset_scoia_consolidated.json")["data"]
    ids = (root / "split" / "train.txt").read_text().split()
    rows, tot = [], collections.Counter()
    for rid in ids:
        tx = {m: load(root / "recordings" / rid / "transcripts" / f"{m}_trimmed_sync_transcript.json")["segments"]
              for m in ("leader", "helper")}
        r = collections.Counter()
        for h in (H.get(rid) or {}).values():
            if h is None:
                continue
            r["handovers"] += 1
            r[f"initiator_{h.get('initiator')}"] += 1
            r[f"flow_{h.get('delivering_flow')}"] += 1
            if "verbal" not in (h.get("initiation_type") or []) or h.get("initiator") not in ("left", "right"):
                continue
            r["verbal"] += 1
            w = louder(tx, h["start_time"] - WIN_BEFORE, h["start_time"] + WIN_AFTER, a.margin)
            if w is None:
                r["tie"] += 1
            elif (h["initiator"] == "left") == (w == "leader"):
                r["left_is_leader"] += 1
            else:
                r["left_is_helper"] += 1
        for s in (S.get(rid) or {}).values():
            if s is None or s.get("annot_type") not in ("A", "AG"):
                continue
            w = louder(tx, s["start_time"] - WIN_BEFORE, s["start_time"] + WIN_AFTER, a.margin)
            r["ctl_n"] += 1
            r[{"leader": "ctl_leader_mic", "helper": "ctl_helper_mic", None: "ctl_tie"}[w]] += 1
        votes = r["left_is_leader"] + r["left_is_helper"]
        share = r["left_is_leader"] / votes if votes else None
        ctl_votes = r["ctl_leader_mic"] + r["ctl_helper_mic"]
        ctl = r["ctl_leader_mic"] / ctl_votes if ctl_votes else None
        verdict = ("too few votes" if votes < a.min_votes else
                   "left=leader" if share >= 0.7 else "left=helper" if share <= 0.3 else "undecided")
        if ctl is not None and ctl < 0.6 and verdict != "too few votes":
            verdict += " (weak proxy)"
        rows.append({"session": rid[:8], "handovers": r["handovers"], "left_initiates": r["initiator_left"],
                     "flow_ltr": r["flow_ltr"], "verbal": r["verbal"], "left_is_leader": r["left_is_leader"],
                     "left_is_helper": r["left_is_helper"], "tie": r["tie"],
                     "agree_left_leader": "" if share is None else f"{share:.0%}",
                     "control_n": r["ctl_n"], "control_leader_mic": "" if ctl is None else f"{ctl:.0%}",
                     "verdict": verdict})
        tot.update(r)
    cols = list(rows[0])
    widths = {c: max(len(c), *(len(str(x[c])) for x in rows)) for c in cols}
    print(" ".join(c.ljust(widths[c]) for c in cols))
    for x in rows:
        print(" ".join(str(x[c]).ljust(widths[c]) for c in cols))
    v = tot["left_is_leader"] + tot["left_is_helper"]
    cv = tot["ctl_leader_mic"] + tot["ctl_helper_mic"]
    print(f"\nall sessions: {tot['handovers']} handovers, left initiates {tot['initiator_left']} "
          f"({tot['initiator_left'] / max(tot['handovers'], 1):.0%}), ltr flow {tot['flow_ltr']}")
    print(f"handover votes: left=leader {tot['left_is_leader']}, left=helper {tot['left_is_helper']}, "
          f"ties {tot['tie']} -> {tot['left_is_leader'] / max(v, 1):.0%} for left=leader")
    print(f"control (speech-cued actions): leader mic louder in {tot['ctl_leader_mic']} of {cv} "
          f"({tot['ctl_leader_mic'] / max(cv, 1):.0%}), ties {tot['ctl_tie']}")
    print("verdicts:", dict(collections.Counter(x["verdict"] for x in rows)))
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=cols)
            wr.writeheader()
            wr.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fields")
    f.add_argument("--comind", required=True)
    v = sub.add_parser("vote")
    v.add_argument("--comind", required=True)
    v.add_argument("--min-votes", type=int, default=5)
    v.add_argument("--margin", type=float, default=1.0, help="word-count difference below which a mic pair is a tie")
    v.add_argument("--csv")
    a = ap.parse_args()
    {"fields": fields, "vote": vote}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
