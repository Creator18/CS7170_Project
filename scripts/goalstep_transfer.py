#!/usr/bin/env python3
"""
Does relevance-to-objective transfer across objectives?

Task: given (goal_description, step_description) predict is_relevant in
{essential, optional, irrelevant}. Ego4D Goal-Step, Torresani et al, NeurIPS 2023.

Three conditions, same classifier throughout:
  step-only      step text alone. CONTROL: if this matches the others, relevance
                 is a property of the step and the objective is doing no work.
  in-domain      step+goal, held-out VIDEOS, goals seen in training.
  cross-goal     step+goal, held-out GOALS. This is the transfer number.

The gap between in-domain and cross-goal is transferability.
"""
import json, collections, sys, numpy as np, torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, classification_report

ENC = "sentence-transformers/all-MiniLM-L6-v2"
DATA = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
KEEP = {"essential", "optional", "irrelevant"}       # 'unsure' dropped, see below

def load():
    rows = []
    for split in ["goalstep_train", "goalstep_valid"]:
        for v in json.load(open(DATA / f"{split}.json"))["videos"]:
            g = v.get("goal_description") or v.get("goal_category") or ""
            def walk(segs):
                for s in segs or []:
                    r = s.get("is_relevant")
                    d = (s.get("step_description") or "").strip()
                    if r in KEEP and d:
                        rows.append(dict(goal=g, goal_cat=v["goal_category"],
                                         video=v["video_uid"], step=d, y=r))
                    walk(s.get("segments"))
            walk(v.get("segments"))
    return rows

@torch.no_grad()
def embed(texts, bs=256):
    tok = AutoTokenizer.from_pretrained(ENC)
    mdl = AutoModel.from_pretrained(ENC).eval()
    out = []
    uniq = sorted(set(texts)); idx = {t: i for i, t in enumerate(uniq)}
    for s in range(0, len(uniq), bs):
        b = tok(uniq[s:s+bs], padding=True, truncation=True, max_length=64, return_tensors="pt")
        h = mdl(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float()
        e = (h * m).sum(1) / m.sum(1)
        out.append(torch.nn.functional.normalize(e, dim=-1).numpy())
    U = np.concatenate(out, 0)
    return U[[idx[t] for t in texts]]

def run(X, y, groups, label):
    macro, birr = [], []
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
        clf.fit(X[tr], y[tr]); p = clf.predict(X[te])
        macro.append(f1_score(y[te], p, average="macro"))
        birr.append(f1_score(y[te] == "irrelevant", p == "irrelevant"))
    print(f"  {label:26s} macro-F1 {np.mean(macro):.3f} +/- {np.std(macro):.3f}   "
          f"irrelevant-F1 {np.mean(birr):.3f} +/- {np.std(birr):.3f}")
    return np.mean(macro), np.mean(birr)

rows = load()
y = np.array([r["y"] for r in rows])
print(f"segments {len(rows)}   goals {len({r['goal_cat'] for r in rows})}   "
      f"videos {len({r['video'] for r in rows})}")
print("  class mix:", dict(collections.Counter(y)))
maj = collections.Counter(y).most_common(1)[0][1] / len(y)
print(f"  majority-class accuracy {maj:.3f}  (so accuracy is useless; using macro-F1)\n")

S = embed([r["step"] for r in rows])
G = embed([r["goal"] for r in rows])
X_step = S
X_both = np.hstack([S, G, S * G, np.abs(S - G)])
gv = np.array([r["video"] for r in rows]); gg = np.array([r["goal_cat"] for r in rows])

print("CONDITIONS")
run(X_step, y, gv, "step only, held-out video")
a, ai = run(X_both, y, gv, "step+goal, held-out video")
b, bi = run(X_both, y, gg, "step+goal, HELD-OUT GOAL")
run(X_step, y, gg, "step only, held-out goal")
print(f"\ntransfer gap (in-domain -> cross-goal): macro-F1 {a-b:+.3f}   irrelevant-F1 {ai-bi:+.3f}")
