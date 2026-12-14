"""Train a model that recognises the dish, tracks recipe progress from video, and predicts the
leader's next instruction.

Target: the mc_v2 questions (step, action, object; 5 options each), the tf_v1 true/false statements,
and open ranking over every candidate. Inputs, all muted:
  recent   both people's SigLIP2 features (full frame plus left and right wrist crops, 2 Hz) over the
           `--window` seconds that end `--gap` seconds before the leader starts speaking
  motion   per time step, from the Aria sensor tracks: wrist positions in the frame, whether each hand is
           tracked and in view, wrist speeds, head speeds (a fourth token per person and step)
  history  the same features and motion from the session start up to that point, in `--hist-bin` s bins
  recipe   one token per recipe step (SigLIP2 text embedding, kind, position, depth, prerequisite and
           dependent summaries), plus one learned VARIATION token for steps that are not in the recipe
  minutes  minutes elapsed
No speech and no labels are inputs (except with --progress-oracle, an upper-bound condition).

Attention is one-way for the recipe: recipe tokens and the three question queries see everything, but
the video, motion and history tokens and the DISH query never see the recipe (nor the question queries,
which have). So the dish is recognised
from video alone, and the video encoding does not depend on which recipe is given, which is what lets
the same model run with an inferred recipe.

Heads:
  dish       zero-shot prior plus a learned correction. Prior: cosine between the mean SigLIP2 image
             embedding of both people's frames so far and each dish's text embedding (name plus mean of
             its step texts); this alone ranks the right dish first for 57% of test items. Correction:
             the dish query against the same dish embeddings. Every dish in --graphs is a candidate at
             evaluation, but training compares only against TRAIN dishes, so dishes never seen in
             training are not pushed down (no test dish is in train)
  progress   per recipe step: started, active. Per the variation token: an off-recipe variation has
             started, is active
  offrecipe  from the step query: the next instruction is off the recipe (any kind), or is a recipe
             variation (labelled not_in_generic_recipe)
  step       text similarity plus a head on the option's recipe-step token (which carries progress)
  object     text similarity; action: a head over the 16 classes
  tf         true/false per statement: a head per field on (query, candidate), and one over the three
             for whole-instruction statements
Recipe modes at evaluation: given (the true recipe) and inferred (the top-1 predicted dish's recipe;
each step option is matched to the most similar step of that recipe). Re-assessment is implicit: the
dish is re-predicted at every cutoff from all history so far, and steps that fit no recipe step show up
on the variation token instead of forcing a wrong step.

Targets (training only, never inputs):
  progress   started = named by an earlier leader instruction (labels/recipes/instruction_map) or given
             a step by the dense labels for `--min-dense` time steps, closed under prerequisites;
             active = dense step label in the last `--active-window` s or an instruction in the last 60 s
  variation  started = a not_in_generic_recipe instruction before t; active = one in the last
             `--var-window` s
  dense, gaze  per time step of the recent window, from the dense labels and the sensor tracks
Each batch also holds random windows from TRAIN sessions that carry the dish, progress and auxiliary
targets only.

    python -I scripts/train_intent.py --items runs/mc_v2/items.jsonl --tf-items runs/tf_v1/items.jsonl \\
        --feats runs/feats/siglip2 --dense runs/dense/qwen8b --sensors runs/sensors \\
        --graphs labels/recipes/graphs --imap labels/recipes/instruction_map --out runs/train/base

Ablations: --vlm-progress (progress features from the dense VLM labels as input), --no-recipe, --no-history, --no-motion, --progress-weight 0, --progress-oracle (true progress
as input: upper bound, uses speech), --views leader / helper, --slots full / wrist_l,wrist_r,
--aux none / dense / gaze, --no-video (recipe, time and options only).
Outputs in OUT: args.json, log.jsonl, best.pt, pred_{dev,test}[_inferred].jsonl, tf_{dev,test}.jsonl,
summary.json.

Evaluate a finished run again without training, choosing the dish for the inferred recipe from the
zero-shot prior instead of the trained dish head (run from the data root; RUN is left untouched):

    python -I scripts/train_intent.py --from-run RUN --dish-source prior --out OUT
Outputs in OUT: pred_{dev,test}_inferred_prior.jsonl, summary_prior.json, args_prior.json.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from build_mc_items import ACTIONS, norm  # noqa: E402
from dense_subactions import HANDS, LOOK, VERBS  # noqa: E402

HZ = 2
WHO = ["leader", "helper"]
SLOTS = ["full", "wrist_l", "wrist_r"]
FIELDS = ["step", "action", "object"]
TF_KINDS = FIELDS + ["whole"]
KINDS = ["fetch", "prep", "cook", "combine", "serve"]
MAX_POS = 40
MAX_DEPTH = 16
N_MOTION = 15
VARIATION = "not_in_generic_recipe"


# ----------------------------------------------------------------------------------------- data

def text_embeddings(strings, model_name, cache):
    """SigLIP2 text embeddings (L2-normalised, float32) for `strings`, cached in an npz by string."""
    cache = Path(cache)
    have = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        have = dict(zip(z["s"].tolist(), z["e"]))
    need = sorted(set(strings) - set(have))
    if need:
        from transformers import AutoModel, AutoProcessor
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = AutoModel.from_pretrained(model_name, dtype=torch.float32).to(dev).eval()
        p = AutoProcessor.from_pretrained(model_name)
        for i in range(0, len(need), 256):
            chunk = need[i:i + 256]
            x = p(text=[s.lower() for s in chunk], padding="max_length", max_length=64, truncation=True,
                  return_tensors="pt").to(dev)
            with torch.no_grad():
                e = m.get_text_features(**x)
            e = F.normalize(e.float(), dim=-1).cpu().numpy()
            have.update(zip(chunk, e))
        del m
        s = sorted(have)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, s=np.array(s), e=np.stack([have[k] for k in s]).astype(np.float32))
        print(f"text embeddings: {len(need)} new, {len(have)} cached", flush=True)
    return {s: have[s] for s in strings}


def load_dense(path, T, steps):
    """Per time step targets from a dense jsonl: verb, hands, look, step index (-1 = missing,
    len(steps) = no step), object string or None."""
    verb = np.full(T, -1, np.int64)
    hands = np.full(T, -1, np.int64)
    look = np.full(T, -1, np.int64)
    step = np.full(T, -1, np.int64)
    obj = [None] * T
    if not path.exists():
        return verb, hands, look, step, obj
    for line in path.read_text().splitlines():
        r = json.loads(line)
        lab = r.get("label")
        if not lab:
            continue
        i0, i1 = int(round(r["t0"] * HZ)), min(T, int(round(r["t1"] * HZ)))
        for i in range(max(0, i0), i1):
            verb[i] = VERBS.index(lab["verb"])
            hands[i] = HANDS.index(lab["hands"]) if lab.get("hands") in HANDS else -1
            look[i] = LOOK.index(lab["looking_at"])
            n = lab.get("step") or 0
            step[i] = n - 1 if 1 <= n <= len(steps) else len(steps)
            o = lab.get("object") or "none"
            obj[i] = None if o in ("none", "") else o
    return verb, hands, look, step, obj


def load_motion(path, T):
    """(T, N_MOTION) float32 motion features from a sensor-track npz; zeros when missing."""
    m = np.zeros((T, N_MOTION), np.float32)
    if not path.exists():
        return m
    s = np.load(path)
    n = min(T, len(s["t"]))
    uv = s["wrist_uv"][:n] / 1408.0  # (n, 2, 2)
    uv_ok = np.isfinite(uv).all(-1)
    m[:n, 0:4] = np.nan_to_num(uv.reshape(n, 4) - 0.5)
    m[:n, 4:6] = uv_ok
    m[:n, 6:8] = s["wrist_in_view"][:n]
    m[:n, 8:10] = s["hand_ok"][:n]
    m[:n, 10:12] = np.clip(np.nan_to_num(s["wrist_speed"][:n]), 0, 3)
    head = np.stack([s["head_ang_speed"][:n], s["head_lin_speed"][:n]], 1)
    m[:n, 12:14] = np.clip(np.nan_to_num(head), 0, 5)
    m[:n, 14] = np.isfinite(head).all(1)
    return m


def binned(x, n):
    """Mean of x (T, ...) over consecutive chunks of n rows; the last partial chunk is kept."""
    T = len(x)
    nb = (T + n - 1) // n
    cs = np.concatenate([np.zeros((1,) + x.shape[1:], np.float64), np.cumsum(x.astype(np.float64), 0)])
    lo = np.arange(nb) * n
    hi = np.minimum(lo + n, T)
    return (cs[hi] - cs[lo]) / (hi - lo).reshape((-1,) + (1,) * (x.ndim - 1))


class Recipe:
    """Graph structure and per-step tensors for one dish."""

    def __init__(self, g, temb):
        self.dish = g["dish_id"]
        self.steps = g["steps"]
        self.ids = [s["step_id"] for s in self.steps]
        self.index = {k: i for i, k in enumerate(self.ids)}
        S = len(self.steps)
        self.parents = [[self.index[r] for r in s["requires"] if r in self.index] for s in self.steps]
        self.children = [[j for j in range(S) if i in self.parents[j]] for i in range(S)]
        self.anc = []
        for i in range(S):
            seen, stack = set(), list(self.parents[i])
            while stack:
                p = stack.pop()
                if p not in seen:
                    seen.add(p)
                    stack += self.parents[p]
            self.anc.append(seen)
        depth = {}

        def d(i):
            if i not in depth:
                depth[i] = 1 + max([d(p) for p in self.parents[i]], default=-1)
            return depth[i]
        text = torch.from_numpy(np.stack([temb[s["text"]] for s in self.steps]))
        mean_of = lambda idx: text[idx].mean(0) if idx else torch.zeros(text.shape[1])  # noqa: E731
        self.t = {
            "text": text,
            "parents": torch.stack([mean_of(p) for p in self.parents]),
            "children": torch.stack([mean_of(c) for c in self.children]),
            "kind": torch.tensor([KINDS.index(s["kind"]) if s.get("kind") in KINDS else len(KINDS) for s in self.steps]),
            "pos": torch.tensor([min(i, MAX_POS - 1) for i in range(S)]),
            "depth": torch.tensor([min(d(i), MAX_DEPTH - 1) for i in range(S)]),
        }
        name = F.normalize(torch.from_numpy(temb[g["dish_name"]]), dim=0)
        self.emb = F.normalize(name + F.normalize(text.mean(0), dim=0), dim=0)  # dish embedding

    def close(self, started):
        out = started.copy()
        for i in np.flatnonzero(started):
            for p in self.anc[i]:
                out[p] = True
        return out

    def nearest(self, emb):
        """Index of the step whose text is most similar to `emb` (E,)."""
        return int((self.t["text"] @ torch.as_tensor(emb)).argmax())


class Data:
    """Everything in memory: features per (session, person), recipes, items, targets."""

    def __init__(self, a):
        self.a = a
        items = [json.loads(l) for l in Path(a.items).read_text().splitlines() if l.strip()]
        feats = Path(a.feats)
        have = {p.stem for p in feats.glob("*.npz")}
        rids = sorted({it["recording_id"] for it in items if all(f"{it['recording_id']}_{w}" in have for w in WHO)})
        missing = len({it["recording_id"] for it in items}) - len(rids)
        self.items = [it for it in items if it["recording_id"] in rids]
        print(f"{len(rids)} sessions with features for both people ({missing} without), "
              f"{len(self.items)} of {len(items)} items", flush=True)
        self.dish_of = {it["recording_id"]: it["dish_id"] for it in self.items}
        graphs = {}
        for p in sorted(Path(a.graphs).glob("*.json")):  # every dish is a candidate, not only these sessions'
            g = json.loads(p.read_text())
            graphs[g["dish_id"]] = g

        self.X, self.valid, self.gaze, self.dense, self.T, self.hist, self.motion = {}, {}, {}, {}, {}, {}, {}
        self.zcum = {}  # cumulative sums of normalized full-frame embeddings over history bins
        bin_n = int(a.hist_bin * HZ)
        for rid in rids:
            steps = graphs[self.dish_of[rid]]["steps"]
            T = min(len(np.load(feats / f"{rid}_{w}.npz")["t"]) for w in WHO)
            self.T[rid] = T
            for w in WHO:
                z = np.load(feats / f"{rid}_{w}.npz")
                x = np.concatenate([z["full"][:T, None], z["wrist"][:T]], 1)  # (T, 3, E) fp16
                v = np.concatenate([np.ones((T, 1), bool), z["wrist_valid"][:T]], 1)
                self.X[rid, w] = torch.from_numpy(x)
                self.valid[rid, w] = torch.from_numpy(v)
                sp = Path(a.sensors) / f"{rid}_{w}.npz"
                mo = load_motion(sp, T)
                full = binned(z["full"][:T].astype(np.float32), bin_n)
                wv = z["wrist_valid"][:T].astype(np.float32)
                wsum = binned((z["wrist"][:T].astype(np.float32) * wv[..., None]).sum(1), bin_n)
                wcnt = binned(wv.sum(1, keepdims=True), bin_n)
                wrist = np.where(wcnt > 0, wsum / np.maximum(wcnt, 1e-6), 0)
                self.hist[rid, w] = (torch.from_numpy(np.stack([full, wrist], 1).astype(np.float16)),
                                     torch.from_numpy(np.stack([np.ones(len(full), bool), wcnt[:, 0] > 0], 1)),
                                     torch.from_numpy(binned(mo, bin_n).astype(np.float32)))
                self.motion[rid, w] = torch.from_numpy(mo)
                fz = z["full"][:T].astype(np.float32)
                fz /= np.linalg.norm(fz, axis=1, keepdims=True) + 1e-6
                zb = binned(fz, bin_n) * np.minimum(bin_n, T - np.arange((T + bin_n - 1) // bin_n) * bin_n)[:, None]
                self.zcum[rid, w] = torch.from_numpy(np.concatenate([np.zeros((1, fz.shape[1])), np.cumsum(zb, 0)])
                                                     .astype(np.float32))
                g = np.full((T, 2), np.nan, np.float32)
                if sp.exists():
                    s = np.load(sp)
                    n = min(T, len(s["t"]))
                    g[:n, 0], g[:n, 1] = s["gaze_yaw"][:n], s["gaze_pitch"][:n]
                self.gaze[rid, w] = torch.from_numpy(g)
                self.dense[rid, w] = load_dense(Path(a.dense) / f"{rid}_{w}.jsonl", T, steps)

        # open-ranking object pool per session, built as in build_mc_items
        imaps = {rid: json.loads((Path(a.imap) / f"{rid}.json").read_text())["mappings"]
                 if (Path(a.imap) / f"{rid}.json").exists() else [] for rid in rids}
        self.pool = {}
        for rid in rids:
            g = graphs[self.dish_of[rid]]
            pool = {norm(i["name"]) for i in g["ingredients"]} | {norm(e["name"]) for e in g["equipment"]}
            pool |= {norm(m["object_text"]) for m in imaps[rid] if not m.get("object_id") and m.get("object_text")}
            self.pool[rid] = pool - {""}
        for it in self.items:
            if it["answer"].get("object"):
                self.pool[it["recording_id"]].add(it["answer"]["object"])
        self.pool = {k: sorted(v) for k, v in self.pool.items()}

        strings = set()
        for v in self.pool.values():
            strings.update(v)
        for it in self.items:
            q = it["questions"]
            if "step" in q:
                strings.update(q["step"]["texts"])
            if "object" in q:
                strings.update(q["object"]["options"])
        for g in graphs.values():
            strings.update(s["text"] for s in g["steps"])
            strings.add(g["dish_name"])
        self.dense_objs = sorted({o for d in self.dense.values() for o in d[4] if o})
        strings.update(self.dense_objs)
        self.temb = text_embeddings(sorted(strings), a.model, Path(a.text_cache or Path(a.out) / "text_emb.npz"))
        self.obj_index = {o: i for i, o in enumerate(self.dense_objs)}
        self.obj_emb = torch.from_numpy(np.stack([self.temb[o] for o in self.dense_objs])) if self.dense_objs \
            else torch.zeros(0, 1152)
        for k, d in self.dense.items():
            self.dense[k] = d[:4] + (np.array([self.obj_index[o] if o else -1 for o in d[4]], np.int64),)
        self.recipe = {d: Recipe(g, self.temb) for d, g in graphs.items()}
        self.dishes = sorted(self.recipe)
        self.dish_index = {d: i for i, d in enumerate(self.dishes)}
        self.dish_emb = torch.stack([self.recipe[d].emb for d in self.dishes])
        train_dishes = {it["dish_id"] for it in self.items if it["split"] == "train"}
        self.train_dish_mask = torch.tensor([d in train_dishes for d in self.dishes])

        # progress sources: cumulative dense step counts (both people), instruction times, variations
        self.cum, self.instr, self.var = {}, {}, {}
        n_instr = n_var = 0
        for rid in rids:
            R = self.recipe[self.dish_of[rid]]
            S, T = len(R.ids), self.T[rid]
            onehot = np.zeros((T, S), np.int32)
            for w in WHO:
                st = self.dense[rid, w][3]
                ok = (st >= 0) & (st < S)
                onehot[np.flatnonzero(ok), st[ok]] += 1
            self.cum[rid] = np.concatenate([np.zeros((1, S), np.int32), np.cumsum(onehot, 0)])
            tt = [(float(m["time"]), R.index[m["step_id"]]) for m in imaps[rid] if m.get("step_id") in R.index]
            self.instr[rid] = (np.array([t for t, _ in tt]), np.array([s for _, s in tt], np.int64))
            self.var[rid] = np.array([float(m["time"]) for m in imaps[rid] if m.get("off_graph") == VARIATION])
            n_instr += len(tt)
            n_var += len(self.var[rid])
        lab = sum((self.dense[k][0] >= 0).sum() for k in self.dense)
        print(f"dense labels on {lab} of {sum(self.T.values()) * 2} person-steps; {len(self.dense_objs)} distinct "
              f"dense objects; {n_instr} step-mapped instructions; {n_var} variation instructions; "
              f"{len(self.dishes)} candidate dishes", flush=True)

        self.tf = {}
        if a.tf_items and Path(a.tf_items).exists():
            for l in Path(a.tf_items).read_text().splitlines():
                r = json.loads(l)
                self.tf.setdefault(r["item_id"], []).append(r)

    def vlm_progress(self, rid, t):
        """Per recipe step, from the dense VLM step labels only (video, no speech), using windows that end at
        least 2 s before t: share of the last 20 s and 60 s, log count so far, done (>= --min-dense time
        steps), and whether the step requires the most labelled step of the last 60 s. (S, 5) float32."""
        R = self.recipe[self.dish_of[rid]]
        cum = self.cum[rid]
        e = int(np.clip(math.floor((t - 2.0) * HZ), 0, len(cum) - 1))
        c = cum[e].astype(np.float32)
        now = c - cum[max(0, e - 20 * HZ)]
        rec = c - cum[max(0, e - 60 * HZ)]
        cur = int(rec.argmax()) if rec.sum() else -1
        after = np.array([cur >= 0 and cur in R.parents[k] for k in range(len(c))], np.float32)
        return np.stack([now / max(1.0, now.sum()), rec / max(1.0, rec.sum()), np.log1p(c / HZ),
                         (c >= self.a.min_dense).astype(np.float32), after], 1).astype(np.float32)

    def progress(self, rid, t):
        """(started, active) over the session's recipe steps, and (started, active) of a variation, at t."""
        a = self.a
        R = self.recipe[self.dish_of[rid]]
        cum = self.cum[rid]
        e = int(np.clip(math.floor(t * HZ), 0, len(cum) - 1))
        started = cum[e] >= a.min_dense
        lo = max(0, e - int(a.active_window * HZ))
        active = (cum[e] - cum[lo]) >= 2
        tt, ss = self.instr[rid]
        if len(tt):
            started[ss[tt < t]] = True
            active[ss[(tt < t) & (tt >= t - 60)]] = True
        started = R.close(started | active)
        v = self.var[rid]
        var = np.array([(v < t).any(), ((v < t) & (v >= t - a.var_window)).any()]) if len(v) else np.zeros(2, bool)
        return started, active, var

    def window(self, rid, end_s, W):
        n = W * HZ
        e = int(math.floor(end_s * HZ))
        idx = np.arange(e - n + 1, e + 1)
        pad = (idx < 0) | (idx >= self.T[rid])
        return np.clip(idx, 0, self.T[rid] - 1), pad

    def sample(self, rid, end_s, item=None):
        a = self.a
        end_s = max(end_s, 0.5)
        idx, pad = self.window(rid, end_s, a.window)
        padt = torch.from_numpy(pad)
        s = {"rid": rid, "x": [], "valid": [], "aux": [], "motion": [], "hist": [], "hvalid": [], "hmotion": []}
        nb = int(math.floor(end_s / a.hist_bin))  # bins that end at or before end_s
        b0 = max(0, nb - a.max_hist)
        for w in WHO:
            v = self.valid[rid, w][idx].clone()
            v[padt] = False
            s["x"].append(self.X[rid, w][idx])
            s["valid"].append(v)
            mo = self.motion[rid, w][idx].clone()
            mo[padt] = 0
            s["motion"].append(mo)
            verb, hands, look, step, obj = (torch.from_numpy(d[idx]) for d in self.dense[rid, w])
            for t in (verb, hands, look, step, obj):
                t[padt] = -1
            g = self.gaze[rid, w][idx].clone()
            g[padt] = float("nan")
            s["aux"].append((verb, hands, look, step, obj, g))
            h, hv, hm = self.hist[rid, w]
            s["hist"].append(h[b0:nb])
            s["hvalid"].append(hv[b0:nb])
            s["hmotion"].append(hm[b0:nb])
            s.setdefault("zvec", []).append(self.zcum[rid, w][min(nb, len(self.zcum[rid, w]) - 1)])
        s["htime"] = torch.arange(b0, nb, dtype=torch.float32) * a.hist_bin  # bin start, seconds
        s["end"] = end_s
        s["minutes"] = end_s / 60.0
        st, ac, var = self.progress(rid, end_s)
        s["prog"] = torch.from_numpy(np.stack([st, ac], 1))
        if a.vlm_progress:
            s["vprog"] = torch.from_numpy(self.vlm_progress(rid, end_s))
        s["var"] = torch.from_numpy(var)
        s["dish"] = s["true_dish"] = self.dish_of[rid]
        s["item"] = item
        return s


# ---------------------------------------------------------------------------------------- model

class Model(nn.Module):
    N_CTX = len(FIELDS) + 2  # field queries, dish query, minutes

    def __init__(self, a, E=1152):
        super().__init__()
        self.a = a
        d = a.dim
        self.proj = nn.Sequential(nn.LayerNorm(E), nn.Linear(E, d))
        n = a.window * HZ
        self.time_emb = nn.Parameter(torch.zeros(n, d))
        self.slot_emb = nn.Parameter(torch.zeros(len(SLOTS) + 1, d))  # + motion slot
        self.who_emb = nn.Parameter(torch.zeros(len(WHO), d))
        self.type_emb = nn.Parameter(torch.zeros(4, d))  # ctx, recent, history, recipe
        self.hslot_emb = nn.Parameter(torch.zeros(2, d))  # history: full, wrist
        for p in (self.time_emb, self.slot_emb, self.who_emb, self.type_emb, self.hslot_emb):
            nn.init.normal_(p, std=0.02)
        self.mproj = nn.Sequential(nn.Linear(N_MOTION, d), nn.GELU(), nn.Linear(d, d))
        self.hmproj = nn.Sequential(nn.Linear(N_MOTION, d), nn.GELU(), nn.Linear(d, d))
        self.hproj = nn.Sequential(nn.LayerNorm(E), nn.Linear(E, d))
        self.htime = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.queries = nn.Parameter(torch.randn(len(FIELDS) + 1, d) * 0.02)  # step, action, object, dish
        self.minutes = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        # recipe step tokens and the variation token
        self.rproj = nn.Sequential(nn.LayerNorm(E), nn.Linear(E, d))
        self.rpar = nn.Linear(E, d)
        self.rchi = nn.Linear(E, d)
        self.rkind = nn.Embedding(len(KINDS) + 1, d)
        self.rpos = nn.Embedding(MAX_POS, d)
        self.rdepth = nn.Embedding(MAX_DEPTH, d)
        self.roracle = nn.Embedding(4, d)  # started x active, only with --progress-oracle
        if a.vlm_progress:  # progress read from the dense VLM step labels, an input (no speech)
            self.vproj = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.var_tok = nn.Parameter(torch.randn(d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, a.heads, 4 * d, a.dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, a.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.to_text = nn.ModuleDict({f: nn.Linear(d, E) for f in ("step", "object", "dish")})
        self.step_tok = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.progress = nn.Linear(d, 2)  # started, active
        self.var_progress = nn.Linear(d, 2)
        self.offrecipe = nn.Linear(d, 2)  # next instruction: off the recipe, a variation
        self.action_head = nn.Linear(d, len(ACTIONS))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.zs_scale = nn.Parameter(torch.tensor(50.0))
        # true/false heads: one hidden vector per field from (query, candidate), then a logit
        self.action_emb = nn.Embedding(len(ACTIONS), d)
        self.tf_cand = nn.ModuleDict({"step": nn.Linear(E, d), "object": nn.Linear(E, d)})
        self.tf_hid = nn.ModuleDict({f: nn.Sequential(nn.Linear((3 if f == "step" else 2) * d, d), nn.GELU())
                                     for f in FIELDS})
        self.tf_out = nn.ModuleDict({f: nn.Linear(d, 1) for f in FIELDS})
        self.tf_whole = nn.Sequential(nn.Linear(3 * d + 3, d), nn.GELU(), nn.Linear(d, 1))
        self.aux_verb = nn.Linear(d, len(VERBS))
        self.aux_hands = nn.Linear(d, len(HANDS))
        self.aux_look = nn.Linear(d, len(LOOK))
        self.aux_step = nn.Linear(d, E)
        self.aux_nostep = nn.Parameter(torch.zeros(E))
        self.aux_obj = nn.Linear(d, E)
        self.aux_gaze = nn.Linear(d, 2)

    def forward(self, b):
        """Returns a dict: q (B, 3, d) field queries, dish (B, d), steps (B, P, n, d) per-step recent
        tokens, rtok (B, S, d) recipe-step tokens (None with --no-recipe), var (B, d)."""
        a = self.a
        x, valid = b["x"], b["valid"]
        B, P, n, S, _ = x.shape
        dev = x.device
        h = self.proj(x.float())
        h = h + self.slot_emb[b["slot_ids"]][None, None, None]
        if not a.no_motion:  # motion as a fourth token per person and step
            h = torch.cat([h, self.mproj(b["motion"])[:, :, :, None] + self.slot_emb[-1]], 3)
            valid = torch.cat([valid, torch.ones_like(valid[..., :1])], 3)
        S2 = h.shape[3]
        h = h + self.time_emb[None, None, :, None] + self.who_emb[b["who_ids"]][None, :, None, None] + self.type_emb[1]
        if a.no_video:
            h = h * 0
            valid = torch.zeros_like(valid)
        if self.training and a.token_drop > 0:
            valid = valid & (torch.rand(valid.shape, device=dev) >= a.token_drop)
        parts = [torch.cat([self.queries[None].expand(B, -1, -1),
                            self.minutes(b["minutes"][:, None, None])], 1) + self.type_emb[0]]
        masks = [torch.ones(B, self.N_CTX, dtype=torch.bool, device=dev)]
        parts.append(h.reshape(B, P * n * S2, -1))
        masks.append(valid.reshape(B, P * n * S2))
        if not a.no_history:
            hx, hv = b["hist"], b["hvalid"]  # (B, P, H, 2, E), (B, P, H, 2)
            H = hx.shape[2]
            tfeat = torch.stack([b["htime"] / 600.0, (b["end"][:, None] - b["htime"]) / 600.0], -1)  # (B, H, 2)
            hh = self.hproj(hx.float()) + self.hslot_emb[None, None, None] + \
                self.who_emb[b["who_ids"]][None, :, None, None] + self.htime(tfeat)[:, None, :, None] + self.type_emb[2]
            if not a.no_motion:
                hh = hh + self.hmproj(b["hmotion"])[:, :, :, None]
            if a.no_video:
                hv = torch.zeros_like(hv)
            parts.append(hh.reshape(B, P * H * 2, -1))
            masks.append(hv.reshape(B, P * H * 2))
        nr = 0
        if not a.no_recipe:
            r = b["recipe"]
            rt = self.rproj(r["text"]) + self.rpar(r["parents"]) + self.rchi(r["children"]) + \
                self.rkind(r["kind"]) + self.rpos(r["pos"]) + self.rdepth(r["depth"]) + self.type_emb[3]
            if a.progress_oracle:
                rt = rt + self.roracle(b["prog"][..., 0].long() * 2 + b["prog"][..., 1].long())
            if a.vlm_progress:
                rt = rt + self.vproj(b["vprog"])
            rt = torch.cat([rt, (self.var_tok + self.type_emb[3]).expand(B, 1, -1)], 1)
            parts.append(rt)
            masks.append(torch.cat([b["rmask"], torch.ones(B, 1, dtype=torch.bool, device=dev)], 1))
            nr = rt.shape[1]
        allt = torch.cat(parts, 1)
        keep = torch.cat(masks, 1)
        L = allt.shape[1]
        attn = None
        if nr:  # one-way recipe: only the field queries and the recipe tokens may look at the recipe
            attn = torch.zeros(L, L, dtype=torch.bool, device=dev)
            attn[len(FIELDS):L - nr, L - nr:] = True  # no recipe
            attn[len(FIELDS):L - nr, :len(FIELDS)] = True  # nor the field queries, which have seen it
        out = self.norm(self.enc(allt, mask=attn, src_key_padding_mask=~keep))
        o = self.N_CTX
        steps = out[:, o:o + P * n * S2].reshape(B, P, n, S2, -1)
        m = valid[..., None].float()
        steps = (steps * m).sum(3) / m.sum(3).clamp(min=1)
        return {"q": out[:, :len(FIELDS)], "dish": out[:, len(FIELDS)], "steps": steps,
                "rtok": out[:, L - nr:L - 1] if nr else None, "var": out[:, L - 1] if nr else None}

    def score(self, q, fld, opts, rtok=None, oidx=None):
        """Logits over options. opts: (B, K, E) text embeddings, or (B, K) action indices.
        For step, rtok (B, S, d) and oidx (B, K) add a head on each option's recipe-step token."""
        if fld == "action":
            return self.action_head(q).gather(1, opts)
        z = F.normalize(self.to_text[fld](q), dim=-1)
        lg = self.logit_scale.exp() * torch.einsum("be,bke->bk", z, opts)
        if fld == "step" and rtok is not None:
            tok = rtok.gather(1, oidx[..., None].expand(-1, -1, rtok.shape[-1]))
            lg = lg + self.step_tok(torch.cat([q[:, None].expand_as(tok), tok], -1))[..., 0]
        return lg

    def dish_logits(self, dq, dish_emb, zvec):
        prior = self.zs_scale * zvec @ dish_emb.T
        return prior + self.logit_scale.exp() * F.normalize(self.to_text["dish"](dq), dim=-1) @ dish_emb.T

    def tf_hidden(self, fld, q, cand, tok=None):
        """Hidden vector for one field: q (N, d); cand (N, E) text or (N,) action index; tok (N, d)."""
        c = self.action_emb(cand) if fld == "action" else self.tf_cand[fld](cand)
        if fld == "step":
            return self.tf_hid[fld](torch.cat([q, c, tok if tok is not None else torch.zeros_like(q)], -1))
        return self.tf_hid[fld](torch.cat([q, c], -1))


# ------------------------------------------------------------------------------------- batching

def pad_stack(ts, value=0):
    n = max(t.shape[0] for t in ts)
    out = ts[0].new_full((len(ts), n) + tuple(ts[0].shape[1:]), value)
    for i, t in enumerate(ts):
        out[i, :t.shape[0]] = t
    return out


def collate(samples, data, a, dev):
    P = [WHO.index(w) for w in a.views]
    S = [SLOTS.index(s) for s in a.slots]
    b = {"who_ids": torch.tensor(P, device=dev), "slot_ids": torch.tensor(S, device=dev)}
    b["x"] = torch.stack([torch.stack([s["x"][p][:, S] for p in P]) for s in samples]).to(dev)
    b["valid"] = torch.stack([torch.stack([s["valid"][p][:, S] for p in P]) for s in samples]).to(dev)
    b["motion"] = torch.stack([torch.stack([s["motion"][p] for p in P]) for s in samples]).to(dev)
    b["minutes"] = torch.tensor([s["minutes"] for s in samples], dtype=torch.float32, device=dev)
    b["end"] = torch.tensor([s["end"] for s in samples], dtype=torch.float32, device=dev)
    b["aux"] = [[torch.stack([s["aux"][p][k] for s in samples]).to(dev) for k in range(6)] for p in P]
    if not a.no_history:
        E = samples[0]["hist"][0].shape[-1]
        hist, hval, hmot = [], [], []
        for s in samples:
            if s["hist"][0].shape[0] == 0:  # no complete bin yet: one empty, masked bin
                hist.append(torch.zeros(1, len(P), 2, E, dtype=torch.float16))
                hval.append(torch.zeros(1, len(P), 2, dtype=torch.bool))
                hmot.append(torch.zeros(1, len(P), N_MOTION))
            else:
                hist.append(torch.stack([s["hist"][p] for p in P], 1))
                hval.append(torch.stack([s["hvalid"][p] for p in P], 1))
                hmot.append(torch.stack([s["hmotion"][p] for p in P], 1))
        keep = torch.tensor([(i == 0 and "full" in a.slots) or (i == 1 and any(x.startswith("wrist") for x in a.slots))
                             for i in range(2)])
        b["hist"] = pad_stack(hist).transpose(1, 2).to(dev)  # (B, P, H, 2, E)
        b["hvalid"] = (pad_stack(hval, False) & keep).transpose(1, 2).to(dev)
        b["hmotion"] = pad_stack(hmot).transpose(1, 2).to(dev)
        b["htime"] = pad_stack([s["htime"] if s["htime"].numel() else torch.zeros(1) for s in samples]).to(dev)
    recs = [data.recipe[s["dish"]].t for s in samples]
    b["recipe"] = {k: pad_stack([r[k] for r in recs]).to(dev) for k in recs[0]}
    b["rmask"] = pad_stack([torch.ones(len(r["kind"]), dtype=torch.bool) for r in recs], False).to(dev)
    b["prog"] = pad_stack([s["prog"] if s["dish"] == s["true_dish"] else torch.zeros(len(r["kind"]), 2, dtype=torch.bool)
                           for s, r in zip(samples, recs)], False).to(dev)
    if a.vlm_progress:  # the VLM labels refer to the true recipe's steps: none when another dish is used
        b["vprog"] = pad_stack([s["vprog"] if s["dish"] == s["true_dish"] else torch.zeros(len(r["kind"]), 5)
                                for s, r in zip(samples, recs)]).to(dev)
    b["prog_ok"] = torch.tensor([s["dish"] == s["true_dish"] for s in samples], device=dev)
    b["var"] = torch.stack([s["var"] for s in samples]).to(dev)
    b["dish_y"] = torch.tensor([data.dish_index[s["true_dish"]] for s in samples], device=dev)
    z = torch.stack([sum(s["zvec"][p] for p in P) for s in samples])
    b["zvec"] = (F.normalize(z, dim=-1) if not a.no_video else torch.zeros_like(z)).to(dev)
    return b


def option_index(data, s, step_id, text_emb):
    """Index of a step option in the sample's recipe: exact when the recipe is the true one, else the
    most similar step of the (inferred) recipe."""
    R = data.recipe[s["dish"]]
    if s["dish"] == s["true_dish"] and step_id in R.index:
        return R.index[step_id]
    return R.nearest(text_emb)


def item_targets(samples, data, dev):
    """Per field: (row indices in batch, option tensor, answer indices, option recipe indices or None)."""
    out = {}
    for fld in FIELDS:
        rows, opts, ans, oidx = [], [], [], []
        for i, s in enumerate(samples):
            it = s["item"]
            if it is None or fld not in it["questions"]:
                continue
            q = it["questions"][fld]
            rows.append(i)
            ans.append(q["answer_index"])
            if fld == "action":
                opts.append(torch.tensor([ACTIONS.index(o) for o in q["options"]]))
            else:
                keys = q["texts"] if fld == "step" else q["options"]
                opts.append(torch.from_numpy(np.stack([data.temb[k] for k in keys])))
            if fld == "step":
                oidx.append(torch.tensor([option_index(data, s, o, data.temb[t])
                                          for o, t in zip(q["options"], q["texts"])]))
        if rows:
            out[fld] = (torch.tensor(rows, device=dev), torch.stack(opts).to(dev), torch.tensor(ans, device=dev),
                        torch.stack(oidx).to(dev) if oidx else None)
    return out


def score_field(model, o, fld, tg):
    rows, opts, ans, oidx = tg
    q = o["q"][rows, FIELDS.index(fld)]
    if fld == "step" and o["rtok"] is not None:
        return model.score(q, fld, opts, o["rtok"][rows], oidx)
    return model.score(q, fld, opts)


def tf_logits(model, o, samples, stmts, data, dev):
    """Logits for true/false statements: stmts is a list of (row in batch, tf record)."""
    if not stmts:
        return torch.zeros(0, device=dev)
    q = o["q"]
    hid = {f: [] for f in FIELDS}
    rows = {f: [] for f in FIELDS}
    for k, (r, st) in enumerate(stmts):
        for f in FIELDS:
            if f in st["value"]:
                rows[f].append(k)
                hid[f].append((r, st["value"][f]))
    d = q.shape[-1]
    H = {f: torch.zeros(len(stmts), d, device=dev) for f in FIELDS}
    for f in FIELDS:
        if not hid[f]:
            continue
        r_ = torch.tensor([r for r, _ in hid[f]], device=dev)
        qq = q[r_, FIELDS.index(f)]
        if f == "action":
            cand = torch.tensor([ACTIONS.index(v) for _, v in hid[f]], device=dev)
            h = model.tf_hidden(f, qq, cand)
        elif f == "object":
            cand = torch.from_numpy(np.stack([data.temb[v] for _, v in hid[f]])).to(dev)
            h = model.tf_hidden(f, qq, cand)
        else:
            texts, toks = [], []
            for r, v in hid[f]:
                s = samples[r]
                t = data.recipe[s["true_dish"]].steps[data.recipe[s["true_dish"]].index[v]]["text"]
                texts.append(data.temb[t])
                if o["rtok"] is not None:
                    toks.append(o["rtok"][r, option_index(data, s, v, data.temb[t])])
            cand = torch.from_numpy(np.stack(texts)).to(dev)
            h = model.tf_hidden(f, qq, cand, torch.stack(toks) if toks else None)
        H[f][torch.tensor(rows[f], device=dev)] = h
    out = []
    for k, (r, st) in enumerate(stmts):
        if st["kind"] == "whole":
            present = torch.tensor([float(f in st["value"]) for f in FIELDS], device=dev)
            out.append(model.tf_whole(torch.cat([H[f][k] for f in FIELDS] + [present]))[0])
        else:
            out.append(model.tf_out[st["kind"]](H[st["kind"]][k])[0])
    return torch.stack(out)


def random_tf(samples, rng):
    """Training statements drawn on the fly from training items, built like build_tf_items."""
    stmts, ys = [], []
    for r, s in enumerate(samples):
        it = s["item"]
        if it is None:
            continue
        qs = it["questions"]
        have = [k for k in FIELDS if k in qs]
        if not have:
            continue
        truth = {k: qs[k]["options"][qs[k]["answer_index"]] for k in have}
        wrong = {k: [o for i, o in enumerate(qs[k]["options"]) if i != qs[k]["answer_index"]] for k in have}
        for kind in have + ["whole"]:
            label = rng.random() < 0.5
            if kind == "whole":
                v = dict(truth)
                if not label:
                    sw = rng.choice(have)
                    v[sw] = rng.choice(wrong[sw])
            else:
                v = {kind: truth[kind] if label else rng.choice(wrong[kind])}
            stmts.append((r, {"kind": kind, "value": v}))
            ys.append(label)
    return stmts, ys


def progress_loss(model, o, b):
    lg = model.progress(o["rtok"])  # (B, S, 2)
    m = b["rmask"] & b["prog_ok"][:, None]
    loss = F.binary_cross_entropy_with_logits(lg[m], b["prog"][m].float())
    return loss + F.binary_cross_entropy_with_logits(model.var_progress(o["var"]), b["var"].float())


def aux_loss(model, steps, b, samples, data, a):
    losses = {}
    B = steps.shape[0]
    if "dense" in a.aux:
        tot = {k: [] for k in ("verb", "hands", "look", "step", "obj")}
        for p, (verb, hands, look, step, obj, _) in enumerate(b["aux"]):
            h = steps[:, p]
            for k, head, y in (("verb", model.aux_verb, verb), ("hands", model.aux_hands, hands),
                               ("look", model.aux_look, look)):
                if (y >= 0).any():
                    tot[k].append(F.cross_entropy(head(h)[y >= 0], y[y >= 0]))
            z = F.normalize(model.aux_step(h), dim=-1)
            for bi in range(B):
                yb = step[bi]
                if (yb >= 0).any():
                    se = data.recipe[samples[bi]["true_dish"]].t["text"].to(h.device)
                    cand = torch.cat([se, F.normalize(model.aux_nostep, dim=0)[None]], 0)
                    lg = model.logit_scale.exp() * z[bi] @ cand.T
                    tot["step"].append(F.cross_entropy(lg[yb >= 0], yb[yb >= 0]))
            ok = obj >= 0
            if ok.any() and len(data.dense_objs):
                uniq, inv = obj[ok].unique(return_inverse=True)
                cand = data.obj_emb.to(h.device)[uniq]
                zo = F.normalize(model.aux_obj(h[ok]), dim=-1)
                tot["obj"].append(F.cross_entropy(model.logit_scale.exp() * zo @ cand.T, inv))
        for k, v in tot.items():
            if v:
                losses["dense_" + k] = torch.stack(v).mean()
    if "gaze" in a.aux:
        gl = []
        for p, a6 in enumerate(b["aux"]):
            g = a6[5]
            ok = torch.isfinite(g).all(-1)
            if ok.any():
                gl.append(F.smooth_l1_loss(model.aux_gaze(steps[:, p][ok]), g[ok] / 0.5))
        if gl:
            losses["gaze"] = torch.stack(gl).mean()
    return losses


def off_targets(samples, dev):
    rows, y = [], []
    for i, s in enumerate(samples):
        it = s["item"]
        if it is not None:
            rows.append(i)
            y.append([it.get("match") == "none", it.get("off_graph") == VARIATION])
    return torch.tensor(rows, device=dev), torch.tensor(y, dtype=torch.float32, device=dev)


# ------------------------------------------------------------------------------------ train/eval

def auroc(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, float)
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    r = np.empty(len(p))
    r[np.argsort(p, kind="mergesort")] = np.arange(1, len(p) + 1)
    for v in np.unique(p):
        t = p == v
        r[t] = r[t].mean()
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def rank_of(scores, answer):
    """(1-based rank of the answer among all candidates, ties counted against it; number of candidates)."""
    scores = scores.float()
    return int((scores >= scores[answer]).sum().item()), int(scores.numel())


def evaluate(model, data, items, a, dev, mode="given"):
    """mode: given (true recipe) or inferred (recipe of the top-1 predicted dish)."""
    model.eval()
    preds, right = [], {f: [] for f in FIELDS}
    prog = {"started": ([], []), "active": ([], []), "var_started": ([], []), "var_active": ([], [])}
    off = {"offrecipe": ([], []), "variation": ([], [])}
    blocked, ranks = [], {f: [] for f in FIELDS}
    dish = {"r1": [], "r5": [], "minutes": [], "same": [], "prior_r1": [], "prior_r5": []}
    tf = []
    with torch.no_grad():
        for i in range(0, len(items), a.batch):
            chunk = items[i:i + a.batch]
            samples = [data.sample(it["recording_id"], it["cutoff_time"] - a.gap, it) for it in chunk]
            b = collate(samples, data, a, dev)
            o = model(b)
            dl = model.dish_logits(o["dish"], data.dish_emb.to(dev), b["zvec"])
            top = dl.topk(5, dim=1).indices.cpu()
            ptop = (b["zvec"] @ data.dish_emb.to(dev).T).topk(5, dim=1).indices.cpu()  # zero-shot prior alone
            use = ptop if a.dish_source == "prior" else top  # dish that picks the inferred recipe
            for bi, s in enumerate(samples):
                y = data.dish_index[s["true_dish"]]
                dish["r1"].append(int(top[bi, 0]) == y)
                dish["r5"].append(y in top[bi].tolist())
                dish["prior_r1"].append(int(ptop[bi, 0]) == y)
                dish["prior_r5"].append(y in ptop[bi].tolist())
                dish["minutes"].append(s["minutes"])
            if mode == "inferred" and not a.no_recipe:
                for bi, s in enumerate(samples):
                    s["dish"] = data.dishes[int(use[bi, 0])]
                    dish["same"].append(s["dish"] == s["true_dish"])
                b = collate(samples, data, a, dev)
                o = model(b)
            tg = item_targets(samples, data, dev)
            rec = [{"item_id": it["item_id"], "dish_pred": data.dishes[int(use[bi, 0])]} for bi, it in enumerate(chunk)]
            for fld in FIELDS:
                if fld not in tg:
                    continue
                lg = score_field(model, o, fld, tg[fld])
                pr = lg.argmax(1)
                for r, p_, y, l in zip(tg[fld][0].tolist(), pr.tolist(), tg[fld][2].tolist(), lg.tolist()):
                    rec[r][fld] = {"pred": p_, "answer": y, "logits": [round(v, 4) for v in l]}
                    right[fld].append(p_ == y)
                    if fld == "step" and p_ != y:
                        blocked.append(chunk[r]["questions"]["step"]["sources"][p_].startswith("blocked"))
            rows, oy = off_targets(samples, dev)
            op = torch.sigmoid(model.offrecipe(o["q"][rows, 0])).cpu()
            for k, name in enumerate(off):
                off[name][0].extend(oy[:, k].bool().tolist())
                off[name][1].extend(op[:, k].tolist())
            if mode == "given":
                for bi, s in enumerate(samples):  # open ranking over every candidate
                    it, R = s["item"], data.recipe[s["dish"]]
                    qs, ans = it["questions"], it["answer"]
                    if "step" in qs and ans.get("step_id") in R.index:
                        z = F.normalize(model.to_text["step"](o["q"][bi, 0]), dim=-1)
                        sc = model.logit_scale.exp() * R.t["text"].to(dev) @ z
                        if o["rtok"] is not None:
                            tok = o["rtok"][bi, :len(R.ids)]
                            sc = sc + model.step_tok(torch.cat([o["q"][bi, 0].expand_as(tok), tok], -1))[:, 0]
                        ranks["step"].append(rank_of(sc, R.index[ans["step_id"]]))
                        rec[bi]["step"]["rank"] = ranks["step"][-1]
                    if "action" in qs:
                        ranks["action"].append(rank_of(model.action_head(o["q"][bi, 1]), ACTIONS.index(ans["action"])))
                        rec[bi]["action"]["rank"] = ranks["action"][-1]
                    if "object" in qs and ans.get("object"):
                        pool = data.pool[s["rid"]]
                        pe = torch.from_numpy(np.stack([data.temb[x] for x in pool])).to(dev)
                        z = F.normalize(model.to_text["object"](o["q"][bi, 2]), dim=-1)
                        ranks["object"].append(rank_of(pe @ z, pool.index(ans["object"])))
                        rec[bi]["object"]["rank"] = ranks["object"][-1]
                if o["rtok"] is not None:
                    pp = torch.sigmoid(model.progress(o["rtok"])).cpu()
                    vp = torch.sigmoid(model.var_progress(o["var"])).cpu()
                    for bi, s in enumerate(samples):
                        S = len(data.recipe[s["dish"]].ids)
                        for k, name in enumerate(("started", "active")):
                            prog[name][0].extend(s["prog"][:S, k].tolist())
                            prog[name][1].extend(pp[bi, :S, k].tolist())
                            prog["var_" + name][0].append(bool(s["var"][k]))
                            prog["var_" + name][1].append(float(vp[bi, k]))
                        rec[bi]["progress"] = {"started": [round(v, 3) for v in pp[bi, :S, 0].tolist()],
                                               "active": [round(v, 3) for v in pp[bi, :S, 1].tolist()],
                                               "target_started": s["prog"][:S, 0].int().tolist(),
                                               "target_active": s["prog"][:S, 1].int().tolist(),
                                               "variation": [round(float(v), 3) for v in vp[bi]]}
                stmts = [(bi, st) for bi, it in enumerate(chunk) for st in data.tf.get(it["item_id"], [])]
                if stmts:
                    tl = tf_logits(model, o, samples, stmts, data, dev).cpu().tolist()
                    for (bi, st), l in zip(stmts, tl):
                        tf.append({"tf_id": st["tf_id"], "pair_id": st["pair_id"], "kind": st["kind"],
                                   "label": st["label"], "logit": round(l, 4)})
            for r in rec:
                r["all"] = all(r[f]["pred"] == r[f]["answer"] for f in FIELDS if f in r)
            preds += rec
    acc = {f: float(np.mean(v)) if v else float("nan") for f, v in right.items()}
    acc["all"] = float(np.mean([r["all"] for r in preds])) if preds else float("nan")
    acc["mean"] = float(np.nanmean([acc[f] for f in FIELDS]))
    acc["step_wrong_blocked"] = float(np.mean(blocked)) if blocked else float("nan")
    acc["dish_r1"] = float(np.mean(dish["r1"]))
    acc["dish_r5"] = float(np.mean(dish["r5"]))
    acc["dish_prior_r1"] = float(np.mean(dish["prior_r1"]))
    acc["dish_prior_r5"] = float(np.mean(dish["prior_r5"]))
    mins = np.array(dish["minutes"])
    for lo, hi in ((0, 5), (5, 15), (15, 1e9)):
        sel = (mins >= lo) & (mins < hi)
        if sel.any():
            acc[f"dish_r1_{lo}-{hi if hi < 1e9 else 'end'}min"] = float(np.mean(np.array(dish["r1"])[sel]))
    for f, rs in ranks.items():
        if rs:
            r = np.array([x[0] for x in rs])
            acc[f"{f}_r1"] = float(np.mean(r == 1))
            acc[f"{f}_r5"] = float(np.mean(r <= 5))
            acc[f"{f}_mrr"] = float(np.mean(1.0 / r))
            acc[f"{f}_cands"] = float(np.mean([x[1] for x in rs]))
            acc[f"{f}_top5_ranks"] = [int((r == k).sum()) for k in range(1, 6)]
    for name, (y, p) in list(prog.items()) + list(off.items()):
        if y:
            acc[f"{name}_auroc"] = auroc(y, p)
            acc[f"{name}_pos"] = int(np.sum(y))
    for k in TF_KINDS:
        sel = [t for t in tf if t["kind"] == k]
        if sel:
            acc[f"tf_{k}_auroc"] = auroc([t["label"] for t in sel], [t["logit"] for t in sel])
    return acc, preds, tf


def tf_report(dev_tf, test_tf):
    """Threshold per kind chosen on dev (best accuracy); accuracy, pair accuracy and AUROC on both."""
    out = {}
    for k in TF_KINDS:
        d = [t for t in dev_tf if t["kind"] == k]
        if not d:
            continue
        cands = sorted({t["logit"] for t in d})
        thr = max(cands + [0.0], key=lambda c: np.mean([(t["logit"] >= c) == t["label"] for t in d]))
        for split, rows in (("dev", d), ("test", [t for t in test_tf if t["kind"] == k])):
            if not rows:
                continue
            ok = {t["tf_id"]: (t["logit"] >= thr) == t["label"] for t in rows}
            pairs = {}
            for t in rows:
                pairs.setdefault(t["pair_id"], []).append(ok[t["tf_id"]])
            out[f"{split}_{k}"] = {"acc": round(float(np.mean(list(ok.values()))), 4),
                                   "pair_acc": round(float(np.mean([all(v) for v in pairs.values() if len(v) == 2])), 4),
                                   "auroc": round(auroc([t["label"] for t in rows], [t["logit"] for t in rows]), 4),
                                   "n": len(rows), "threshold": round(float(thr), 4)}
    return out


def rounded(acc):
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in acc.items()}


def pick_device():
    import os
    if os.environ.get("CS7170_DEVICE"):
        return os.environ["CS7170_DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def eval_only(a):
    """Score a trained run in inferred mode with the chosen dish source; no training. Writes
    pred_{dev,test}_inferred_<source>.jsonl and summary_<source>.json to OUT (the run folder is not touched)."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"args_{a.dish_source}.json").write_text(json.dumps(vars(a), indent=1))
    torch.manual_seed(a.seed)
    dev = pick_device()
    data = Data(a)
    model = Model(a).to(dev)
    model.load_state_dict(torch.load(Path(a.from_run) / "best.pt", map_location=dev))
    summary = {"from_run": a.from_run, "dish_source": a.dish_source}
    for s in ("dev", "test"):
        items = [it for it in data.items if it["split"] == s]
        acc, preds, _ = evaluate(model, data, items, a, dev, "inferred")
        key = f"{s}_inferred"
        summary[key] = rounded(acc)
        summary[key]["n"] = len(items)
        with open(out / f"pred_{key}_{a.dish_source}.jsonl", "w") as f:
            for r in preds:
                f.write(json.dumps(r) + "\n")
    (out / f"summary_{a.dish_source}.json").write_text(json.dumps(summary, indent=1))
    print("summary", json.dumps(summary), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", help="required unless --from-run")
    ap.add_argument("--tf-items", default="runs/tf_v1/items.jsonl", help="true/false statements for evaluation")
    ap.add_argument("--feats", help="required unless --from-run")
    ap.add_argument("--dense", default="runs/dense/qwen8b")
    ap.add_argument("--sensors", default="runs/sensors")
    ap.add_argument("--graphs", default="labels/recipes/graphs")
    ap.add_argument("--imap", default="labels/recipes/instruction_map", help="targets only")
    ap.add_argument("--model", default="google/siglip2-so400m-patch14-384", help="for the text embeddings")
    ap.add_argument("--text-cache", default=None, help="text embedding cache (default OUT/text_emb.npz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=32, help="seconds of recent video before the cutoff")
    ap.add_argument("--gap", type=float, default=1.0, help="window ends this many seconds before speech")
    ap.add_argument("--jitter", type=float, default=2.0, help="train only: move the window end back up to this")
    ap.add_argument("--hist-bin", type=float, default=10.0, help="history bin length (s)")
    ap.add_argument("--max-hist", type=int, default=360, help="most recent history bins kept")
    ap.add_argument("--min-dense", type=int, default=8, help="dense step labels (time steps) to count as started")
    ap.add_argument("--active-window", type=float, default=30.0, help="seconds of dense labels that count as active")
    ap.add_argument("--var-window", type=float, default=120.0, help="seconds a variation counts as active")
    ap.add_argument("--progress-weight", type=float, default=1.0)
    ap.add_argument("--dish-weight", type=float, default=0.5)
    ap.add_argument("--offrecipe-weight", type=float, default=0.5)
    ap.add_argument("--tf-weight", type=float, default=0.5)
    ap.add_argument("--progress-oracle", action="store_true", help="true progress as input (upper bound)")
    ap.add_argument("--vlm-progress", action="store_true",
                    help="progress features from the dense VLM step labels as input (video only; the VLM saw the "
                         "true recipe, so this is a given-recipe input)")
    ap.add_argument("--no-recipe", action="store_true")
    ap.add_argument("--no-history", action="store_true")
    ap.add_argument("--no-motion", action="store_true")
    ap.add_argument("--views", default="leader,helper")
    ap.add_argument("--slots", default="full,wrist_l,wrist_r", help="or full / wrist_l,wrist_r")
    ap.add_argument("--aux", default="dense,gaze", help="comma list of dense, gaze; or none")
    ap.add_argument("--aux-weight", type=float, default=0.3)
    ap.add_argument("--aux-windows", type=int, default=16, help="random target-only windows added to each batch")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--token-drop", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dish-source", choices=("model", "prior"), default="model",
                    help="dish that picks the recipe in inferred mode: the trained dish head or the zero-shot prior")
    ap.add_argument("--from-run", default=None,
                    help="evaluate only: load RUN/args.json and RUN/best.pt, score inferred mode on dev and test")
    a = ap.parse_args()
    if not a.from_run and not (a.items and a.feats):
        ap.error("--items and --feats are required (unless --from-run)")
    a.views = a.views.split(",")
    a.slots = a.slots.split(",")
    a.aux = [] if a.aux == "none" else a.aux.split(",")
    if a.from_run:
        keep = {"out", "from_run", "dish_source", "batch"}
        for k, v in json.loads((Path(a.from_run) / "args.json").read_text()).items():
            if k not in keep:
                setattr(a, k, v)
    if a.dish_source == "prior" and a.no_video:
        ap.error("--dish-source prior needs video features (the prior is image-text similarity)")
    if a.from_run:
        return eval_only(a)
    if a.no_recipe:
        a.progress_weight, a.progress_oracle, a.vlm_progress = 0.0, False, False
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = pick_device()

    data = Data(a)
    by = {s: [it for it in data.items if it["split"] == s] for s in ("train", "dev", "test")}
    print({s: len(v) for s, v in by.items()}, f"tf statements for {len(data.tf)} items", flush=True)
    train_rids = sorted({it["recording_id"] for it in by["train"]})
    # random target-only windows stay inside the training part of a session: a session that also has
    # dev or test items (within-session splits) is sampled only up to its last train cutoff
    split_rids = {it["recording_id"] for it in by["dev"] + by["test"]}
    aux_end = {rid: data.T[rid] / HZ for rid in train_rids}
    for rid in split_rids & set(aux_end):
        aux_end[rid] = max(it["cutoff_time"] - a.gap for it in by["train"] if it["recording_id"] == rid)
    model = Model(a).to(dev)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters on {dev}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = math.ceil(len(by["train"]) / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * steps_per_epoch, pct_start=0.1)
    log = open(out / "log.jsonl", "w")
    best, best_ep = -1.0, -1
    dish_emb = data.dish_emb.to(dev)
    train_dish_mask = data.train_dish_mask.to(dev)
    for ep in range(a.epochs):
        model.train()
        t0 = time.time()
        order = random.sample(by["train"], len(by["train"]))
        sums = {}
        for i in range(0, len(order), a.batch):
            samples = [data.sample(it["recording_id"], it["cutoff_time"] - a.gap - random.uniform(0, a.jitter), it)
                       for it in order[i:i + a.batch]]
            for _ in range(a.aux_windows):
                rid = random.choice(train_rids)
                samples.append(data.sample(rid, random.uniform(min(a.window / 2, aux_end[rid]), aux_end[rid])))
            b = collate(samples, data, a, dev)
            o = model(b)
            losses = {}
            for fld, tg in item_targets(samples, data, dev).items():
                losses[fld] = F.cross_entropy(score_field(model, o, fld, tg), tg[2])
            if a.dish_weight:
                dl = model.dish_logits(o["dish"], dish_emb, b["zvec"]).masked_fill(~train_dish_mask, float("-inf"))
                losses["dish"] = a.dish_weight * F.cross_entropy(dl, b["dish_y"])
            if o["rtok"] is not None and a.progress_weight:
                losses["progress"] = a.progress_weight * progress_loss(model, o, b)
            rows, oy = off_targets(samples, dev)
            if a.offrecipe_weight and len(rows):
                losses["offrecipe"] = a.offrecipe_weight * F.binary_cross_entropy_with_logits(
                    model.offrecipe(o["q"][rows, 0]), oy)
            if a.tf_weight:
                stmts, ys = random_tf(samples, rng)
                if stmts:
                    losses["tf"] = a.tf_weight * F.binary_cross_entropy_with_logits(
                        tf_logits(model, o, samples, stmts, data, dev), torch.tensor(ys, dtype=torch.float32, device=dev))
            if a.aux:
                for k, v in aux_loss(model, o["steps"], b, samples, data, a).items():
                    losses[k] = a.aux_weight * v
            loss = sum(losses.values())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + v.item() / steps_per_epoch
        dacc, _, _ = evaluate(model, data, by["dev"], a, dev)
        rec = {"epoch": ep, "loss": {k: round(v, 4) for k, v in sums.items()}, "dev": rounded(dacc),
               "sec": round(time.time() - t0, 1)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        if dacc["mean"] > best:
            best, best_ep = dacc["mean"], ep
            torch.save(model.state_dict(), out / "best.pt")
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    summary = {"best_epoch": best_ep}
    tfs = {}
    for mode in ("given", "inferred") if not a.no_recipe else ("given",):
        for s in ("dev", "test"):
            acc, preds, tf = evaluate(model, data, by[s], a, dev, mode)
            key = s if mode == "given" else f"{s}_inferred"
            summary[key] = rounded(acc)
            summary[key]["n"] = len(by[s])
            with open(out / f"pred_{key}.jsonl", "w") as f:
                for r in preds:
                    f.write(json.dumps(r) + "\n")
            if mode == "given":
                tfs[s] = tf
                with open(out / f"tf_{s}.jsonl", "w") as f:
                    for r in tf:
                        f.write(json.dumps(r) + "\n")
    if tfs.get("dev"):
        summary["tf"] = tf_report(tfs["dev"], tfs.get("test", []))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("summary", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
