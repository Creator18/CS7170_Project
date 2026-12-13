"""Exploratory, zero-shot only: blind vs video (Qwen3-VL, scripts/blind_llm.py), step accuracy, same and
changed, with the test plan methods (exact session-level sign-flip, McNemar, session bootstrap CI with
10,000 resamples, seed 7170). Imports compare() and friends from the committed test_plan_analysis.py.
Reliable = not in make_split.py NOT_TESTABLE. Diff = video minus blind. Read-only; writes --out.
"""
import argparse, ast, importlib.util, json, sys
from pathlib import Path

ap = argparse.ArgumentParser()
for k in ("items", "tpa", "make-split", "out"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--blind", action="append", required=True)
ap.add_argument("--video", action="append", required=True)
a = ap.parse_args()
a.boot, a.boot_seed = 10000, 7170
spec = importlib.util.spec_from_file_location("tpa", a.tpa)
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
tree = ast.parse(Path(a.make_split).read_text(encoding="utf-8"))
bad = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
       and any(getattr(t, "id", "") == "NOT_TESTABLE" for t in n.targets)][0]
items = {}
for l in open(a.items, encoding="utf-8"):
    it = json.loads(l)
    if it["recording_id"][:8] not in bad:
        items[it["item_id"]] = it

def load(paths):
    out = {}
    for p in paths:
        for i, r in T.read_jsonl(p).items():
            if i in items:
                if i in out:
                    sys.exit(f"duplicate {i}")
                out[i] = T.zeroshot_right(r, items[i])
    return out

B, V = load(a.blind), load(a.video)
lines = ["Exploratory, zero-shot only. A = video_w32, B = blind; diff = video minus blind. Reliable sessions only.",
         f"bootstrap {a.boot} resamples, seed {a.boot_seed}; sign-flip exact over sessions; McNemar exact.", ""]
for name, splits in (("(a) train, reliable", {"train"}), ("(b) train+dev+test, reliable", {"train", "dev", "test"})):
    sub = {i: it for i, it in items.items() if it["split"] in splits}
    miss = sum(1 for i in sub if i not in B or i not in V)
    sess = len({it["recording_id"] for it in sub.values()})
    lines.append(f"{name}: {len(sub)} items, {sess} sessions, missing predictions {miss}")
    for g in ("same", "changed", "all"):
        r = T.compare(f"video vs blind {name[:3]}", V, B, sub, "step", g, a)
        lines.append("  " + T.fmt(r) + f"  [exact: sign-flip {r['p']:.2g}, McNemar {r['p_mc']:.2g}]")
    lines.append("")
Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
