# CLAUDE.md

Guidance for Claude Code (and anyone else) working in this repository.

## Project

Predict the leader's next instruction (recipe step, action, object) from muted egocentric video of both cooks,
on CoMind. Speech is used only to make the labels, never as model input. The model also has to work out which
dish is being cooked, how far along the recipe the cooks are, and when they leave the recipe. See README.md
for the test and the pipeline, docs/results.md for the zero-shot results.

## Layout

- `scripts/`: every pipeline stage, one script each (table in README.md). Cluster wrappers in
  `scripts/cluster/` and `scripts/*.sh`.
- `labels/recipes/graphs/`: generic recipe task graphs, one per dish (written from the dish name only).
- `labels/recipes/subactions/`: generic sub-action scripts per recipe step (from the graphs only).
- `splits/`: session-level train, dev and test split. No test dish appears in train.
- `schemas/`: JSON schema for the coordination labels.
- `docs/`: proposal, results, label schema, related work.
- `runs/`, `data/`: experiment outputs and raw data, git-ignored.

## Status (December 2026)

Done:
- Multiple-choice items (`runs/mc_v2`, `scripts/build_mc_items.py`) and true/false items built from them
  (`runs/tf_v1`, `scripts/build_tf_items.py`).
- Zero-shot Qwen3-VL baselines (docs/results.md).
- Dense per-2-s labels from a VLM (`scripts/dense_subactions.py`), checked against CoMind
  (`scripts/eval_dense_vs_comind.py`). A hand-check of these labels is in progress.
- Sensor tracks: gaze, hands, head at 2 Hz on the video clock (`scripts/sensor_tracks.py`).
- SigLIP2 features for all 110 videos: full frame plus left and right wrist crops at 2 Hz
  (`scripts/cache_features.py`).
- The training script `scripts/train_intent.py`: dish recognition (zero-shot prior plus learned correction),
  a recipe-progress tracker, a variation token for off-recipe steps, hand and head motion inputs, and the
  three evaluations (multiple choice, true/false, open ranking), with given and inferred recipes.
  Only 3-epoch smoke tests so far.

Next (in order):
1. Run the experiment grid: `scripts/cluster/run_experiments.sh` (12 configs x 3 seeds, see
   `scripts/cluster/configs.txt`). Collect with `scripts/collect_runs.py`.
2. Read the grid on dev: which inputs matter (video, recipe, history, motion, each person, wrist vs frame), how
   much true progress would add (`progress_oracle`), and the cost of inferring the recipe (`*_inferred`).
   Then score test once for the configs to report, with paired tests against zero-shot.
3. Cue-type split of the results (what kind of visible cue precedes each instruction).
4. A helper ("self") model that acts on the prediction.

## Running the training

On Explorer, with the data root (features, labels, env, text-embedding cache) at `CS7170_ROOT`. If you are
using a teammate's shared copy, set `CS7170_ROOT` to that folder; it only needs read access.

```
export CS7170_ROOT=/path/to/shared/cs7170
bash scripts/cluster/run_experiments.sh                        # full grid on courses-gpu
EXTRA="--epochs 1" SEEDS=0 CONFIGS=main bash scripts/cluster/run_experiments.sh   # quick check first
python -I scripts/collect_runs.py /scratch/$USER/cs7170/runs/train
```

- Runs write to `/scratch/$USER/cs7170/runs/train/<config>/seed<k>/` (set `OUT` to change). A run with a
  `summary.json` is skipped if resubmitted.
- One run is about 12 to 15 min on one GPU (data loading about 3 min, about 12 s per epoch x 40).
- Each `summary.json` holds `dev`, `test`, `dev_inferred`, `test_inferred` and `tf`. Key fields: `step`,
  `action`, `object`, `all` (multiple choice); `*_r1`, `*_r5`, `*_mrr` (open ranking over all candidates);
  `dish_r1` and `dish_prior_r1` (model vs zero-shot prior); `started_auroc`, `active_auroc` (progress);
  `offrecipe_auroc`, `variation_auroc`; `step_wrong_blocked` (wrong step answers that pick a step whose
  prerequisites are not done); `tf` (accuracy, pair accuracy, AUROC per statement kind).
- `pred_*.jsonl` hold per-item predictions for paired tests.

Smoke-test reference (3 epochs, seed 0, test): step 48.1%, action 37.6%, object 38.1%, all three 8.9%;
inferred recipe step 45.2%; dish top-1 40.8% (zero-shot prior alone 57%); started AUROC 0.90. Zero-shot
Qwen3-VL with video: 48.9%, 34.4%, 39.4%, 8.9%.

## Rules for this repo

- The repo is public. Commit code, recipe graphs, schemas and docs only. Never commit CoMind video,
  annotations or transcripts, labels derived from the transcripts (seed labels, thoughts, instruction map,
  dish evidence, schema examples), frames, cached features, or model outputs that quote speech. Check
  `git status` before every commit.
- No participant identifiers beyond the CoMind recording ids, no personal details or personal cluster paths in
  code or docs (use `CS7170_ROOT`, `$USER`).
- Do not use em dashes in files.
- Commit or push only when asked. Do not add AI co-author lines to commits.
- Labels are training targets only. Nothing derived from speech (instruction map, progress state from earlier
  instructions) may be a model input at test time; anything that uses it is reported as an oracle condition.
- Splits are by session. Choose models and thresholds on dev; score test once, at the end.
- Report paired tests (McNemar) when comparing two models on the same items, and state n.

## Running other stages

- Python 3.10+, PyTorch, transformers, PyAV, numpy. Run scripts with `python -I`.
- Each script documents its own usage in its docstring.
- Order after the labels exist: `build_mc_items.py`, `build_tf_items.py`, `sensor_tracks.py`,
  `cache_features.py decode` then `encode`, `dense_subactions.py`, then `train_intent.py`.

## Cluster (Northeastern Explorer)

- Submit every course job with `--account=cs7170.202710`, including self-resubmitting workers.
- Heavy work goes through `srun` or `sbatch`, never on the login node.
- Do not cancel or disturb jobs that are not yours to manage.
- Keep data and outputs on scratch, which is purged monthly; keep anything that matters in the repo or
  elsewhere.
- If the gpu partitions hit the per-user submit limit, `courses-gpu` (P100/V100, 1 day max, 2 running jobs per
  user) is the fallback.
- Ask before deleting anything, locally or on the cluster.
