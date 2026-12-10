# CLAUDE.md

Guidance for Claude Code (and anyone else) working in this repository.

## Project

Predict the leader's next instruction (recipe step, action, object; each a five-option question) from muted
egocentric video of both cooks plus the recipe, on CoMind. Speech is used only to make the labels, never as
model input. See README.md for the test, the pipeline and the results so far.

## Layout

- `scripts/`: every pipeline stage, one script each (table in README.md). Cluster wrappers in `scripts/cluster/`
  and `scripts/*.sh`.
- `labels/recipes/graphs/`: generic recipe task graphs, one per dish (written from the dish name only).
- `labels/recipes/subactions/`: generic sub-action scripts per recipe step.
- `splits/`: session-level train, dev and test split.
- `schemas/`: JSON schema for the coordination labels.
- `docs/`: proposal, results, label schema, related work.
- `runs/`, `data/`: experiment outputs and raw data, git-ignored.

## Rules for this repo

- The repo is public. Commit code, recipe graphs, schemas and docs only. Never commit CoMind video,
  annotations or transcripts, labels derived from the transcripts (seed labels, thoughts, instruction map),
  frames, cached features, or model outputs that quote speech. `.gitignore` covers the usual paths; check
  `git status` before every commit.
- No participant identifiers beyond the CoMind recording ids, and no personal details in code or docs.
- Do not use em dashes in files.
- Commit or push only when asked. Do not add AI co-author lines to commits.
- Labels are training targets only. Nothing derived from speech (instruction map, progress state from earlier
  instructions) may be a model input at test time; anything that uses it is reported as an oracle condition.
- Splits are by session. Choose models and thresholds on dev; score test once, at the end.
- Report paired tests (McNemar) when comparing two models on the same items, and state n.

## Running

- Python 3.10+, PyTorch, transformers, PyAV, numpy. Run scripts with `python -I`.
- Each script documents its own usage in its docstring.
- Main stages after the labels exist:
  1. `scripts/build_mc_items.py`: build the multiple-choice items.
  2. `scripts/cache_features.py decode`, then `encode`: cache SigLIP2 features for the 2 Hz frames and wrist
     crops.
  3. `scripts/train_intent.py`: train and score the intent model. Ablations are flags (`--views`, `--slots`,
     `--aux`, `--arch`, `--no-video`).

## Cluster (Northeastern Explorer)

- Submit every course job with `--account=cs7170.202710`, including self-resubmitting workers.
- Heavy work goes through `srun` or `sbatch`, never on the login node.
- Do not cancel or disturb jobs that are not yours to manage.
- Keep data and outputs on scratch, which is purged monthly; keep anything that matters in the repo or
  elsewhere.
- If the gpu partitions hit the per-user submit limit, `courses-gpu` (P100/V100, 1 day max, 2 running jobs per
  user) is the fallback.
- Ask before deleting anything, locally or on the cluster.
