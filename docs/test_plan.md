# Test plan

Fixed before the test split is scored. The sequence below is final: nothing on test is run, read or reported
before it, and test is scored once. Every choice here was made on dev. `scripts/test_plan_analysis.py` runs
the whole sequence on one split.

## Data and grouping

- Items: multiple-choice items in `runs/mc_v2/items.jsonl`, split by session.
- Changed rule, per question: an item is **same** if its answer equals the answer of the session's previous
  instruction for that field (`previous` in items.jsonl), otherwise **changed**. The first instruction of a
  session has no previous one and counts as changed. For step this compares `step_id`.
- Step items per group, counted from items.jsonl with this rule:

  | split | sessions | same | changed | of which first in session |
  |---|---|---|---|---|
  | dev | 6 | 39 | 50 | 5 |
  | test | 11 | 56 | 79 | 11 |

- Seed combining: each trained config has seeds 0, 1 and 2. If, for every seed and question, argmax of the
  stored logits reproduces the stored pred (first index wins ties) and the answers agree across seeds, the
  combined pick is argmax of the logits averaged over seeds; otherwise a majority vote over the seeds' picks,
  ties going to the lowest seed. Dish picks are combined by majority vote, ties to the lowest seed.

## Statistics

- Accuracy is pooled over items in the group.
- **Session-level paired bootstrap.** Resample the split's sessions with replacement, keeping each session's
  items together (sessions with at least one item in the group). 10,000 resamples, numpy
  `default_rng(7170)`, restarted for each comparison. In each resample, difference = accuracy of A minus
  accuracy of B over the pooled items. p = 2 x the smaller of the shares of resampled differences <= 0 and
  >= 0, capped at 1. The 95% interval is the 2.5th and 97.5th percentiles.
- **McNemar**, exact two-sided (`scripts/paired_tests.py`), reported alongside with n and the discordant
  counts. The decision uses the bootstrap p.

## 1. Primary

- **no_recipe vs novideo_norecipe** (no_video with `--no-recipe`), step accuracy on **changed** steps,
  seed-combined, given-recipe mode.
- Two-sided, uncorrected, alpha 0.05, p from the session-level paired bootstrap; McNemar reported alongside.
- Test n: 79 items, 11 sessions.

## 2. Secondary (only if the primary passes)

Tested only if the primary has p < 0.05. Holm step-down at 0.05 within this family of six:

1. main vs no_video, step, same steps
2. main vs no_video, step, changed steps
3. main vs zero-shot Qwen3-VL with video, step, same steps
4. main vs zero-shot Qwen3-VL with video, step, changed steps
5. no_recipe vs novideo_norecipe, step, same steps
6. main in inferred-recipe mode: dish top-1 vs the zero-shot dish prior (all items in the split)

Each uses the bootstrap p and reports McNemar alongside. Main, no_video and the two no-recipe configs are
seed-combined; the zero-shot run has one pass.

Main in inferred-recipe mode: step accuracy is reported (same, changed, all), not tested.

If the primary fails, all six are exploratory: effect sizes, bootstrap intervals and raw p, no claims.

Open item for hypothesis 6: `pred_*.jsonl` holds the model's dish pick per item but not the prior's. The
prior (cosine of the mean image embedding with each dish name) does not depend on the seed, so its per-item
pick has to be exported once before test is scored; until then the script reports only the summary dish
rates and leaves hypothesis 6 untested, and Holm runs over the five that remain, flagged as incomplete.

## 3. Exploratory

Everything else: action, object and all three; the other grid configs; the lead-time and settings sweeps; the
cue-type split; inferred-recipe step accuracy. Reported as effect sizes, bootstrap intervals and raw p, with
no claims.

Once the two-person audit of the labels is done: rerun the primary and secondary comparisons on the items
where both auditors agree the speaker is right, as an exploratory check.

## Dev rehearsal

The script was run on dev only to check it end to end. Dev results are exploratory by construction (dev was
used to choose this plan) and are not part of the test result.
