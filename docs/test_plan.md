# Test plan

Fixed before the test split is scored. The sequence below is final: nothing on test is run, read or reported
before it, and test is scored once. Every choice here was made on dev. `scripts/test_plan_analysis.py` runs
the whole sequence on one split.

## Data and grouping

- Items: multiple-choice items in `runs/mc_v2/items.jsonl`, split by session.
- Changed rule, per question: an item is **same** if its answer equals the answer of the session's previous
  instruction for that field (`previous` in items.jsonl), otherwise **changed**. The first instruction of a
  session has no previous one and counts as changed. For step this compares `step_id`.
- Step items per group, counted from items.jsonl (labels only) with this rule. k is the number of sessions
  with at least one item in the group.

  | split | sessions | same: items (k) | changed: items (k) | changed items per session | first in session |
  |---|---|---|---|---|---|
  | dev | 6 | 39 (6) | 50 (6) | 5 to 12 | 5 |
  | test | 11 | 56 (9) | 79 (**11**) | 2 to 13 | 11 |

- Seed combining: each trained config has seeds 0, 1 and 2. If, for every seed and question, argmax of the
  stored logits reproduces the stored pred (first index wins ties) and the answers agree across seeds, the
  combined pick is argmax of the logits averaged over seeds; otherwise a majority vote over the seeds' picks,
  ties going to the lowest seed. Dish picks are combined by majority vote, ties to the lowest seed.

## Statistics

- **p-values: exact session-level sign-flip test.** For each session s with items in the group,
  d_s = sum over its items of (A correct minus B correct), that is, the session's item-weighted difference in
  accuracy. Statistic T = sum of d_s. Under the null each session's sign is exchangeable, so the two-sided
  p = share of all 2^k sign assignments with |sum of +/- d_s| >= |T|, computed exactly. Sessions with no
  items in the group drop out and do not count in k. With k sessions the smallest possible p is 2 / 2^k
  (test primary, k = 11: 0.001).
- **McNemar**, exact two-sided (`scripts/paired_tests.py`), reported alongside with n and the discordant
  counts. It treats items as independent, so it is not the decision test.
- **Bootstrap: intervals only.** Resample the group's sessions with replacement, keeping each session's
  items together; 10,000 resamples, numpy `default_rng(7170)`, restarted for each comparison; difference =
  accuracy of A minus accuracy of B over the pooled items; 95% interval = 2.5th and 97.5th percentiles. With
  this few sessions the intervals are likely too narrow, and they are reported as descriptive.

## 1. Primary

- **no_recipe vs novideo_norecipe** (no_video with `--no-recipe`), step accuracy on **changed** steps,
  seed-combined, given-recipe mode.
- Two-sided, uncorrected, alpha 0.05, p from the exact session-level sign-flip test; McNemar alongside;
  bootstrap interval for the difference.
- Test: k = 11 sessions, 79 items.
- **Fallback rule.** If k for the test primary were below 6, the smallest attainable p (2 / 2^k) would be
  0.0625 or more, so the primary would instead be the dish-grouped cross-validation comparison below (same
  configs, same question and group, same sign-flip statistic over the held-out sessions of all 31 pool
  sessions), and the test comparison would be exploratory. With k = 11 this rule does not apply; it is kept
  so the choice is fixed in advance.

## 2. Secondary (only if the primary passes)

Tested only if the primary has p < 0.05. Holm step-down at 0.05 within this family of five, each with the
sign-flip p and McNemar alongside:

1. main vs no_video, step, same steps
2. main vs no_video, step, changed steps
3. main vs zero-shot Qwen3-VL with video, step, same steps
4. main vs zero-shot Qwen3-VL with video, step, changed steps
5. no_recipe vs novideo_norecipe, step, same steps

Main, no_video and the two no-recipe configs are seed-combined; the zero-shot run has one pass.

Also secondary, reported outside Holm with no test: step accuracy of main in inferred-recipe mode, on same,
changed and all step items.

If the primary fails, all of these are exploratory: effect sizes, bootstrap intervals and raw p, no claims.

## 3. Cross-validation (supporting)

Five folds grouped by dish over the 31 pool sessions (the 25 reliable train sessions and the 6 dev sessions;
30 dishes). The 11 unreliable-speaker sessions with items (`NOT_TESTABLE` in `scripts/make_split.py`) are always
in training. Each fold holds out about a fifth of the dishes, takes a small dev set of 3 other dishes for
epoch selection, and trains on the rest. Test sessions are never used. Configs: no_recipe, novideo_norecipe,
main and no_video, 3 seeds each, seed-combined within each fold.

Reported twice, with the same statistics as above (sign-flip p over sessions, McNemar, bootstrap interval):

- on all 31 pool sessions;
- without the 6 original dev sessions (25 sessions), because the primary hypothesis was found on dev.

Unless the fallback rule applies, CV is supporting evidence, not a test of the primary.

## 4. Exploratory

Everything else, reported as effect sizes, bootstrap intervals and raw p, with no claims:

- action, object and all three; the other grid configs; the lead-time and settings sweeps; the cue-type split.
- **Dish vs prior**, per session: main in inferred-recipe mode (dish top-1, seed-combined) against the
  zero-shot dish prior, as counts correct per session in a per-session table, with the number of sessions
  where the model is above, below and tied with the prior; and top-1 of both by elapsed time (0 to 5, 5 to 15,
  15 or more minutes) as a description. The prior's per-item pick is recomputed from the cached features as
  `train_intent.py` computes it; on dev this reproduces its 50.0%.
- Once the two-person audit of the labels is done: the primary and secondary comparisons on the items where
  both auditors agree the speaker is right.

## Dev rehearsal

The script was run on dev only to check it end to end. Dev results are exploratory by construction (dev was
used to choose this plan) and are not part of the test result.
