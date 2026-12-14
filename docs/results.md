# Results

All runs score the mc_v2 items: three five-option questions per leader instruction (step, action, object), chance 20% each, splits by session. Zero-shot runs use Qwen3-VL-4B-Instruct in fp16 (`scripts/blind_llm.py`). Each question is scored from the next-token log-probabilities of the letters A to E, summed over the 5 cyclic rotations of the option order, so letter position cannot help. Trained runs are `scripts/train_intent.py` (3 seeds each).

**Status of each result.** Only one test was confirmatory: the pre-registered primary in [test_plan.md](test_plan.md), scored once on test at commit 1d4fb21. It did not pass, so everything else below is exploratory (effect sizes, intervals and raw p, no claims), including the planned secondary family. The dish-grouped CV was pre-specified as supporting evidence.

**Terms.** *Same* = the item's answer equals the previous instruction's answer for that question; *changed* = it does not (the first instruction of a session counts as changed). *Seed-combined* = argmax of the mean logits over 3 seeds when every seed's stored prediction matches its logits, otherwise majority vote. *Reliable sessions* = sessions not in `make_split.py`'s NOT_TESTABLE list (12 unreliable-speaker sessions, 11 of which have items, all in train). There are 42 reliable sessions: 25 train, 6 dev, 11 test.

**Tests.** McNemar = exact two-sided McNemar on items, counts given as "right only with A : right only with B". Sign-flip = exact two-sided session-level sign-flip test (per session, summed paired difference; p over all 2^k sign assignments; sessions with no items in the group drop out). CI = 95% session bootstrap, 10,000 resamples, seed 7170. n = items, k = sessions.

Outputs live on Explorer under the checks working folder `~/cs7170_checks/` and run outputs under `/scratch/$USER/cs7170/runs/`. Scripts are in [scripts/checks/](../scripts/checks/).

## 1. Zero-shot blind vs video, dev and test

Exploratory. Output: `runs/mc_v2/{blind,video_w32}/results.txt` in the shared project folder.

- **Blind:** dish name, the numbered recipe steps, minutes elapsed, the question and options. No video, no session history.
- **Zero-shot video:** the same prompt plus two silent clips, the leader's and the helper's head-mounted views, 32 frames each at 1 fps and 320 px, ending 1 s before the leader starts speaking. About 4,000 tokens per prompt.

| split | question | n | prior | blind | video |
|---|---|---|---|---|---|
| test | step | 135 | 20.0% | 31.9% | 48.9% |
| test | action | 157 | 28.0% | 24.8% | 34.4% |
| test | object | 155 | 18.7% | 34.2% | 39.4% |
| test | all three | 157 | 1.3% | 1.9% | 8.9% |
| dev | step | 89 | | 25.8% | 36.0% |
| dev | action | 118 | | 22.9% | 27.1% |
| dev | object | 115 | | 36.5% | 37.4% |
| dev | all three | 118 | | 1.7% | 5.9% |

Paired, McNemar (video only : blind only): test step 37:14 (p 0.002), action 21:6 (p 0.006), object 20:12 (p 0.22), all three 11:0 (p 0.001). Dev + test: step 50:18, action 31:11 (p 0.003), object 27:18 (p 0.23), all three 17:1 (both step and all three p < 0.001).

## 2. Zero-shot same vs changed

Exploratory. Item-level McNemar. Outputs: `same_vs_changed.txt` (dev and test), `train/same_vs_changed_train.txt` (train). Train zero-shot runs: `runs/mc_v2_train/{blind_train,video_w32_train}` (Explorer, 1 GPU each; same settings as dev and test).

| items | question | group | n | blind | video | McNemar | p |
|---|---|---|---|---|---|---|---|
| test | step | same | 56 | 30.4% | 64.3% | 22:3 | 0.00016 |
| test | step | changed | 79 | 32.9% | 38.0% | 15:11 | 0.56 |
| dev + test | step | same | 95 | 28.4% | 51.6% | 29:7 | 0.0003 |
| dev + test | step | changed | 129 | 30.2% | 38.0% | 21:11 | 0.11 |
| train, 25 reliable sessions | step | same | 107 | 25.2% | 54.2% | 41:10 | 1.5e-05 |
| train, 25 reliable sessions | step | changed | 190 | 30.0% | 43.7% | 40:14 | 0.0005 |
| train, 11 unreliable sessions | step | same | 33 | 45.5% | 57.6% | 10:6 | 0.45 |
| train, 11 unreliable sessions | step | changed | 65 | 23.1% | 29.2% | 11:7 | 0.48 |

Train overall (551 items, 36 sessions): blind step 28.9%, action 28.9%, object 29.2%; video 45.3%, 34.1%, 41.7%. Most of the video gain on dev and test sits on same steps; on train it also shows on changed steps.

## 3. Zero-shot blind vs video, session level

Exploratory. Step accuracy, reliable sessions only; diff = video minus blind. Output: `zs_signflip/zs_signflip.txt`.

| sessions | group | n | k | video | blind | diff [CI] | sign-flip p | McNemar (video : blind) |
|---|---|---|---|---|---|---|---|---|
| 25 train | same | 107 | 20 | 54.2 | 25.2 | +29.0 [+13.0, +48.8] | 0.0014 | 41:10, p 1.5e-05 |
| 25 train | changed | 190 | 25 | 43.7 | 30.0 | +13.7 [+7.6, +21.0] | 0.0003 | 40:14, p 0.0005 |
| 42 train + dev + test | same | 202 | 35 | 53.0 | 26.7 | +26.2 [+12.9, +40.8] | 0.00015 | 70:17, p 8e-09 |
| 42 train + dev + test | changed | 319 | 42 | 41.4 | 30.1 | +11.3 [+5.7, +17.0] | 0.0006 | 61:25, p 0.0001 |

## 4. Trained models on dev: the 12-config grid and the sweeps

What each trained config sees (from `scripts/train_intent.py`; `--no-video` zeroes the recent video and motion tokens, the history tokens and the video-based dish prior; `--no-recipe` drops the recipe tokens). Every config also has the answer options (step text, object name and action class embeddings) and learned per-question priors. The best epoch of every run is chosen on dev mean accuracy.

| config | recent video and motion | history | recipe | minutes elapsed | options |
|---|---|---|---|---|---|
| main | yes | yes | yes | yes | yes |
| no_video | no | no | yes | yes | yes |
| no_recipe | yes | yes | no | yes | yes |
| novideo_norecipe | no | no | no | yes | yes |

For comparison, the zero-shot runs see the dish name, recipe text, minutes elapsed and options (blind), plus two 32 s clips (video). Exploratory: novideo_norecipe, which sees only minutes elapsed and the options, reaches 40.5% on test changed steps (section 5) and 42.5% in CV (section 6), against 38.0% for zero-shot video on test changed steps.

Exploratory (dev chose the test plan). 6 dev sessions, 118 items (step: 39 same, 50 changed). Accuracy is mean over 3 seeds; the paired rows are seed-combined, McNemar. Outputs: `grid_dev/collect_dev.txt`, `grid_dev/main_vs_no_video_combined.txt`, `grid_dev/collect_dev_inferred.txt`, `sweeps/<sweep>/collect_dev.txt`, `sweeps/<sweep>/*_combined.txt`; runs in `runs/train/` and `runs/<sweep>/`.

Grid, given recipe, mean step / action / object accuracy (3 seeds): main 47.9 / 42.9 / 47.0; no_video 52.1 / 37.0 / 41.5; no_recipe 57.3 / 43.2 / 44.1; no_history 53.9 / 39.5 / 45.8; progress_oracle 60.7 / 45.5 / 45.2; the view and module ablations fall between 46.8 and 50.6 on step. With the recipe inferred, main step is 47.6% and no_video 28.8%.

Main vs no_video, step, seed-combined (main : no_video right-only counts):

| run | lead time | same, main vs no_video | changed, main vs no_video | changed McNemar |
|---|---|---|---|---|
| grid | 1 s | 46.2 vs 48.7 | 44.0 vs 52.0 | 2:6, p 0.29 |
| gap5 | 5 s | 46.2 vs 53.8 | 42.0 vs 56.0 | 0:7, p 0.016 |
| gap15 | 15 s | 53.8 vs 51.3 | 44.0 vs 50.0 | 3:6, p 0.51 |
| gap60 | 60 s | 53.8 vs 48.7 | 54.0 vs 56.0 | 4:5, p 1 |
| dim128_layers2 | 1 s | 38.5 vs 46.2 | 48.0 vs 52.0 | 1:3, p 0.62 |
| dropout04_wd01 | 1 s | 48.7 vs 48.7 | 46.0 vs 56.0 | 1:6, p 0.12 |
| progress_weight2 | 1 s | 48.7 vs 48.7 | 48.0 vs 54.0 | 1:4, p 0.38 |

Lead time is the gap between the end of the video window and the start of the instruction. Video never helps the trained model on changed steps at any lead time; the only significant row (5 s) favours no video.

no_recipe vs novideo_norecipe (the later primary pair), dev, seed-combined: changed steps 58.0 vs 44.0, McNemar 8:1 (p 0.039), sign-flip p 0.0625 over 6 sessions; same steps 59.0 vs 59.0. This dev result is what the primary test was written to confirm.

## 5. Pre-registered test (confirmatory)

Scored once on test (11 sessions, 157 items) at commit 1d4fb21, with `test_plan_analysis.py --confirm-test`. Output: `test/test_plan_test.txt`, provenance in `test/RUN_INFO.txt`.

**Primary:** no_recipe vs novideo_norecipe, step, changed, seed-combined (neither config uses a recipe). n 79, k 11. 35.4% vs 40.5%, diff -5.1 [-15.2, +3.0], **sign-flip p 0.44**, McNemar 6:10 (p 0.45). **Does not pass.**

Planned secondaries, now exploratory (raw p):

| comparison | group | n | k | A | B | sign-flip p | McNemar |
|---|---|---|---|---|---|---|---|
| main vs no_video | same | 56 | 9 | 33.9 | 44.6 | 0.69 | 3:9, p 0.15 |
| main vs no_video | changed | 79 | 11 | 39.2 | 46.8 | 0.43 | 7:13, p 0.26 |
| main vs zero-shot video | same | 56 | 9 | 33.9 | 64.3 | 0.38 | 5:22, p 0.002 |
| main vs zero-shot video | changed | 79 | 11 | 39.2 | 38.0 | 1.0 | 15:14, p 1.0 |
| no_recipe vs novideo_norecipe | same | 56 | 9 | 44.6 | 35.7 | 0.25 | 7:2, p 0.18 |

Main with the recipe inferred: step 30.4% (same, changed and all). Dish top-1 in inferred mode: model 46/157 (29.3%) vs the zero-shot dish prior 89/157 (56.7%); per session the model is above the prior in 1, below in 4, tied in 6. One exploratory row reached p < 0.05: object, changed, no_recipe 33.6% vs novideo_norecipe 40.2% (sign-flip p 0.031), in the no-video direction.

## 6. Dish-grouped cross-validation

Supporting evidence, pre-specified. 5 folds over the 31 reliable train and dev sessions, grouped by dish; the 11 unreliable sessions always in training; each fold has its own small dev set. 4 configs x 5 folds x 3 seeds = 60 runs. Held-out predictions seed-combined per fold, then pooled. Output: `cv/cv_report.txt`; runs in `runs/cv/`.

| sessions | comparison | group | n | k | A | B | sign-flip p | McNemar |
|---|---|---|---|---|---|---|---|---|
| all 31 | no_recipe vs novideo_norecipe | same | 146 | 26 | 47.3 | 38.4 | 0.11 | 18:5, p 0.011 |
| all 31 | no_recipe vs novideo_norecipe | changed | 240 | 31 | 42.9 | 42.5 | 1.0 | 24:23, p 1.0 |
| all 31 | main vs no_video | same | 146 | 26 | 46.6 | 43.2 | 0.67 | 21:16, p 0.51 |
| all 31 | main vs no_video | changed | 240 | 31 | 44.6 | 45.0 | 1.0 | 17:18, p 1.0 |
| 25 without dev | no_recipe vs novideo_norecipe | same | 107 | 20 | 45.8 | 36.4 | 0.20 | 14:4, p 0.031 |
| 25 without dev | no_recipe vs novideo_norecipe | changed | 190 | 25 | 40.5 | 40.5 | 1.0 | 19:19, p 1.0 |
| 25 without dev | main vs no_video | same | 107 | 20 | 43.0 | 47.7 | 0.39 | 6:11, p 0.33 |
| 25 without dev | main vs no_video | changed | 190 | 25 | 44.2 | 43.2 | 0.84 | 14:12, p 0.85 |

The dev effect on changed steps (+14 points) is gone in CV, with and without the dev sessions.

## 7. Zero-shot video vs trained no_video

Exploratory. Step accuracy, 42 reliable sessions. no_video predictions: CV held-out for the 31 pool sessions, grid seed-combined for the 11 test sessions. Diff = zero-shot minus no_video. Output: `zs_vs_novideo/zs_vs_novideo_login.txt`.

| sessions | group | n | k | zero-shot | no_video | diff [CI] | sign-flip p | McNemar |
|---|---|---|---|---|---|---|---|---|
| all 42 | same | 202 | 35 | 53.0 | 43.6 | +9.4 [-3.2, +21.3] | 0.21 | 49:30, p 0.042 |
| all 42 | changed | 319 | 42 | 41.4 | 45.5 | -4.1 [-11.1, +2.5] | 0.28 | 61:74, p 0.30 |
| pool 31 | same | 146 | 26 | 48.6 | 43.2 | +5.5 | 0.51 | 33:25, p 0.36 |
| pool 31 | changed | 240 | 31 | 42.5 | 45.0 | -2.5 | 0.57 | 51:57, p 0.63 |
| test 11 | same | 56 | 9 | 64.3 | 44.6 | +19.6 | 0.31 | 16:5, p 0.027 |
| test 11 | changed | 79 | 11 | 38.0 | 46.8 | -8.9 | 0.39 | 10:17, p 0.25 |

## 8. Gesture item set

Exploratory. One item per CoMind cued event: 985 events, 54 sessions, all splits pooled. Two questions per event: the helper's annotated action (CoMind verb mapped by hand to blind_llm's action classes) and object (CoMind noun; distractors from the same session, the dish graph and other events). The video window ends at cue completion (gap 0), so a gesture is visible but the helper's action has not started (median cue-to-action 0.53 s). Blind and video run with `blind_llm.py` unchanged; its prompt still describes a leader instruction. Outputs: `gesture/report.txt`, `gesture/did_report_login.txt`; items and runs in `runs/gesture/`.

Blind vs video by cue type (McNemar and sign-flip are video vs blind):

| cue | question | n | k | always-most-frequent | blind | video | McNemar (video : blind) | sign-flip p |
|---|---|---|---|---|---|---|---|---|
| speech | action | 435 | 53 | 51.3 | 52.2 | 45.1 | 32:63, p 0.002 | 0.016 |
| speech | object | 435 | 53 | 4.1 | 19.8 | 22.5 | 34:22, p 0.14 | 0.15 |
| gesture | action | 165 | 46 | 98.2 | 93.9 | 64.2 | 2:51, p 3e-13 | 1e-05 |
| gesture | object | 165 | 46 | 10.9 | 10.9 | 20.0 | 23:8, p 0.011 | 0.016 |
| speech + gesture | action | 373 | 48 | 68.1 | 65.7 | 53.6 | 22:67, p 2e-06 | 8e-05 |
| speech + gesture | object | 373 | 48 | 6.7 | 18.8 | 25.2 | 38:14, p 0.001 | 0.016 |
| none | action / object | 12 | 4 | | 58.3 / 8.3 | 58.3 / 8.3 | 1:1 / 0:0 | 1.0 |
| all | action | 985 | 54 | 65.7 | 64.4 | 51.7 | 57:182, p 2e-16 | 5e-06 |
| all | object | 985 | 54 | 6.2 | 17.8 | 22.9 | 95:44, p 2e-05 | 0.0004 |
| all | action and object | 985 | 54 | 6.0 | 10.9 | 12.9 | 74:54, p 0.093 | 0.14 |

Action is dominated by one class (fetch or hand is 66% of answers, 98% of gesture-only answers); blind mostly picks it and video moves away from it, so action measures the label prior more than gesture reading.

**Pre-stated difference test.** Per session with both gesture-only and speech-only items (k 46; 165 gesture and 376 speech items): d = (video - blind object accuracy on gesture items) - (the same on speech items). Pooled: gesture +9.1 (10.9 to 20.0), speech +2.7 (19.1 to 21.8). Mean d +9.0 points, median 0; 19 sessions positive, 12 negative, 15 zero. **Sign-flip p 0.15** (100,000 random sign draws, seed 7170). Not significant.

Object accuracy vs 20% chance (exact binomial over items; session-bootstrap CI): video is at chance on gesture-only items (20.0% [14.8, 26.3], p 1.0) and blind is below it (10.9% [5.8, 17.0], p 0.002), so the gesture-item video gain is the blind model falling below chance, not video rising above it. Video is above chance only on speech + gesture items (25.2% [20.6, 29.8], p 0.014). Speech-only: blind 19.8%, video 22.5% (both n.s.).

## 9. Session variance

Exploratory. Main, step accuracy per session, seed-combined. Output: `cv/cv_report.txt`.

| set | sessions | items | pooled | per-session range | median |
|---|---|---|---|---|---|
| grid dev | 6 | 89 | 44.9% | 14 to 65% | 44% |
| grid test | 11 | 135 | 37.0% | 0 to 67% | 40% |
| CV fold 0 | 5 | 87 | 43.7% | 20 to 70% | 57% |
| CV fold 1 | 6 | 75 | 33.3% | 0 to 67% | 36% |
| CV fold 2 | 8 | 82 | 64.6% | 43 to 100% | 70% |
| CV fold 3 | 6 | 74 | 39.2% | 20 to 75% | 45% |
| CV fold 4 | 6 | 68 | 44.1% | 27 to 100% | 49% |
| CV, all folds | 31 | 386 | 45.3% | 0 to 100% | 54% |

Per-session accuracy spans most of the 0 to 100% range, and pooled fold accuracy varies from 33% to 65%. The dish prior varies the same way: on test it gets every item wrong in 5 sessions and over 90% right in 4 others.

## Main claims

1. **Zero-shot video beats recipe-only, including on changed steps.** Across the 42 reliable sessions, video vs blind on step: same 53.0 vs 26.7 (sign-flip p 0.00015), changed 41.4 vs 30.1 (p 0.0006); the same holds on the 25 train sessions alone (sections 2 and 3). The changed-step gain is significant on train and on the 42 pooled sessions, but small and not significant on test alone (38.0 vs 32.9, McNemar p 0.56).
2. **A trained model without video does at least as well as it on changed steps, and adding video to the trained model doesn't help.** Trained no_video vs zero-shot video on changed steps: 45.5 vs 41.4 (p 0.28, section 7); zero-shot's advantage is at most +2.5 points (CI -11.1 to +2.5). main vs no_video on changed steps: test 39.2 vs 46.8 (p 0.43), CV 44.6 vs 45.0 (p 1.0), and no dev run or sweep in which video helps (sections 4 to 6).
3. **No evidence of reading intent cues.** The pre-registered primary failed (35.4 vs 40.5, p 0.44); CV shows no changed-step gain (42.9 vs 42.5); shortening the lead time to the instruction from 60 s to 1 s does not make video help; and on the gesture set the pre-stated gesture-vs-speech test is not significant (p 0.15), with video at chance on gesture-only objects (sections 4, 5, 6 and 8).
4. **Sessions vary far more than any effect.** Per-session step accuracy runs from 0 to 100% and pooled fold accuracy from 33 to 65%, while every trained-model video or recipe effect on test and in CV is within about 11 points and none survives a session-level test (sections 5, 6 and 9).

## Caveats

- Dev also chose each run's best epoch (best dev mean accuracy), so dev accuracies are optimistic. This helps explain main's drop from about 48% step on dev (seed mean; 44.9% seed-combined) to 37.0% on test.
- Labels are model-made; the two-person audit is not done yet, and the planned check on audit-agreed items has not been run.
- Few sessions: test has 11, dev 6, so the smallest possible sign-flip p on test is 0.001 and bootstrap intervals are narrow approximations.
- The gesture set maps CoMind verbs to action classes by hand, reuses a prompt written for leader instructions, and has only 12 items with no cue.
- The gesture difference test and the chance tests were run on the login node during a cluster outage with 100,000 sign draws; a queued rerun (job 12632053) repeats them with 1,000,000.
