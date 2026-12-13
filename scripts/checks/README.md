# Checks and analyses

Scripts behind the checks in [docs/results.md](../../docs/results.md). They read items, labels and predictions from
the cluster at run time; none of those, and no frames, clips, audit files or per-item predictions, are in the repo.
Every script prints counts and tables only, except `handcheck_sheet.py`, which writes a reviewer sheet with transcript
lines to a file on the cluster; that sheet is never committed. No script contains transcript text, labels or answers.

The scripts ran from a working folder (`~/cs7170_checks/` on Explorer) laid out like this one, with copies of
`scripts/paired_tests.py` and `scripts/test_plan_analysis.py` placed where a script expects them (next to it, or in
`test/`). Shared inputs are read from `$CS7170_ROOT`; outputs go to `/scratch/$USER/cs7170/` and `~/cs7170_checks/`.
Each script's docstring gives its usage.

| file | what it does |
|---|---|
| `same_vs_changed.py` | blind vs video (or any two runs), split by whether the answer equals the previous instruction's |
| `same_vs_changed_train.py` | the same on the train items, unreliable-speaker sessions reported apart |
| `same_vs_changed_v1.py` | first version of `same_vs_changed.py`, superseded |
| `cue_split.py`, `cue_split_runs.py` | accuracy by CoMind cue type of the instruction (speech, gesture, both, none) |
| `combine_seeds.py` | combine 3 seeds' predictions (mean logits when consistent, else majority vote) |
| `collect_split.py` | `collect_runs.py`'s table for one chosen split (such as `dev_inferred`) |
| `grid_dev.sh`, `grid_dev2.sh` | dev only: 12-config grid summary and paired comparisons |
| `sweep_dev.sh`, `nvnr_dev.sh` | dev only: sweeps (lead time, size, regularisation, progress weight) and no-video no-recipe |
| `test/dish_prior.py` | zero-shot dish prior top-1 per item; test needs `--confirm-test` |
| `cv/make_cv.py`, `cv/cv_report.py` | dish-grouped 5-fold CV item files, and the CV report |
| `zs_signflip/zs_signflip.py` | zero-shot blind vs video, session sign-flip, reliable sessions |
| `zs_vs_novideo/zs_vs_novideo.py` | zero-shot video vs trained no_video (CV held-out plus test) |
| `gesture/build_gesture_items.py` | gesture item set: one item per CoMind cued event, action and object questions |
| `gesture/gesture_report.py` | gesture set: blind vs video by cue type |
| `gesture/gesture_did.py` | gesture set: pre-stated difference test, and object accuracy vs chance |
| `side_check.py`, `swap_impact.py` | which video side is the leader, and what a side swap would change |
| `handcheck_sheet.py`, `handover_frames.py` | build the hand-check sheet and handover frame checks (outputs stay on the cluster) |
| `jobs/*.sh` | Slurm wrappers (all `--account=cs7170.202710`) |
