# Seed label files (schema 0.2.0)

One file per CoMind **training** recording (55), generated from CoMind's own human annotations by [scripts/comind_to_labels.py](../../scripts/comind_to_labels.py). They are the starting point for labelling, not finished labels.

## What's in them

| | Count | Source |
| --- | --- | --- |
| Handover events, each with the sender's `pass` action | 350 | CoMind handovers |
| Response events, each with the helper's action | 986 | CoMind cued actions |
| **Implicit events** (derived: no cue, partner-dependent) | **89** | 77 handovers + 12 cued actions |
| Events with no cue type in CoMind (`unknown`, never treated as implicit) | 49 | cued actions |
| Handover and receive pairs linked as the same moment | 129 | matched by object and time |
| Speech in the 10 s before each event, both microphones | 1,306 of 1,336 events | WhisperX transcripts |
| Resources | 572 objects, 94 fixtures | CoMind object categories, one per name per session (not instances) |

Counts match CoMind's training split exactly. Every `comind_ref` resolves to a real, non-hidden CoMind event.

Every imported action is marked `partner_influence: influenced` (that is what CoMind labelled), with its trigger and cue channels; `relevance` and `predictable_silently` are `not_assessed`. The `thoughts` list is empty until the speech-to-thoughts step runs.

## What's missing, and needs someone watching the video

1. **The task layer.** Each file has one placeholder goal, `g0`, so references resolve. Replace it with real goals, steps and substeps, then re-point each action's `task_id` and each event's `task_context`.
2. **Left = leader is checked on a sample, not per file.** `side_mapping_verified` is still `false` everywhere. See "Left = leader check" below.
3. **Speakers.** Every utterance is `speaker_id: "unknown"`. Both microphones hear both people and WhisperX labels are anonymous.
4. **Resource conflicts, implicit events CoMind didn't label, and the uncalled, obvious actions.** None are generated; dense actions need the video.
5. **Joint attention** isn't converted: it's a shared-attention state, not a coordination event in this schema.
6. 41 handovers carry CoMind's `skip=true`, whose meaning isn't documented. They're kept, marked low confidence.

## Left = leader check (2026-12-10)

CoMind's handover file names people only by side (`initiator`, `delivering_flow`), and no CoMind field says which side is the leader. So the handovers were checked against the head-mounted video.

- **Method:** 2 handovers per session. Each image is a 2x2 grid: frames from `leader_trimmed_sync.mp4` and `helper_trimmed_sync.mp4` at 1 s before the handover's `end_time` and at `end_time`. Each was judged by eye: did the leader or the helper give the object, and does that match `delivering_flow` under left = leader? Handovers were picked as not skipped, 1 to 8 s long, with no other handover within 10 s. `806c599c` had none that qualified, so its two are fallback picks, one of them `skip=true`.
- **Result:** 16 yes, 0 no, 4 unclear (cdd2114f 044536, 806c599c 001003, 9db1ea2e 014965, 6473136b 010675).
- **Sessions:** cdd2114f, 806c599c, 9db1ea2e, b4f68f2b, f87737d4, 73e68fb0, 1326e688, 6473136b, 665e4989, f867da74. The first six include the five that a transcript-based vote had leaned toward left = helper; that vote's own control was near chance, so it is not evidence.
- **Script:** [scripts/checks/handover_frames.py](../../scripts/checks/handover_frames.py). The images are not in the repo.

So left = leader holds for handovers. This says nothing about the side order in CoMind's joint-attention file, which this schema does not use.

## Timing

From CoMind's annotator guide: in a cued action, `start_time` is just after the cue completes and `end_time` is just before the action becomes obvious, so the action begins at `end_time`. For handovers the end semantics aren't in the material we read, so treat them as approximate.

## Regenerate and validate

```bash
python scripts/comind_to_labels.py --comind data/comind/v1 --out labels/seed
python scripts/validate_labels.py labels/seed/*.json --comind data/comind/v1/annotations
```

Both need CoMind's annotations and transcripts locally (about 128 MiB; see the download notes).

## Attribution

Derived from the CoMind dataset (Gavryushin et al., *CoMind: Understanding Collaborative Human Activity from Multiple Minds and Views*, ECCV 2026, [arXiv:2607.06691](https://arxiv.org/abs/2607.06691)), released under CC BY 4.0. Changes: converted to this schema, roles inferred from screen side, transcript speech attached by time window.
