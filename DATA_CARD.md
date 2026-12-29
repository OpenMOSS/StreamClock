# StreamClock Data Card

- **Paper (arXiv)**: <https://arxiv.org/abs/2612.44261>
- **Code & Evaluation Suite**: <https://github.com/OpenMOSS/StreamClock>
- **HuggingFace Benchmark Dataset**: <https://huggingface.co/datasets/OpenMOSS-Team/StreamClock>

## Summary

StreamClock is a bilingual (English / Chinese) evaluation benchmark for real-time temporal perception, future-action scheduling, mid-stream revision, and causal timing diagnostics in streaming vision-language models.

This release contains **evaluation annotations, upstream clip manifests, and deterministic overlay recipes only**. No raw video files, no extracted image frames, and no training datasets are distributed.

---

## Suite Inventory

| File | Items | Languages | Frame Rates | Media Mechanism | License Scope |
|---|---:|---|---|---|---|
| `eval_data/main/streamclock_main_v3n.jsonl` | 2,990 | 1,496 EN / 1,494 ZH | 1 fps (`N`, 1,495) & 2 fps (`R`, 1,495) | 116 upstream clips + 116 deterministic overlays (232 recipes total) | Apache-2.0 (annotations) |
| `eval_data/diagnostics/gs1_paraphrase.jsonl` | 200 | 100 EN / 100 ZH | 1 & 2 fps | Passive FineGym backgrounds | Apache-2.0 (annotations) |
| `eval_data/diagnostics/gs2_duration.jsonl` | 200 | 100 EN / 100 ZH | 1 & 2 fps | Passive FineGym backgrounds | Apache-2.0 (annotations) |
| `eval_data/diagnostics/gs3_schedule.jsonl` | 200 | 100 EN / 100 ZH | 1 & 2 fps | Passive FineGym backgrounds | Apache-2.0 (annotations) |
| `eval_data/diagnostics/gs4_fps_shift.jsonl` | 152 | 76 EN / 76 ZH | 1, 2, 4, 8 fps (38/rate) | Passive FineGym backgrounds | Apache-2.0 (annotations) |
| `eval_data/diagnostics/mech_swap.jsonl` | 480 | 240 EN / 240 ZH | 1 & 2 fps | Passive FineGym backgrounds | Apache-2.0 (annotations) |
| `eval_data/diagnostics/mech_shift_rev.jsonl` | 480 | 240 EN / 240 ZH | 1 & 2 fps | Passive FineGym backgrounds | Apache-2.0 (annotations) |
| `eval_data/diagnostics/mech_delay.jsonl` | 360 | 180 EN / 180 ZH | 1 & 2 fps (5..160 s) | Passive FineGym backgrounds | Apache-2.0 (annotations) |
| `eval_data/real_video_cc_by_nc_sa/gs5b_v1_event_wait.jsonl` | 84 | 42 EN / 42 ZH | 1 & 2 fps | 68 QVH primary + 16 Breakfast descriptive | **Isolated** (`CC-BY-NC-SA-4.0` for QVH; `CC-BY-4.0` for Breakfast) |
| `eval_data/real_video_cc_by_nc_sa/gs5b_v2_event_cancel.jsonl` | 188 | 94 EN / 94 ZH | 1 & 2 fps | 84 QVH primary + 92 Breakfast primary + 12 Breakfast descriptive | **Isolated** (`CC-BY-NC-SA-4.0` for QVH; `CC-BY-4.0` for Breakfast) |

---

## Main Set Task Counts (`streamclock_main_v3n.jsonl`)

| Task Code | Paper Name | Tier | Total Items | 1 fps (`N`) | 2 fps (`R`) | Video Type |
|---|---|---|---:|---:|---:|---|
| `T2` | Since start | Telling time | 232 | 116 | 116 | Base clip |
| `T8` | Since last query | Telling time | 232 | 116 | 116 | Base clip |
| `T10` | Elapsed bin | Telling time | 228 | 114 | 114 | Base clip |
| `T4` | Since event end | Timing events | 232 | 116 | 116 | Overlay stimulus |
| `T11` | Duration bin | Timing events | 228 | 114 | 114 | Overlay stimulus |
| `T1` | Periodic count | Acting on beats | 232 | 116 | 116 | Base clip |
| `T15` | Countdown | Acting on beats | 232 | 116 | 116 | Base clip |
| `T5` | Reminder | Acting at computed times | 232 | 116 | 116 | Base clip |
| `T12` | Arithmetic schedule | Acting at computed times | 230 | 115 | 115 | Base clip |
| `T13` | Geometric schedule | Acting at computed times | 216 | 108 | 108 | Base clip |
| `T14` | Listed schedule | Acting at computed times | 232 | 116 | 116 | Base clip |
| `T16` | Two deadlines | Acting at computed times | 232 | 116 | 116 | Base clip |
| `T17` | Revision | Revising | 232 | 116 | 116 | Base clip |

Four tasks have slightly fewer than 116 clips per frame rate (`T10`/`T11`: 114; `T12`: 115; `T13`: 108) because clips too short to fit the sampled schedule or bin span are excluded deterministically during construction.

---

## Manifests and Recipes

- **`eval_data/main/video_manifest.jsonl`** (116 entries): Upstream dataset key, clip ID, duration, and relative target path (`media/base/<clip>.mp4`) spanning ProactiveVideoQA (31 Ego4D + 5 TV), RIVER (32), OVO-Bench (30), OmniMMI (7), ViSpeak-Bench (7), and Ego4D-ESTP (4).
- **`eval_data/main/stimulus_recipe.jsonl`** (232 entries):
  - 116 `kind="main_stimulus"` recipes (`used_in_main_v3n=true`) specifying the exact colored-square overlay intervals (`start_s = x.25`, integer `duration_s`, RGB color, corner `tl`/`bl`) burned onto `media/stimulus/<src>_<idx>.mp4` for `T4` and `T11`.
  - 116 `kind="pair_stimulus"` recipes (`used_in_main_v3n=false`) specifying paired top-left / top-right corner overlay intervals for optional visual duration-comparison extensions.
- **`eval_data/diagnostics/finegym_manifest.jsonl`** (155 entries): 132 `gym99_train` and 23 `gym99_val` FineGym YouTube IDs used strictly as passive background videos for `GS1`–`GS4` and `X1`–`X3`.

---

## Known Limitations

- Background media must be obtained independently by users from their respective upstream hosts (or substituted with clean synthetic passive backgrounds via `media_prep/stimulus_renderer.py --synthetic-bg` for non-real-video tests).
- Synthetic prompts follow structured bilingual task families; unseen open-ended natural paraphrases, concurrent overlapping timers, and variable/irregular frame rates are left to future extensions.
- Real-video `GS5-B` descriptive Breakfast views (`analysis_layer == "descriptive_action_completion"`, 28 views total) are kept in the JSONLs for completeness and diagnostic inspection, and excluded from the primary hard-cut scoring layer (`244` primary views: `68` `V1` + `176` `V2`).
