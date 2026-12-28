# Real-Video Subset License & Attribution Notice (CC-BY-NC-SA-4.0 Isolation)

This subdirectory (`eval_data/real_video_cc_by_nc_sa/`) is intentionally isolated from the
Apache-2.0 licensed code and newly authored benchmark annotations at the repository root
because part of its scene-onset descriptions derive from **QVHighlights**, which is
distributed under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
(CC-BY-NC-SA-4.0)**.

## Composition and Per-Source Licenses

| Subset / Source | Instances | Views (EN/ZH x 1/2 fps) | License | Primary Hard-Cut Views |
|---|---:|---:|---|---:|
| **QVHighlights** (`source_stratum == "QVH"`) | 38 | 152 (68 V1 + 84 V2) | **CC-BY-NC-SA-4.0** (ShareAlike, Non-Commercial) | 152 (68 V1 + 84 V2) |
| **Breakfast Actions** (`source_stratum == "Breakfast"`) | 30 | 120 (16 V1 + 104 V2) | **CC-BY-4.0** | 92 (V2 non-appear controls; 28 descriptive action-completion views excluded from primary hard-cut scoring) |
| **Total** | **68** | **272** | Mixed (isolated here) | **244** (68 V1 + 176 V2) |

## Zero Media Redistribution

- **No raw videos and no extracted JPEG/PNG frames are distributed in this repository.**
- Each JSONL record stores only:
  1. Upstream `parent_source_id`, `source_dataset`, and optional `source_clip_offset_seconds`,
  2. Deterministic `decode_ts` / `declared_ts` frame sampling timestamps and `native_pts` offsets,
  3. Relative frame paths (`media/gs5b_frames/<instance_id>/<fps>fps/<frame>.jpg`) populated locally via `media_prep/extract_gs5b_frames.py` after you obtain the upstream videos directly from their official hosts.

## Attribution & Modifications Notice

- **QVHighlights**: Jie Lei, Tamara L. Berg, Mohit Bansal, *Detecting Moments and Highlights in Videos via Natural Language Queries*, NeurIPS 2021. Licensed under CC-BY-NC-SA-4.0.
  - *Changes made*: Selected hard scene-cut onset timestamps (verified by independent frame inspection), authored bilingual (English/Chinese) event-triggered wait (`V1`) and event-triggered cancellation (`V2`) instruction prompts, and paired each event with 1 fps and 2 fps evaluation grids.
- **Breakfast Actions**: Hilde Kuehne, Ali Arslan, Thomas Serre, *The Language of Actions: Recovering the Syntax and Semantics of Goal-Directed Human Activities*, 2014. Licensed under CC-BY-4.0.
  - *Changes made*: Authored bilingual non-appear cancellation control items (`V2`) and descriptive action-completion diagnostic items over user-obtained Breakfast clips.

Commercial users who cannot accept the `CC-BY-NC-SA-4.0` Non-Commercial / ShareAlike terms must
exclude records where `source_stratum == "QVH"` (or omit this entire directory) and may freely
use all Apache-2.0 code and non-NC benchmark annotations elsewhere in this repository.
