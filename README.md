<div align="center">

# StreamClock

**Knowing the Time Is Not Keeping Time: Temporal Commitments for Streaming Video-Language Models**

<p>
  <a href="https://arxiv.org/abs/2612.44261"><img src="https://img.shields.io/badge/arXiv-2612.44261-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv 2612.44261"></a>
  <a href="https://huggingface.co/datasets/OpenMOSS-Team/StreamClock"><img src="https://img.shields.io/badge/HF%20Dataset-OpenMOSS--Team%2FStreamClock-ffd21e?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face Dataset"></a>
  <a href="https://github.com/OpenMOSS/MOSS-VL"><img src="https://img.shields.io/badge/OpenMOSS-MOSS--VL-2f6feb?style=flat-square&logo=github&logoColor=white" alt="OpenMOSS MOSS-VL"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2da44e?style=flat-square" alt="License Apache-2.0"></a>
</p>

<p>
  <a href="#benchmark-highlights">Benchmark Highlights</a> &nbsp;·&nbsp;
  <a href="#repository-structure">Structure</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#openmoss-ecosystem--related-projects">OpenMOSS Ecosystem</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<img src="assets/teaser.png" alt="StreamClock overview and tier performance" width="100%"/>

</div>

**StreamClock** is a bilingual (English & Chinese) streaming benchmark and diagnostic evaluation suite for measuring whether streaming multimodal models can tell elapsed time, time visual events, act on exact future schedules, revise pending plans mid-stream, and generalize across frame rates, long delays, and real-video event onsets.

> **Benchmark-Only Release Scope**: This repository distributes **benchmark annotations, video source manifests, deterministic stimulus overlay recipes, media-preparation scripts, causal evaluation runners, reference model adapters, and unified scoring code only**. It contains **zero raw videos, zero extracted video frames, and zero training datasets or training synthesis scripts**.

---

## Benchmark Highlights

### Open Streaming Models on Scheduled Actions (100-item paired subset, exact strict execution %)

| Model | Countdown | Arithmetic | Geometric | Listed | Two-DL | **All** |
|---|---:|---:|---:|---:|---:|---:|
| OneStreamer-4B | 0 | 0 | 0 | 0 | 0 | **0** |
| VideoChat3-4B | 0 | 0 | 0 | 0 | 0 | **0** |
| AURA | 0 | 0 | 0 | 0 | 0 | **0** |
| JoyAI-VL-Interaction<sup>†</sup> | 40 | 0 | 0 | 0 | 10 | **10** |
| [MOSS-VL-Realtime](https://huggingface.co/OpenMOSS-Team/MOSS-VL-Realtime) | 0 | 0 | 0 | 0 | 0 | **0** |
| *ReplayFT* (fine-tuned from MOSS-VL-Realtime 8B) | 0 | 0 | 0 | 0 | 0 | **0** |
| *TimeFT* (timed fine-tuning, neutral ack) | 100 | 80 | 30 | 0 | 20 | **46** |
| ***TimeCommit*** (explicit temporal commitments) | **100** | **100** | **100** | **100** | **100** | **100** |

<sub><sup>†</sup>Evaluated under JoyAI's native sampling policy (T=0.8, top-p=0.9, top-k=40); all other models use greedy decoding.</sub>

### Full StreamClock Main Set & Generalization Summary (2,990 main items, exact timing %)

| Variant | Telling Time | Timing Events | Acting on Beats | Computed Times | Revising | 4 & 8 fps Shift | Real-Video V1 Joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base (MOSS-VL-Realtime 8B) | 46.9 | 18.7 | 0.0 | 0.0 | 0.4 | — | — |
| ReplayFT | 49.7 | 19.0 | 0.0 | 0.3 | 0.9 | — | — |
| TimeFT | **99.9** | **76.4** | 98.3 | 25.8 | 60.8 | 0.0 | 2.9 |
| **TimeCommit** | 99.6 | 69.0 | **99.8** | **98.5** | **99.6** | **82.9** | **39.7** |

---

## Repository Structure

```text
StreamClock/
├── assets/
│   └── teaser.png                          # Paper teaser diagram (vector export; zero video frames)
├── eval_data/
│   ├── main/
│   │   ├── streamclock_main_v3n.jsonl      # 2,990 main benchmark items (13 tasks x 1/2 fps x EN/ZH)
│   │   ├── video_manifest.jsonl            # 116 upstream background clip source entries
│   │   └── stimulus_recipe.jsonl           # 232 deterministic colored-square overlay recipes
│   ├── diagnostics/
│   │   ├── gs1_paraphrase.jsonl            # 200 unseen-paraphrase items
│   │   ├── gs2_duration.jsonl              # 200 unseen-duration items
│   │   ├── gs3_schedule.jsonl              # 200 unseen-schedule composition items
│   │   ├── gs4_fps_shift.jsonl             # 152 frame-rate shift items (1/2/4/8 fps)
│   │   ├── mech_swap.jsonl                 # 480 commitment-swap causal intervention items (X1)
│   │   ├── mech_shift_rev.jsonl            # 480 plan-shift dose-response & revision items (X2)
│   │   ├── mech_delay.jsonl                # 360 delay-sweep items (5..160 s; X3)
│   │   └── finegym_manifest.jsonl          # 155 unique FineGym YouTube IDs (passive backgrounds)
│   └── real_video_cc_by_nc_sa/
│       ├── LICENSE_DATA.md                 # Isolated CC-BY-NC-SA-4.0 / CC-BY-4.0 notice
│       ├── gs5b_v1_event_wait.jsonl        # 84 real-video event-then-wait views (V1)
│       └── gs5b_v2_event_cancel.jsonl      # 188 real-video event-cancel views (V2)
├── scoring/                                # Unified exact-frame & tolerant scorers + anchored T1 + mechanism + GS5-B
├── media_prep/                             # Deterministic ffmpeg overlay renderer & local GS5-B frame extractor
├── runner/                                 # Causal PyAV/OpenCV streaming runner + reference adapters (incl. moss_vl_realtime)
└── tests/                                  # Pytest verification suite
```

---

## Quick Start

### 1. Install dependencies and run unit tests

```bash
pip install -r requirements.txt
pytest -q
```

### 2. Prepare visual media locally (zero media redistributed)

StreamClock does not host third-party videos. Depending on what you wish to evaluate:

- **Option A — Reconstruct with original upstream videos**: Obtain the source clips listed in `eval_data/main/video_manifest.jsonl` (main set), `eval_data/diagnostics/finegym_manifest.jsonl` (diagnostics), or `eval_data/real_video_cc_by_nc_sa/` (real-video suite) from their official hosts (see [`DATA_LICENSES.md`](DATA_LICENSES.md)), place base clips under `<MEDIA_ROOT>/media/base/`, and burn the deterministic `T4`/`T11` colored-square overlays locally:

  ```bash
  python3 media_prep/stimulus_renderer.py render-recipes \
    --recipes eval_data/main/stimulus_recipe.jsonl \
    --media-root <MEDIA_ROOT>
  ```

- **Option B — Clean synthetic passive backgrounds (no external downloads required)**: Because text-clock tasks and colored-square timing tasks do not depend on third-party video copyright, you can render clean passive backgrounds + exact colored-square overlays locally via `--synthetic-bg`:

  ```bash
  python3 media_prep/stimulus_renderer.py render-recipes \
    --recipes eval_data/main/stimulus_recipe.jsonl \
    --media-root <MEDIA_ROOT> \
    --synthetic-bg
  ```

- **Real-video GS5-B frames**: After obtaining QVHighlights and/or Breakfast Actions clips from their official sources, extract the exact `decode_ts` frame grids locally:

  ```bash
  python3 media_prep/extract_gs5b_frames.py \
    --jsonl eval_data/real_video_cc_by_nc_sa/gs5b_v1_event_wait.jsonl \
            eval_data/real_video_cc_by_nc_sa/gs5b_v2_event_cancel.jsonl \
    --media-root <MEDIA_ROOT> \
    --qvh-dir /path/to/qvhighlights \
    --breakfast-dir /path/to/breakfast
  ```

  *(Pass `--exclude-qvh` if you require strictly non-NC data.)*

### 3. Run causal streaming evaluation and score

Evaluate the public **`OpenMOSS-Team/MOSS-VL-Realtime`** checkpoint directly using the built-in `moss_vl_realtime` adapter (install `runner/adapters/moss_vl_realtime/requirements.txt`), or swap `--adapter` to `onestreamer`, `videochat3`, `aura`, `joyai`, `mock`, or any custom Python module exposing `create_session(checkpoint, **options)`:

```bash
python3 runner/run_streamclock.py \
  --adapter moss_vl_realtime \
  --checkpoint OpenMOSS-Team/MOSS-VL-Realtime \
  --input eval_data/main/streamclock_main_v3n.jsonl \
  --media-root <MEDIA_ROOT> \
  --output runs/moss_vl_realtime_main

python3 runner/score_streamclock.py runs/moss_vl_realtime_main \
  --input eval_data/main/streamclock_main_v3n.jsonl \
  --output scores/moss_vl_realtime_main
```

`score_streamclock.py` writes `exact.json` (exact-frame zero-tolerance scoring, including anchored `T1` strict execution and last-visible `T4` gold), `tolerant.json` (official tolerant scoring), and `coverage.json`.

---

## Documentation

- [`TASKS.md`](TASKS.md) — Taxonomy, prompts, and gold definitions for all 13 main tasks, diagnostics (`GS1`–`GS4`, `X1`–`X3`), and real-video tasks (`V1`/`V2`).
- [`EVALUATION.md`](EVALUATION.md) — Exact vs. tolerant scoring contracts, acknowledgment/first-clause stripping, anchored `T1`, `T4` last-visible offset, mechanism metrics, and `GS5-B` causal scoring.
- [`DATA_CARD.md`](DATA_CARD.md) — Dataset counts, split composition, provenance summary, and known limitations.
- [`DATA_LICENSES.md`](DATA_LICENSES.md) — Licensing summary for code (`Apache-2.0`), upstream media sources, and strict isolation of `CC-BY-NC-SA-4.0` QVHighlights annotations.

---

## OpenMOSS Ecosystem & Related Projects

- **[OpenMOSS/MOSS-VL](https://github.com/OpenMOSS/MOSS-VL)** ([Technical Report, arXiv:2608.15045](https://arxiv.org/abs/2608.15045) · [HF Weights: `OpenMOSS-Team/MOSS-VL-Realtime`](https://huggingface.co/OpenMOSS-Team/MOSS-VL-Realtime)): Open-weight cross-attention vision-language model series for long-form and real-time streaming video understanding, serving as the public streaming backbone evaluated and analyzed in StreamClock.
- **[StreamClock Benchmark Dataset on Hugging Face](https://huggingface.co/datasets/OpenMOSS-Team/StreamClock)**: Official benchmark-only dataset mirror with 13 structured configs (`main`, diagnostics, manifests, overlay recipes, and isolated real-video subsets).

---

## Citation

If you use StreamClock in your research, please cite the accompanying paper (see [`CITATION.bib`](CITATION.bib)):

```bibtex
@misc{tan2026streamclock,
  title         = {Knowing the Time Is Not Keeping Time: Temporal Commitments for Streaming Video-Language Models},
  author        = {Tan, Chenkun and Wang, Pengyu and Zhou, Shaojun and Zhou, Qirui and Jiang, Botian and Qiu, Xipeng},
  year          = {2026},
  eprint        = {2612.44261},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.44261}
}
```
