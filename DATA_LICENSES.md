# Licenses and Upstream Data Attribution

## 1. Repository Code and Newly Authored Benchmark Annotations

Unless explicitly noted otherwise below, all source code (`scoring/`, `media_prep/`, `runner/`, `tests/`) and newly authored benchmark JSONL files (`eval_data/main/`, `eval_data/diagnostics/`) are licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

---

## 2. Reference Model Adapters (`runner/adapters/`)

| Adapter | Provenance & License | Included Files |
|---|---|---|
| `runner/adapters/mock/` | Newly authored CPU-only mock session (`Apache-2.0`) | `adapter.py` |
| `runner/adapters/moss_vl_realtime/` | Clean-room public Transformers adapter for `OpenMOSS-Team/MOSS-VL-Realtime` (`Apache-2.0`) | `adapter.py`, `requirements.txt` |
| `runner/adapters/onestreamer/` | Adapted from `MCG-NJU/OneStreamer` (`Apache-2.0`) | `adapter.py`, upstream `LICENSE`, upstream `NOTICE`, `requirements.txt` |
| `runner/adapters/videochat3/` | Adapted from `MCG-NJU/VideoChat3-4B` (`Apache-2.0`) | `adapter.py`, `native_session.py`, upstream `LICENSE`, `requirements.txt` |
| `runner/adapters/aura/` | Clean-room self-written Hugging Face `transformers` adapter (`Apache-2.0`); **zero upstream source code copied** | `adapter.py`, `requirements.txt` |
| `runner/adapters/joyai/` | Clean-room self-written Hugging Face `transformers` adapter (`Apache-2.0`); **zero upstream source code copied** | `adapter.py`, `requirements.txt` |

Model weights are never hosted or bundled in this repository; users load weights directly from their official Hugging Face / GitHub releases subject to each model's own license.

---

## 3. Isolated Real-Video Subset (`eval_data/real_video_cc_by_nc_sa/`)

- **QVHighlights portion** (38 instances / 152 views, `source_stratum == "QVH"`): Derived from QVHighlights (Lei et al., NeurIPS 2021) and isolated under **CC-BY-NC-SA-4.0** (Non-Commercial, ShareAlike). See [`eval_data/real_video_cc_by_nc_sa/LICENSE_DATA.md`](eval_data/real_video_cc_by_nc_sa/LICENSE_DATA.md) for full attribution and modification notices.
- **Breakfast Actions portion** (30 instances / 120 views, `source_stratum == "Breakfast"`): Derived from Breakfast Actions (Kuehne et al., 2014), licensed under **CC-BY-4.0**.

---

## 4. Upstream Background Video Sources (Zero Media Redistributed)

StreamClock distributes **zero raw videos and zero extracted video frames**. Background clip identifiers in `eval_data/main/video_manifest.jsonl` and `eval_data/diagnostics/finegym_manifest.jsonl` point to the following upstream datasets, which users must obtain directly under each source's own terms:

| Source Key | Dataset | Upstream Terms / Access |
|---|---|---|
| `pvqa_ego`, `estp` | ProactiveVideoQA / ESTP (Ego4D) | Ego4D signed license (NDA) |
| `pvqa_tv` | ProactiveVideoQA (TV subset) | Upstream dataset access / third-party TV copyright |
| `river` | RIVER | Upstream Ego4D / YouTube Terms of Service |
| `ovo` | OVO-Bench | Upstream YouTube Terms of Service |
| `omnimmi` | OmniMMI | Upstream Ego4D / YouTube Terms of Service |
| `vispeak` | ViSpeak-Bench | Upstream dataset access / third-party media terms |
| `finegym` | FineGym (`gym99`) | FineGym annotations + YouTube Terms of Service (passive backgrounds only) |

For all non-real-video suites (`eval_data/main/` and `eval_data/diagnostics/`), users who do not wish to download third-party background videos can synthesize clean passive background videos locally via `media_prep/stimulus_renderer.py --synthetic-bg`.
