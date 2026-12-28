#!/usr/bin/env python3
"""Deterministic colored-square stimulus overlay renderer for StreamClock.

Reconstructs the exact T4 (Since event end) and T11 (Duration bin) visual
stimuli locally on user-obtained background videos (or on a clean synthetic
passive canvas) without redistributing any third-party videos.

Half-frame alignment rule:
- Every event starts at ``x.25`` seconds (``QUARTER = 0.25``) and has an
  integer-second duration ``D``.
- At 1 fps (timestamps ``0, 1, 2, ...``) and 2 fps (``0, 0.5, 1.0, ...``),
  boundaries never land on a sampling slot, so ``visible_frames / fps == D``
  holds identically across both frame rates.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

# RGB palette (primary) and BGR equivalents (for OpenCV verification)
PALETTE: dict[str, tuple[int, int, int]] = {
    "red": (255, 0, 0),
    "green": (0, 200, 0),
    "blue": (0, 0, 255),
    "yellow": (220, 220, 0),
    "purple": (200, 0, 200),
    "cyan": (0, 220, 220),
    "红色": (255, 0, 0),
    "绿色": (0, 200, 0),
    "蓝色": (0, 0, 255),
    "黄色": (220, 220, 0),
    "紫色": (200, 0, 200),
    "青色": (0, 220, 220),
}
PALETTE_BGR: dict[str, tuple[int, int, int]] = {
    name: (rgb[2], rgb[1], rgb[0]) for name, rgb in PALETTE.items()
}

BOX_FRAC = 0.16
MARGIN_FRAC = 0.06
QUARTER = 0.25
CORNERS = ("tl", "tr", "bl")


def _require_tool(name: str) -> str:
    exe = shutil.which(name)
    if not exe:
        raise FileNotFoundError(f"Required media binary not found on PATH: {name}")
    return exe


def probe_size(path: str | Path) -> tuple[int, int]:
    ffprobe = _require_tool("ffprobe")
    out = subprocess.run(
        [
            ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "csv=p=0:s=x", str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    w, h = out.split("x")[:2]
    return int(w), int(h)


def probe_duration(path: str | Path) -> float:
    ffprobe = _require_tool("ffprobe")
    out = subprocess.run(
        [
            ffprobe, "-v", "error",
            "-show_entries", "format=duration",
            "-of", "csv=p=0", str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return float(out)


def _event_fields(ev: dict) -> tuple[float, float, tuple[int, int, int], str]:
    start = float(ev["start_s"] if "start_s" in ev else ev["start"])
    dur = float(ev["duration_s"] if "duration_s" in ev else ev["dur"])
    if "rgb" in ev and ev["rgb"] is not None:
        r, g, b = [int(v) for v in ev["rgb"]]
        rgb = (r, g, b)
    else:
        cname = ev.get("color_en") or ev.get("color_zh") or ev["color"]
        rgb = PALETTE[cname]
    corner = str(ev.get("corner", "tl"))
    if corner not in CORNERS:
        raise ValueError(f"Unsupported corner: {corner!r} (expected one of {CORNERS})")
    return start, dur, rgb, corner


def corner_box(width: int, height: int, corner: str) -> dict[str, int]:
    side = int(min(width, height) * BOX_FRAC)
    margin = int(min(width, height) * MARGIN_FRAC)
    x = margin if corner in ("tl", "bl") else width - margin - side
    y = margin if corner in ("tl", "tr") else height - margin - side
    return {"x": x, "y": y, "side": side}


def visible_frames(ev: dict, fps: float, span_s: float) -> list[int]:
    """Return expected frame indices where ``ev`` is visible at ``fps``."""
    start, dur, _, _ = _event_fields(ev)
    end = start + dur
    n = int(span_s * fps) + 1
    return [i for i in range(n) if start <= i / fps <= end]


def generate_passive_background(
    dst: str | Path,
    duration_s: float,
    *,
    width: int = 640,
    height: int = 360,
    fps: int = 10,
    color: str = "0x20242B",
) -> Path:
    """Synthesize a clean passive background MP4 with ffmpeg (zero external media required)."""
    ffmpeg = _require_tool("ffmpeg")
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-v", "error", "-y",
        "-f", "lavfi",
        "-i", f"color=c={color}:s={width}x{height}:r={fps}:d={duration_s}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-an", str(dst_path),
    ]
    subprocess.run(cmd, check=True)
    return dst_path


def render_multi(
    src: str | Path,
    dst: str | Path,
    events: list[dict],
    *,
    size_hint: tuple[int, int] | None = None,
) -> dict:
    """Burn colored-square overlay events onto ``src`` in a single ffmpeg pass."""
    ffmpeg = _require_tool("ffmpeg")
    w, h = size_hint or probe_size(src)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    filters = []
    boxes = []
    for ev in events:
        start, dur, (r, g, b), corner = _event_fields(ev)
        box = corner_box(w, h, corner)
        boxes.append(box)
        end = start + dur
        filters.append(
            f"drawbox=x={box['x']}:y={box['y']}:w={box['side']}:h={box['side']}:"
            f"color=0x{r:02X}{g:02X}{b:02X}@1.0:t=fill:enable='between(t,{start},{end})'"
        )
    vf = ",".join(filters) if filters else "null"
    cmd = [
        ffmpeg, "-v", "error", "-y",
        "-i", str(src),
        "-vf", vf,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-an", str(dst_path),
    ]
    subprocess.run(cmd, check=True)
    return {"path": str(dst_path), "width": w, "height": h, "events": events, "boxes": boxes}


def detect_multi(manifest: dict, fps: float, span_s: float, *, tol: float = 60.0) -> dict[int, list[int]]:
    """Decode rendered video and verify square colors on each sampled frame (requires opencv-python)."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(manifest["path"])
    got = {i: [] for i in range(len(manifest["events"]))}
    n = int(span_s * fps) + 1
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_MSEC, (k / fps) * 1000.0)
        ok, frame = cap.read()
        if not ok:
            break
        for i, (ev, box) in enumerate(zip(manifest["events"], manifest["boxes"])):
            _, _, (r, g, b), _ = _event_fields(ev)
            patch = frame[box["y"]:box["y"] + box["side"], box["x"]:box["x"] + box["side"]]
            if patch.size == 0:
                continue
            med = np.median(patch.reshape(-1, 3), axis=0)
            target_bgr = np.array([b, g, r], dtype=float)
            if float(np.linalg.norm(med - target_bgr)) <= tol:
                got[i].append(k)
    cap.release()
    return got


def verify_multi(manifest: dict, fps: float, span_s: float) -> list[dict]:
    """Compare expected vs detected visible frames for every event."""
    got = detect_multi(manifest, fps, span_s)
    report = []
    for i, ev in enumerate(manifest["events"]):
        _, dur, _, corner = _event_fields(ev)
        want = visible_frames(ev, fps, span_s)
        have = got[i]
        ok = (
            bool(have)
            and abs(len(have) - len(want)) <= 1
            and abs(have[0] - want[0]) <= 1
            and abs(have[-1] - want[-1]) <= 1
        )
        report.append({
            "idx": i,
            "corner": corner,
            "want": want,
            "have": have,
            "ok": ok,
            "want_dur": dur,
            "have_dur": len(have) / fps,
        })
    return report


def render_from_recipe_jsonl(
    recipe_jsonl: str | Path,
    media_root: str | Path,
    *,
    main_only: bool = True,
    synthetic_bg: bool = False,
    limit: int = 0,
    overwrite: bool = False,
) -> dict:
    """Render stimulus videos locally from ``eval_data/main/stimulus_recipe.jsonl``."""
    media_root = Path(media_root)
    recipes = [
        json.loads(line)
        for line in Path(recipe_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if main_only:
        recipes = [r for r in recipes if r.get("used_in_main_v3n", True)]
    if limit > 0:
        recipes = recipes[:limit]

    rendered = skipped = missing_base = 0
    for rec in recipes:
        base_path = media_root / rec["base_video_path"]
        out_path = media_root / rec["output_video_path"]
        if out_path.is_file() and not overwrite:
            skipped += 1
            continue
        if not base_path.is_file():
            if synthetic_bg:
                generate_passive_background(base_path, float(rec["duration_s"]) + 1.0)
            else:
                missing_base += 1
                continue
        render_multi(base_path, out_path, rec["events"])
        rendered += 1
    return {
        "total_selected": len(recipes),
        "rendered": rendered,
        "skipped_existing": skipped,
        "missing_base": missing_base,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Render StreamClock visual stimulus overlays locally.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_batch = sub.add_parser("render-recipes", help="Render overlays from stimulus_recipe.jsonl")
    p_batch.add_argument("--recipes", type=Path, required=True)
    p_batch.add_argument("--media-root", type=Path, required=True)
    p_batch.add_argument("--include-pairs", action="store_true", help="Also render paired-corner auxiliary recipes")
    p_batch.add_argument("--synthetic-bg", action="store_true", help="Generate clean passive backgrounds if base clips are absent")
    p_batch.add_argument("--limit", type=int, default=0)
    p_batch.add_argument("--overwrite", action="store_true")

    p_single = sub.add_parser("render-one", help="Render a single overlay clip from JSON event list")
    p_single.add_argument("--src", type=Path, required=True)
    p_single.add_argument("--dst", type=Path, required=True)
    p_single.add_argument("--events-json", type=str, required=True)

    p_bg = sub.add_parser("make-bg", help="Generate a clean synthetic passive MP4 video")
    p_bg.add_argument("--dst", type=Path, required=True)
    p_bg.add_argument("--duration", type=float, default=10.0)
    p_bg.add_argument("--width", type=int, default=640)
    p_bg.add_argument("--height", type=int, default=360)

    args = parser.parse_args()
    if args.cmd == "render-recipes":
        res = render_from_recipe_jsonl(
            args.recipes,
            args.media_root,
            main_only=not args.include_pairs,
            synthetic_bg=args.synthetic_bg,
            limit=args.limit,
            overwrite=args.overwrite,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "render-one":
        events = json.loads(args.events_json)
        man = render_multi(args.src, args.dst, events)
        print(json.dumps(man, indent=2))
        return 0
    if args.cmd == "make-bg":
        out = generate_passive_background(args.dst, args.duration, width=args.width, height=args.height)
        print(json.dumps({"path": str(out), "duration_s": args.duration}))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
