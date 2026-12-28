#!/usr/bin/env python3
"""Deterministic local frame extractor for real-video GS5-B annotations.

No raw videos or extracted JPEG frames are distributed with StreamClock.
After obtaining upstream QVHighlights and/or Breakfast Actions videos from their
official hosts, run this script to populate ``media/gs5b_frames/`` on the exact
``decode_ts`` timestamp grid specified by ``gs5b_v1_event_wait.jsonl`` and
``gs5b_v2_event_cancel.jsonl``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


def _require_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise FileNotFoundError("ffmpeg not found on PATH")
    return exe


def resolve_source_video(
    row: dict,
    *,
    qvh_dir: Path | None,
    breakfast_dir: Path | None,
) -> Path | None:
    stratum = row["source_stratum"]
    parent_id = row["parent_source_id"]
    if stratum == "QVH" and qvh_dir is not None:
        for ext in (".mp4", ".mkv", ".webm"):
            cand = qvh_dir / f"{parent_id}{ext}"
            if cand.is_file():
                return cand
        matches = sorted(qvh_dir.glob(f"{parent_id}*"))
        return matches[0] if matches else None
    if stratum == "Breakfast" and breakfast_dir is not None:
        # parent_source_id format: "breakfast:P23:milk" -> match P23_*milk*.avi / .mp4
        parts = parent_id.split(":")
        if len(parts) == 3:
            _, person, activity = parts
            for pattern in (
                f"{person}/**/*{activity}*.mp4",
                f"{person}/**/*{activity}*.avi",
                f"**/{person}_*{activity}*.mp4",
                f"**/{person}_*{activity}*.avi",
            ):
                matches = sorted(breakfast_dir.glob(pattern))
                if matches:
                    return matches[0]
    return None


def extract_frames_for_row(
    row: dict,
    video_path: Path,
    media_root: Path,
    *,
    overwrite: bool = False,
) -> dict:
    """Extract causal frames matching ``row['model_input']['frames']`` timestamps."""
    ffmpeg = _require_ffmpeg()
    offset = float(row.get("source_clip_offset_seconds") or 0.0)
    frames = row["model_input"]["frames"]
    extracted = skipped = 0
    for fr in frames:
        dst = media_root / fr["path"]
        if dst.is_file() and not overwrite:
            skipped += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        ts = offset + float(fr["decode_timestamp"])
        cmd = [
            ffmpeg, "-v", "error", "-y",
            "-ss", f"{ts:.6f}",
            "-i", str(video_path),
            "-frames:v", "1",
            "-q:v", "2",
            str(dst),
        ]
        subprocess.run(cmd, check=True)
        extracted += 1
    return {"item_id": row["item_id"], "extracted": extracted, "skipped": skipped}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", type=Path, nargs="+", required=True, help="GS5-B annotation JSONL file(s)")
    parser.add_argument("--media-root", type=Path, required=True, help="Root directory where media/gs5b_frames/ will be written")
    parser.add_argument("--qvh-dir", type=Path, help="Directory containing user-obtained QVHighlights clips")
    parser.add_argument("--breakfast-dir", type=Path, help="Directory containing user-obtained Breakfast Actions clips")
    parser.add_argument("--exclude-qvh", action="store_true", help="Skip CC-BY-NC-SA-4.0 QVHighlights rows")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    rows = []
    for path in args.jsonl:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if args.exclude_qvh and r.get("source_stratum") == "QVH":
                    continue
                rows.append(r)
    if args.limit > 0:
        rows = rows[:args.limit]

    done = missing = 0
    for row in rows:
        src = resolve_source_video(row, qvh_dir=args.qvh_dir, breakfast_dir=args.breakfast_dir)
        if src is None:
            missing += 1
            continue
        extract_frames_for_row(row, src, args.media_root, overwrite=args.overwrite)
        done += 1
    print(json.dumps({"rows_selected": len(rows), "rows_extracted": done, "rows_missing_source": missing}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
