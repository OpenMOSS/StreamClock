#!/usr/bin/env python3
"""Validate and score StreamClock raw prediction directories (exact + tolerant)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner.common import DEFAULT_INPUT, atomic_json, sha256, validate_record
from scoring.exact_tolerant import score_rows


def load_raw_rows(raw_root: Path) -> list[dict]:
    rows = []
    if raw_root.is_file():
        for line in raw_root.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows
    for path in sorted(raw_root.rglob("raw_data.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_root", type=Path, help="Output directory from run_streamclock.py or raw_data.jsonl file")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Reference benchmark JSONL file")
    parser.add_argument("--output", type=Path, required=True, help="New output directory for exact.json, tolerant.json, coverage.json")
    parser.add_argument("--partial", action="store_true", help="Allow scoring a subset of items in --input")
    parser.add_argument("--no-drop-ack", action="store_true", help="Disable instruction-slot acknowledgment stripping")
    parser.add_argument("--no-t4-last-visible", action="store_true", help="Keep stored first-invisible T4 gold instead of +1/fps last-visible anchor")
    args = parser.parse_args()

    source_docs = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    release = {d["item_id"]: d for d in source_docs}
    rows = load_raw_rows(args.raw_root)
    if not rows:
        raise ValueError(f"No prediction rows found under {args.raw_root}")

    ids = [r["doc"]["item_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate item_id in raw predictions")
    unknown = set(ids) - set(release.keys())
    if unknown:
        raise ValueError(f"Unknown item_id(s) not in {args.input}: {sorted(unknown)[:5]}")

    for row in rows:
        if "raw_slots" in row and "execution" in row:
            validate_record(row, release[row["doc"]["item_id"]])

    full = len(rows) == len(release)
    if not full and not args.partial:
        raise ValueError(f"Coverage {len(rows)}/{len(release)}; pass --partial to score subsets")

    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out}")
    out.mkdir(parents=True)

    drop_ack = not args.no_drop_ack
    t4_last_visible = not args.no_t4_last_visible
    exact = score_rows(rows, mode="exact", drop_ack=drop_ack, t4_last_visible=t4_last_visible)
    tolerant = score_rows(rows, mode="tolerant", drop_ack=drop_ack, t4_last_visible=t4_last_visible)

    atomic_json(out / "exact.json", exact)
    atomic_json(out / "tolerant.json", tolerant)
    atomic_json(
        out / "coverage.json",
        {
            "scope": "full" if full else "partial",
            "rows": len(rows),
            "expected_rows": len(release),
            "input_sha256": sha256(args.input),
            "item_ids": ids,
        },
    )
    print(json.dumps({"output": str(out), "rows": len(rows), "scope": "full" if full else "partial"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
