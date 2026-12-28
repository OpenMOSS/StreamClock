#!/usr/bin/env python3
"""Run any causal streaming model adapter on StreamClock JSONL suites."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
from pathlib import Path
import sys
import traceback

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner.common import (
    ADAPTERS_ROOT,
    BUILTIN_ADAPTERS,
    DEFAULT_INPUT,
    atomic_json,
    infer_doc,
    load_adapter,
    resolve_video_path,
    sha256,
    shard_lock,
    validate_doc,
    validate_record,
)


def select_rows(args):
    docs = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [d["item_id"] for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("input contains duplicate item_id")
    selected = [
        (i, d)
        for i, d in enumerate(docs)
        if (not args.tasks or d["task"] in args.tasks)
        and (not args.arms or d["arm"] in args.arms)
        and (not args.languages or d["lang"] in args.languages)
        and (not args.item_ids or d["item_id"] in args.item_ids)
    ]
    if args.item_ids and set(args.item_ids) != {d["item_id"] for _, d in selected}:
        raise ValueError("item-id selection is absent or conflicts with filters")
    if args.limit:
        selected = selected[:args.limit]
    selection = list(selected)
    selected = [
        (i, d)
        for pos, (i, d) in enumerate(selected)
        if pos % args.num_shards == args.shard_index
    ]
    if not selected:
        raise ValueError("empty sample selection")
    for _, d in selected:
        validate_doc(d)
        vpath = resolve_video_path(d["video_path"], media_root=args.media_root)
        if not vpath.is_file():
            raise FileNotFoundError(f"Missing video file: {vpath} (pass --media-root if media lives elsewhere)")
    return docs, selected, selection


def adapter_hashes(name: str) -> dict[str, str]:
    key = name.lower()
    if key not in BUILTIN_ADAPTERS:
        return {}
    root = ADAPTERS_ROOT / BUILTIN_ADAPTERS[key]
    return {
        str(p.relative_to(root)): sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix in {".py", ".json", ".txt"} and "__pycache__" not in p.parts
    }


def runtime_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": sys.version.split()[0]}
    for pkg in ("torch", "transformers", "av", "numpy", "Pillow"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def materialize_raw(shard_dir: Path, records: list[Path]) -> None:
    path = shard_dir / "raw_data.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as output:
        for record in records:
            if record.exists():
                output.write(json.dumps(json.loads(record.read_text(encoding="utf-8")), ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def run_locked_shard(args, selected, checkpoint_str: str, identity: dict, shard: Path) -> int:
    meta = shard / "run_meta.json"
    old = None
    if meta.exists():
        if not args.resume:
            raise FileExistsError(f"use a new output directory or pass --resume: {shard}")
        old = json.loads(meta.read_text(encoding="utf-8"))
        if any(old.get(k) != v for k, v in identity.items()):
            raise ValueError("resume identity differs from existing shard metadata")
    elif args.resume:
        raise FileNotFoundError("resume requested without existing run metadata")

    records = [shard / "records" / f"{i:06d}.json" for i, _ in selected]
    atomic_json(shard / "run_done.json", {"state": "running", "scoreable": False})
    atomic_json(meta, {**identity, "model_metadata": old.get("model_metadata") if old else None})
    atomic_json(shard / "errors.json", [])

    errors = []
    complete = truncated = 0
    session = None
    try:
        session = load_adapter(args.adapter).create_session(
            checkpoint_str,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
            **args.options,
        )
        atomic_json(meta, {**identity, "model_metadata": getattr(session, "metadata", None)})
        for (index, doc), record in zip(selected, records):
            if record.exists():
                cached = json.loads(record.read_text(encoding="utf-8"))
                expected = min(args.max_steps or len(doc["decode_ts"]), len(doc["decode_ts"]))
                validate_record(cached, doc, decisions=expected)
                status = cached["execution"]["status"]
                complete += status == "complete"
                truncated += status == "truncated"
                continue
            try:
                row = infer_doc(session, doc, media_root=args.media_root, max_steps=args.max_steps)
                row["model"] = args.adapter
                atomic_json(record, row)
                complete += row["execution"]["status"] == "complete"
                truncated += row["execution"]["status"] == "truncated"
            except Exception:
                errors.append({"item_id": doc["item_id"], "index": index, "traceback": traceback.format_exc()})
                atomic_json(shard / "errors.json", errors)
                print(errors[-1]["traceback"], file=sys.stderr, flush=True)
                if not args.keep_going:
                    break
    finally:
        if session is not None and hasattr(session, "close"):
            session.close()
        atomic_json(shard / "errors.json", errors)
        materialize_raw(shard, records)
        failed = bool(errors) or (complete + truncated != len(selected))
        atomic_json(
            shard / "run_done.json",
            {
                "state": "failed" if failed else "truncated" if truncated else "complete",
                "complete_samples": complete,
                "truncated_samples": truncated,
                "failed_samples": len(errors),
                "selected_samples": len(selected),
                "scoreable": (not failed) and (not truncated) and (complete == len(selected)) and (args.max_steps is None),
            },
        )
    return 1 if errors else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, help="Built-in adapter (mock, moss_vl_realtime, onestreamer, videochat3, aura, joyai) or Python module path")
    parser.add_argument("--checkpoint", type=str, default="mock", help="Local path or Hugging Face model repo ID")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--media-root", type=Path, help="Base directory for resolving relative video_path fields")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--languages", nargs="+", choices=("en", "zh"))
    parser.add_argument("--item-ids", nargs="+")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--options", type=json.loads, default={})
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    args = parser.parse_args()

    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards or args.limit < 0:
        parser.error("invalid shard/limit settings")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("max-steps must be positive")
    if args.max_new_tokens < 1 or not math.isfinite(args.repetition_penalty) or args.repetition_penalty <= 0:
        parser.error("invalid generation limits")

    docs, selected, selection = select_rows(args)
    identity = {
        "schema": "streamclock.run/v1",
        "adapter": args.adapter,
        "checkpoint": args.checkpoint,
        "input": str(args.input.resolve()),
        "input_sha256": sha256(args.input),
        "adapter_sha256": adapter_hashes(args.adapter),
        "source_rows": len(docs),
        "selected_ids": [d["item_id"] for _, d in selected],
        "original_indices": [i for i, _ in selected],
        "selection_ids": [d["item_id"] for _, d in selection],
        "selection_indices": [i for i, _ in selection],
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "max_steps": args.max_steps,
        "max_new_tokens": args.max_new_tokens,
        "repetition_penalty": args.repetition_penalty,
        "options": args.options,
        "runtime_versions": runtime_versions(),
    }
    if args.preflight:
        print(json.dumps({"preflight": "passed", **identity}, ensure_ascii=False, indent=2))
        return 0
    if args.output is None:
        parser.error("--output is required for inference")
    shard = args.output.resolve() / "_shards" / f"shard_{args.shard_index:03d}"
    with shard_lock(shard):
        return run_locked_shard(args, selected, args.checkpoint, identity, shard)


if __name__ == "__main__":
    sys.exit(main())
