#!/usr/bin/env python3
"""Minimal open-source example addon for Silica Studio."""
import argparse
import os
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Silica Studio Example Addon")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect a folder of WAV/LAB files")
    p_ins.add_argument("--input-dir", required=True)
    p_ins.add_argument("--output", required=True)
    p_ins.add_argument("--name", default="Example Voice STD")
    p_ins.add_argument("--language", default="auto")
    p_ins.add_argument("--export-sfpk", action="store_true")
    p_ins.add_argument("--store-llsm", action="store_true")

    args, unknown = parser.parse_known_args()
    src = Path(args.input_dir)
    if not src.is_dir():
        print(f"ERROR: Input directory not found: {src}", file=sys.stderr, flush=True)
        return 1

    wavs = list(src.rglob("*.wav"))
    labs = list(src.rglob("*.lab"))
    print(f"Voice Name : {args.name}", flush=True)
    print(f"Language   : {args.language}", flush=True)
    print(f"Output     : {args.output}", flush=True)
    print(f"Temp Dir   : {os.environ.get('TEMP', '(default)')}", flush=True)
    print(f"Found      : {len(wavs)} .wav file(s), {len(labs)} .lab file(s)", flush=True)
    if unknown:
        print(f"Ignored extra args: {unknown}", flush=True)
    print("Demo inspection complete! Replace this logic with your custom importer.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
