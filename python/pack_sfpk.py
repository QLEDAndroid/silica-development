#!/usr/bin/env python3
"""
Standalone SynthV Flat / Flat Manager `.sfpk` Packager (`pack_sfpk.py`)
=======================================================================
Packages any R2 STD `.nofs` voicebank into a `.sfpk` installer archive
compatible with Synthesizer V Studio Flat / Flat Manager
(`InstallApi::installOne` & `TinyJson`).

Zero external dependencies (pure Python 3 standard library).
Automatically reads `.name` and `.version` from inside the `.nofs` archive
and optionally bundles `profile.png`, `background.png`, and `license.txt`.

Usage:
  python pack_sfpk.py --nofs voice.100.nofs
  python pack_sfpk.py --nofs teto_scratch_r2.nofs --output Kasane_Teto_STD.sfpk --profile profile.png --background background.png
  python pack_sfpk.py --nofs voice.100.nofs --assets-dir "C:\\path\\to\\voicebank_folder"
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import zipfile
from pathlib import Path
from typing import Dict, Optional, Sequence


def _normalize_version(raw: Optional[str]) -> str:
    """Normalizes version strings (e.g. '1.00', '100', 'v100') to R2 3-digit string ('100')."""
    if not raw:
        return "100"
    digits = re.sub(r"[^0-9]", "", str(raw).strip())
    if not digits:
        return "100"
    if len(digits) == 1:
        return digits + "00"
    if len(digits) == 2:
        return digits + "0"
    return digits[:3]


def _read_nofs_metadata(nofs_path: Path) -> Dict[str, str]:
    """
    Lightweight NOFS v10 reader (`0x0000F580`, paged 4096-byte FileHeader nodes)
    that extracts literal ASCII metadata entries (`.name`, `.version`, `.vendor`,
    `.language`, `.phoneset`, `.groups`) via targeted seeks without loading the
    full `.nofs` archive into RAM.
    """
    NOFS_MAGIC = 0x0000F580
    NOFS_VERSION = 10
    NOFS_PAGE_SIZE = 4096
    NOFS_HEADER_MAX_ENTRIES = (0xFF4 - 6) // 12  # 339

    meta: Dict[str, str] = {}
    wanted = {b".name", b".version", b".vendor", b".language", b".phoneset", b".groups"}
    file_actual_size = nofs_path.stat().st_size

    with nofs_path.open("rb") as f:
        hdr = f.read(16)
        if len(hdr) < 16:
            raise ValueError(f"File too small to be a valid NOFS v10 archive: {nofs_path}")
        magic, ver, declared_size = struct.unpack_from("<IIQ", hdr, 0)
        if magic != NOFS_MAGIC:
            raise ValueError(f"Invalid NOFS magic 0x{magic:08X} (expected 0x{NOFS_MAGIC:08X}): {nofs_path}")
        if ver != NOFS_VERSION:
            raise ValueError(f"Unsupported NOFS version {ver} (expected {NOFS_VERSION}): {nofs_path}")
        if declared_size != file_actual_size:
            raise ValueError(f"NOFS file_size mismatch: header={declared_size}, actual={file_actual_size}")

        # Walk FileHeader pages to collect entry offsets (with cycle detection)
        offsets = []
        seen_pages = set()
        hdr_off = 0x10
        page_idx = 0
        while hdr_off != 0:
            if hdr_off in seen_pages or page_idx >= 1024:
                raise ValueError(f"Cycle or excessive header page count in NOFS archive: {nofs_path}")
            if hdr_off + NOFS_PAGE_SIZE > file_actual_size:
                break
            seen_pages.add(hdr_off)
            f.seek(hdr_off)
            page = f.read(NOFS_PAGE_SIZE)
            if len(page) < NOFS_PAGE_SIZE:
                break
            p_size, p_type = struct.unpack_from("<IH", page, 0)
            exp_type = 0x1000 if page_idx == 0 else 0x2000
            if p_size != NOFS_PAGE_SIZE or p_type != exp_type:
                raise ValueError(f"Invalid NOFS FileHeader page at 0x{hdr_off:X}")
            next_off, _tail = struct.unpack_from("<QI", page, 0xFF4)
            for i in range(NOFS_HEADER_MAX_ENTRIES):
                tok, e_off = struct.unpack_from("<IQ", page, 6 + i * 12)
                if tok == 0 and e_off == 0:
                    break
                offsets.append(e_off)
            hdr_off = next_off
            page_idx += 1

        # Read only PlainText (0x0001) metadata entries matching `wanted`
        for e_off in offsets:
            if len(meta) == len(wanted):
                break
            f.seek(e_off)
            head = f.read(8)
            if len(head) < 8:
                continue
            blk_size, e_type, name_len = struct.unpack("<IHH", head)
            if e_type != 0x0001 or name_len > 32 or blk_size > 4096:
                continue
            raw_name = f.read(name_len)
            if raw_name in wanted:
                dlen_b = f.read(4)
                if len(dlen_b) < 4:
                    continue
                data_len = struct.unpack("<I", dlen_b)[0]
                data = f.read(data_len)
                meta[raw_name.decode("ascii")] = data.decode("utf-8", errors="replace").strip()

    return meta


def pack_sfpk(
    nofs_path: Path,
    output_sfpk: Optional[Path] = None,
    name_override: Optional[str] = None,
    version_override: Optional[str] = None,
    profile_path: Optional[Path] = None,
    background_path: Optional[Path] = None,
    license_path: Optional[Path] = None,
    assets_dir: Optional[Path] = None,
    compress: bool = False,
) -> Dict[str, object]:
    """Creates a Flat Manager `.sfpk` archive from a `.nofs` file."""
    nofs_p = Path(nofs_path)
    if not nofs_p.is_file():
        raise FileNotFoundError(f".nofs file not found: {nofs_p}")

    meta = _read_nofs_metadata(nofs_p)
    final_name = (name_override or meta.get(".name") or nofs_p.stem).strip()
    final_version = _normalize_version(version_override or meta.get(".version") or "100")

    if output_sfpk is None:
        safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", final_name).strip("_") or "voicebank"
        out_p = nofs_p.parent / f"{safe_name}_v{final_version}.sfpk"
    else:
        out_p = Path(output_sfpk)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    search_dir = Path(assets_dir) if assets_dir is not None else nofs_p.parent

    # Resolve optional visual & license assets
    prof_file = Path(profile_path) if profile_path else (search_dir / "profile.png")
    bg_file = Path(background_path) if background_path else (search_dir / "background.png")
    has_profile = prof_file.is_file()
    has_background = bg_file.is_file()

    # Flat Manager InstallApi::installOne exact TinyJson config.json schema
    cfg_obj = {
        "name": str(final_name),
        "version": str(final_version),
        "profile": bool(has_profile),
        "background": bool(has_background),
        "model_types": [],
        "models": [],
        "phonesets": [],
        "translations": "",
    }

    comp_mode = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    bundled_files = ["config.json", "voice.nofs"]

    with zipfile.ZipFile(out_p, "w", compression=comp_mode) as zf:
        # Always store config.json cleanly
        zf.writestr("config.json", json.dumps(cfg_obj, ensure_ascii=False))
        zf.write(nofs_p, arcname="voice.nofs")

        if has_profile:
            zf.write(prof_file, arcname="profile.png")
            bundled_files.append("profile.png")
        if has_background:
            zf.write(bg_file, arcname="background.png")
            bundled_files.append("background.png")

        if license_path and Path(license_path).is_file():
            zf.write(Path(license_path), arcname="license.txt")
            bundled_files.append("license.txt")
        else:
            for extra in ("license.txt", "license-en.txt"):
                cand = search_dir / extra
                if cand.is_file():
                    zf.write(cand, arcname=extra)
                    bundled_files.append(extra)

    return {
        "status": "OK",
        "sfpk_path": str(out_p),
        "sfpk_size_bytes": out_p.stat().st_size,
        "name": final_name,
        "version": final_version,
        "vendor": meta.get(".vendor", ""),
        "language": meta.get(".language", ""),
        "phoneset": meta.get(".phoneset", ""),
        "groups": meta.get(".groups", ""),
        "bundled_files": bundled_files,
        "config_json": cfg_obj,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pack_sfpk.py",
        description="Pack a Synthesizer V R2 STD .nofs voicebank into a Flat Manager .sfpk installer package.",
    )
    parser.add_argument("--nofs", required=True, help="Path to input .nofs voicebank (e.g. voice.100.nofs)")
    parser.add_argument("--output", "-o", default=None, help="Output .sfpk path (default: <name>_v<ver>.sfpk next to .nofs)")
    parser.add_argument("--name", default=None, help="Override voicebank name (default: read from .nofs)")
    parser.add_argument("--version", default=None, help="Override 3-digit version string (default: read from .nofs, e.g. 100)")
    parser.add_argument("--profile", default=None, help="Optional path to profile.png avatar")
    parser.add_argument("--background", default=None, help="Optional path to background.png")
    parser.add_argument("--license", default=None, help="Optional path to license.txt")
    parser.add_argument("--assets-dir", default=None, help="Optional folder to auto-detect profile.png, background.png, license.txt")
    parser.add_argument("--compress", action="store_true", help="Use ZIP deflate compression (smaller .sfpk, slower to pack)")

    args = parser.parse_args(argv)
    res = pack_sfpk(
        nofs_path=Path(args.nofs),
        output_sfpk=Path(args.output) if args.output else None,
        name_override=args.name,
        version_override=args.version,
        profile_path=Path(args.profile) if args.profile else None,
        background_path=Path(args.background) if args.background else None,
        license_path=Path(args.license) if args.license else None,
        assets_dir=Path(args.assets_dir) if args.assets_dir else None,
        compress=bool(args.compress),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())