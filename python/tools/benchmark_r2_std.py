#!/usr/bin/env python3
"""
Silica Creator - Official R2 STD Voicebank Benchmark Tool
=========================================================
Compares any Silica-built `.nofs` voicebank (and/or rendered `.wav`) directly
against one or more official Dreamtonics R2 STD `.nofs` reference voicebanks
(e.g., D:\\SilicaTrainBanks) on:
  1. Root Config Parity (use_enc_only, concat_reg_fade, pf_eq_voiced, groups)
  2. LCOD72 Spectral Distribution & 4-Band Mel Tilt (Low / Mid / Presence / Air)
  3. 5-Band Aperiodicity (BAP5) medians across libllsm2 channels
  4. Voiced F0 stability (frame-to-frame semitone jitter)
  5. Consonant-to-Vowel balance (unvoiced vs voiced spec64 delta in dB)
  6. Transition Smoothness (boundary vs interior frame-to-frame spec64 L2 flux)
  7. UDE Ensemble Base Consonant Duration (ms)
  8. Optional WAV Render QA (peak, clipping, active RMS, 5-band tilt, dips)

Outputs a side-by-side ASCII scorecard (0-100 Parity Score) + optional JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import wave
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Locate r1_to_r2_std_converter.py from python/ or addons/silica-importers/
_THIS = Path(__file__).resolve()
for _cand in (_THIS.parent.parent, _THIS.parent.parent.parent / "addons" / "silica-importers"):
    if (_cand / "r1_to_r2_std_converter.py").is_file() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import r1_to_r2_std_converter as r2c


def _parse_timeline_boundaries_frames(txt_data: bytes, hop_sec: float = 220.0 / 44100.0) -> List[int]:
    """Extracts internal phoneme boundary frame indices from a `.txt` timeline."""
    if len(txt_data) < 8:
        return []
    magic, cnt = struct.unpack_from("<II", txt_data, 0)
    if magic != 0x0000FCFC or cnt <= 1:
        return []
    bnds: List[int] = []
    pos = 8
    for i in range(cnt):
        if pos + 4 > len(txt_data):
            break
        slen = struct.unpack_from("<I", txt_data, pos)[0]
        pos += 4 + slen
        if pos + 8 > len(txt_data):
            break
        t0, t1 = struct.unpack_from("<ff", txt_data, pos)
        pos += 8
        if i > 0 and math.isfinite(t0) and t0 > 0.0:
            bnds.append(int(round(t0 / hop_sec)))
    return bnds


def _extract_ude_base_ms(reader: r2c.NOFSReader) -> Optional[float]:
    """Reads base consonant duration bias (b6, last float) from UDE ensemble members."""
    vals: List[float] = []
    for m_idx in range(5):
        key = f"\x8d\xc6+[i{m_idx}".encode("latin1")
        if key in reader.entries_by_name:
            blob = reader.entries_by_name[key].data
            if len(blob) >= 16 and (len(blob) % 4) == 0:
                b6 = struct.unpack_from("<f", blob, len(blob) - 4)[0]
                if math.isfinite(b6) and 0.005 <= b6 <= 0.300:
                    vals.append(b6 * 1000.0)
    return float(np.median(vals)) if vals else None


def _read_nofs_bytes_from_path(path: Path) -> bytes:
    """Reads raw .nofs bytes directly from a .nofs file or inside a .svpk/.sfpk ZIP archive."""
    suf = path.suffix.lower()
    if suf in (".svpk", ".sfpk", ".zip"):
        with zipfile.ZipFile(path, "r") as zf:
            nofs_members = [m for m in zf.namelist() if m.lower().endswith(".nofs")]
            if not nofs_members:
                raise ValueError(f"No .nofs file found inside {path.name}")
            # Prefer voice.nofs or largest .nofs member
            nofs_members.sort(key=lambda m: (0 if m.lower().endswith("voice.nofs") else 1, -zf.getinfo(m).file_size))
            return zf.read(nofs_members[0])
    return path.read_bytes()


def analyze_nofs(nofs_path: Path, max_units_per_group: int = 60) -> Dict[str, object]:
    """Extracts structural and LCOD72 acoustic metrics from a single R2 STD `.nofs`, `.svpk`, or `.sfpk`."""
    raw = _read_nofs_bytes_from_path(nofs_path)
    reader = r2c.NOFSReader(raw)
    cfg = reader.parse_feff_config(b"\x91")
    str_map, f64_map, i32_map = cfg[0], cfg[1], cfg[2]

    name = reader.entries_by_name[b".name"].data.decode("utf-8", errors="replace") if b".name" in reader.entries_by_name else nofs_path.stem
    lang = (str_map.get("language") or ["?"])[0]
    pset = (str_map.get("phoneset") or ["?"])[0]
    use_enc_only = int((i32_map.get("use_enc_only") or [0])[0])
    concat_fade = float((f64_map.get("concat_reg_fade") or [0.25])[0])
    pf_eq_v = [float(x) for x in f64_map.get("pf_eq_voiced", [])]

    # Collect group dirs from group_mapdir (triplets [label, dir, ""])
    gmd = str_map.get("group_mapdir", [])
    groups: List[str] = []
    for i in range(1, len(gmd), 3):
        g = str(gmd[i]).strip()
        if g and g not in groups:
            groups.append(g)
    if not groups:
        groups = [str(g) for g in str_map.get("default_group", []) if str(g).strip()]

    v_spec_list: List[np.ndarray] = []
    u_spec_list: List[np.ndarray] = []
    v_bap_list: List[np.ndarray] = []
    f0_jitters: List[float] = []
    interior_flux: List[float] = []
    boundary_flux: List[float] = []
    total_units = 0
    sampled_units = 0

    for g_name in groups:
        cat_key = r2c.nofs_encode_path(f"{g_name}/\x93")
        if cat_key not in reader.entries_by_name:
            continue
        cat_cfg = reader.parse_feff_config(cat_key)
        u_names = [str(u) for u in cat_cfg[0].get("entries", []) if str(u)]
        total_units += len(u_names)
        if not u_names:
            continue
        step = max(1, len(u_names) // max_units_per_group)
        for u_str in u_names[::step][:max_units_per_group]:
            lcod_key = r2c.nofs_encode_path(f"{g_name}/\xa3/{u_str}.lcod")
            if lcod_key not in reader.entries_by_name:
                continue
            lcod_ent = reader.entries_by_name[lcod_key]
            n_fr = len(lcod_ent.table_item_offsets)
            if n_fr < 4:
                continue
            sampled_units += 1

            txt_key = r2c.nofs_encode_path(f"{g_name}/\xa1/{u_str}.txt")
            bnd_set = set()
            if txt_key in reader.entries_by_name:
                bnd_set = set(_parse_timeline_boundaries_frames(reader.entries_by_name[txt_key].data))

            u_specs = np.empty((n_fr, 64), dtype=np.float32)
            u_baps = np.empty((n_fr, 5), dtype=np.float32)
            u_voiced = np.zeros(n_fr, dtype=bool)
            u_f0 = np.zeros(n_fr, dtype=np.float32)

            ok_fr = 0
            for fi in range(n_fr):
                pl = reader.get_table_item_payload(lcod_ent.table_item_offsets[fi])
                if len(pl) < 28:
                    continue
                is_v = pl[0] > 127
                f0_v = struct.unpack_from("<f", pl, 1)[0]
                c3_min, c3_max = struct.unpack_from("<ff", pl, 7)
                sp, nxt = r2c.decode_ar2_u16_vector(pl, 15, 64, c3_min, c3_max)
                if len(sp) != 64 or nxt + 13 > len(pl):
                    continue
                b_min, b_max = struct.unpack_from("<ff", pl, nxt)
                b_u8 = np.frombuffer(pl[nxt + 8 : nxt + 13], dtype=np.uint8).astype(np.float32)
                bap = b_min + (b_u8 / 255.0) * (b_max - b_min)

                u_voiced[ok_fr] = is_v
                u_f0[ok_fr] = f0_v
                u_specs[ok_fr] = sp
                u_baps[ok_fr] = bap
                ok_fr += 1

            if ok_fr < 4:
                continue
            u_voiced = u_voiced[:ok_fr]
            u_f0 = u_f0[:ok_fr]
            u_specs = u_specs[:ok_fr]
            u_baps = u_baps[:ok_fr]

            # Filter out dead-silence frames (mean spec64 < -8.5 Np)
            frame_peak = np.max(u_specs, axis=1)
            active_v = u_voiced & (frame_peak > -9.5)
            active_u = (~u_voiced) & (frame_peak > -9.5)

            if np.any(active_v):
                v_spec_list.append(u_specs[active_v])
                v_bap_list.append(u_baps[active_v])
            if np.any(active_u):
                u_spec_list.append(u_specs[active_u])

            # Voiced F0 jitter (frame-to-frame |delta semitones|)
            vv = active_v[:-1] & active_v[1:] & (u_f0[:-1] > 40.0) & (u_f0[1:] > 40.0)
            if np.any(vv):
                st_diff = np.abs(12.0 * np.log2(u_f0[1:][vv] / u_f0[:-1][vv]))
                f0_jitters.append(float(np.median(st_diff)))

            # Frame-to-frame spec64 L2 flux (interior vs phoneme boundary)
            if ok_fr >= 6:
                diffs = np.linalg.norm(u_specs[1:] - u_specs[:-1], axis=1)
                for fi in range(1, ok_fr - 1):
                    if frame_peak[fi] <= -9.5 or frame_peak[fi - 1] <= -9.5:
                        continue
                    if fi in bnd_set or (fi - 1) in bnd_set or (fi + 1) in bnd_set:
                        boundary_flux.append(float(diffs[fi - 1]))
                    elif u_voiced[fi] and u_voiced[fi - 1]:
                        interior_flux.append(float(diffs[fi - 1]))

    v_all = np.concatenate(v_spec_list, axis=0) if v_spec_list else np.zeros((1, 64), dtype=np.float32)
    u_all = np.concatenate(u_spec_list, axis=0) if u_spec_list else np.zeros((1, 64), dtype=np.float32)
    b_all = np.concatenate(v_bap_list, axis=0) if v_bap_list else np.zeros((1, 5), dtype=np.float32)

    # 4-band Mel spectral profile in dB (1 Np = 8.6858896 dB)
    NP2DB = 8.6858896
    v_low = float(np.median(np.mean(v_all[:, 0:16], axis=1))) * NP2DB
    v_mid = float(np.median(np.mean(v_all[:, 16:32], axis=1))) * NP2DB
    v_pres = float(np.median(np.mean(v_all[:, 32:48], axis=1))) * NP2DB
    v_air = float(np.median(np.mean(v_all[:, 48:64], axis=1))) * NP2DB
    v_mean_db = float(np.median(np.mean(v_all, axis=1))) * NP2DB
    u_mean_db = float(np.median(np.mean(u_all, axis=1))) * NP2DB if u_spec_list else float("nan")
    bap_med = [round(float(x), 3) for x in np.median(b_all, axis=0)]

    return {
        "file": str(nofs_path),
        "name": name,
        "language": lang,
        "phoneset": pset,
        "size_mb": round(len(raw) / (1024.0 * 1024.0), 2),
        "groups": groups,
        "total_units": total_units,
        "sampled_units": sampled_units,
        "use_enc_only": use_enc_only,
        "concat_reg_fade": round(concat_fade, 3),
        "pf_eq_voiced": pf_eq_v,
        "ude_base_ms": round(_extract_ude_base_ms(reader), 1) if _extract_ude_base_ms(reader) is not None else None,
        "voiced_mean_db": round(v_mean_db, 2),
        "unvoiced_rel_db": round(u_mean_db - v_mean_db, 2) if math.isfinite(u_mean_db) else None,
        "tilt_mid_rel_low_db": round(v_mid - v_low, 2),
        "tilt_pres_rel_low_db": round(v_pres - v_low, 2),
        "tilt_air_rel_low_db": round(v_air - v_low, 2),
        "bap5_med": bap_med,
        "f0_jitter_st": round(float(np.median(f0_jitters)), 4) if f0_jitters else None,
        "interior_flux_med": round(float(np.median(interior_flux)), 3) if interior_flux else None,
        "boundary_flux_med": round(float(np.median(boundary_flux)), 3) if boundary_flux else None,
        "boundary_flux_p95": round(float(np.percentile(boundary_flux, 95)), 3) if boundary_flux else None,
    }


def analyze_wav(wav_path: Path) -> Dict[str, object]:
    """Measures render quality metrics on a synthesized WAV file."""
    with wave.open(str(wav_path), "rb") as wf:
        sr, nch, sw = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        v = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
        v = np.where(v >= 0x800000, v - 0x1000000, v)
        x = v.astype(np.float32) / 8388608.0
    else:
        x = np.frombuffer(raw, dtype=np.float32)
    if nch > 1:
        x = x.reshape(-1, nch).mean(axis=1)

    nfft, hop = 2048, 220
    win = np.hanning(nfft).astype(np.float32)
    nfr = max(0, (len(x) - nfft) // hop)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    bands = [
        (freqs >= 100) & (freqs < 1000),
        (freqs >= 1000) & (freqs < 4000),
        (freqs >= 4000) & (freqs < 8000),
        (freqs >= 8000) & (freqs < 16000),
        (freqs >= 16000),
    ]
    eb_rows = []
    step = max(1, nfr // 6000)
    for fi in range(0, nfr, step):
        seg = x[fi * hop : fi * hop + nfft]
        if 20.0 * math.log10(float(np.sqrt(np.mean(seg ** 2) + 1e-12))) > -30.0:
            psd = (np.abs(np.fft.rfft(seg * win)) + 1e-9) ** 2
            eb_rows.append([10.0 * math.log10(float(np.mean(psd[m])) + 1e-18) for m in bands])
    eb = np.median(eb_rows, axis=0) if eb_rows else np.zeros(5)
    eb_rel = eb - eb[0]

    hop5 = int(sr * 0.005)
    n5 = len(x) // hop5
    rms5 = 20.0 * np.log10(np.sqrt(np.mean(x[: n5 * hop5].reshape(n5, hop5) ** 2, axis=1) + 1e-12))
    active = rms5[rms5 > -45.0]
    dips = 0
    last_dip = -1.0
    for i in range(4, len(rms5) - 4):
        lm = float(np.max(rms5[max(0, i - 8) : i - 1]))
        rm = float(np.max(rms5[i + 2 : min(len(rms5), i + 9)]))
        if lm > -24.0 and rm > -24.0 and rms5[i] < min(lm, rm) - 14.0:
            t_s = i * 0.005
            if t_s - last_dip > 0.08:
                dips += 1
                last_dip = t_s

    # Fine-grained vocal bands (rel 350-1000 Hz body) + deep (>12 dB) mid-phrase dips
    hop10 = max(1, int(sr * 0.010))
    win25 = max(64, int(sr * 0.025))
    nfr25 = max(0, (len(x) - win25) // hop10)
    sub_db = mid_db = himid_db = sibil_db = air_db = 0.0
    dips12 = 0
    if nfr25 > 6:
        w25 = np.hanning(win25).astype(np.float32)
        rms10 = np.empty(nfr25, dtype=np.float32)
        act_segs = []
        for fi in range(nfr25):
            seg = x[fi * hop10 : fi * hop10 + win25]
            rv = 20.0 * math.log10(float(np.sqrt(np.mean(seg ** 2) + 1e-12)))
            rms10[fi] = rv
            if rv > -45.0:
                act_segs.append(seg * w25)
        for fi in range(3, nfr25 - 3):
            if rms10[fi - 3] > -45.0 and rms10[fi + 3] > -45.0 and (min(rms10[fi - 3], rms10[fi + 3]) - rms10[fi]) > 12.0:
                dips12 += 1
        if act_segs:
            sp2 = (np.abs(np.fft.rfft(np.stack(act_segs, axis=0), n=2048, axis=1)) ** 2)
            f2 = np.fft.rfftfreq(2048, 1.0 / sr)
            def _bdb(a: float, b: float) -> float:
                m = (f2 >= a) & (f2 < b)
                return 10.0 * math.log10(float(np.mean(sp2[:, m])) + 1e-18)
            body = _bdb(350, 1000)
            sub_db = _bdb(100, 350) - body
            mid_db = _bdb(1000, 3000) - body
            himid_db = _bdb(3000, 6000) - body
            sibil_db = _bdb(6000, 10000) - body
            air_db = _bdb(10000, 16000) - body

    return {
        "file": str(wav_path),
        "duration_s": round(len(x) / float(sr), 2),
        "peak_dbfs": round(20.0 * math.log10(max(1e-9, float(np.max(np.abs(x))))), 2),
        "clipped_samples": int(np.sum(np.abs(x) >= 0.999)),
        "active_med_dbfs": round(float(np.median(active)), 2) if len(active) else -99.0,
        "tilt_1_4k_db": round(float(eb_rel[1]), 1),
        "tilt_4_8k_db": round(float(eb_rel[2]), 1),
        "tilt_8_16k_db": round(float(eb_rel[3]), 1),
        "tilt_16k_plus_db": round(float(eb_rel[4]), 1),
        "sharp_dips_gt14db": dips,
        "deep_dips_gt12db": dips12,
        "sub_100_350_db": round(sub_db, 2),
        "mid_1_3k_db": round(mid_db, 2),
        "himid_3_6k_db": round(himid_db, 2),
        "sibil_6_10k_db": round(sibil_db, 2),
        "air_10_16k_db": round(air_db, 2),
    }


def _collect_nofs_files(paths: Sequence[str]) -> List[Path]:
    out: List[Path] = []
    exts = {".nofs", ".svpk", ".sfpk"}
    for raw_p in paths:
        p = Path(raw_p)
        if p.is_file() and p.suffix.lower() in exts:
            out.append(p)
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in exts:
                    out.append(f)
    return out


def _compare_and_score(target: Dict[str, object], refs: List[Dict[str, object]]) -> Tuple[float, List[Dict[str, object]]]:
    """Computes side-by-side deltas and a 0-100 Official R2 STD Parity Score."""
    specs = [
        ("voiced_mean_db", "Voiced Mean Level (dB)", 3.5, 6.5),
        ("unvoiced_rel_db", "Consonant-to-Vowel (dB)", 4.0, 8.0),
        ("tilt_mid_rel_low_db", "Spectral Tilt Mid (1-4k)", 3.5, 7.0),
        ("tilt_pres_rel_low_db", "Spectral Tilt Pres (4-8k)", 4.0, 8.0),
        ("tilt_air_rel_low_db", "Spectral Tilt Air (8-22k)", 5.0, 10.0),
        ("bap_0", "BAP Band 0 (0-3 kHz)", 0.04, 0.10),
        ("bap_1", "BAP Band 1 (3-6 kHz)", 0.10, 0.22),
        ("bap_2", "BAP Band 2 (6-10 kHz)", 0.15, 0.30),
        ("bap_3", "BAP Band 3 (10-16 kHz)", 0.15, 0.30),
        ("f0_jitter_st", "F0 Jitter (semitones)", 0.04, 0.10),
        ("interior_flux_med", "Interior Spec64 Flux", 0.35, 0.75),
        ("boundary_flux_med", "Boundary Spec64 Flux", 0.50, 1.10),
        ("concat_reg_fade", "concat_reg_fade", 0.10, 0.25),
    ]

    def _get_val(d: Dict[str, object], k: str) -> Optional[float]:
        if k.startswith("bap_"):
            idx = int(k.split("_")[1])
            arr = d.get("bap5_med")
            return float(arr[idx]) if isinstance(arr, list) and len(arr) > idx else None
        v = d.get(k)
        return float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else None

    rows: List[Dict[str, object]] = []
    penalties: List[float] = []
    for key, label, pass_tol, warn_tol in specs:
        t_val = _get_val(target, key)
        r_vals = [v for r in refs for v in (_get_val(r, key),) if v is not None]
        if t_val is None or not r_vals:
            continue
        r_mean = float(np.mean(r_vals))
        r_std = float(np.std(r_vals)) if len(r_vals) > 1 else 0.0
        delta = t_val - r_mean
        ad = abs(delta)
        # Tolerance widens slightly with official bank diversity (r_std)
        eff_pass = max(pass_tol, r_std * 1.25)
        eff_warn = max(warn_tol, r_std * 2.25)
        if ad <= eff_pass:
            status = "PASS"
            pen = 0.0
        elif ad <= eff_warn:
            status = "WARN"
            pen = 4.0 * (ad - eff_pass) / max(1e-6, eff_warn - eff_pass)
        else:
            status = "FIX"
            pen = min(12.0, 4.0 + 8.0 * (ad - eff_warn) / max(1e-6, eff_warn))
        penalties.append(pen)
        rows.append({
            "metric": label,
            "target": round(t_val, 3),
            "ref_mean": round(r_mean, 3),
            "ref_std": round(r_std, 3),
            "delta": round(delta, 3),
            "status": status,
        })

    score = max(0.0, min(100.0, 100.0 - sum(penalties)))
    return round(score, 1), rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark a Silica R2 STD .nofs (and/or .wav) against official R2 STD banks.")
    ap.add_argument("--target", help="Path to primary target .nofs/.sfpk (e.g. Python build)")
    ap.add_argument("--target2", help="Optional second target .nofs/.sfpk (e.g. Native Rust build) for 3-way parity check")
    ap.add_argument("--project", help="Auto-build this project folder in BOTH Python and Native Rust (silica-cli) and run 3-way benchmark!")
    ap.add_argument("--cli", "--rust-cli", dest="cli", help="Optional explicit path to silica-cli.exe (auto-detected if omitted)")
    ap.add_argument("--ref", "--official-dir", dest="ref", nargs="*", default=[], help="One or more official R2 STD .nofs files or folders (e.g. D:\\SilicaTrainBanks)")
    ap.add_argument("--keep-nofs", help="Optional folder to save auto-built python_build.nofs and rust_build.nofs instead of deleting temp files")
    ap.add_argument("--wav", help="Optional rendered .wav file (e.g. Python MixDown) to measure")
    ap.add_argument("--wav2", help="Optional second rendered .wav file (e.g. Native Rust MixDown) for 3-way WAV comparison")
    ap.add_argument("--ref-wav", help="Optional reference .wav render (e.g. v100 MixDown) for A/B or 3-way comparison")
    ap.add_argument("--max-units", type=int, default=60, help="Max sampled units per pitch group (default: 60)")
    ap.add_argument("--json-out", help="Optional path to save full JSON benchmark report")
    args = ap.parse_args(argv)

    if not args.target and not args.wav and not args.project:
        ap.error("Provide --project <dir>, --target <.nofs>, or --wav <.wav>")

    report: Dict[str, object] = {}
    tmp_ctx = None

    if args.project:
        proj_dir = Path(args.project).resolve()
        if not proj_dir.is_dir():
            raise SystemExit(f"Project folder not found: {proj_dir}")
        repo_root = _THIS.parent.parent.parent
        py_builder = repo_root / "python" / "silica_r2_builder.py"
        if not py_builder.is_file():
            py_builder = repo_root / "addons" / "silica-importers" / "silica_r2_builder.py"

        cli_bin: Optional[Path] = Path(args.cli) if args.cli else None
        if cli_bin is None or not cli_bin.is_file():
            for cand in (
                repo_root / "Silica-Creator-Windows-x64" / "addons" / "silica-cli-mcp" / "silica-cli.exe",
                repo_root / "Silica-Creator-Windows-x64" / "silica-cli.exe",
                repo_root / "target" / "release" / "silica-cli.exe",
                repo_root / "Silica-Creator-Linux-x64" / "addons" / "silica-cli-mcp" / "silica-cli",
                repo_root / "target" / "release" / "silica-cli",
            ):
                if cand.is_file():
                    cli_bin = cand
                    break
        if cli_bin is None:
            raise SystemExit("Could not auto-locate silica-cli binary; pass --cli <path/to/silica-cli.exe>")

        if args.keep_nofs:
            tmp_dir = Path(args.keep_nofs).resolve()
            tmp_dir.mkdir(parents=True, exist_ok=True)
        else:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="silica_bench_")
            tmp_dir = Path(tmp_ctx.name)
        py_nofs = tmp_dir / "python_build.nofs"
        rs_nofs = tmp_dir / "rust_build.nofs"

        print(f"[AutoBench] Project: {proj_dir}")
        print(f"[AutoBench] 1/2 Building via Python ({py_builder.name}) ...")
        t0 = time.perf_counter()
        subprocess.run(
            [sys.executable, str(py_builder), "build", "--project", str(proj_dir), "--output", str(py_nofs)],
            check=True,
        )
        py_sec = time.perf_counter() - t0
        print(f"[AutoBench] Python build done in {py_sec:.1f}s -> {py_nofs.name}")

        print(f"[AutoBench] 2/2 Building via Native Rust ({cli_bin.name}) ...")
        t1 = time.perf_counter()
        subprocess.run(
            [str(cli_bin), "build", str(proj_dir), "--out", str(rs_nofs), "--no-sfpk"],
            check=True,
        )
        rs_sec = time.perf_counter() - t1
        print(f"[AutoBench] Native Rust build done in {rs_sec:.1f}s -> {rs_nofs.name} ({py_sec / max(0.1, rs_sec):.1f}x faster!)\n")
        report["build_times_sec"] = {"python": round(py_sec, 2), "rust": round(rs_sec, 2)}
        args.target = str(py_nofs)
        args.target2 = str(rs_nofs)

    if args.target:
        t_path = Path(args.target)
        print(f"[Benchmark] Analyzing target .nofs: {t_path.name} ...")
        t_metrics = analyze_nofs(t_path, max_units_per_group=args.max_units)
        report["target_nofs"] = t_metrics
        print(f"  Name={t_metrics['name']} | Lang={t_metrics['language']}/{t_metrics['phoneset']} | Groups={t_metrics['groups']} | Units={t_metrics['total_units']} | Size={t_metrics['size_mb']} MB")

        ref_paths = _collect_nofs_files(args.ref)
        ref_metrics: List[Dict[str, object]] = []
        for rp in ref_paths:
            if rp.resolve() == t_path.resolve():
                continue
            try:
                print(f"[Benchmark] Analyzing official ref: {rp.parent.name}/{rp.name} ...")
                ref_metrics.append(analyze_nofs(rp, max_units_per_group=args.max_units))
            except Exception as exc:
                print(f"  [WARN] Skipped {rp.name}: {exc}")

        t2_metrics = None
        if args.target2:
            t2_path = Path(args.target2)
            print(f"[Benchmark] Analyzing target2 .nofs: {t2_path.name} ...")
            t2_metrics = analyze_nofs(t2_path, max_units_per_group=args.max_units)
            report["target2_nofs"] = t2_metrics
            print(f"  Name={t2_metrics['name']} | Lang={t2_metrics['language']}/{t2_metrics['phoneset']} | Groups={t2_metrics['groups']} | Units={t2_metrics['total_units']} | Size={t2_metrics['size_mb']} MB")

        if ref_metrics and t2_metrics is not None:
            score1, rows1 = _compare_and_score(t_metrics, ref_metrics)
            score2, rows2 = _compare_and_score(t2_metrics, ref_metrics)
            sync_score, _ = _compare_and_score(t2_metrics, [t_metrics])
            report["official_refs"] = ref_metrics
            report["parity_score_target1"] = score1
            report["parity_score_target2"] = score2
            report["target1_vs_target2_sync_score"] = sync_score
            r2_by_m = {r["metric"]: r for r in rows2}
            print(f"\n================ 3-WAY OFFICIAL R2 STD BENCHMARK ({len(ref_metrics)} ref bank(s)) ================")
            print(f"  Target 1 Parity: {score1:.1f}/100  |  Target 2 Parity: {score2:.1f}/100  |  Target1-vs-Target2 Sync: {sync_score:.1f}/100")
            print(f"{'Metric':<26s} {'Official':>15s} {'Target1':>9s} {'Target2':>9s} {'T2-T1':>8s}  {'T1/T2'}")
            print("-" * 82)
            for r1 in rows1:
                r2 = r2_by_m.get(r1["metric"])
                if not r2:
                    continue
                ref_s = f"{r1['ref_mean']:.2f} +/- {r1['ref_std']:.2f}"
                diff_12 = r2["target"] - r1["target"]
                print(f"{r1['metric']:<26s} {ref_s:>15s} {r1['target']:>9.2f} {r2['target']:>9.2f} {diff_12:>+8.2f}  [{r1['status']}/{r2['status']}]")
        elif ref_metrics:
            score, rows = _compare_and_score(t_metrics, ref_metrics)
            report["official_refs"] = ref_metrics
            report["parity_score"] = score
            report["comparison"] = rows
            print(f"\n================ OFFICIAL R2 STD PARITY SCORE: {score:.1f} / 100 ({len(ref_metrics)} ref bank(s)) ================")
            print(f"{'Metric':<28s} {'Target':>9s} {'Official':>15s} {'Delta':>9s}  {'Status'}")
            print("-" * 74)
            for r in rows:
                ref_s = f"{r['ref_mean']:.2f} +/- {r['ref_std']:.2f}"
                print(f"{r['metric']:<28s} {r['target']:>9.2f} {ref_s:>15s} {r['delta']:>+9.2f}  [{r['status']}]")
        else:
            print("\n=== Target .nofs Metrics (pass --ref D:\\SilicaTrainBanks to compare against official banks) ===")
            for k, v in t_metrics.items():
                if k != "file":
                    print(f"  {k:<22s}: {v}")

    if args.wav or args.wav2:
        wav_rows: List[Tuple[str, Dict[str, object]]] = []
        if args.ref_wav:
            rw_m = analyze_wav(Path(args.ref_wav))
            report["ref_wav"] = rw_m
            wav_rows.append((f"Ref ({Path(args.ref_wav).name[:18]})", rw_m))
        if args.wav:
            w1_m = analyze_wav(Path(args.wav))
            report["target_wav"] = w1_m
            wav_rows.append((f"W1 ({Path(args.wav).name[:19]})", w1_m))
        if args.wav2:
            w2_m = analyze_wav(Path(args.wav2))
            report["target2_wav"] = w2_m
            wav_rows.append((f"W2 ({Path(args.wav2).name[:19]})", w2_m))

        print(f"\n================ RENDERED WAV QA COMPARISON ({len(wav_rows)} file(s)) ================")
        print(f"{'Render':<26s} {'Peak':>7s} {'Clip':>5s} {'ActMed':>7s} {'Dip12':>6s} {'Sub':>7s} {'Mid':>7s} {'HiMid':>7s} {'Sibil':>7s} {'Air':>7s}")
        print("-" * 96)
        for lbl, wm in wav_rows:
            print(
                f"{lbl:<26s} {wm['peak_dbfs']:>7.2f} {wm['clipped_samples']:>5d} {wm['active_med_dbfs']:>7.2f} "
                f"{wm['deep_dips_gt12db']:>6d} {wm['sub_100_350_db']:>+7.2f} {wm['mid_1_3k_db']:>+7.2f} "
                f"{wm['himid_3_6k_db']:>+7.2f} {wm['sibil_6_10k_db']:>+7.2f} {wm['air_10_16k_db']:>+7.2f}"
            )
        if args.ref_wav:
            ref_m = report["ref_wav"]
            print("-" * 96)
            for lbl, wm in wav_rows[1:]:
                clip_pen = min(35.0, float(wm["clipped_samples"]) * 0.5)
                med_pen = max(0.0, abs(float(wm["active_med_dbfs"]) - float(ref_m["active_med_dbfs"])) - 1.0) * 3.0
                dip_pen = max(0.0, float(wm["deep_dips_gt12db"]) - float(ref_m["deep_dips_gt12db"]) - 4.0) * 0.8
                tilt_pen = sum(
                    max(0.0, abs(float(wm[k]) - float(ref_m[k])) - 1.0) * 1.5
                    for k in ("sub_100_350_db", "mid_1_3k_db", "himid_3_6k_db", "sibil_6_10k_db", "air_10_16k_db")
                )
                w_score = max(0.0, round(100.0 - clip_pen - med_pen - dip_pen - tilt_pen, 1))
                print(
                    f"  vs Ref -> {lbl:<22s} Match={w_score:5.1f}/100 | "
                    f"dMed={wm['active_med_dbfs'] - ref_m['active_med_dbfs']:+.2f} dB | "
                    f"dSub={wm['sub_100_350_db'] - ref_m['sub_100_350_db']:+.2f} | "
                    f"dAir={wm['air_10_16k_db'] - ref_m['air_10_16k_db']:+.2f} | "
                    f"dDips={wm['deep_dips_gt12db'] - ref_m['deep_dips_gt12db']:+d}"
                )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[Saved] JSON report -> {args.json_out}")
    if tmp_ctx is not None:
        tmp_ctx.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
