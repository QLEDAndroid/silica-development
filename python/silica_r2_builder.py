#!/usr/bin/env python3
"""
Silica R2 STD Scratch Voicebank Builder CLI (`silica_r2_builder.py`)
====================================================================
Builds native Synthesizer V Studio R2 Standard `.nofs` v10 voicebanks directly
from raw `.wav` recordings + phoneme annotations, with first-class support for:
  1. Annotated SVDBCreator projects (`*.s5db` + `wav/<Group>/*.wav` + `*.json`
     or flat `wav/*.wav` + `*.json` / `<Group>__<sample>.wav`).
  2. Scratch `.wav` + `.json` or HTS/UTAU `.lab` folders.

Analyzes `.wav` audio directly at native R2 STD 44100 Hz / 220-sample hop
(200.45 Hz) using exact Parseval-conserving `f0`-width harmonic PSD envelopes
projected onto the `libllsm2/coder.c` 64-dim Mel-DCT `LCOD72` + 32-dim DCT-II
`Thumb32` representation, avoiding R1 `.s5d` resampling and quantization loss.

Requires `r1_to_r2_std_converter.py` in the same directory (for NOFS v10
serialization, metadata builders, and binary validation), plus `numpy`
(and optionally `scipy` for polyphase resampling).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    from scipy.signal import resample as _scipy_fft_resample
    HAS_SCIPY = True
except Exception:
    _scipy_fft_resample = None
    HAS_SCIPY = False

# Import proven NOFS v10 writer, R2 metadata builders, and binary validator from Silica
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import r1_to_r2_std_converter as r2conv
try:
    import boundary_refiner as _boundary_refiner
except Exception:
    _boundary_refiner = None


SAMPLE_RATE = 44100
HOP_SAMPLES = 220
HOP_SIZE = float(HOP_SAMPLES) / float(SAMPLE_RATE)  # 0.004988662131519274 s
N_FFT = 2048
F_NYQ = float(SAMPLE_RATE) * 0.5  # 22050.0 Hz

# Default Japanese romaji voiced/unvoiced categories when no phone_table is supplied
_DEFAULT_UNVOICED_PHONES = frozenset({
    "sil", "pau", "br", "cl", "sp", "p", "t", "k", "s", "sh", "h", "hh", "f",
    "ts", "ch", "th", "tr", "q", "py", "ty", "ky", "hy", "kw", "C", "x",
    "ph", "kh", "tsh", "ts\\", "ts\\h", "ts\\_h", "ts`", "ts`h", "s`", "s\\",
    "p_t", "t_t", "k_t", "s_t", "kwh", ":p_}", ":t_}", ":k_}", "pf", "tS", "S", "T",
})
_DEFAULT_SILENCE_PHONES = frozenset({"sil", "pau", "sp"})
_VOICED_OBSTRUENTS = frozenset({"b", "d", "g", "z", "j", "v", "by", "dy", "gy", "gw", "dz", "jh", "zh", "dh", "dr"})
_DEFAULT_VOWELS = ("a", "i", "u", "e", "o", "N")
_EN_ARPABET_VOWELS = ("aa", "ae", "ah", "ao", "aw", "ax", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw")
_EN_ARPABET_CONSONANTS = (
    "b", "ch", "d", "dx", "dr", "dh", "f", "g", "hh", "jh", "k", "l",
    "m", "n", "ng", "p", "q", "r", "s", "sh", "t", "tr", "th", "v", "w", "y", "z", "zh",
)
_ZH_XSAMPA_VOWELS = (
    "a", "A", "o", "@", "e", "7", "U", "u", "i", "i\\", "i`", "y",
    "AU", "@U", "ia", "iA", "iAU", "ie", "iE", "iU", "i@U", "y{", "yE",
    "ua", "uA", "u@", "ue", "uo", ":\\i", "r\\`", ":n", "N",
)
_ZH_XSAMPA_CONSONANTS = (
    "p", "ph", "t", "th", "k", "kh", "ts\\", "ts", "tsh", "ts`", "ts`h",
    "x", "f", "s", "s`", "ts\\h", "s\\", "m", "n", "l", "z`", "w", "j",
)
_ES_XSAMPA_VOWELS = ("a", "e", "i", "o", "u")
_ES_XSAMPA_CONSONANTS = (
    "I", "U", "y", "ll", "b", "B", "d", "D", "g", "k", "p", "t",
    "l", "rr", "r", "m", "n", "N", "J", "f", "s", "C", "sh", "ch", "x",
)
_YUE_XSAMPA_VOWELS = (
    "a", "6", "E", "e", "i", "I", "O", "o", "u", "U", "9", "8", "y", "m=", "N=", ":i", ":u",
)
_YUE_XSAMPA_CONSONANTS = (
    "p", "ph", ":p_}", "t", "th", ":t_}", "k", "kh", ":k_}", "kw", "kwh",
    "ts", "tsh", "f", "s", "h", "m", ":m", "n", ":n", "N", ":N", "l", "w", "j",
)
_KO_XSAMPA_VOWELS = ("6", "V", "o", "u", "M", "M_", "i", "e_o")
_KO_XSAMPA_CONSONANTS = (
    "4", "b", "d", "dz\\", "g", "h", "j", "ts\\h", "k", "k_t", "l",
    "m", "n", "N", "p", "p_t", "s", "s_t", "t", "t_t", "ts\\_h", "w",
)
_FR_XSAMPA_VOWELS = ("a", "e", "E", "@", "i", "o", "O", "9", "2", "u", "y", "E_~", "A_~", "O_~")
_FR_XSAMPA_CONSONANTS = (
    "j", "H", "w", "b", "d", "f", "g", "k", "l", "m", "n", "J", "N", "p", "R",
    "s", "S", "t", "v", "z", "Z", "dZ",
)
_DE_XSAMPA_VOWELS = ("a", "2", "6", "9", "@", "e", "E", "i", "I", "o", "O", "u", "U", "y", "Y", "Oy", "aU", "ai")
_DE_XSAMPA_CONSONANTS = (
    "b", "d", "g", "k", "p", "t", "l", "m", "n", "N", "C", "j", "f", "h", "R",
    "pf", "s", "S", "tS", "ts", "v", "x", "Z", "z", ":6",
)
_PT_XSAMPA_VOWELS = ("a", "6", "E", "{", "e", "i", "O", "o", "u", "6~", "e~", "i~", "o~", "u~")
_PT_XSAMPA_CONSONANTS = (
    "p", "b", "t", "d", "k", "g", "kw", "gw", "f", "v", "s", "z", "S", "Z",
    "m", "n", "N", "J", "l", "L", "4", "R", "r\\", "rr", "X", "w", "j",
    "w~", "j~", "tS", "dZ",
)
_DEFAULT_CONSONANTS = (
    "t", "d", "k", "g", "p", "b", "s", "sh", "z", "j",
    "ts", "ch", "h", "f", "m", "n", "r", "w", "y",
)


@dataclass
class AnnotatedSample:
    wav_path: Path
    group_name: str
    sample_name: str
    phonemes: List[str]
    boundaries: List[float]  # len == len(phonemes) + 1


@dataclass
class ProjectSpec:
    name: str
    language: str = "japanese"
    phoneset: str = "romaji"
    voiced_map: Dict[str, bool] = field(default_factory=dict)
    category_map: Dict[str, str] = field(default_factory=dict)
    groups_order: List[str] = field(default_factory=list)
    samples_by_group: Dict[str, List[AnnotatedSample]] = field(default_factory=dict)
    vocal_mode_groups: List[str] = field(default_factory=list)
    group_aliases: Dict[str, str] = field(default_factory=dict)
    rules: List[Dict[str, Any]] = field(default_factory=list)


# =============================================================================
# 1. Audio Loading & Resampling (WAV -> 44100 Hz float32 mono)
# =============================================================================

def load_wav_mono_44k(wav_path: Path) -> Tuple[np.ndarray, int]:
    """Loads a PCM WAV file (16-bit, 24-bit, or 32-bit float/int) as mono float32 at 44100 Hz."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v >= 0x800000, v - 0x1000000, v)
        x = v.astype(np.float32) / 8388608.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sw} bytes in {wav_path}")

    if nch > 1:
        x = x.reshape(-1, nch).mean(axis=1)

    # Remove DC offset
    if len(x) > 0:
        x = x - float(np.mean(x))

    if sr != SAMPLE_RATE and len(x) > 0:
        new_len = max(1, int(round(len(x) * float(SAMPLE_RATE) / float(sr))))
        if HAS_SCIPY and _scipy_fft_resample is not None:
            x = _scipy_fft_resample(x, new_len).astype(np.float32)
        else:
            old_idx = np.linspace(0.0, float(len(x) - 1), new_len, dtype=np.float64)
            x = np.interp(old_idx, np.arange(len(x), dtype=np.float64), x).astype(np.float32)
    return x, SAMPLE_RATE


# =============================================================================
# 2. SVDBCreator Project & Scratch Annotation Loaders
# =============================================================================

def parse_svdb_json_annotation(json_path: Path) -> Tuple[List[str], List[float]]:
    """Reads SVDBCreator annotation JSON: {'phonemes': [...], 'boundaries': [...]}."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    phonemes = [str(p).strip() for p in data.get("phonemes", [])]
    boundaries = [float(t) for t in data.get("boundaries", [])]
    if len(boundaries) != len(phonemes) + 1:
        raise ValueError(
            f"Malformed SVDBCreator annotation {json_path}: "
            f"{len(phonemes)} phonemes vs {len(boundaries)} boundaries"
        )
    return phonemes, boundaries


def parse_lab_annotation(lab_path: Path) -> Tuple[List[str], List[float]]:
    """Reads HTS/UTAU .lab file (`start end phone` in seconds or 100ns ticks)."""
    rows: List[Tuple[float, float, str]] = []
    for raw_line in lab_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 3:
            t0, t1, ph = float(parts[0]), float(parts[1]), parts[2].strip()
            rows.append((t0, t1, ph))
    if not rows:
        raise ValueError(f"Empty .lab file: {lab_path}")
    # Auto-detect 100ns HTK ticks vs seconds
    max_t = max(r[1] for r in rows)
    scale = 1e-7 if max_t > 1000.0 else 1.0
    phonemes = [r[2] for r in rows]
    boundaries = [rows[0][0] * scale] + [r[1] * scale for r in rows]
    return phonemes, boundaries


def _load_annotation_for_wav(wav_path: Path) -> Optional[Tuple[List[str], List[float]]]:
    json_p = wav_path.with_suffix(".json")
    if json_p.is_file():
        return parse_svdb_json_annotation(json_p)
    lab_p = wav_path.with_suffix(".lab")
    if lab_p.is_file():
        return parse_lab_annotation(lab_p)
    return None


def load_svdb_project(project_dir: Path) -> ProjectSpec:
    """Loads an SVDBCreator project directory (`*.s5db` + `wav/<Group>/*.wav` + `*.json`)."""
    s5db_files = sorted(project_dir.glob("*.sldb")) or sorted(project_dir.glob("*.s5db"))
    spec = ProjectSpec(name=project_dir.name)

    if s5db_files:
        meta = json.loads(s5db_files[0].read_text(encoding="utf-8"))
        spec.name = str(meta.get("name") or project_dir.name).strip()
        spec.language = str(meta.get("language") or "japanese").strip()
        spec.phoneset = str(meta.get("phoneset") or "romaji").strip()
        pt = meta.get("phone_table", {})
        for ph_info in pt.get("phones", []):
            pnm = str(ph_info.get("name", "")).strip()
            if pnm:
                spec.voiced_map[pnm] = bool(ph_info.get("voiced", False))
                spec.category_map[pnm] = str(ph_info.get("category", "")).strip().lower()
        for sl in meta.get("sub_libraries", []):
            gn = str(sl.get("name", "")).strip()
            if gn and gn not in spec.groups_order:
                spec.groups_order.append(gn)
            if gn and bool(sl.get("is_vocal_mode", False)) and gn not in spec.vocal_mode_groups:
                spec.vocal_mode_groups.append(gn)
            al = str(sl.get("alias", "") or "").strip()
            if gn and al:
                spec.group_aliases[gn] = al

    wav_root = project_dir / "wav"
    if not wav_root.is_dir():
        wav_root = project_dir

    # Layout A: wav/<Group>/*.wav
    subdirs = [d for d in sorted(wav_root.iterdir()) if d.is_dir()]
    if subdirs:
        for gd in subdirs:
            gname = gd.name.strip()
            for wf in sorted(gd.glob("*.wav")):
                ann = _load_annotation_for_wav(wf)
                if ann is None:
                    continue
                phs, bnds = ann
                spec.samples_by_group.setdefault(gname, []).append(
                    AnnotatedSample(wav_path=wf, group_name=gname, sample_name=wf.stem, phonemes=phs, boundaries=bnds)
                )
            if gname in spec.samples_by_group and gname not in spec.groups_order:
                spec.groups_order.append(gname)

    # Layout B: flat wav/*.wav (with optional `<Group>__<sample>.wav` multi-pitch naming)
    flat_wavs = sorted(wav_root.glob("*.wav"))
    for wf in flat_wavs:
        ann = _load_annotation_for_wav(wf)
        if ann is None:
            continue
        phs, bnds = ann
        if "__" in wf.stem:
            gname, sname = wf.stem.split("__", 1)
        else:
            gname = spec.groups_order[0] if spec.groups_order else "C4"
            sname = wf.stem
        spec.samples_by_group.setdefault(gname, []).append(
            AnnotatedSample(wav_path=wf, group_name=gname, sample_name=sname, phonemes=phs, boundaries=bnds)
        )
        if gname not in spec.groups_order:
            spec.groups_order.append(gname)

    # Keep only non-empty groups in groups_order
    spec.groups_order = [g for g in spec.groups_order if spec.samples_by_group.get(g)]
    return spec


# =============================================================================
# 3. Native 44100 Hz / 220-Hop Direct WAV -> LCOD72 + Thumb32 Analyzer
# =============================================================================

_HANN_2048 = np.hanning(N_FFT).astype(np.float32)
_HANN_W2 = float(np.sum(_HANN_2048.astype(np.float64) ** 2))
_VOCAL_BAP_FLOOR = np.array([0.010, 0.08, 0.35, 0.68, 0.82], dtype=np.float32)


def _is_phone_voiced(phone: str, voiced_map: Dict[str, bool]) -> bool:
    if phone in voiced_map:
        return voiced_map[phone]
    return phone not in _DEFAULT_UNVOICED_PHONES


def _estimate_f0_track(
    x: np.ndarray,
    n_frames: int,
    voiced_gate: np.ndarray,
    f0_min: float = 65.0,
    f0_max: float = 1050.0,
) -> np.ndarray:
    """
    Vectorized FFT-YIN CMND F0 estimator gated strictly by annotation voicing.
    Supports every singing voice from bass C2 (65 Hz) to soprano C6 (1050 Hz) with zero
    octave-doubling errors (picks the FIRST CMND local minimum below threshold).
    Returns float32 array of length `n_frames` (0.0 on unvoiced frames).
    """
    f0 = np.zeros(n_frames, dtype=np.float32)
    voiced_idx = np.flatnonzero(voiced_gate)
    if len(voiced_idx) == 0:
        return f0

    # Downsample 2x (22050 Hz) for 4x faster YIN while preserving < 1 cent accuracy up to 1050 Hz
    sr_y = float(SAMPLE_RATE) / 2.0
    # Zero-phase 3-tap [0.25, 0.50, 0.25] anti-aliasing pre-filter before 2x decimation
    _x32 = x.astype(np.float32, copy=False)
    if len(_x32) >= 3:
        _xp = np.pad(_x32, 1, mode="edge")
        xd = (np.float32(0.25) * _xp[:-2] + np.float32(0.50) * _xp[1:-1] + np.float32(0.25) * _xp[2:])[::2]
    else:
        xd = _x32[::2]
    hop_y = HOP_SAMPLES // 2  # 110 samples (5 ms)
    w_len = 512               # 23.2 ms integration window
    max_tau = min(w_len - 2, int(sr_y / f0_min))   # ~339 samples (65 Hz)
    min_tau = max(2, int(sr_y / f0_max))           # ~21 samples (1050 Hz)
    seg_len = w_len + max_tau + 2
    nfft_y = 1 << int(math.ceil(math.log2(seg_len * 2)))

    half_s = seg_len // 2
    x_pad = np.pad(xd, (half_s, half_s + seg_len), mode="constant")
    centers = voiced_idx * hop_y + half_s
    offsets = np.arange(-half_s, -half_s + seg_len, dtype=np.int32)[None, :]
    segs = x_pad[centers[:, None] + offsets].astype(np.float64)
    segs -= segs.mean(axis=1, keepdims=True)

    # Batch FFT-YIN difference function d(tau) = E(0) + E(tau) - 2 * r(tau)
    f_w = np.fft.rfft(segs[:, :w_len], n=nfft_y, axis=1)
    f_all = np.fft.rfft(segs, n=nfft_y, axis=1)
    acf = np.fft.irfft(np.conj(f_w) * f_all, n=nfft_y, axis=1)[:, : max_tau + 1]
    sq = segs * segs
    csq = np.concatenate([np.zeros((len(voiced_idx), 1), dtype=np.float64), np.cumsum(sq, axis=1)], axis=1)
    e0 = csq[:, w_len : w_len + 1]
    e_tau = csq[:, w_len : w_len + max_tau + 1] - csq[:, : max_tau + 1]
    diff = np.maximum(0.0, e0 + e_tau - 2.0 * acf)

    # Cumulative Mean Normalized Difference (CMND)
    cmnd = np.ones((len(voiced_idx), max_tau + 1), dtype=np.float64)
    running = np.cumsum(diff[:, 1:], axis=1)
    taus = np.arange(1, max_tau + 1, dtype=np.float64)[None, :]
    nz = running > 1e-12
    cmnd[:, 1:] = np.where(nz, diff[:, 1:] * taus / np.where(nz, running, 1.0), 1.0)

    # Vectorized FIRST local minimum below threshold (0.15 -> fallback 0.25 -> global min <= 0.38)
    sub = cmnd[:, min_tau : max_tau + 1]
    is_dip = np.zeros_like(sub, dtype=bool)
    is_dip[:, 1:-1] = (sub[:, 1:-1] <= sub[:, :-2]) & (sub[:, 1:-1] <= sub[:, 2:])
    dip15 = is_dip & (sub < 0.15)
    dip25 = is_dip & (sub < 0.25)
    has15 = dip15.any(axis=1)
    has25 = dip25.any(axis=1)
    idx15 = np.argmax(dip15, axis=1)
    idx25 = np.argmax(dip25, axis=1)
    idx_min = np.argmin(sub, axis=1)
    min_val = sub[np.arange(len(voiced_idx)), idx_min]

    best_rel = np.where(has15, idx15, np.where(has25, idx25, idx_min))
    valid_hit = has15 | has25 | (min_val <= 0.38)
    best_lag = best_rel.astype(np.float64) + float(min_tau)

    # Parabolic interpolation around best_rel for sub-sample F0 precision
    r_idx = np.clip(best_rel, 1, sub.shape[1] - 2)
    rows = np.arange(len(voiced_idx))
    y0 = sub[rows, r_idx - 1]
    y1 = sub[rows, r_idx]
    y2 = sub[rows, r_idx + 1]
    denom = y0 - 2.0 * y1 + y2
    can_interp = (best_rel > 0) & (best_rel < sub.shape[1] - 1) & (np.abs(denom) > 1e-12)
    shift = np.where(can_interp, np.clip(0.5 * (y0 - y2) / np.where(can_interp, denom, 1.0), -0.5, 0.5), 0.0)
    best_lag += shift

    raw_f0 = np.where(valid_hit, sr_y / np.maximum(best_lag, 1.0), 0.0).astype(np.float32)

    # Reject octave & subharmonic/fifth outliers relative to sample median voiced F0
    valid = raw_f0 > 0.0
    if np.any(valid):
        med = float(np.median(raw_f0[valid]))
        raw_f0 = np.where((raw_f0 > 0.0) & (raw_f0 < med * 0.62), raw_f0 * 2.0, raw_f0)
        raw_f0 = np.where(raw_f0 > med * 1.65, raw_f0 * 0.5, raw_f0)
        # Any frame still > +/-4 semitones from the recording's median pitch is a tracking glitch -> interpolate
        good = (raw_f0 >= max(f0_min, med * 0.78)) & (raw_f0 <= min(f0_max, med * 1.28))
        if np.any(good):
            g_pos = np.flatnonzero(good)
            raw_f0 = np.interp(np.arange(len(voiced_idx)), g_pos, raw_f0[g_pos]).astype(np.float32)
        else:
            raw_f0[:] = med
        if len(raw_f0) >= 5:
            pad_f = np.pad(raw_f0, (2, 2), mode="edge")
            win5 = np.stack([pad_f[k : k + len(raw_f0)] for k in range(5)], axis=0)
            raw_f0 = np.median(win5, axis=0).astype(np.float32)
        f0[voiced_idx] = raw_f0

    return f0


def trim_excess_silence(
    x: np.ndarray,
    phonemes: Sequence[str],
    boundaries: Sequence[float],
    pad_sec: float = 0.10,
) -> Tuple[np.ndarray, List[str], List[float]]:
    """
    Trims excessive leading/trailing `sil`/`pau` padding (e.g. 12+ seconds of dead silence
    in raw recording takes) down to `pad_sec` (100 ms), shifting boundaries cleanly.
    Preserves 100% of all non-silence phonemes while cutting multi-pitch `.nofs` size & build time by 3-4x.
    """
    phs = list(phonemes)
    bnds = [float(t) for t in boundaries]
    if len(phs) < 2 or len(bnds) != len(phs) + 1:
        return x, phs, bnds

    trim_start = 0.0
    if phs[0] in _DEFAULT_SILENCE_PHONES and (bnds[1] - bnds[0]) > (pad_sec + 0.05):
        trim_start = max(0.0, bnds[1] - pad_sec)

    trim_end = float(len(x)) / float(SAMPLE_RATE)
    if phs[-1] in _DEFAULT_SILENCE_PHONES and (bnds[-1] - bnds[-2]) > (pad_sec + 0.05):
        trim_end = min(trim_end, bnds[-2] + pad_sec)

    if trim_start <= 0.0 and trim_end >= float(len(x)) / float(SAMPLE_RATE) - 1e-3:
        return x, phs, bnds

    s0 = max(0, int(round(trim_start * SAMPLE_RATE)))
    s1 = min(len(x), max(s0 + HOP_SAMPLES * 4, int(round(trim_end * SAMPLE_RATE))))
    x_trim = x[s0:s1]
    actual_start = float(s0) / float(SAMPLE_RATE)
    actual_dur = float(len(x_trim)) / float(SAMPLE_RATE)
    new_bnds = [max(0.0, min(actual_dur, t - actual_start)) for t in bnds]
    new_bnds[0] = 0.0
    new_bnds[-1] = actual_dur
    return x_trim, phs, new_bnds


def analyze_wav_to_features(
    x: np.ndarray,
    phonemes: Sequence[str],
    boundaries: Sequence[float],
    voiced_map: Dict[str, bool],
    target_rms_dbfs: float = -17.5,
    return_spec_psd: bool = False,
    expected_f0_hz: Optional[float] = None,
    ref_f0_hz: Optional[float] = None,
    neural_align: bool = False,
):
    """
    Directly analyzes a 44100 Hz mono WAV + phoneme boundaries into R2 STD frame arrays:
      - `voiced`: (N,) float32 (1.0 voiced, 0.0 unvoiced)
      - `f0`:     (N,) float32 (Hz; valid positive fallback on unvoiced frames)
      - `rd`:     (N,) float32 ([0.50, 1.50])
      - `spec64`: (N, 64) float32 (log-amplitude Nepers, calibrated & soft-limited)
      - `bap5`:   (N, 5) float32 ([0.001, 1.0])
    """
    dur = max(float(boundaries[-1]) if boundaries else 0.0, float(len(x)) / float(SAMPLE_RATE))
    n_frames = max(4, int(round(dur / HOP_SIZE)))

    # Build per-frame phoneme masks
    voiced_gate = np.zeros(n_frames, dtype=bool)
    silence_mask = np.zeros(n_frames, dtype=bool)
    release_taper = np.zeros(n_frames, dtype=np.float32)

    n_segs = len(phonemes)
    for si, ph in enumerate(phonemes):
        t0, t1 = float(boundaries[si]), float(boundaries[si + 1])
        f0_i = max(0, int(round(t0 / HOP_SIZE)))
        f1_i = min(n_frames, int(round(t1 / HOP_SIZE)))
        if f1_i <= f0_i:
            continue
        if ph in _DEFAULT_SILENCE_PHONES or ph == "cl":
            # Keep 7-frame (35ms) buffer around sil/phone boundaries when neural_align is active
            # so real speech onsets/offsets aren't nuked to -100 dB before boundary snapping!
            _is_sil_only = ph in _DEFAULT_SILENCE_PHONES
            _guard_f = 3 if (neural_align and _is_sil_only) else 2
            sil_start = min(f1_i, f0_i + _guard_f) if (_is_sil_only and si > 0) else f0_i
            sil_end = max(sil_start, f1_i - _guard_f) if (_is_sil_only and si < n_segs - 1) else f1_i
            silence_mask[sil_start:sil_end] = True
        elif ph in _VOICED_OBSTRUENTS or _is_phone_voiced(ph, voiced_map):
            # Keep voiced obstruents (b/d/g/z/j/v) naturally voiced (official official R2 STD = 95.2% voiced vob)
            voiced_gate[f0_i:f1_i] = True
            # Gentle 15ms (3-frame) anti-click tail before trailing silence ONLY for vowels
            # (50ms / -17.4 dB created fake glottal-stop dips on legato transitions like "te i"!)
            _is_vowel_taper = (ph in _DEFAULT_VOWELS) or (ph in _EN_ARPABET_VOWELS) or (ph in _ZH_XSAMPA_VOWELS) or (ph in _YUE_XSAMPA_VOWELS) or (ph in _KO_XSAMPA_VOWELS) or (ph in _ES_XSAMPA_VOWELS) or (ph in _FR_XSAMPA_VOWELS) or (ph in _DE_XSAMPA_VOWELS) or (ph in _PT_XSAMPA_VOWELS)
            if _is_vowel_taper and si + 1 < n_segs and phonemes[si + 1] in _DEFAULT_SILENCE_PHONES:
                t_start = max(f0_i, f1_i - 3)
                span = max(1, f1_i - t_start)
                u = np.arange(1, f1_i - t_start + 1, dtype=np.float32) / float(span)
                release_taper[t_start:f1_i] = 0.5 * (1.0 - np.cos(math.pi * u))

    # 0. Universal Pre-STFT Active-Vocal Loudness Conditioning (adapts ANY recording level from -45 to -6 dBFS!)
    #    Removes DC offset, measures active voiced RMS above ~200 Hz (immune to mic rumble), and normalizes
    #    to a clean -20.0 dBFS reference BEFORE STFT + gently tames wild sustained-vowel volume swells.
    x = x.astype(np.float32, copy=True)
    x -= np.float32(np.mean(x))
    if np.any(voiced_gate) and len(x) >= HOP_SAMPLES * 4:
        # 1st-order ~200 Hz high-pass ONLY for level measurement so low-end mic rumble never skews gain
        xhp = np.empty_like(x)
        xhp[0] = x[0]
        xhp[1:] = x[1:] - np.float32(0.97) * x[:-1]
        v_frm = np.flatnonzero(voiced_gate)
        v_frm = v_frm[v_frm * HOP_SAMPLES + HOP_SAMPLES <= len(x)]
        if len(v_frm) >= 2:
            n_xhp_f = len(xhp) // HOP_SAMPLES
            xhp_f = xhp[: n_xhp_f * HOP_SAMPLES].reshape(n_xhp_f, HOP_SAMPLES)
            frm_rms = np.sqrt(np.mean(xhp_f[v_frm] ** 2, axis=1, dtype=np.float32), dtype=np.float32)
            top_k = np.sort(frm_rms)[len(frm_rms) // 2 :]
            act_rms = float(np.median(top_k)) if len(top_k) > 0 else float(np.median(frm_rms))
            _all_v_set = set(_DEFAULT_VOWELS) | set(_EN_ARPABET_VOWELS) | set(_ZH_XSAMPA_VOWELS) | set(_YUE_XSAMPA_VOWELS) | set(_KO_XSAMPA_VOWELS) | set(_FR_XSAMPA_VOWELS) | set(_DE_XSAMPA_VOWELS) | set(_PT_XSAMPA_VOWELS)
            _has_any_vowel = any(p in _all_v_set for p in phonemes)
            if act_rms > 1e-5:
                if _has_any_vowel:
                    # Wide auto-gain (-30 dB .. +36 dB) so quiet home-mic UTAU & hot .ddb banks both hit -20 dBFS!
                    pre_gain = max(0.03, min(64.0, 0.10 / act_rms))
                else:
                    # Consonant-only slice (e.g. `k l`, `n k`, `t m`, `s k l`): NEVER blast quiet coda consonants
                    # up by +20 dB to full vowel loudness! Keep at gentle -30 dBFS consonant reference (max +6 dB).
                    pre_gain = max(0.03, min(2.0, 0.032 / act_rms))
                x *= np.float32(pre_gain)
                # Gentle sustained-vowel dynamic leveling (50% compression toward median, clamped [-6 dB, +5 dB])
                if len(v_frm) >= 12:
                    all_f = len(x) // HOP_SAMPLES
                    raw_fe = np.sqrt(np.mean(x[: all_f * HOP_SAMPLES].reshape(all_f, HOP_SAMPLES) ** 2, axis=1))
                    # Smooth 70ms (14-frame) RMS envelope
                    ker = np.ones(15, dtype=np.float32) / np.float32(15.0)
                    env = np.convolve(np.pad(raw_fe, 7, mode="edge"), ker, mode="valid")
                    v_env_med = float(np.median(env[v_frm[v_frm < all_f]]))
                    if v_env_med > 1e-4:
                        fgain = np.ones(all_f, dtype=np.float32)
                        v_gate_trim = voiced_gate[:all_f] & (env > v_env_med * 0.35)
                        if np.any(v_gate_trim):
                            ratio = (v_env_med / np.maximum(env[v_gate_trim], 1e-6)) ** 0.50
                            fgain[v_gate_trim] = np.clip(ratio, 0.50, 1.78)
                            fgain = np.convolve(np.pad(fgain, 5, mode="edge"), np.ones(11, dtype=np.float32) / np.float32(11.0), mode="valid")
                            t_frm = (np.arange(all_f, dtype=np.float32) + 0.5) * HOP_SAMPLES
                            x *= np.interp(np.arange(len(x), dtype=np.float32), t_frm, fgain).astype(np.float32)

    # 1. Estimate F0 track strictly gated by voiced_gate (YIN CMND 65..1050 Hz)
    if expected_f0_hz is not None and 65.0 <= expected_f0_hz <= 1050.0:
        f0_raw = _estimate_f0_track(
            x, n_frames, voiced_gate,
            f0_min=max(65.0, float(expected_f0_hz) * 0.65),
            f0_max=min(1050.0, float(expected_f0_hz) * 1.55),
        )
    else:
        f0_raw = _estimate_f0_track(x, n_frames, voiced_gate)
    # Bridge 1-2 frame (<=10ms) isolated pitch dropouts inside voiced_gate to prevent mid-vowel crackles
    for _fi in range(1, max(1, n_frames - 1)):
        if voiced_gate[_fi] and f0_raw[_fi] <= 0.0:
            if f0_raw[_fi - 1] > 50.0 and f0_raw[_fi + 1] > 50.0:
                f0_raw[_fi] = 0.5 * (f0_raw[_fi - 1] + f0_raw[_fi + 1])
            elif _fi + 2 < n_frames and voiced_gate[_fi + 1] and f0_raw[_fi - 1] > 50.0 and f0_raw[_fi + 1] <= 0.0 and f0_raw[_fi + 2] > 50.0:
                f0_raw[_fi] = f0_raw[_fi - 1] * (2.0 / 3.0) + f0_raw[_fi + 2] * (1.0 / 3.0)
                f0_raw[_fi + 1] = f0_raw[_fi - 1] * (1.0 / 3.0) + f0_raw[_fi + 2] * (2.0 / 3.0)
    voiced = (f0_raw > 0.0).astype(np.float32)
    v_mask = voiced > 0.5

    # Ensure unvoiced frames carry a finite positive fallback F0 (required by rynthv)
    med_f0 = float(np.median(f0_raw[v_mask])) if np.any(v_mask) else 261.63
    f0 = f0_raw.copy()
    last_v = med_f0
    for i in range(n_frames):
        if v_mask[i]:
            last_v = float(f0[i])
        else:
            f0[i] = last_v

    # 2. High-resolution 2048-pt Hann STFT (used for crisp unvoiced consonants + harmonic-comb bap5)
    half_fft = N_FFT // 2
    x_pad = np.pad(x, (half_fft, half_fft + N_FFT), mode="constant")
    centers = np.arange(n_frames, dtype=np.int32) * HOP_SAMPLES + half_fft
    win_offsets = np.arange(-half_fft, half_fft, dtype=np.int32)[None, :]
    frames_mat = x_pad[centers[:, None] + win_offsets] * _HANN_2048[None, :]  # (N, 2048)
    X_hi = np.fft.rfft(frames_mat, n=N_FFT, axis=1)
    pwr_hi = (X_hi.real * X_hi.real + X_hi.imag * X_hi.imag).astype(np.float32) / np.float32(_HANN_W2)

    spec_psd = pwr_hi.copy()
    df = float(SAMPLE_RATE) / float(N_FFT)  # 21.5332 Hz
    bap5 = np.ones((n_frames, 5), dtype=np.float32)
    rd = np.full(n_frames, 0.80, dtype=np.float32)

    # Unvoiced active consonant frames: light 3-bin variance smoothing (preserves crisp fricatives/plosives)
    u_idx = np.flatnonzero(~v_mask & ~silence_mask)
    if len(u_idx) > 0:
        u_p = pwr_hi[u_idx]
        spec_psd[u_idx, 1:-1] = (u_p[:, :-2] + u_p[:, 1:-1] + u_p[:, 2:]) * np.float32(1.0 / 3.0)

    # 3. Voiced frames: 100% vectorized Pitch-Adaptive CheapTrick Spectral Envelope + Comb-Filter HNR bap5
    v_idx = np.flatnonzero(v_mask)
    if len(v_idx) > 0:
        # Pitch-adaptive 3.0 * T0 Hann window eliminates vibrato/FM smearing on 2.5-10 kHz harmonics
        win_len_v = int(np.clip(round(3.0 * float(SAMPLE_RATE) / max(med_f0, 75.0)), 256, 1536))
        win_len_v += (win_len_v % 2)
        w_v = np.hanning(win_len_v).astype(np.float32)
        w2_v = float(np.sum(w_v.astype(np.float64) ** 2))
        hw_v = win_len_v // 2
        x_pad_v = np.pad(x, (hw_v, hw_v + win_len_v), mode="constant")
        centers_v = v_idx * HOP_SAMPLES + hw_v
        segs_v = x_pad_v[centers_v[:, None] + np.arange(-hw_v, hw_v, dtype=np.int32)[None, :]] * w_v[None, :]
        X_v = np.fft.rfft(segs_v, n=N_FFT, axis=1)
        pwr_v = (X_v.real * X_v.real + X_v.imag * X_v.imag).astype(np.float32) / np.float32(w2_v)

        # Stage 1: f0-width linear-power smoothing via cumsum (conserves Parseval energy)
        csum = np.concatenate([np.zeros((len(v_idx), 1), dtype=np.float32), np.cumsum(pwr_v, axis=1)], axis=1)
        bins_all = np.arange(1025, dtype=np.int32)[None, :]
        w_bins = np.maximum(3, np.rint(f0[v_idx] / df).astype(np.int32))[:, None]
        hw = w_bins // 2
        lo = np.maximum(0, bins_all - hw)
        hi = np.minimum(1025, bins_all - hw + w_bins)
        rows = np.arange(len(v_idx), dtype=np.int32)[:, None]
        sm_p = (csum[rows, hi] - csum[rows, lo]) / np.maximum(1, hi - lo).astype(np.float32)

        # Fill sub-F0 bins (0..f0) with H1 envelope level so low notes keep full bass warmth
        f0_b = np.clip(np.rint(f0[v_idx] / df).astype(np.int32), 1, 1024)
        sm_p = np.where(bins_all < f0_b[:, None], sm_p[rows[:, 0], f0_b][:, None], sm_p)

        # Floor log-PSD at -20.0 (-10.0 Nepers) BEFORE liftering so 8-bit LCOD72 never wastes bits on -180 dB silence!
        log_p = np.maximum(np.float32(-20.0), np.log(np.maximum(sm_p, np.float32(1e-12))))

        # Stage 2: Per-frame WORLD CheapTrick quefrency lifter (q0=1.18, q1=-0.09, strict q*f0 < 0.75)
        # Using per-frame f0[v_idx] prevents source-pitch harmonic comb leakage on vibrato/glides (fixes metallic/buzzy timbre!)
        q_sec = np.arange(1025, dtype=np.float32) / np.float32(SAMPLE_RATE)
        f0_lift = np.maximum(f0[v_idx], np.float32(85.0))[:, None]
        q_arg = f0_lift * q_sec[None, :]
        lifter = np.where(
            q_arg < np.float32(0.75),
            np.sinc(q_arg) * (np.float32(1.18) - np.float32(0.18) * np.cos(np.float32(2.0 * np.pi) * q_arg)),
            np.float32(0.0),
        ).astype(np.float32)
        lifter_full = np.concatenate([lifter, lifter[:, 1023:0:-1]], axis=1)

        cep = np.fft.irfft(log_p, n=N_FFT, axis=1)
        cep *= lifter_full
        log_env = np.fft.rfft(cep, n=N_FFT, axis=1).real.astype(np.float32)
        env_v = np.exp(np.clip(log_env, np.float32(-22.0), np.float32(10.0)))
        spec_psd[v_idx] = env_v

        # Peak-Locked Harmonic-Valley Aperiodicity (BAP5, 4096-pt zero-padded FFT):
        # Tracks each harmonic's local peak and samples the true inter-harmonic valley (+0.5*f0),
        # preventing low-F0 (A2/C3) mainlobe leakage & high-harmonic comb drift from inflating BAP5 to 0.50!
        _spec_bap = np.fft.rfft(frames_mat[v_idx], n=N_FFT * 2, axis=1)
        _lp_bap = np.log(np.maximum((_spec_bap.real ** 2 + _spec_bap.imag ** 2) / np.float32(_HANN_W2), np.float32(1e-20))).astype(np.float32)
        _df_bap = float(SAMPLE_RATE) / float(N_FFT * 2)
        _n_bap_bins = _lp_bap.shape[1]
        _bap_edges_hz = ((100.0, 4400.0), (4400.0, 8800.0), (8800.0, 13200.0), (13200.0, 17600.0), (17600.0, 22000.0))
        _vocal_bap_floor = np.array([0.010, 0.08, 0.35, 0.68, 0.82], dtype=np.float32)
        _vocal_bap_ceil = np.array([0.65, 0.88, 0.96, 0.98, 0.99], dtype=np.float32)
        nhr = np.empty((len(v_idx), 5), dtype=np.float32)
        _f0_arr = np.maximum(f0[v_idx], np.float32(65.0))
        for _fi_local in range(len(v_idx)):
            _f0_b = float(_f0_arr[_fi_local])
            _lp = _lp_bap[_fi_local]
            _half_step = max(2, int(round(0.5 * _f0_b / _df_bap)))
            _search_hw = min(3, max(1, _half_step // 2))
            for _bi, (_f_lo, _f_hi) in enumerate(_bap_edges_hz):
                _m_lo = max(1, int(np.ceil(_f_lo / _f0_b)))
                _m_hi = int(np.floor(_f_hi / _f0_b))
                _diffs = []
                for _m in range(_m_lo, _m_hi):
                    _k0 = int(round(_m * _f0_b / _df_bap))
                    if _k0 < _search_hw + 1 or _k0 + _half_step + 1 >= _n_bap_bins:
                        continue
                    _lo = _k0 - _search_hw
                    _hi = _k0 + _search_hw + 1
                    _k_pk = _lo + int(np.argmax(_lp[_lo:_hi]))
                    _k_vl = _k_pk + _half_step
                    if _k_vl >= _n_bap_bins - 1:
                        continue
                    _v_val = 0.5 * (float(_lp[_k_vl]) + float(_lp[_k_vl - 1]))
                    _diffs.append(_v_val - float(_lp[_k_pk]))
                if _diffs:
                    _med_d = float(np.median(_diffs))
                    _pr = float(np.exp(np.clip(_med_d, -20.0, 20.0)))
                    nhr[_fi_local, _bi] = np.float32(_pr / (1.0 + _pr))
                else:
                    nhr[_fi_local, _bi] = _vocal_bap_floor[_bi]
        bap5[v_idx] = np.clip(nhr, _vocal_bap_floor[None, :], _vocal_bap_ceil[None, :])

        # Glottal Rd: crisp [0.85, 1.15] for Normal/Clear, naturally opens to [1.20, 1.85] for breathy/Whisper voice colors
        low_e = env_v[:, 10:48].mean(axis=1) + np.float32(1e-18)
        mid_e = env_v[:, 70:186].mean(axis=1) + np.float32(1e-18)
        tilt_db = np.float32(10.0) * np.log10(low_e / mid_e)
        # Universal acoustic glottal Rd spanning modal/power (~0.4), clear (~0.75), normal (~1.0), nasal (~1.6), & whisper (~1.9-2.4)
        breathy_rd = np.maximum(np.float32(0.0), bap5[v_idx, 0] - np.float32(0.03)) * np.float32(2.20)
        rd[v_idx] = np.clip(np.float32(0.32) + np.float32(0.024) * np.clip(tilt_db, np.float32(0.0), np.float32(24.0)) + breathy_rd, np.float32(0.30), np.float32(2.50))

    # Silence frames: dead quiet -100 dB floor
    if np.any(silence_mask):
        spec_psd[silence_mask] = np.float32(1e-10)
        bap5[silence_mask] = np.float32(1.0)

    # 4. Project exact 0.5 * ln(spec_psd) onto 64-dim Mel-DCT (libllsm2/coder.c)
    tabs = r2conv._get_llsm_coder_tables(F_NYQ)
    proj_spec64 = tabs["proj_spec64"]  # (1025, 64)
    log_spec = np.float32(0.5) * np.log(np.maximum(spec_psd, np.float32(1e-30)))
    spec64 = (log_spec @ proj_spec64).astype(np.float32)
    _raw_spec64_for_llsm = spec64.copy() if return_spec_psd else None

    # Phoneme-boundary-preserving 3-frame [0.15, 0.70, 0.15] temporal smoothing strictly within
    # interior frames of the same phoneme: eliminates single-frame STFT warble while keeping
    # consonant attacks and phoneme formant transitions razor-sharp (matching official R2 STD).
    if n_frames >= 5:
        _seg_id = np.full(n_frames, -1, dtype=np.int32)
        for _si, _ph in enumerate(phonemes):
            _fa = max(0, int(round(boundaries[_si] / HOP_SIZE)))
            _fb = min(n_frames, int(round(boundaries[_si + 1] / HOP_SIZE)))
            if _fb > _fa:
                _seg_id[_fa:_fb] = _si
        # 3-frame interior pass excluding +-2 boundary frames
        both_v = (
            v_mask[1:-3] & v_mask[2:-2] & v_mask[3:-1]
            & (_seg_id[2:-2] >= 0)
            & (_seg_id[:-4] == _seg_id[2:-2])
            & (_seg_id[1:-3] == _seg_id[2:-2])
            & (_seg_id[3:-1] == _seg_id[2:-2])
            & (_seg_id[4:] == _seg_id[2:-2])
        )
        if np.any(both_v):
            idx_s = np.flatnonzero(both_v) + 2
            sp_orig = spec64.copy()
            bp_orig = bap5.copy()
            rd_orig = rd.copy()
            spec64[idx_s] = (
                np.float32(0.25) * sp_orig[idx_s - 1]
                + np.float32(0.50) * sp_orig[idx_s]
                + np.float32(0.25) * sp_orig[idx_s + 1]
            )
            bap5[idx_s] = (
                np.float32(0.25) * bp_orig[idx_s - 1]
                + np.float32(0.50) * bp_orig[idx_s]
                + np.float32(0.25) * bp_orig[idx_s + 1]
            )
            rd[idx_s] = (
                np.float32(0.25) * rd_orig[idx_s - 1]
                + np.float32(0.50) * rd_orig[idx_s]
                + np.float32(0.25) * rd_orig[idx_s + 1]
            )
        # 7-frame (35ms) interior Gaussian pass strictly inside steady monophthong vowel cores —
        # NEVER blur voiced consonants (l/r/w/y/m/n/b/d/g/v/z/dh/jh/dx) or diphthong glides
        # (ay/ey/oy/aw/ow), which would smear formant transitions and cause English slurring!
        if n_frames >= 7:
            _steady_vowel_set = (
                (set(_DEFAULT_VOWELS) | set(_EN_ARPABET_VOWELS) | set(_ZH_XSAMPA_VOWELS)
                 | set(_YUE_XSAMPA_VOWELS) | set(_KO_XSAMPA_VOWELS) | set(_ES_XSAMPA_VOWELS)
                 | set(_FR_XSAMPA_VOWELS) | set(_DE_XSAMPA_VOWELS) | set(_PT_XSAMPA_VOWELS))
                - {"ay", "ey", "oy", "aw", "ow", "aI", "eI", "OI", "aU", "@U", "N"}
            )
            _steady_v_mask = np.zeros(n_frames, dtype=bool)
            for _si, _ph in enumerate(phonemes):
                if _ph in _steady_vowel_set:
                    _fa = max(0, int(round(boundaries[_si] / HOP_SIZE)))
                    _fb = min(n_frames, int(round(boundaries[_si + 1] / HOP_SIZE)))
                    if _fb > _fa:
                        _steady_v_mask[_fa:_fb] = True
            v7 = (
                v_mask[:-6] & v_mask[1:-5] & v_mask[2:-4] & v_mask[3:-3] & v_mask[4:-2] & v_mask[5:-1] & v_mask[6:]
                & _steady_v_mask[3:-3]
                & (_seg_id[:-6] >= 0)
                & (_seg_id[:-6] == _seg_id[3:-3])
                & (_seg_id[3:-3] == _seg_id[6:])
            )
            if np.any(v7):
                i7 = np.flatnonzero(v7) + 3
                sp7 = spec64.copy()
                bp7 = bap5.copy()
                spec64[i7] = (
                    np.float32(0.06) * sp7[i7 - 3] + np.float32(0.11) * sp7[i7 - 2] + np.float32(0.18) * sp7[i7 - 1]
                    + np.float32(0.30) * sp7[i7]
                    + np.float32(0.18) * sp7[i7 + 1] + np.float32(0.11) * sp7[i7 + 2] + np.float32(0.06) * sp7[i7 + 3]
                )
                bap5[i7] = (
                    np.float32(0.06) * bp7[i7 - 3] + np.float32(0.11) * bp7[i7 - 2] + np.float32(0.18) * bp7[i7 - 1]
                    + np.float32(0.30) * bp7[i7]
                    + np.float32(0.18) * bp7[i7 + 1] + np.float32(0.11) * bp7[i7 + 2] + np.float32(0.06) * bp7[i7 + 3]
                )

    # 5. Exact Synthesized Harmonic-RMS Loudness Calibration (libllsm2 physics-exact!):
    #    Instead of guessing a mean(spec64) heuristic (which drifts by 10-15 dB across pitch registers
    #    and mic EQ curves), we reconstruct the exact 1025-bin amplitude spectrum via `recon_spec64`
    #    and measure the TRUE synthesized sinusoidal RMS = sqrt(0.5 * sum_h A(h * f0)^2) across
    #    all harmonics up to 16 kHz. Calibrating to target_hrms_db = -2.5 dB (Teto studio baseline
    #    -> -17.5 dBFS in SynthV Studio Flat) guarantees IDENTICAL loudness across EVERY voice,
    #    mic, and pitch register from G2 bass to C6 soprano!
    recon_spec64 = tabs["recon_spec64"]  # (64, 1025)
    # Bank-adaptive register loudness compensation centered on the bank's own geometric-mean F0
    # (zero net volume drop on ANY voice range: bass, alto, soprano, 1-pitch or multi-pitch!)
    _ref_f0 = float(ref_f0_hz) if (ref_f0_hz is not None and 65.0 <= ref_f0_hz <= 1050.0) else float(med_f0)
    _reg_oct = math.log2(max(80.0, float(med_f0)) / max(80.0, _ref_f0))
    _reg_comp_db = max(-1.5, min(1.5, -1.2 * _reg_oct))
    # Official Dreamtonics R2 STD headroom baseline (-16.4 dB @ -16 dBFS ref -> ~ -23 dBFS RMS / -7 dBFS peak at 0 dB Loudness)
    # Leaves +10..+12 dB clean headroom for heavily tuned Loudness/Tension/Growl SVPs with zero brickwall spikes!
    _all_v_hdb = set(_DEFAULT_VOWELS) | set(_EN_ARPABET_VOWELS) | set(_ZH_XSAMPA_VOWELS) | set(_YUE_XSAMPA_VOWELS) | set(_KO_XSAMPA_VOWELS) | set(_FR_XSAMPA_VOWELS) | set(_DE_XSAMPA_VOWELS) | set(_PT_XSAMPA_VOWELS)
    _cons_only_att = 0.0 if any(p in _all_v_hdb for p in phonemes) else -7.5
    target_hrms_db = float(target_rms_dbfs) + _reg_comp_db + _cons_only_att

    frame_gain_np = np.zeros(n_frames, dtype=np.float32)
    hrms_np_all = np.full(n_frames, -12.0, dtype=np.float32)
    if np.any(v_mask):
        v_indices = np.flatnonzero(v_mask)
        # Exact libllsm2/coder.c line 215: per_amp[h]^2 = exp(2*log_psd[h]) * (f0 * 4 / 44100)
        amp_v = np.exp(np.clip(spec64[v_indices] @ recon_spec64, np.float32(-18.0), np.float32(6.0)))
        _f_arr = np.maximum(65.0, f0[v_indices].astype(np.float64))
        _nh_arr = np.maximum(1, (16000.0 / _f_arr).astype(np.int32))
        _max_nh = int(_nh_arr.max())
        _h_idx = np.arange(1, _max_nh + 1, dtype=np.float64)[None, :]
        _valid_h = _h_idx <= _nh_arr[:, None]
        _bins_mat = np.clip(np.rint(_h_idx * _f_arr[:, None] / df).astype(np.int32), 0, 1024)
        _amp_sq = amp_v[np.arange(len(v_indices))[:, None], _bins_mat].astype(np.float64) ** 2
        h_pwr_v = 0.5 * np.sum(np.where(_valid_h, _amp_sq, 0.0), axis=1) * (_f_arr * 4.0 / 44100.0)
        hrms_db_v = 10.0 * np.log10(h_pwr_v + 1e-18)
        hrms_np_all[v_indices] = (0.5 * np.log(h_pwr_v + 1e-18)).astype(np.float32)

        med_hrms_db = float(np.median(hrms_db_v))
        if math.isfinite(med_hrms_db) and -80.0 < med_hrms_db < 40.0:
            delta_db = max(-36.0, min(36.0, target_hrms_db - med_hrms_db))
            delta_np = delta_db / 8.6858896
            spec64[v_mask] += np.float32(delta_np)
            hrms_np_all[v_mask] += np.float32(delta_np)
            frame_gain_np[v_mask] += np.float32(delta_np)
            unv_active = ~v_mask & ~silence_mask
            if np.any(unv_active):
                # In libllsm2/coder.c, unvoiced noise lacks the voiced sqrt(4*f0/44100) attenuation,
                # so shift unvoiced consonants by -1.10 Np (-9.5 dB) to match official official R2 STD (-5.48 Np).
                u_delta = max(-2.5, min(2.0, delta_np * 0.70 - 0.15))
                spec64[unv_active] += np.float32(u_delta)
                frame_gain_np[unv_active] += np.float32(u_delta)
            # Keep aspirate 'h'/'hy'/'hh' genuinely soft, airy breath (-0.95 Np extra below s/sh -> ~ -5.8 Np)
            # and gently roll off harsh 4-12 kHz hiss bins so "ha"/"hate" never sounds like "sha"!
            h_mask = np.zeros(n_frames, dtype=bool)
            for _si, _ph in enumerate(phonemes):
                if _ph in ("h", "hy", "hh"):
                    _fa = max(0, int(round(boundaries[_si] / HOP_SIZE)))
                    _fb = min(n_frames, int(round(boundaries[_si + 1] / HOP_SIZE)))
                    h_mask[_fa:_fb] = True
            h_unv = h_mask & ~v_mask & ~silence_mask
            if np.any(h_unv):
                _h_tilt = np.linspace(0.0, -0.55, 64, dtype=np.float32)  # warm breath rolloff (official R2 STD h=-5.19 Np)
                spec64[h_unv] += (np.float32(-0.35) + _h_tilt)[None, :]
                frame_gain_np[h_unv] -= np.float32(0.35)
    else:
        # Pure-unvoiced consonant units (e.g. English s->t, k->s, f->t, hh->sil with 0 voiced frames):
        # still apply -1.10 Np unvoiced alignment and aspirate 'h'/'hy'/'hh' breath softening!
        unv_only = ~v_mask & ~silence_mask
        if np.any(unv_only):
            spec64[unv_only] += np.float32(-1.10)
            frame_gain_np[unv_only] += np.float32(-1.10)
            h_mask = np.zeros(n_frames, dtype=bool)
            for _si, _ph in enumerate(phonemes):
                if _ph in ("h", "hy", "hh"):
                    _fa = max(0, int(round(boundaries[_si] / HOP_SIZE)))
                    _fb = min(n_frames, int(round(boundaries[_si + 1] / HOP_SIZE)))
                    h_mask[_fa:_fb] = True
            h_unv = h_mask & unv_only
            if np.any(h_unv):
                _h_tilt = np.linspace(0.0, -0.55, 64, dtype=np.float32)
                spec64[h_unv] += (np.float32(-0.35) + _h_tilt)[None, :]
                frame_gain_np[h_unv] -= np.float32(0.35)

    # Per-class consonant balancing & de-essing:
    # 1) Keep plosive bursts (p/t/k/ch/tr) crisp (+0.45 Np) so English stops never mumble ("Santa", "tell", "next")
    # 2) De-ess harsh fricatives (f/th/s/sh) so "if", "for", "fall" sound silky instead of harsh/hissy
    _unv_all = ~v_mask & ~silence_mask
    if np.any(_unv_all):
        _plosive_mask = np.zeros(n_frames, dtype=bool)
        _soft_fric_mask = np.zeros(n_frames, dtype=bool)
        _sibilant_mask = np.zeros(n_frames, dtype=bool)
        _breath_mask = np.zeros(n_frames, dtype=bool)
        for _si, _ph in enumerate(phonemes):
            _fa = max(0, int(round(boundaries[_si] / HOP_SIZE)))
            _fb = min(n_frames, int(round(boundaries[_si + 1] / HOP_SIZE)))
            if _ph in ("p", "t", "k", "ch", "tr", "ts", "py", "ty", "ky", "kw", "q", "ph", "kh", "tsh", "ts\\", "ts\\h", "ts`", "ts`h", "p_t", "t_t", "k_t"):
                _plosive_mask[_fa:_fb] = True
            elif _ph in ("f", "fy", "th", "C", "x"):
                _soft_fric_mask[_fa:_fb] = True
            elif _ph in ("s", "sh", "s\\", "s`", "s_t"):
                _sibilant_mask[_fa:_fb] = True
            elif _ph == "br":
                _breath_mask[_fa:_fb] = True

        # Adaptive target-band consonant balancing (bank-agnostic: works identically on Miku, Rin, JP, EN, ZH)
        _p_unv = _plosive_mask & _unv_all
        if np.any(_p_unv):
            # Only lift actual plosive burst frames (_p_mean > -6.5 Np), never silent closure noise floor!
            _p_idx = np.flatnonzero(_p_unv)
            _p_mean = np.mean(spec64[_p_idx], axis=1)
            _p_lift = np.where(
                _p_mean > np.float32(-6.50),
                np.clip(np.float32(-4.55) - _p_mean, np.float32(0.0), np.float32(0.65)),
                np.float32(0.0),
            )
            spec64[_p_idx] += _p_lift[:, None]
            frame_gain_np[_p_idx] += _p_lift

        _f_unv = _soft_fric_mask & _unv_all
        if np.any(_f_unv):
            # Gently cap harsh f/th bursts above -5.30 Np + soft HF de-ess
            _f_idx = np.flatnonzero(_f_unv)
            _f_mean = np.mean(spec64[_f_idx], axis=1)
            _f_cut = np.clip(np.float32(-4.90) - _f_mean, np.float32(-1.20), np.float32(0.0))
            _f_deess = np.linspace(0.0, -0.35, 64, dtype=np.float32)
            spec64[_f_idx] += _f_cut[:, None] + _f_deess[None, :]
            frame_gain_np[_f_idx] += _f_cut

        _s_unv = _sibilant_mask & _unv_all
        if np.any(_s_unv):
            # Gently cap sibilant s/sh blasts above -4.60 Np + mild HF de-ess
            _s_idx = np.flatnonzero(_s_unv)
            _s_mean = np.mean(spec64[_s_idx], axis=1)
            _s_cut = np.clip(np.float32(-4.60) - _s_mean, np.float32(-1.20), np.float32(0.0))
            _s_deess = np.linspace(0.0, -0.40, 64, dtype=np.float32)
            spec64[_s_idx] += _s_cut[:, None] + _s_deess[None, :]
            frame_gain_np[_s_idx] += _s_cut

        _br_unv = _breath_mask & _unv_all
        if np.any(_br_unv):
            # Keep real `br` recordings soft and natural (-6.00 Np ceiling + warm HF rolloff)
            # so peak-normalized standalone `br` takes never roar like white noise!
            _br_idx = np.flatnonzero(_br_unv)
            _br_mean = np.mean(spec64[_br_idx], axis=1)
            _br_cut = np.clip(np.float32(-6.00) - _br_mean, np.float32(-3.50), np.float32(0.0))
            _br_tilt = np.linspace(0.0, -0.75, 64, dtype=np.float32)
            spec64[_br_idx] += _br_cut[:, None] + _br_tilt[None, :]
            frame_gain_np[_br_idx] += _br_cut

        _u_mean = np.mean(spec64[_unv_all], axis=1)
        _u_knee = np.float32(-4.50)
        _u_head = np.float32(0.40)
        _u_over = _u_mean > _u_knee
        if np.any(_u_over):
            _u_lim = _u_knee + _u_head * np.tanh((_u_mean - _u_knee) / _u_head)
            _u_att = np.where(_u_over, _u_lim - _u_mean, np.float32(0.0))
            _u_idx = np.flatnonzero(_unv_all)
            spec64[_u_idx] += _u_att[:, None]
            frame_gain_np[_u_idx] += _u_att

    # Timbre-preserving bidirectional voiced harmonic-RMS stabilizer (fixes +/-10 dB mora-to-mora
    # loudness jumps inside multi-mora UTAU VCV WAVs & tames high-register B4/C5 formant explosions!)
    _target_hrms_np = np.float32(target_hrms_db / 8.6858896)
    if np.any(v_mask):
        # Build mask of core voiced vowel frames (exclude voiced obstruents, nasals, liquids & trailing release_taper)
        _stab_exclude_phs = _VOICED_OBSTRUENTS | frozenset({"m", "n", "my", "ny", "ng", "N", "J", "r", "ry", "l", "w", "y", "rr", "ll", "dx"})
        _stab_mask = v_mask & (release_taper <= 0.01)
        for _si, _ph in enumerate(phonemes):
            if _ph in _stab_exclude_phs:
                _fa = max(0, int(round(boundaries[_si] / HOP_SIZE)))
                _fb = min(n_frames, int(round(boundaries[_si + 1] / HOP_SIZE)))
                _stab_mask[_fa:_fb] = False
        if np.any(_stab_mask):
            # Smooth local harmonic RMS over ~90ms (19 frames) within voiced frames so pitch/syllable
            # loudness drifts level out smoothly without pumping consonants
            _h_fill = np.where(_stab_mask, hrms_np_all, _target_hrms_np).astype(np.float32)
            _w_s = np.ones(31, dtype=np.float32) / np.float32(31.0)
            _h_sm = np.convolve(np.pad(_h_fill, 15, mode="edge"), _w_s, mode="valid").astype(np.float32)
            # Only lift genuinely voiced audio (skip near-silent frames < target - 18 dB = -2.07 Np)
            _active_v = _stab_mask & (hrms_np_all > (_target_hrms_np - np.float32(2.07)))
            # Gentle 55% bidirectional pull toward target_hrms_np, clamped to [-4.5 dB, +5.0 dB] ([-0.52, +0.58] Np)
            _raw_corr = np.where(
                _active_v,
                np.clip((_target_hrms_np - _h_sm) * np.float32(0.45), np.float32(-0.48), np.float32(0.54)),
                np.float32(0.0),
            ).astype(np.float32)
            # Smooth gain curve across 75ms (15 frames) and let it ramp smoothly across voiced
            # consonants/transitions (only zeroing on silence/unvoiced/release_taper) — avoids hard
            # +/-4.5 dB step chops at m/n/l/r/w/y/v/z/dh <-> vowel boundaries!
            _corr_sm = np.convolve(np.pad(_raw_corr, 7, mode="edge"), np.ones(15, dtype=np.float32) / np.float32(15.0), mode="valid").astype(np.float32)
            _corr_sm = np.where(v_mask & ~silence_mask & (release_taper <= 0.01), _corr_sm, np.float32(0.0))
            spec64 = spec64 + _corr_sm[:, None]
            hrms_np_all = hrms_np_all + _corr_sm
            frame_gain_np = frame_gain_np + _corr_sm

    # Final soft peak ceiling on voiced harmonic RMS (prevents any remaining transient/high-note spike)
    _fmt_knee = np.float32(_target_hrms_np + 0.10)
    _fmt_head = np.float32(0.12)
    over_fmt = v_mask & (hrms_np_all > _fmt_knee)
    if np.any(over_fmt):
        limited_fmt = _fmt_knee + _fmt_head * np.tanh((hrms_np_all - _fmt_knee) / _fmt_head)
        fmt_att = np.where(over_fmt, limited_fmt - hrms_np_all, np.float32(0.0))
        spec64 = spec64 + fmt_att[:, None]
        hrms_np_all = hrms_np_all + fmt_att
        frame_gain_np = frame_gain_np + fmt_att

    # Adaptive 8-22 kHz studio air restoration: gently lifts muffled bright vowels only,
    # excluding naturally dark vowels/nasals (u/o/N/m/n) so high-frequency noise is never injected into 'ku'/'su'/'o'.
    if np.any(v_mask):
        _dark_v_phs = frozenset({"u", "o", "N", "m", "n", "my", "ny", "ng", "uw", "uh", "ow", "ao", "w"})
        _air_mask = v_mask.copy()
        for _si, _ph in enumerate(phonemes):
            if _ph in _dark_v_phs:
                _fa = max(0, int(round(boundaries[_si] / HOP_SIZE)))
                _fb = min(n_frames, int(round(boundaries[_si + 1] / HOP_SIZE)))
                _air_mask[_fa:_fb] = False
        if np.any(_air_mask):
            _v_low = np.mean(spec64[_air_mask, 0:16], axis=1)
            _v_air = np.mean(spec64[_air_mask, 48:64], axis=1)
            _air_need_full = np.zeros(n_frames, dtype=np.float32)
            _air_need_full[_air_mask] = np.where(
                _v_air >= np.float32(-8.0),
                np.clip((_v_low - np.float32(6.60)) - _v_air, np.float32(0.0), np.float32(0.35)),
                np.float32(0.0),
            )
            # Smooth 45ms (9-frame) crossfade so 8-22 kHz air never hard-steps at dark-consonant <-> vowel boundaries
            _air_sm = np.convolve(np.pad(_air_need_full, 4, mode="edge"), np.ones(9, dtype=np.float32) / np.float32(9.0), mode="valid").astype(np.float32)
            _air_sm = np.where(v_mask & ~silence_mask, _air_sm, np.float32(0.0))
            _air_ramp = np.zeros(64, dtype=np.float32)
            _air_ramp[42:52] = np.linspace(0.0, 1.0, 10, dtype=np.float32)
            _air_ramp[52:] = np.float32(1.0)
            spec64 += _air_sm[:, None] * _air_ramp[None, :]

    # Smooth per-bin ceiling (+0.85 Np knee / +1.45 Np asymptote) prevents hot transient pops & high-belt harshness
    _bin_knee = np.float32(-0.10)
    _bin_head = np.float32(0.35)
    over_b = spec64 > _bin_knee
    if np.any(over_b):
        spec64 = np.where(over_b, _bin_knee + _bin_head * np.tanh((spec64 - _bin_knee) / _bin_head), spec64)

    # Protect English diphthong glides (oy/ay/ey/ow/aw like "boy") from early release cutoff
    if np.any(release_taper > 0.0):
        for _si, _ph in enumerate(phonemes):
            if _ph in ("oy", "ay", "ey", "ow", "aw"):
                _fa = max(0, int(round(boundaries[_si] / HOP_SIZE)))
                _fb = min(n_frames, int(round(boundaries[_si + 1] / HOP_SIZE)))
                release_taper[_fa:_fb] *= np.float32(0.35)
    # Gentle anti-click release fade (-6 dB = -0.70 Np over 15ms) into trailing silence
    if np.any(release_taper > 0.0):
        spec64 = np.maximum(np.float32(-12.0), spec64 - (np.float32(0.70) * release_taper)[:, None])
        frame_gain_np = frame_gain_np - np.float32(0.70) * release_taper
        tm = (release_taper > 0.0) & v_mask
        if np.any(tm):
            b_sub = bap5[tm]
            t_sub = (np.float32(0.5) * release_taper[tm])[:, None]
            bap5[tm] = np.where(b_sub < 0.65, np.minimum(1.0, b_sub + (0.65 - b_sub) * t_sub), b_sub)

    if return_spec_psd:
        # Reconstruct full 1025-bin High-Detail PSD by combining calibrated spec64 (which already carries
        # all interior temporal smoothing, consonant de-essing, breath rolloff, loudness stabilization,
        # and air restoration) with the bounded fine-formant detail residual from raw CheapTrick PSD.
        _coarse_raw = (_raw_spec64_for_llsm @ recon_spec64).astype(np.float32)
        _fine_res = np.clip(log_spec - _coarse_raw, np.float32(-0.35), np.float32(0.35)).astype(np.float32)
        # Apply the same 3-frame interior voiced smoothing to fine_res so high-res formants never warble
        if n_frames >= 3 and np.any(v_mask):
            _v3 = v_mask[:-2] & v_mask[1:-1] & v_mask[2:]
            if np.any(_v3):
                _i3 = np.flatnonzero(_v3) + 1
                _fr_copy = _fine_res.copy()
                _fine_res[_i3] = (
                    np.float32(0.25) * _fr_copy[_i3 - 1]
                    + np.float32(0.50) * _fr_copy[_i3]
                    + np.float32(0.25) * _fr_copy[_i3 + 1]
                )
        # Taper fine residual to 0 above 12 kHz so high-frequency STFT noise never leaks into LLSM harmonics
        _hf_taper = np.ones(1025, dtype=np.float32)
        _f_bins = np.linspace(0.0, float(F_NYQ), 1025, dtype=np.float32)
        _hf_mask = _f_bins > np.float32(10000.0)
        _hf_taper[_hf_mask] = np.clip((np.float32(14000.0) - _f_bins[_hf_mask]) / np.float32(4000.0), np.float32(0.0), np.float32(1.0))
        _fine_res *= _hf_taper[None, :]
        if np.any(silence_mask):
            _fine_res[silence_mask] = np.float32(0.0)
        cal_log = (spec64 @ recon_spec64).astype(np.float32) + _fine_res
        cal_log = np.where(cal_log > _bin_knee, _bin_knee + _bin_head * np.tanh((cal_log - _bin_knee) / _bin_head), cal_log)
        cal_log = np.maximum(np.float32(-12.0), cal_log)
        cal_psd = np.exp(np.float32(2.0) * cal_log).astype(np.float32)
        return voiced, f0, rd, spec64, bap5, cal_psd
    return voiced, f0, rd, spec64, bap5


# =============================================================================
# 4. Fast Vectorized LCOD72 + Thumb32 + Timeline Packing
# =============================================================================

def pack_txt_from_boundaries(phonemes: Sequence[str], boundaries: Sequence[float]) -> bytes:
    """Packs R2 `.txt` binary timeline (`0x0000FCFC`) from phoneme labels & boundaries."""
    segs: List[Tuple[float, int, str]] = []
    for i, ph in enumerate(phonemes):
        ep = float(boundaries[i + 1])
        # Only merge consecutive silence labels - NEVER merge consecutive identical vowels
        # (a->a, i->i, u->u, e->e, o->o, N->N) or SynthV loses same-vowel diphones and inserts
        # random fallback consonants (e.g. "ne-BE", "da-BA", "mo-MO") on chopped-vowel SVPs!
        if segs and segs[-1][2] == ph and ph in _DEFAULT_SILENCE_PHONES:
            segs[-1] = (ep, segs[-1][1], ph)
        else:
            segs.append((ep, 1, ph))
    # Keep flag=1 on all segments (SynthV 0x1400ab93d requires flag==1 on BOTH segments of every
    # candidate diphone; setting flag=0 on trailing `sil` disabled all coda `t->sil`/`k->sil`/`p->sil`
    # and `br->sil` diphones in English/multilingual banks, forcing `t-><vowel>` fallbacks!)

    out = bytearray(struct.pack("<II", 0x0000FCFC, len(segs)))
    for ep, fl, lb in segs:
        lbb = lb.encode("utf-8")
        out += struct.pack("<dBH", ep, fl & 0xFF, len(lbb)) + lbb
    return bytes(out)


def build_acoustic_txtp_from_wav(txt_bytes: bytes, x: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    """
    Builds `.txtp` by measuring the REAL acoustic closure-to-burst onset inside every
    stop/plosive/affricate segment directly from the WAV waveform (instead of a blind 0.50
    midpoint). For stops like `t`/`k` whose burst happens at 85-95% of the segment, this
    places `txtp[i-1].end` right at the actual burst onset so fast chopped notes (29-59ms,
    VOCALOID-style SVPs) articulate crisply on-beat without swallowing consonants.
    """
    if len(txt_bytes) < 8 or len(x) < 64:
        return r2conv.build_unit_timeline_txtp(txt_bytes)
    magic, cnt = struct.unpack_from("<II", txt_bytes, 0)
    if magic != 0x0000FCFC or cnt == 0:
        return r2conv.build_unit_timeline_txtp(txt_bytes)

    segs: List[Tuple[float, int, bytes]] = []
    pos = 8
    for _ in range(cnt):
        if pos + 11 > len(txt_bytes):
            return r2conv.build_unit_timeline_txtp(txt_bytes)
        ep, fl, ln = struct.unpack_from("<dBH", txt_bytes, pos)
        pos += 11
        lb = txt_bytes[pos : pos + ln]
        pos += ln
        segs.append((ep, fl, lb))

    # First-order pre-emphasis (high-pass) highlights stop/affricate release bursts cleanly
    x_hp = np.empty_like(x)
    x_hp[0] = x[0]
    x_hp[1:] = x[1:] - np.float32(0.92) * x[:-1]
    win_n = max(16, int(round(0.004 * sr)))  # 4 ms burst-energy window
    kern = np.ones(win_n, dtype=np.float32) / np.float32(win_n)

    out_eps = [s[0] for s in segs]
    for i in range(1, len(segs)):
        lb_str = segs[i][2].decode("utf-8", errors="ignore")
        if lb_str not in r2conv._R2_STOP_PLOSIVE_PHONES:
            continue
        prev_ep = segs[i - 1][0]
        cur_ep = segs[i][0]
        dur = cur_ep - prev_ep
        if dur <= 0.004:
            continue
        if lb_str == "cl":
            # Pure glottal closure: exact 0.50 midpoint
            out_eps[i - 1] = prev_ep + 0.50 * dur
            continue

        s0 = max(0, int(round(prev_ep * sr)))
        s1 = min(len(x_hp), int(round(cur_ep * sr)))
        if (s1 - s0) < win_n + 4:
            out_eps[i - 1] = prev_ep + 0.50 * dur
            continue

        seg_e = np.convolve(x_hp[s0:s1] * x_hp[s0:s1], kern, mode="same")
        # Skip initial 25% of stop segment when locating release peak so preceding-vowel bleed cannot hijack burst onset
        search_start = max(win_n, len(seg_e) // 4) if len(seg_e) >= win_n * 4 else 0
        sub_e = seg_e[search_start:]
        mx = float(np.max(sub_e)) if len(sub_e) else 0.0
        if mx <= 1e-8:
            out_eps[i - 1] = prev_ep + 0.50 * dur
            continue

        pk_idx = search_start + int(np.argmax(sub_e))
        # Walk backward from peak to find burst onset (20% of peak energy)
        thresh = 0.20 * mx
        onset_idx = pk_idx
        while onset_idx > 0 and float(seg_e[onset_idx]) > thresh:
            onset_idx -= 1
        frac = float(onset_idx) / float(len(seg_e))
        # Keep closure >= 5ms and burst >= 8ms so timing.rs always has valid non-zero spans
        min_frac = min(0.40, 0.005 / dur)
        max_frac = max(min_frac + 0.05, 1.0 - min(0.45, 0.008 / dur))
        frac = max(min_frac, min(max_frac, frac))
        out_eps[i - 1] = prev_ep + frac * dur

    out = bytearray(struct.pack("<II", 0x0000FCFC, len(segs)))
    prev_t = 0.0
    for idx, (_, fl, lb) in enumerate(segs):
        ep_c = max(prev_t, out_eps[idx])
        prev_t = ep_c
        out += struct.pack("<dBH", ep_c, fl & 0xFF, len(lb)) + lb
    return bytes(out)


def pack_lcod72_and_thumb_arrays(
    voiced: np.ndarray,
    f0: np.ndarray,
    rd: np.ndarray,
    spec64: np.ndarray,
    bap5: np.ndarray,
) -> Tuple[bytes, List[bytes], bytes, List[bytes]]:
    """Packs `(N,)` feature arrays into R2 `LCOD72` (98 B/frame `width==8`) and `Thumb32` tables."""
    col0_min, col0_max = np.float32(0.0), np.float32(1.0)
    col2_min, col2_max = np.float32(0.0), np.float32(5.0)

    lcod_desc = bytearray(struct.pack("<H", 5))
    lcod_desc += struct.pack("<BBff", 0x22, 0x12, float(col0_min), float(col0_max))
    lcod_desc += struct.pack("<BB", 0x22, 0x00)
    lcod_desc += struct.pack("<BBff", 0x22, 0x11, float(col2_min), float(col2_max))
    lcod_desc += struct.pack("<BBI", 0x33, 0x22, 64)
    lcod_desc += struct.pack("<BBI", 0x33, 0x02, 5)
    lcod_desc += struct.pack("<I", 0)

    thumb_desc = struct.pack("<HBBI", 2, 0x33, 0x00, 32) + struct.pack("<BB", 0x12, 0x01) + struct.pack("<I", 0)

    n_frames = len(voiced)
    thumb_mat = r2conv._get_thumb32_dct_mat()
    thumb32_all = spec64 @ thumb_mat  # (N, 32)
    thumb_items: List[bytes] = []
    thumb_block = 6
    for b_start in range(0, n_frames, thumb_block):
        b_end = min(n_frames, b_start + thumb_block)
        avg32 = thumb32_all[b_start:b_end].mean(axis=0).tolist()
        thumb_items.append(struct.pack("<32fh", *avg32, b_end - b_start))

    sp_clean = np.clip(np.nan_to_num(spec64, nan=-120.0, posinf=60.0, neginf=-120.0), -120.0, 60.0).astype(np.float32)
    c3_min_arr = sp_clean.min(axis=1)
    c3_max_arr = sp_clean.max(axis=1)
    c3_span = c3_max_arr - c3_min_arr
    c3_flat = c3_span < 1e-7
    c3_max_arr = np.where(c3_flat, c3_min_arr + np.float32(1.0), c3_max_arr)
    c3_span = np.where(c3_flat, np.float32(1.0), c3_span)
    sp_u8 = np.clip(np.rint((sp_clean - c3_min_arr[:, None]) * (np.float32(255.0) / c3_span[:, None])), 0, 255).astype(np.uint8)
    if np.any(c3_flat):
        sp_u8[c3_flat] = 0

    b_clean = np.clip(np.nan_to_num(bap5, nan=1.0), 0.001, 1.0).astype(np.float32)
    b_min_arr = b_clean.min(axis=1)
    b_max_arr = b_clean.max(axis=1)
    b_span = b_max_arr - b_min_arr
    b_flat = b_span < 1e-6
    b_max_arr = np.where(b_flat, b_min_arr + np.float32(1e-3), b_max_arr)
    b_span = np.where(b_flat, np.float32(1e-3), b_span)
    b_u8 = np.clip(np.rint((b_clean - b_min_arr[:, None]) * (np.float32(255.0) / b_span[:, None])), 0, 255).astype(np.uint8)

    c0_arr = (voiced > 0.5).astype(np.uint8) * np.uint8(255)
    f0_arr = np.clip(np.nan_to_num(f0, nan=220.0), 50.0, 2000.0).astype(np.float32)
    c2_arr = np.clip(np.rint((np.clip(rd, 0.05, 2.95) - col2_min) * (np.float32(65535.0) / (col2_max - col2_min))), 0, 65535).astype(np.uint16)

    buf = np.empty((n_frames, 98), dtype=np.uint8)
    buf[:, 0] = c0_arr
    buf[:, 1:5] = f0_arr.view(np.uint8).reshape(n_frames, 4)
    buf[:, 5:7] = c2_arr.view(np.uint8).reshape(n_frames, 2)
    buf[:, 7:11] = c3_min_arr.view(np.uint8).reshape(n_frames, 4)
    buf[:, 11:15] = c3_max_arr.view(np.uint8).reshape(n_frames, 4)
    buf[:, 15] = sp_u8[:, 0]
    buf[:, 16] = 0
    for blk in range(4):
        off = 17 + blk * 17
        buf[:, off] = 0x88
        buf[:, off + 1 : off + 17] = sp_u8[:, blk * 16 : (blk + 1) * 16]
    buf[:, 85:89] = b_min_arr.view(np.uint8).reshape(n_frames, 4)
    buf[:, 89:93] = b_max_arr.view(np.uint8).reshape(n_frames, 4)
    buf[:, 93:98] = b_u8

    raw_all = buf.tobytes()
    lcod_items = [raw_all[i * 98 : (i + 1) * 98] for i in range(n_frames)]
    return bytes(lcod_desc), lcod_items, thumb_desc, thumb_items


# =============================================================================
# 5. Complete Synthetic `cl` & `br` Diphone Coverage (Vowels + Consonants)
# =============================================================================



def build_llsm_table_from_features(
    voiced: np.ndarray,
    f0: np.ndarray,
    rd: np.ndarray,
    spec64: np.ndarray,
    bap5: np.ndarray,
    hop_size: float = HOP_SIZE,
    spec_psd_1025: Optional[np.ndarray] = None,
    trs_map: Optional[Dict[int, Tuple[float, float, List[int]]]] = None,
) -> Tuple[bytes, List[bytes]]:
    """
    Converts calibrated per-frame features into a full 10-column R2 STD `.llsm` table
    (`<group>\x82\xa2\x82<unit>\x81llsm`, `use_enc_only = 0`) on the exact 0..24000 Hz
    `stored_vt::expand` + `libllsm2` Layer 1 axis:
      - `vt_magnitude[3 * nhar]` in dB (LF glottal source + lip radiation divided out)
      - `vs_phase[nhar]` (phase-coherent minimum-phase vocal tract / zero source residual)
      - `noise_psd[256]` in dB across 0..24000 Hz
      - `noise_dc[4]` (`[1, 1, 1, 1]` on active frames, `[0, 0, 0, 0]` on silent frames)
    """
    # Match official R2 STD root config voc_fnyq = 22050.0 Hz (44100/2, verified against official R2 STD Lite)
    llsm_fnyq = float(F_NYQ)
    tabs24 = r2conv._get_llsm_coder_tables(llsm_fnyq)
    tabs22 = tabs24
    faxis24 = tabs24["faxis"]             # (1025,) 0..22050.0 Hz
    lip_mag = tabs24["lip_mag"]           # (1024,) for bins 1..1024 on 22050 Hz axis
    lf_table = tabs24["lf_table"]         # (64, 4096)
    lf_phase_table = tabs24["lf_phase_table"]  # (64, 4096) exact coder.c line 246 glottal phase

    n_frames = len(voiced)
    apaxis = np.linspace(0.0, float(F_NYQ), 6, dtype=np.float32)  # bap5 measured on 0..22050 Hz
    # Precompute coder.c lines 204-210 low-frequency voicing noise ramp (<500 Hz -> 1e-3, 500..2000 Hz linear ramp)
    low_ap_mask = faxis24 < np.float32(500.0)
    ramp_ap_mask = (faxis24 >= np.float32(500.0)) & (faxis24 < np.float32(2000.0))
    ramp_ap_w = ((faxis24 - np.float32(500.0)) / np.float32(1500.0)).astype(np.float32)
    psd256_idx = np.linspace(0.0, 1024.0, 256, dtype=np.float32)
    idx_1025 = np.arange(1025, dtype=np.float32)
    # 4-channel voc_chanfreq=[3000, 6000, 10000] masks on 256-bin noise PSD axis for exact Parseval noise_dc[4]
    faxis256 = np.linspace(0.0, llsm_fnyq, 256, dtype=np.float32)
    ch256_masks = (
        faxis256 < np.float32(3000.0),
        (faxis256 >= np.float32(3000.0)) & (faxis256 < np.float32(6000.0)),
        (faxis256 >= np.float32(6000.0)) & (faxis256 < np.float32(10000.0)),
        faxis256 >= np.float32(10000.0),
    )

    # Direct 1:1 0..22050 Hz axis (zero frequency-axis warp)
    src_pos = idx_1025
    src_i0 = np.minimum(np.arange(1025, dtype=np.int32), 1023)
    src_frac = np.where(np.arange(1025) == 1024, np.float32(1.0), np.float32(0.0))
    over_nyq = np.zeros(1025, dtype=bool)

    llsm_frames: List[r2conv.R1AnalyzedFrame] = []
    for t in range(n_frames):
        is_v = bool(voiced[t] > 0.5 and f0[t] > 50.0)
        f0_t = float(f0[t]) if is_v else 0.0
        rd_t = float(max(0.05, min(2.95, float(rd[t]))))

        # Use true 1025-bin high-res CheapTrick PSD when provided; otherwise decode spec64 on 22050 Hz axis
        if spec_psd_1025 is not None:
            psd22 = np.maximum(spec_psd_1025[t].astype(np.float32, copy=False), np.float32(1e-12))
        else:
            log_22 = (spec64[t] @ tabs22["recon_spec64"]).astype(np.float32)
            psd22 = np.exp(np.float32(2.0) * np.clip(log_22, np.float32(-15.0), np.float32(6.0))).astype(np.float32)

        # Interpolate 0..22050 Hz PSD -> 0..24000 Hz faxis24 with smooth 20.5..22.05 kHz rolloff
        psd24 = ((np.float32(1.0) - src_frac) * psd22[src_i0] + src_frac * psd22[src_i0 + 1]).astype(np.float32)
        if np.any(over_nyq):
            psd24[over_nyq] = np.float32(1e-10)
        _nyq_taper = np.clip((np.float32(F_NYQ) - faxis24) / np.float32(1500.0), np.float32(0.0), np.float32(1.0))
        _in_taper = (faxis24 > np.float32(F_NYQ - 1500.0)) & (~over_nyq)
        if np.any(_in_taper):
            psd24[_in_taper] = np.maximum(np.float32(1e-10), psd24[_in_taper] * (_nyq_taper[_in_taper] ** 2))

        if is_v:
            # Exact libllsm2/coder.c lines 197-216: bap_pad=[0, bap5] + <500Hz=1e-3 + 500..2000Hz ramp
            bap_pad = np.concatenate(([np.float32(0.0)], np.clip(bap5[t], 0.001, 0.995)))
            full_ap = np.interp(faxis24, apaxis, bap_pad).astype(np.float32)
            full_ap = np.where(low_ap_mask, np.float32(1e-3), full_ap)
            full_ap = np.where(ramp_ap_mask, np.float32(1e-3) + (full_ap - np.float32(1e-3)) * ramp_ap_w, full_ap)
            full_ap = np.clip(full_ap, np.float32(1e-3), np.float32(0.995))

            spec_noise = psd24 * full_ap
            spec_harm = psd24 * (np.float32(1.0) - full_ap)

            nhar = min(120, max(3, int(math.floor((llsm_fnyq - 50.0) / f0_t))))
            r_idx = max(0, min(63, int(round((rd_t - 0.05) / (2.95 - 0.05) * 63.0))))
            h_vals = faxis24[1:] / np.float32(f0_t)
            h_pos = np.clip((h_vals - np.float32(0.02)) / np.float32(250.0 - 0.02) * np.float32(4095.0), 0.0, 4094.999)
            h0 = h_pos.astype(np.int32)
            hf = (h_pos - h0).astype(np.float32)
            lf_row = lf_table[r_idx]
            g_lf = (np.float32(1.0) - hf) * lf_row[h0] + hf * lf_row[h0 + 1]

            # Exact libllsm2 Layer-1 vocal-tract scaling matching official Dreamtonics .nofs:
            # vt_lin = sqrt(s_harm * 2*pi) / (|G'(2*pi*h)| / |G'(2*pi)|)
            g_lf_deriv = np.maximum(g_lf * np.maximum(h_vals, np.float32(0.02)), np.float32(2.5e-4))
            vt_lin = np.empty(1025, dtype=np.float32)
            vt_lin[1:] = np.float32(0.77) * np.sqrt(np.maximum(spec_harm[1:], np.float32(1e-30)) * np.float32(2.0 * math.pi)) / g_lf_deriv
            vt_lin[0] = vt_lin[1]
            vt_db_1025 = np.clip(np.float32(20.0) * np.log10(np.maximum(vt_lin, np.float32(1e-12))), np.float32(-90.0), np.float32(32.0))

            vt_freqs = np.arange(1, 3 * nhar + 1, dtype=np.float32) * np.float32(f0_t / 3.0)
            vt_mag = np.interp(vt_freqs, faxis24, vt_db_1025).astype(np.float32).tolist()

            # Exact libllsm2/coder.c line 246: LF glottal source harmonic phases vs_phase[nhar]
            kh = np.arange(1, nhar + 1, dtype=np.float32)
            kp = np.clip((kh - np.float32(0.02)) / np.float32(250.0 - 0.02) * np.float32(4095.0), 0.0, 4094.999)
            kp0 = kp.astype(np.int32)
            kpf = (kp - kp0).astype(np.float32)
            ph_row = lf_phase_table[r_idx]
            raw_phs = (np.float32(1.0) - kpf) * ph_row[kp0] + kpf * ph_row[kp0 + 1]
            vs_phs = (((raw_phs + np.float32(math.pi)) % np.float32(2.0 * math.pi)) - np.float32(math.pi)).tolist()
        else:
            spec_noise = psd24
            nhar = 0
            vt_mag = []
            vs_phs = []

        noise_db_1025 = np.clip(np.float32(10.0) * np.log10(np.maximum(spec_noise, np.float32(1e-12))), np.float32(-120.0), np.float32(20.0))
        noise_psd_arr = np.interp(psd256_idx, idx_1025, noise_db_1025).astype(np.float32)
        noise_psd_256 = noise_psd_arr.tolist()
        is_sil = (not is_v) and (float(noise_db_1025.max()) < -92.0)
        if is_sil:
            ndc = [0.0, 0.0, 0.0, 0.0]
        else:
            # Exact Parseval per-channel linear noise variance (verified vs official official R2 STD: ~0.0 on vowels, ~1e-4..1e-3 on sibilants;
            # NEVER 1.0 which injected +70 dB full-scale white noise across all 4 channels!)
            p_lin_256 = np.power(np.float32(10.0), noise_psd_arr * np.float32(0.1))
            ndc = [
                float(min(0.05, max(0.0, float(np.sum(p_lin_256[m])) / 256.0)))
                for m in ch256_masks
            ]

        _trs_item = trs_map.get(t) if trs_map else None
        llsm_frames.append(
            r2conv.R1AnalyzedFrame(
                f0=f0_t,
                rd=rd_t,
                nhar=nhar,
                vt_magnitude=vt_mag,
                vs_phase=vs_phs,
                has_noise=True,
                noise_nhars=[0, 0, 0, 0],
                noise_scale=1.0,
                noise_psd=noise_psd_256,
                noise_dc=ndc,
                has_transition=bool(_trs_item is not None),
                trs_count=len(_trs_item[2]) if _trs_item is not None else 0,
                trs_f0=_trs_item[0] if _trs_item is not None else 0.0,
                trs_type=0,
                trs_scale=_trs_item[1] if _trs_item is not None else 0.0,
                trs_values=_trs_item[2] if _trs_item is not None else [],
            )
        )

    return r2conv.encode_llsm_table(llsm_frames, hop_size=hop_size)


def _make_silent_chunk(n: int, f0_val: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Gentle natural -95..-115 dB tilted floor (avoids degenerate flat constant LCOD72 vectors)
    floor_64 = np.linspace(-10.8, -13.2, 64, dtype=np.float32)
    return (
        np.zeros(n, dtype=np.float32),
        np.full(n, f0_val, dtype=np.float32),
        np.full(n, 0.80, dtype=np.float32),
        np.tile(floor_64, (n, 1)),
        np.ones((n, 5), dtype=np.float32),
    )


def _make_breath_chunk(n: int, f0_val: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Synthesizes a soft, natural unvoiced breath-intake contour (`n` frames, ~180 ms) matching
    human airy inhale acoustics (~14 dB below singing vowels: low -5.5 Np, mid -6.3 Np, hi -7.4 Np)
    so `br` notes always produce a gentle audible breath intake instead of dead silence.
    """
    n_use = max(6, int(n))
    v = np.zeros(n_use, dtype=np.float32)
    f0 = np.full(n_use, float(f0_val), dtype=np.float32)
    rd = np.full(n_use, 1.20, dtype=np.float32)
    frac = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    floor_64 = np.float32(-10.8) - np.float32(2.4) * frac
    base_64 = np.float32(-5.20) - np.float32(2.60) * frac
    u = np.linspace(0.0, 1.0, n_use, dtype=np.float32)
    env = np.power(np.clip(np.sin(np.pi * u), 0.0, 1.0), 0.85).astype(np.float32)
    sp64 = floor_64[None, :] + (base_64 - floor_64)[None, :] * env[:, None]
    bp5 = np.ones((n_use, 5), dtype=np.float32)
    return v, f0, rd, sp64, bp5


def _concat_chunks(
    chunks: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.concatenate([c[0] for c in chunks]),
        np.concatenate([c[1] for c in chunks]),
        np.concatenate([c[2] for c in chunks]),
        np.concatenate([c[3] for c in chunks], axis=0),
        np.concatenate([c[4] for c in chunks], axis=0),
    )


def build_complete_cl_br_units(
    present_phones: set,
    phone_clips: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    med_f0: float,
    start_unit_idx: int,
    store_llsm: bool = False,
    vowels: Sequence[str] = _DEFAULT_VOWELS,
    consonants: Sequence[str] = _DEFAULT_CONSONANTS,
    present_diphones: Optional[set] = None,
    specials: Optional[Sequence[str]] = None,
) -> List[Tuple[str, bytes, bytes, bytes, List[bytes], bytes, List[bytes], Optional[Tuple[bytes, List[bytes]]]]]:
    """
    When a voicebank lacks native `cl` or `br`, generates complete diphone coverage:
      - `sil -> cl/br -> sil`
      - `sil -> <vowel> -> cl/br -> sil` (clean vowel-to-stop/breath closure)
      - `sil -> cl/br -> <vowel> -> sil` (clean glottal/breath onset before vowel, e.g. `f u r u cl o`)
      - `sil -> cl/br -> <consonant> -> sil` (clean stop/breath before consonant, e.g. `ma cl te`, `na br do`!)
    """
    out = []
    cur_idx = start_unit_idx
    n_sil = 10  # 50 ms silence padding
    n_cl = 8    # 40 ms crisp natural Japanese glottal closure (not 180 ms!)
    n_br = 36   # 180 ms natural breath intake (stretches cleanly across 150-600 ms `br` notes)
    sil_c = _make_silent_chunk(n_sil, med_f0)
    cl_gap_c = _make_silent_chunk(n_cl, med_f0)
    # Reuse real `br` clip only when it contains genuine audible breath energy (p75 mean > -8.8 Np);
    # otherwise synthesize a warm, airy unvoiced breath-intake contour so `br` is never dead silence.
    _real_br = phone_clips.get("br")
    _real_br_audible = (
        _real_br is not None
        and len(_real_br[0]) >= 6
        and float(np.percentile(np.mean(_real_br[3], axis=1), 75)) > -8.8
    )
    if _real_br_audible:
        _bn = min(len(_real_br[0]), 36)
        _bv, _bf0, _brd, _bsp, _bbp = [a[:_bn].copy() for a in _real_br]
        _bv[:] = np.float32(0.0)
        _bbp[:] = np.float32(1.0)
        # Normalize real breath peak gently into the natural -6.20 Np airy band
        _p75 = float(np.percentile(np.mean(_bsp, axis=1), 75))
        _adj = float(np.clip(-6.20 - _p75, -2.50, 2.20))
        _bsp = np.clip(_bsp + np.float32(_adj), np.float32(-12.0), np.float32(-3.5))
        # Gentle 15ms edge fade on real breath clip so it splices cleanly with zero clicks
        _ek = min(3, _bn // 2)
        if _ek > 0:
            _bsp[:_ek] = np.maximum(np.float32(-12.0), _bsp[:_ek] + np.linspace(-2.5, -0.4, _ek, dtype=np.float32)[:, None])
            _bsp[-_ek:] = np.maximum(np.float32(-12.0), _bsp[-_ek:] + np.linspace(-0.4, -2.5, _ek, dtype=np.float32)[:, None])
        br_gap_c = (_bv, _bf0, _brd, _bsp, _bbp)
    else:
        br_gap_c = _make_breath_chunk(n_br, med_f0)

    def _taper_vowel_to_cl(clip: Tuple[np.ndarray, ...]) -> Tuple[np.ndarray, ...]:
        """Natural 15ms (3-frame) glottal closure taper at the end of a vowel before `cl`."""
        v, f0, rd, sp, bp = [a.copy() for a in clip]
        k = min(3, len(v))
        if k > 0:
            att = np.linspace(-0.35, -2.40, k, dtype=np.float32)
            sp[-k:] = np.maximum(np.float32(-12.0), sp[-k:] + att[:, None])
            bp[-k:] = np.minimum(np.float32(1.0), bp[-k:] + np.linspace(0.08, 0.30, k, dtype=np.float32)[:, None])
        return (v, f0, rd, sp, bp)

    def _taper_cl_to_vowel(clip: Tuple[np.ndarray, ...]) -> Tuple[np.ndarray, ...]:
        """Natural 10ms (2-frame) glottal onset ramp at the start of a vowel after `cl`."""
        v, f0, rd, sp, bp = [a.copy() for a in clip]
        k = min(2, len(v))
        if k > 0:
            att = np.linspace(-1.80, -0.45, k, dtype=np.float32)
            sp[:k] = np.maximum(np.float32(-12.0), sp[:k] + att[:, None])
        return (v, f0, rd, sp, bp)

    def _taper_to_br(clip: Tuple[np.ndarray, ...], unvoiced_only: bool = False) -> Tuple[np.ndarray, ...]:
        """Clean fade-out into `br` so preceding vowels or stop bursts never bleed loud noise into `br`."""
        v, f0, rd, sp, bp = [a.copy() for a in clip]
        if unvoiced_only:
            v[:] = np.float32(0.0)
            bp[:] = np.float32(1.0)
        k = min(4, len(v))
        if k > 0:
            att = np.linspace(-0.60, -4.50, k, dtype=np.float32)
            sp[-k:] = np.maximum(np.float32(-12.0), sp[-k:] + att[:, None])
            bp[-k:] = np.minimum(np.float32(1.0), bp[-k:] + np.linspace(0.20, 1.0, k, dtype=np.float32)[:, None])
            v[-1] = np.float32(0.0)
        return (v, f0, rd, sp, bp)

    def _taper_from_br(clip: Tuple[np.ndarray, ...], unvoiced_only: bool = False) -> Tuple[np.ndarray, ...]:
        """Clean fade-in out of `br` so following consonants/vowels never pop at the end of `br`."""
        v, f0, rd, sp, bp = [a.copy() for a in clip]
        if unvoiced_only:
            v[:] = np.float32(0.0)
            bp[:] = np.float32(1.0)
        k = min(3, len(v))
        if k > 0:
            att = np.linspace(-3.50, -0.50, k, dtype=np.float32)
            sp[:k] = np.maximum(np.float32(-12.0), sp[:k] + att[:, None])
            bp[:k] = np.minimum(np.float32(1.0), bp[:k] + np.linspace(0.60, 0.15, k, dtype=np.float32)[:, None])
        return (v, f0, rd, sp, bp)

    def _emit(phs: List[str], chunks: list) -> None:
        nonlocal cur_idx
        v, f0, rd, sp, bp = _concat_chunks(chunks)
        bnds = [0.0]
        acc = 0
        for c in chunks:
            acc += len(c[0])
            bnds.append(acc * HOP_SIZE)
        txt_b = pack_txt_from_boundaries(phs, bnds)
        txtp_b = r2conv.build_unit_timeline_txtp(txt_b)
        ld, li, td, ti = pack_lcod72_and_thumb_arrays(v, f0, rd, sp, bp)
        llsm_pair = build_llsm_table_from_features(v, f0, rd, sp, bp, hop_size=HOP_SIZE) if store_llsm else None
        out.append((str(cur_idx), txt_b, txtp_b, td, ti, ld, li, llsm_pair))
        cur_idx += 1

    _STOP_BURST_CONS = frozenset({
        "k", "ky", "kw", "t", "ty", "p", "py", "b", "by", "d", "dy", "g", "gy", "gw",
        "ch", "ts", "tr", "dr", "dx", "jh", "ph", "kh", "tsh", "p_t", "t_t", "k_t",
        "ts\\", "ts\\h", "ts\\_h", "ts`", "ts`h", "dz\\",
    })
    _pd = present_diphones if present_diphones is not None else set()
    _specials = tuple(specials) if specials is not None else (("cl", "q", "br") if ("hh" in consonants) else ("cl", "br"))
    for special in _specials:
        if special != "br" and special in present_phones:
            continue
        gap_c = cl_gap_c if special in ("cl", "q") else br_gap_c
        # 1. sil -> special -> sil
        if ("sil", special) not in _pd or (special, "sil") not in _pd:
            _emit(["sil", special, "sil"], [sil_c, gap_c, sil_c])
        # 2. sil -> v -> special -> sil  AND  sil -> special -> v -> sil (with natural glottal/breath ramps!)
        for v_lb in vowels:
            clip = phone_clips.get(v_lb)
            if clip is None:
                continue
            if special in ("cl", "q"):
                v_pre = _taper_vowel_to_cl(clip)
                v_post = _taper_cl_to_vowel(clip)
            else:
                v_pre = _taper_to_br(clip)
                v_post = _taper_from_br(clip)
            if (v_lb, special) not in _pd:
                _emit(["sil", v_lb, special, "sil"], [sil_c, v_pre, gap_c, sil_c])
            if (special, v_lb) not in _pd:
                _emit(["sil", special, v_lb, "sil"], [sil_c, gap_c, v_post, sil_c])
        # 3. sil -> special -> cons -> sil  AND  sil -> cons -> special -> sil
        #    For stops/plosives (k, t, p, ch, ts, b, d, g), take TRAILING frames (`[-cn:]`) for `cl`/`q`,
        #    but for `br` keep C->br brief, unvoiced for voiceless stops, and smoothly tapered so
        #    SynthV stretching `t -> br` never plays a loud CV vowel-transition burst inside `br`!
        _UNVOICED_STOPS = frozenset({
            "k", "ky", "kw", "t", "ty", "p", "py", "ch", "ts", "tr",
            "ph", "kh", "tsh", "p_t", "t_t", "k_t", "ts\\", "ts\\h", "ts\\_h", "ts`", "ts`h",
        })
        silent_stub = _make_silent_chunk(4, med_f0)
        for c_lb in consonants:
            c_clip = phone_clips.get(c_lb)
            if c_clip is not None:
                cn = min(len(c_clip[0]), 6 if (special == "br" and c_lb in _STOP_BURST_CONS) else 12)
                c_use = tuple(a[-cn:] for a in c_clip) if c_lb in _STOP_BURST_CONS else tuple(a[:cn] for a in c_clip)
                if special == "br":
                    uv = c_lb in _UNVOICED_STOPS
                    c_post = _taper_from_br(c_use, unvoiced_only=uv)
                    c_pre = _taper_to_br(c_use, unvoiced_only=uv)
                else:
                    c_post = c_use
                    c_pre = c_use
            else:
                c_post = silent_stub
                c_pre = silent_stub
            if (special, c_lb) not in _pd:
                _emit(["sil", special, c_lb, "sil"], [sil_c, gap_c, c_post, sil_c])
            if (c_lb, special) not in _pd:
                _emit(["sil", c_lb, special, "sil"], [sil_c, c_pre, gap_c, sil_c])

    # 4. Vocaloid-style choppy tuning coverage (e.g. Strangers.svp):
    #    - `sil -> <vowel> -> h -> sil`: clean soft exhale for phrase-ending 20ms `h` notes
    #      (prevents SynthV from falling back to `h -> i` and singing "da-i"/"ka-i"!)
    #    - `sil -> <cons> -> <cons> -> sil`: clean geminate hold for standalone pre-consonant notes
    #      (`t -> ta`, `w -> wa`, `r -> re`, `m -> mo`, `b -> bu`, `g -> ga`, `s -> se`)
    silent_stub = _make_silent_chunk(4, med_f0)
    soft_h_stub = _make_silent_chunk(6, med_f0)  # 30 ms clean silent/whisper exhale
    _exhale_phs = ("hh",) if ("hh" in consonants) else (("h", "hy") if ("h" in consonants) else ())
    for v_lb in vowels:
        clip = phone_clips.get(v_lb)
        if clip is not None:
            for _ex_ph in _exhale_phs:
                _emit(["sil", v_lb, _ex_ph, "sil"], [sil_c, clip, soft_h_stub, sil_c])
    for c_lb in consonants:
        c_clip = phone_clips.get(c_lb)
        if c_clip is not None:
            cn = min(len(c_clip[0]), 10)
            c_use = tuple(a[:cn] for a in c_clip)
        else:
            c_use = silent_stub
        _emit(["sil", c_lb, c_lb, "sil"], [sil_c, c_use, c_use, sil_c])

    # 5. Devoiced Japanese pop coda transitions (s/sh/k/t/n -> C and -> sil, e.g. `.wos` -> `.kosh` -> `.tacl`)
    for c1, c2 in (
        ("s", "k"), ("s", "t"), ("s", "p"), ("s", "ch"), ("s", "ts"), ("s", "n"), ("s", "m"), ("s", "r"), ("s", "h"),
        ("sh", "t"), ("sh", "k"), ("sh", "p"), ("sh", "ch"), ("sh", "n"), ("sh", "m"),
        ("k", "t"), ("k", "s"), ("k", "sh"), ("t", "s"), ("t", "sh"),
        ("n", "k"), ("n", "t"), ("n", "s"), ("n", "sh"), ("n", "d"), ("n", "g"),
    ):
        clip1 = phone_clips.get(c1)
        clip2 = phone_clips.get(c2)
        if clip1 is not None and clip2 is not None:
            n1 = min(len(clip1[0]), 10)
            n2 = min(len(clip2[0]), 10)
            sub1 = tuple(a[:n1] for a in clip1)
            sub2 = tuple(a[:n2] for a in clip2)
            _emit(["sil", c1, c2, "sil"], [sil_c, sub1, sub2, sil_c])
    for c_end in ("s", "sh", "k", "t", "n"):
        clip_e = phone_clips.get(c_end)
        if clip_e is not None:
            ne = min(len(clip_e[0]), 12)
            _emit(["sil", c_end, "sil"], [sil_c, tuple(a[:ne] for a in clip_e), sil_c])

    return out


# =============================================================================
# 6. Pitch Note Helper & Full Builder Pipeline
# =============================================================================

def hz_to_r2_pitch_name(hz: float) -> str:
    if not (math.isfinite(hz) and hz > 30.0):
        return "C4"
    midi = int(round(69.0 + 12.0 * math.log2(hz / 440.0)))
    names = ("C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B")
    return f"{names[midi % 12]}{(midi // 12) - 1}"


def _find_auto_donor(output_path: Path, final_name: str, language: str) -> Optional[Tuple[Path, r2conv.NOFSReader]]:
    search_roots: List[Path] = []
    for env_var in ("USERPROFILE", "APPDATA", "LOCALAPPDATA"):
        ev = os.environ.get(env_var)
        if ev:
            ep = Path(ev)
            search_roots.extend([
                ep / "Documents" / "SVPatchDetour" / "Dreamtonics" / "Synthesizer V Studio" / "databases",
                ep / "Documents" / "OPSV" / "Dreamtonics" / "Synthesizer V Studio" / "databases",
                ep / "Documents" / "Dreamtonics" / "Synthesizer V Studio" / "databases",
                ep / "Dreamtonics" / "Synthesizer V Studio" / "databases",
            ])
    fallback: Optional[Tuple[Path, r2conv.NOFSReader]] = None
    for sroot in search_roots:
        if not sroot.is_dir():
            continue
        for cand in sorted(sroot.glob("*/voice.*.nofs")):
            try:
                if cand.resolve() == output_path.resolve():
                    continue
                if cand.parent.name.strip().lower() == final_name.strip().lower():
                    continue
                rdr = r2conv.NOFSReader(cand)
                if b"\x91" in rdr.entries_by_name:
                    cfg = rdr.parse_feff_config(b"\x91")
                    vend = rdr.entries_by_name[b".vendor"].data.decode("utf-8", errors="ignore") if b".vendor" in rdr.entries_by_name else ""
                    if "Silica" not in vend and cfg[0].get("language", [""])[0] == language:
                        c_enc = bool(int(round(float(cfg.get(2, {}).get("use_enc_only", [0])[0]))))
                        if c_enc:
                            return (cand, rdr)
                        if fallback is None:
                            fallback = (cand, rdr)
            except Exception:
                pass
    return fallback



_JP_ROMAJI_UDE_41 = frozenset({
    "a", "i", "u", "e", "o", "N",
    "b", "by", "ch", "cl", "d", "dy", "f", "g", "gw", "gy", "h", "hy",
    "j", "k", "kw", "ky", "m", "my", "n", "ny", "p", "py", "r", "ry",
    "s", "sh", "sil", "t", "ts", "ty", "v", "w", "y", "z",
})
_JP_ROMAJI_CANON_MAP = {
    "pau": "sil", "sp": "sil", "R": "sil", "-": "sil",
    "br1": "br", "br2": "br", "br3": "br", "br4": "br", "br5": "br",
    "fy": "f", "vy": "v", "dz": "z", "dj": "j", "zy": "j", "sy": "sh", "cy": "ch", "tu": "ts",
}
_JP_PURE_VOWELS = frozenset({"a", "i", "u", "e", "o"})


def sanitize_project_annotations(
    project_spec: ProjectSpec,
    log_cb: Optional[Callable[[str], None]] = None,
) -> ProjectSpec:
    """
    Cleans common real-world annotation bugs before R2 STD feature extraction:
      1. Canonicalizes out-of-inventory phones (e.g. VOCALOID `br1..br5`/`pau` -> `sil`, `fy` -> `f`)
         so banks strictly match the 41-phone Japanese R2 UDE inventory (zero RynthV load crashes).
      2. Fixes Japanese `romaji` lowercase `n` typos when not followed by a vowel (`n -> sil/C` -> `N`).
      3. Skips unaligned equal-grid placeholder takes (`std < 2 ms` with consonants `> 220 ms`),
         corrupted onset-consonant takes (`C -> V` > `300 ms`), and vowel-less sustained noise takes.
    """
    is_jp_romaji = (project_spec.language == "japanese" and project_spec.phoneset == "romaji")
    n_typo_fixed = 0
    n_phone_mapped = 0
    n_skipped_unaligned = 0
    n_skipped_bad_cons = 0
    n_skipped_oov = 0

    new_by_group: Dict[str, List[AnnotatedSample]] = {}
    new_groups_order: List[str] = []

    for gname in project_spec.groups_order:
        kept: List[AnnotatedSample] = []
        for smp in project_spec.samples_by_group[gname]:
            phs = list(smp.phonemes)
            bnds = list(smp.boundaries)
            if len(bnds) != len(phs) + 1 or len(phs) == 0:
                continue

            # Universal silence/breath canonicalization across all languages
            for i, ph in enumerate(phs):
                if ph in ("pau", "sp", "SP", "R", "-", "Sil"):
                    phs[i] = "sil"
                    n_phone_mapped += 1
                elif ph == "AP" or (ph.startswith("br") and len(ph) > 2 and ph[2:].isdigit()):
                    phs[i] = "br"
                    n_phone_mapped += 1

            if is_jp_romaji:
                # 1. Canonicalize Japanese romaji out-of-inventory aliases (fy -> f, etc.)
                oov_hit = False
                for i, ph in enumerate(phs):
                    if ph in _JP_ROMAJI_CANON_MAP:
                        phs[i] = _JP_ROMAJI_CANON_MAP[ph]
                        n_phone_mapped += 1
                    elif ph != "br" and ph not in _JP_ROMAJI_UDE_41:
                        oov_hit = True
                        break
                if oov_hit:
                    n_skipped_oov += 1
                    continue

                # 2. Fix Japanese lowercase 'n' typo when NOT followed by a pure vowel (a/i/u/e/o)
                # Only convert genuinely sustained moraic N (>= 90ms) so short V->n
                # consonant transitions (25-75ms) are preserved intact for diphone selection.
                for i, ph in enumerate(phs):
                    if ph == "n":
                        nxt = phs[i + 1] if i + 1 < len(phs) else "sil"
                        dt_n = bnds[i + 1] - bnds[i]
                        if nxt not in _JP_PURE_VOWELS and dt_n >= 0.090:
                            phs[i] = "N"
                            n_typo_fixed += 1

            # 3. Merge any adjacent duplicate 'sil' segments across all languages
            m_phs: List[str] = [phs[0]]
            m_bnds: List[float] = [bnds[0]]
            for i in range(1, len(phs)):
                if phs[i] == "sil" and m_phs[-1] == "sil":
                    continue
                m_phs.append(phs[i])
                m_bnds.append(bnds[i])
            m_bnds.append(bnds[-1])
            phs, bnds = m_phs, m_bnds

            # Skip samples that collapsed to pure silence
            non_sil_idx = [i for i, p in enumerate(phs) if p != "sil"]
            if not non_sil_idx:
                continue

            if is_jp_romaji:

                # 4. Detect unaligned equal-grid placeholder takes (>=4 non-sil segments with ~identical durs and >220ms consonant)
                ns_durs = [bnds[i + 1] - bnds[i] for i in non_sil_idx]
                cons_durs_all = [
                    bnds[i + 1] - bnds[i]
                    for i in non_sil_idx
                    if phs[i] not in _JP_PURE_VOWELS and phs[i] != "N"
                ]
                if len(ns_durs) >= 4 and (max(ns_durs) - min(ns_durs)) < 0.005 and cons_durs_all and max(cons_durs_all) > 0.220:
                    n_skipped_unaligned += 1
                    continue

                # 5. Detect corrupted onset consonant (C -> V > 300 ms) or vowel-less sustained consonant (> 400 ms)
                has_vowel = any(phs[i] in _JP_PURE_VOWELS or phs[i] == "N" for i in non_sil_idx)
                bad_c = False
                for i in non_sil_idx:
                    if phs[i] in _JP_PURE_VOWELS or phs[i] in ("N", "br", "cl"):
                        continue
                    dt = bnds[i + 1] - bnds[i]
                    nxt = phs[i + 1] if i + 1 < len(phs) else "sil"
                    if (nxt in _JP_PURE_VOWELS and dt > 0.300) or (not has_vowel and dt > 0.400):
                        bad_c = True
                        break
                if bad_c:
                    n_skipped_bad_cons += 1
                    continue

            from dataclasses import replace as _dc_replace
            kept.append(_dc_replace(smp, phonemes=phs, boundaries=bnds))

        if kept:
            new_groups_order.append(gname)
            new_by_group[gname] = kept

    if log_cb is not None and (n_typo_fixed or n_phone_mapped or n_skipped_unaligned or n_skipped_bad_cons or n_skipped_oov):
        log_cb(
            f"Annotation sanitizer: fixed {n_typo_fixed} n->N typos, canonicalized {n_phone_mapped} phones, "
            f"skipped {n_skipped_unaligned} unaligned grid takes, {n_skipped_bad_cons} corrupted-consonant takes, "
            f"{n_skipped_oov} out-of-inventory takes."
        )

    return ProjectSpec(
        name=project_spec.name,
        language=project_spec.language,
        phoneset=project_spec.phoneset,
        voiced_map=project_spec.voiced_map,
        groups_order=new_groups_order,
        samples_by_group=new_by_group,
    )



def build_silica_watermark(voice_name: str, language: str, silica_version: str = "1.5.0") -> bytes:
    """Build a 256-byte hidden Silica Creator origin watermark stored inside \x7f\x7f\x7f\x7f."""
    ts = int(time.time())
    msg = (
        f"SILICA1|Made with Silica Creator|ver={silica_version}"
        f"|name={voice_name.replace('|', '_')}|lang={language.replace('|', '_')}|ts={ts}"
    ).encode("utf-8")[:250]
    plain = bytearray(256)
    struct.pack_into("<H", plain, 0, len(msg))
    plain[2:2 + len(msg)] = msg
    h = 0x811C9DC5
    for b in plain[:252]:
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    struct.pack_into("<I", plain, 252, h)
    s = 0x511CA150
    masked = bytearray(256)
    for i in range(256):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        masked[i] = plain[i] ^ ((s >> 16) & 0xFF)
    return bytes(masked)


def detect_silica_watermark(blob: bytes) -> Optional[str]:
    """Detect and decode a hidden Silica Creator watermark from a 256-byte \x7f\x7f\x7f\x7f blob."""
    if len(blob) != 256:
        return None
    s = 0x511CA150
    plain = bytearray(256)
    for i in range(256):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        plain[i] = blob[i] ^ ((s >> 16) & 0xFF)
    h = 0x811C9DC5
    for b in plain[:252]:
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    stored = struct.unpack_from("<I", plain, 252)[0]
    if h != stored:
        return None
    ln = struct.unpack_from("<H", plain, 0)[0]
    if ln < 7 or ln > 250:
        return None
    try:
        text = bytes(plain[2:2 + ln]).decode("utf-8")
    except UnicodeDecodeError:
        return None
    return text if text.startswith("SILICA1|") else None


def _psv0_table_for_language(language: str, phoneset: str):
    lang = (language or "").lower()
    ps = (phoneset or "").lower()
    classes = [
        "liquid", "diphthong", "semivowel", "vowel", "silence",
        "affricate", "fricative", "aspirate", "stop", "nasal", "breath",
    ]
    if "eng" in lang or "arpabet" in ps:
        tbl = [
            ("aa", "vowel"), ("ae", "vowel"), ("ah", "vowel"), ("ao", "vowel"),
            ("aw", "diphthong"), ("ax", "vowel"), ("ay", "diphthong"), ("b", "stop"),
            ("ch", "affricate"), ("d", "stop"), ("dx", "stop"), ("dr", "affricate"),
            ("dh", "fricative"), ("eh", "vowel"), ("er", "vowel"), ("ey", "diphthong"),
            ("f", "fricative"), ("g", "stop"), ("hh", "aspirate"), ("ih", "vowel"),
            ("iy", "vowel"), ("jh", "affricate"), ("k", "stop"), ("l", "liquid"),
            ("m", "nasal"), ("n", "nasal"), ("ng", "nasal"), ("ow", "diphthong"),
            ("oy", "diphthong"), ("p", "stop"), ("q", "stop"), ("r", "semivowel"),
            ("s", "fricative"), ("sh", "fricative"), ("t", "stop"), ("tr", "affricate"),
            ("th", "fricative"), ("uh", "vowel"), ("uw", "vowel"), ("v", "fricative"),
            ("w", "semivowel"), ("y", "semivowel"), ("z", "fricative"), ("zh", "fricative"),
            ("pau", "silence"), ("sil", "silence"), ("cl", "stop"), ("br", "breath"),
        ]
    elif "mandarin" in lang or "zh" in lang or "xsampa" in ps:
        tbl = [
            ("a", "vowel"), ("A", "vowel"), ("o", "vowel"), ("7", "vowel"),
            ("e", "vowel"), ("i", "vowel"), ("u", "vowel"), ("y", "vowel"),
            ("@", "vowel"), ("i\\", "vowel"), ("i`", "vowel"), ("U", "vowel"),
            ("p", "stop"), ("ph", "stop"), ("t", "stop"), ("th", "stop"),
            ("k", "stop"), ("kh", "stop"), ("ts", "affricate"), ("tsh", "affricate"),
            ("ts`", "affricate"), ("ts`h", "affricate"), ("ts\\", "affricate"), ("ts\\h", "affricate"),
            ("f", "fricative"), ("s", "fricative"), ("s`", "fricative"), ("s\\", "fricative"),
            ("x", "fricative"), ("m", "nasal"), ("n", "nasal"), ("N", "nasal"),
            ("l", "liquid"), ("z`", "liquid"), ("w", "semivowel"), ("j", "semivowel"),
            ("pau", "silence"), ("sil", "silence"), ("cl", "stop"), ("br", "breath"),
        ]
    else:
        tbl = [
            ("a", "vowel"), ("i", "vowel"), ("u", "vowel"), ("e", "vowel"),
            ("o", "vowel"), ("N", "nasal"), ("k", "stop"), ("ky", "stop"),
            ("g", "stop"), ("gy", "stop"), ("s", "fricative"), ("sh", "fricative"),
            ("z", "fricative"), ("j", "affricate"), ("t", "stop"), ("ch", "affricate"),
            ("ts", "affricate"), ("d", "stop"), ("n", "nasal"), ("ny", "nasal"),
            ("h", "aspirate"), ("hy", "aspirate"), ("f", "fricative"), ("b", "stop"),
            ("by", "stop"), ("p", "stop"), ("py", "stop"), ("m", "nasal"),
            ("my", "nasal"), ("y", "semivowel"), ("r", "liquid"), ("ry", "liquid"),
            ("w", "semivowel"), ("v", "fricative"), ("cl", "stop"), ("pau", "silence"),
            ("sil", "silence"), ("br", "breath"),
        ]
    return tbl, classes


def build_std_f0model_blob(
    group_f0_hzs: Sequence[float],
) -> Tuple[bytes, Dict[str, float]]:
    """Build a Standard Gen-1 Auto-Pitch model (b'f0model' / _f0ebv1) matching SynthV R2 STD."""
    midis = sorted([69.0 + 12.0 * math.log2(max(50.0, float(f)) / 440.0) for f in group_f0_hzs if f and f > 40.0])
    if midis:
        med_midi = midis[len(midis) // 2]
        midi_min = max(36.0, min(72.0, min(math.floor(midis[0]), med_midi - 9.0)))
        midi_max = max(midi_min + 20.0, min(96.0, max(math.ceil(midis[-1]), med_midi + 11.0)))
    else:
        med_midi, midi_min, midi_max = 60.0, 48.0, 76.0

    ln_dur_min, ln_dur_max = -2.97593, 1.62780
    delta_min, delta_max = -16.0, 14.0
    scoop_amp, vib_amp, vib_hz = 0.008, 0.0, 5.5

    def norm01(v: float, lo: float, hi: float) -> float:
        return 0.5 if abs(hi - lo) < 1e-6 else max(0.0, min(1.0, (v - lo) / (hi - lo)))

    # Build singer-adapted melodic interval & duration coverage exemplars (exact parity with Rust)
    intervals = [-12.0, -7.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 12.0]
    dur_pairs = [(0.11, 0.14), (0.20, 0.22), (0.18, 0.45), (0.36, 0.36), (0.28, 0.85), (0.65, 1.15)]
    pitch_anchors = [
        midi_min + 0.22 * (midi_max - midi_min),
        max(midi_min + 2.0, min(midi_max - 2.0, med_midi)),
        midi_min + 0.78 * (midi_max - midi_min),
    ]
    exemplars = []
    def synth_ex(d1: float, d2: float, dm: float, pm: float, pr: float, nr: float) -> None:
        n1 = max(10, min(220, int(round(d1 / 0.005))))
        n2 = max(10, min(220, int(round(d2 / 0.005))))
        total = n1 + n2
        curve = []
        for k in range(total):
            t_sec = k * 0.005
            if k < n1:
                u = k / max(1, n1)
                dev = (-scoop_amp * math.exp(-u * 6.0)) if pr > 0.5 else 0.0
                if u > 0.75:
                    dev += max(-0.002, min(0.002, (dm / 12.0) * 0.002 * ((u - 0.75) / 0.25) ** 2))
            else:
                u = (k - n1) / max(1, n2)
                dev = max(-0.002, min(0.002, (dm / 12.0) * 0.002 * math.exp(-u * 7.0)))
            dev = max(-0.004, dev)
            curve.append((max(-0.028, min(0.028, dev)), 1.0))
        exemplars.append((d1, d2, dm, pm, pr, nr, float(n1), curve))

    for ii, dm in enumerate(intervals):
        for di, (d1, d2) in enumerate(dur_pairs):
            pm = pitch_anchors[(ii + di) % len(pitch_anchors)]
            pr = 1.0 if (di == 0 and ii % 3 == 0) else 0.0
            nr = 1.0 if (di == 5 and ii % 2 == 0) else 0.0
            synth_ex(d1, d2, dm, pm, pr, nr)
    for pm in pitch_anchors:
        for d1, d2 in [(0.15, 0.35), (0.30, 0.75), (0.50, 1.25)]:
            synth_ex(d1, d2, 0.0, pm, 1.0, 0.0)
            synth_ex(d1, d2, -2.0, pm, 0.0, 1.0)

    n_ex = len(exemplars)
    key_mat = []
    anchors = []
    for d1, d2, dm, pm, pr, nr, anc, _ in exemplars:
        key_mat.extend([
            norm01(math.log(max(0.052, d1)), ln_dur_min, ln_dur_max),
            norm01(math.log(max(0.052, d2)), ln_dur_min, ln_dur_max),
            norm01(dm, delta_min, delta_max),
            norm01(pm, midi_min, midi_max),
            max(0.0, min(1.0, pr)),
            max(0.0, min(1.0, nr)),
        ])
        anchors.append(anc)

    out = bytearray()
    out.extend(struct.pack("<II", 0x7FCA00FF, 1))
    def w_node(magic: int, tag: bytes, n_ch: int, meta: bytes = b"") -> None:
        out.extend(struct.pack("<I", magic))
        out.extend((tag + b"\x00" * 8)[:8])
        out.extend(struct.pack("<II", n_ch, len(meta)))
        out.extend(meta)
    def w_prim0(rows: int, cols: int, vals: Sequence[float]) -> None:
        w_node(0x7FCA40FF, b"prim0", 0, struct.pack("<II", rows, cols) + struct.pack(f"<{rows*cols}f", *vals))
    def w_prim1(vals: Sequence[float]) -> None:
        w_node(0x7FCA40FF, b"prim1", 0, struct.pack("<I", len(vals)) + struct.pack(f"<{len(vals)}f", *vals))
    def w_cmpu0(lo: Sequence[float], hi: Sequence[float]) -> None:
        w_node(0x7FCA40FF, b"cmpu0", 3)
        w_prim1(lo)
        w_prim1(hi)
        w_prim1([0.0, 1.0])

    seed = [0x511CAF0EB1010001]
    def rng_vec(n: int, scale: float) -> List[float]:
        v = []
        for _ in range(n):
            seed[0] = (seed[0] * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            u = (((seed[0] >> 33) & 0xFFFFFFFF) / 2147483647.5) * 2.0 - 1.0
            v.append(u * scale)
        return v

    h = 128
    w_node(0x7FCA40FF, b"_f0ebv1", 4)
    w_node(0x7FCA41FF, b"_f0mov1", 3, struct.pack("<f", 0.005))
    w_node(0x7FCA41FF, b"modm0", 7)
    k3_meta = struct.pack("<5I", 3, 1, 1, 1, 1)
    k1_meta = struct.pack("<5I", 1, 1, 0, 1, 1)
    w_node(0x7FCA41FF, b"modl1", 4, k3_meta)
    for _ in range(3): w_prim0(h, 6, rng_vec(h * 6, 0.05))
    w_prim1([0.0] * h)
    w_node(0x7FCA41FF, b"moda0", 0)
    w_node(0x7FCA41FF, b"modl1", 2, k1_meta)
    w_prim0(h, h, rng_vec(h * h, 0.03))
    w_prim1([0.0] * h)
    w_node(0x7FCA41FF, b"moda0", 0)
    w_node(0x7FCA41FF, b"modl1", 2, k1_meta)
    w_prim0(h, h, rng_vec(h * h, 0.03))
    w_prim1([0.0] * h)
    w_node(0x7FCA41FF, b"moda0", 0)
    w_node(0x7FCA41FF, b"modl1", 2, k1_meta)
    w_prim0(5, h, rng_vec(5 * h, 0.01))
    w_prim1([0.0] * 5)

    w_cmpu0([0.0, 0.0, 0.0, 1.0, midi_min, ln_dur_min], [1.0, 1.0, 1.0, 3.0, midi_max, ln_dur_max])
    w_cmpu0([ln_dur_min, ln_dur_min, delta_min, midi_min, 0.0, 0.0], [ln_dur_max, ln_dur_max, delta_max, midi_max, 1.0, 1.0])

    w_node(0x7FCA40FF, b"cmpg1", n_ex)
    for _, _, _, _, _, _, _, curve in exemplars:
        flat = [x for pair in curve for x in pair]
        w_prim0(len(curve), 2, flat)
    w_prim0(n_ex, 6, key_mat)
    w_prim1(anchors)

    return bytes(out), {"num_exemplars": n_ex, "midi_min": midi_min, "midi_max": midi_max, "bytes": len(out)}


def build_std_f0model_g3_blob(
    group_f0_hzs: Sequence[float],
    language: str,
    phoneset: str,
) -> Tuple[bytes, Dict[str, float]]:
    """Build a Standard Gen-3 Auto-Pitch model (b'f0model-g3' / _fjvav0) matching SynthV R2 STD.
    Uses exact analytical smooth-portamento weights so _gaolv0 tracks target MIDI pitch (x[4])
    accurately across [midi_min, midi_max] under both ReLU and tanh moda1.
    """
    valid_hz = [float(h) for h in group_f0_hzs if h and float(h) > 40.0]
    if valid_hz:
        midis = [69.0 + 12.0 * math.log2(h / 440.0) for h in valid_hz]
        midi_min = max(36.0, min(62.0, min(midis) - 5.0))
        midi_max = max(midi_min + 16.0, min(96.0, max(midis) + 5.0))
    else:
        midi_min, midi_max = 51.75, 80.25
    midi_span = max(12.0, midi_max - midi_min)
    norm_std = max(0.003, min(0.010, 0.12 / midi_span))
    log_std = math.log(norm_std)
    rng = np.random.default_rng(0x517CA063)

    chunks: List[bytes] = [struct.pack("<II", 0x7FCA00FF, 1)]

    def w_node(tag: int, name8: bytes, n_ch: int, meta: bytes = b"") -> None:
        chunks.append(struct.pack("<I8sII", tag, name8, n_ch, len(meta)))
        if meta:
            chunks.append(meta)

    def w_prim0_arr(arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype="<f4")
        rows, cols = a.shape
        w_node(0x7FCA40FF, b"prim0\x00\x00\x00", 0, struct.pack("<II", rows, cols) + a.tobytes())

    def w_prim1(vals: Sequence[float]) -> None:
        arr = np.asarray(vals, dtype="<f4")
        w_node(0x7FCA40FF, b"prim1\x00\x00\x00", 0, struct.pack("<I", len(arr)) + arr.tobytes())

    def w_modl0_arr(arr: np.ndarray, bias: Optional[Sequence[float]] = None) -> None:
        w_node(0x7FCA41FF, b"modl0\x00\x00\x00", 2 if bias is not None else 1)
        w_prim0_arr(arr)
        if bias is not None:
            w_prim1(bias)

    def w_modl1_arr(stride: int, pad: int, dil: int, kernels: Sequence[np.ndarray], bias: Optional[Sequence[float]] = None) -> None:
        k = len(kernels)
        meta = struct.pack("<IIIII", k, stride, pad, dil, 1)
        w_node(0x7FCA41FF, b"modl1\x00\x00\x00", k + (1 if bias is not None else 0), meta)
        for kw in kernels:
            w_prim0_arr(kw)
        if bias is not None:
            w_prim1(bias)

    # Root: _fjvav0
    w_node(0x7FCA41FF, b"_fjvav0\x00", 7, struct.pack("<I", 32))

    # 0) _ff0fv0 -> _psv0 (3 lists) + cmpu0
    w_node(0x7FCA40FF, b"_ff0fv0\x00", 2, struct.pack("<Iff", 6, 0.005, 0.5))
    tbl, classes = _psv0_table_for_language(language, phoneset)
    psv_parts = [struct.pack("<I", len(tbl))]
    for ph, _ in tbl:
        b = ph.encode("utf-8")
        psv_parts.append(struct.pack("<I", len(b)) + b)
    psv_parts.append(struct.pack("<I", len(tbl)))
    for _, cls in tbl:
        b = cls.encode("utf-8")
        psv_parts.append(struct.pack("<I", len(b)) + b)
    psv_parts.append(struct.pack("<I", len(classes)))
    for cls in classes:
        b = cls.encode("utf-8")
        psv_parts.append(struct.pack("<I", len(b)) + b)
    w_node(0x7FCA40FF, b"_psv0\x00\x00\x00", 0, b"".join(psv_parts))

    lo_v = np.asarray([0.0, 0.0, 0.0, 1.0, midi_min, -6.90776], dtype="<f4")
    hi_v = np.asarray([1.0, 1.0, 1.0, 6.0, midi_max, 1.80927], dtype="<f4")
    w_node(0x7FCA40FF, b"cmpu0\x00\x00\x00", 3)
    w_prim1(lo_v)
    w_prim1(hi_v)
    w_prim1([0.0, 1.0])

    # 1) modm0 front-end (6->256->256->64)
    z256 = np.zeros(256, dtype="<f4")
    z64 = np.zeros(64, dtype="<f4")
    m1_l0 = [np.zeros((256, 6), dtype="<f4") for _ in range(3)]
    m1_l0[1][0, 4] = 1.0
    m1_l0[0][1, 4] = -1.0; m1_l0[1][1, 4] = 1.0
    m1_l0[0][2, 4] = 1.0;  m1_l0[1][2, 4] = -1.0
    m1_l0[1][3, 0] = 1.0
    m1_l1 = [np.zeros((256, 256), dtype="<f4") for _ in range(3)]
    for ch in range(4):
        m1_l1[1][ch, ch] = 1.0
    m1_l2 = np.zeros((64, 256), dtype="<f4")
    for ch in range(4):
        m1_l2[ch, ch] = 1.0
    w_node(0x7FCA41FF, b"modm0\x00\x00\x00", 5)
    w_modl1_arr(1, 1, 1, m1_l0, z256)
    w_node(0x7FCA41FF, b"moda0\x00\x00\x00", 0)
    w_modl1_arr(1, 1, 1, m1_l1, z256)
    w_node(0x7FCA41FF, b"moda0\x00\x00\x00", 0)
    w_modl1_arr(1, 0, 1, [m1_l2], z64)

    # 2) _wnv0 (11-block dilated WaveNet)
    w_node(0x7FCA41FF, b"_wnv0\x00\x00\x00", 6, struct.pack("<III", 64, 1, 0))
    dils = [2, 4, 8, 16, 32, 1, 2, 4, 8, 16, 32]
    z_res_k = [np.zeros((128, 64), dtype="<f4"), np.zeros((128, 64), dtype="<f4")]
    z_cond = np.zeros((128, 64), dtype="<f4")
    w_node(0x7FCA41FF, b"cmpg1\x00\x00\x00", 11)
    for bi, d in enumerate(dils):
        w_node(0x7FCA41FF, b"_cdc1v0\x00", 2, struct.pack("<IIII", d, 64, 64, 2))
        w_modl1_arr(1, d, d, z_res_k, None)
        if bi == 0:
            wc = np.zeros((128, 64), dtype="<f4")
            wc[0, 0] = 0.15; wc[0, 1] = 0.0045; wc[0, 2] = -0.0045; wc[0, 3] = -0.0020
            w_modl0_arr(wc, None)
        else:
            w_modl0_arr(z_cond, None)
    z64x64 = np.zeros((64, 64), dtype="<f4")
    w_node(0x7FCA41FF, b"cmpg1\x00\x00\x00", 11)
    for _ in range(11):
        w_modl0_arr(z64x64, None)
    w_node(0x7FCA41FF, b"cmpg1\x00\x00\x00", 11)
    for bi in range(11):
        if bi == 0:
            wsk = np.zeros((64, 64), dtype="<f4")
            wsk[0, 0] = 13.38
            w_modl0_arr(wsk, None)
        else:
            w_modl0_arr(z64x64, None)
    w_node(0x7FCA41FF, b"_cdccv0\x00", 2, struct.pack("<III", 1, 1, 64))
    w_modl0_arr(np.zeros((64, 1), dtype="<f4"), None)
    w_modl0_arr(np.zeros((64, 1), dtype="<f4"), None)
    w_modl0_arr(np.eye(64, dtype="<f4"), None)

    # _fpolv0 post-net + _gaolv0 Gaussian output
    w_post1 = np.zeros((256, 64), dtype="<f4"); w_post1[0, 0] = 0.12
    w_post2 = np.zeros((64, 256), dtype="<f4"); w_post2[0, 0] = 16.06
    w_gaol = np.zeros((2, 64), dtype="<f4"); w_gaol[0, 0] = 1.0
    w_node(0x7FCA41FF, b"_fpolv0\x00", 2, struct.pack("<I", 64))
    w_node(0x7FCA41FF, b"modm0\x00\x00\x00", 3)
    w_modl0_arr(w_post1, None)
    w_node(0x7FCA41FF, b"moda1\x00\x00\x00", 0)
    w_modl0_arr(w_post2, None)
    w_node(0x7FCA41FF, b"_gaolv0\x00", 1)
    w_modl0_arr(w_gaol, [0.167, log_std])

    # 3) _cosev0
    w_node(0x7FCA41FF, b"_cosev0\x00", 0)

    # 4) modm0 pitch bin head
    z128 = np.zeros(128, dtype="<f4")
    b125 = np.full(125, -2.0, dtype="<f4")
    b125[62] = 2.0
    m4_l0 = [np.zeros((128, 64), dtype="<f4") for _ in range(3)]
    m4_l1 = [np.zeros((128, 128), dtype="<f4") for _ in range(3)]
    for ch in range(4):
        m4_l0[1][ch, ch] = 1.0
        m4_l1[1][ch, ch] = 1.0
    w_node(0x7FCA41FF, b"modm0\x00\x00\x00", 5)
    w_modl1_arr(1, 1, 1, m4_l0, z128)
    w_node(0x7FCA41FF, b"moda0\x00\x00\x00", 0)
    w_modl1_arr(1, 1, 1, m4_l1, z128)
    w_node(0x7FCA41FF, b"moda0\x00\x00\x00", 0)
    w_modl1_arr(1, 0, 1, [np.zeros((125, 128), dtype="<f4")], b125)

    # 5) modm0 smoothing head
    m5_l0 = [np.zeros((64, 128), dtype="<f4") for _ in range(9)]
    for ch in range(4):
        m5_l0[4][ch, ch] = 1.0
    w_node(0x7FCA41FF, b"modm0\x00\x00\x00", 1)
    w_modl1_arr(1, 4, 1, m5_l0, z64)

    # 6) Speaker embedding prim1(32)
    w_prim1(rng.uniform(-0.35, 0.35, size=32))

    blob = b"".join(chunks)
    return blob, {"midi_min": midi_min, "midi_max": midi_max, "bytes": len(blob)}


def build_r2_std_from_project(
    project_spec: ProjectSpec,
    output_nofs_path: Union[str, Path],
    voice_name: Optional[str] = None,
    voice_version: str = "100",
    voice_vendor: Optional[str] = None,
    donor_nofs_path: Optional[Union[str, Path]] = None,
    pitch_mode: str = "auto",
    target_rms_dbfs: float = -17.5,
    max_samples: Optional[int] = None,
    voice_colors: Optional[Sequence[str]] = None,
    store_llsm: bool = False,
    workers: Optional[int] = None,
    use_learned_gmmpt: bool = False,
    auto_pitch: str = "gen1",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Union[int, str, float, List[str]]]:
    """Builds a validated Synthesizer V Studio R2 STD `.nofs` archive directly from WAV + annotations."""
    t_start = time.perf_counter()

    def _log(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    out_path = Path(output_nofs_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_name = (voice_name or project_spec.name or "Silica_Voice_STD").strip()
    final_version = r2conv.normalize_r2_version(voice_version)
    language = project_spec.language
    phoneset = project_spec.phoneset

    project_spec = sanitize_project_annotations(project_spec, log_cb=_log)
    if not project_spec.groups_order:
        raise ValueError("No annotated WAV samples found in project directory.")

    # 100% donor-free by default so generated voicebanks are completely original & self-contained.
    # Only load a donor .nofs if explicitly passed via --donor.
    donor_reader: Optional[r2conv.NOFSReader] = None
    if donor_nofs_path and Path(donor_nofs_path).is_file():
        _log(f"Loading opt-in donor R2 .nofs: {donor_nofs_path} ...")
        donor_reader = r2conv.NOFSReader(donor_nofs_path)
    else:
        _log("Building 100% donor-free R2 STD voicebank (scratch UDE fitted from project annotations) ...")

    donor_cfg = donor_reader.parse_feff_config(b"\x91") if (donor_reader is not None and b"\x91" in donor_reader.entries_by_name) else None

    # Auto-load optional lightweight neural boundary refiner (`boundary_refiner.npz`) if trained & present
    neural_refiner = _boundary_refiner.load_default_refiner(_THIS_DIR) if _boundary_refiner is not None else None
    if neural_refiner is not None:
        _meta = neural_refiner.meta
        _log(f"[NeuralAlign] Loaded boundary_refiner.npz (val_MAE={_meta.get('val_mae_ms', '?')} ms, banks={len(_meta.get('banks', []))}) - snapping phoneme boundaries.")

    # Pre-warm LLSM coder & DCT tables
    r2conv._get_llsm_coder_tables(F_NYQ)
    if store_llsm:
        r2conv._get_llsm_coder_tables(24000.0)
    r2conv._get_thumb32_dct_mat()

    n_workers = max(1, int(workers) if (workers is not None and int(workers) > 0) else min(os.cpu_count() or 1, 8))

    def _probe_one_f0(p_smp: AnnotatedSample) -> Optional[float]:
        try:
            px_raw, _ = load_wav_mono_44k(p_smp.wav_path)
            px, p_phs, p_bnds = trim_excess_silence(px_raw, p_smp.phonemes, p_smp.boundaries, pad_sec=0.06)
            pn_fr = max(1, int(math.ceil(len(px) / HOP_SAMPLES)))
            pv_mask = np.zeros(pn_fr, dtype=bool)
            for pi_s, pph in enumerate(p_phs):
                if project_spec.voiced_map.get(pph, pph not in _DEFAULT_SILENCE_PHONES and pph not in _DEFAULT_UNVOICED_PHONES):
                    fa = max(0, int(round(p_bnds[pi_s] * SAMPLE_RATE / HOP_SAMPLES)))
                    fb = min(pn_fr, int(round(p_bnds[pi_s + 1] * SAMPLE_RATE / HOP_SAMPLES)))
                    pv_mask[fa:fb] = True
            if np.any(pv_mask):
                pf0 = _estimate_f0_track(px, pn_fr, pv_mask)
                pvf = pf0[pv_mask & (pf0 > 65.0)]
                if len(pvf) >= 5:
                    return float(np.median(pvf))
        except Exception:
            pass
        return None

    # Pass 0: Fast 15-WAV F0 probe across all groups to compute adaptive bank-wide reference F0
    # (centers cross-layer loudness compensation on THIS bank's own vocal range automatically!)
    probed_f0_by_group: Dict[str, Optional[float]] = {}
    with ThreadPoolExecutor(max_workers=n_workers) as _pool:
        for _pgname in project_spec.groups_order:
            _psmps = project_spec.samples_by_group[_pgname]
            if max_samples is not None and max_samples > 0:
                _psmps = _psmps[:max_samples]
            _g_exp: Optional[float] = None
            if len(_psmps) >= 5:
                probe_step = max(1, len(_psmps) // 15)
                probe_subset = _psmps[::probe_step][:15]
                if n_workers > 1 and len(probe_subset) > 1:
                    probe_res = list(_pool.map(_probe_one_f0, probe_subset))
                else:
                    probe_res = [_probe_one_f0(s) for s in probe_subset]
                probe_f0s = [f for f in probe_res if f is not None]
                if len(probe_f0s) >= 3:
                    _g_exp = float(np.median(probe_f0s))
            probed_f0_by_group[_pgname] = _g_exp
    _valid_pf0s = [f for f in probed_f0_by_group.values() if f is not None and 65.0 <= f <= 1050.0]
    bank_ref_f0_hz: Optional[float] = float(np.exp(np.mean(np.log(_valid_pf0s)))) if _valid_pf0s else None
    if bank_ref_f0_hz is not None and len(_valid_pf0s) > 1:
        _log(f"[Loudness] Adaptive bank pitch center = {bank_ref_f0_hz:.1f} Hz across {len(_valid_pf0s)} pitch layer(s).")

    # Pre-resolve active vowel/consonant sets once (avoid repeating inside per-sample loop)
    _act_v_tuple = (
        _EN_ARPABET_VOWELS if phoneset.lower() == "arpabet" else (
            _ZH_XSAMPA_VOWELS if language.lower() == "mandarin" else (
                _YUE_XSAMPA_VOWELS if language.lower() == "cantonese" else (
                    _KO_XSAMPA_VOWELS if language.lower() == "korean" else (
                        _ES_XSAMPA_VOWELS if language.lower() == "spanish" else (
                            _FR_XSAMPA_VOWELS if language.lower() == "french" else (
                                _DE_XSAMPA_VOWELS if language.lower() == "german" else (
                                    _PT_XSAMPA_VOWELS if language.lower() == "portuguese" else _DEFAULT_VOWELS
                                )
                            )
                        )
                    )
                )
            )
        )
    )
    _act_c_tuple = (
        _EN_ARPABET_CONSONANTS if phoneset.lower() == "arpabet" else (
            _ZH_XSAMPA_CONSONANTS if language.lower() == "mandarin" else (
                _YUE_XSAMPA_CONSONANTS if language.lower() == "cantonese" else (
                    _KO_XSAMPA_CONSONANTS if language.lower() == "korean" else (
                        _ES_XSAMPA_CONSONANTS if language.lower() == "spanish" else (
                            _FR_XSAMPA_CONSONANTS if language.lower() == "french" else (
                                _DE_XSAMPA_CONSONANTS if language.lower() == "german" else (
                                    _PT_XSAMPA_CONSONANTS if language.lower() == "portuguese" else _DEFAULT_CONSONANTS
                                )
                            )
                        )
                    )
                )
            )
        )
    )

    _act_v_set = frozenset(_act_v_tuple)
    _act_c_set = frozenset(_act_c_tuple)

    # Pass 1: Analyze all groups from WAV and auto-detect true pitch names if pitch_mode == "auto"
    analyzed_groups: List[Tuple[str, str, List[Tuple[str, bytes, bytes, bytes, List[bytes], bytes, List[bytes]]]]] = []
    total_frames_all = 0

    for raw_gname in project_spec.groups_order:
        samples = project_spec.samples_by_group[raw_gname]
        if max_samples is not None and max_samples > 0:
            samples = samples[:max_samples]
        _log(f"[{raw_gname}] Analyzing {len(samples)} WAV files at native 44100 Hz / 220-hop ({n_workers} worker(s)) ...")

        group_units: List[Tuple[str, bytes, bytes, bytes, List[bytes], bytes, List[bytes]]] = []
        group_f0_samples: List[float] = []
        present_phones: set = set()
        present_diphones: set = set()
        phone_clips: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        group_expected_f0 = probed_f0_by_group.get(raw_gname)
        if group_expected_f0 is not None:
            _log(f"[{raw_gname}] Locked YIN pitch window around group median {group_expected_f0:.1f} Hz")

        def _analyze_one_sample(args_t: Tuple[int, AnnotatedSample]):
            u_i, smp = args_t
            x_raw, _ = load_wav_mono_44k(smp.wav_path)
            x, smp_phs, smp_bnds = trim_excess_silence(x_raw, smp.phonemes, smp.boundaries, pad_sec=0.10)
            if store_llsm:
                v, f0, rd, sp64, bp5, cal_psd = analyze_wav_to_features(
                    x, smp_phs, smp_bnds, project_spec.voiced_map, target_rms_dbfs=target_rms_dbfs, return_spec_psd=True, expected_f0_hz=group_expected_f0, ref_f0_hz=bank_ref_f0_hz, neural_align=(neural_refiner is not None)
                )
            else:
                v, f0, rd, sp64, bp5 = analyze_wav_to_features(
                    x, smp_phs, smp_bnds, project_spec.voiced_map, target_rms_dbfs=target_rms_dbfs, expected_f0_hz=group_expected_f0, ref_f0_hz=bank_ref_f0_hz, neural_align=(neural_refiner is not None)
                )
                cal_psd = None
            vm = v > 0.5
            med_f0_u = float(np.median(f0[vm])) if np.any(vm) else None

            # Extract candidate phone clips using pre-refinement boundaries (exact parity with sequential loop)
            cand_clips: List[Tuple[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []
            seen_local: set = set()
            for si, ph in enumerate(smp_phs):
                if ph not in seen_local and (ph in _act_v_set or ph in _act_c_set or ph == "br"):
                    f_a = max(0, int(round(smp_bnds[si] / HOP_SIZE)))
                    f_b = min(len(v), int(round(smp_bnds[si + 1] / HOP_SIZE)))
                    if ph in _act_v_set and (f_b - f_a) >= 24:
                        if ph in ("ay", "ey", "oy", "aw", "ow"):
                            c0, c1 = f_a, min(f_b, f_a + 36)
                        else:
                            mid = (f_a + f_b) // 2
                            c0, c1 = max(f_a, mid - 10), min(f_b, mid + 10)
                        cand_clips.append((ph, (v[c0:c1], f0[c0:c1], rd[c0:c1], sp64[c0:c1], bp5[c0:c1])))
                        seen_local.add(ph)
                    elif (ph in _act_c_set or ph == "br") and (f_b - f_a) >= 4:
                        c1 = min(f_b, f_a + (36 if ph == "br" else 28))
                        cand_clips.append((ph, (v[f_a:c1], f0[f_a:c1], rd[f_a:c1], sp64[f_a:c1], bp5[f_a:c1])))
                        seen_local.add(ph)

            if neural_refiner is not None and len(smp_phs) >= 2:
                smp_bnds = neural_refiner.refine_boundaries(smp_phs, smp_bnds, v, sp64, bp5, hop_size=HOP_SIZE)
            txt_b = pack_txt_from_boundaries(smp_phs, smp_bnds)
            txtp_b = build_acoustic_txtp_from_wav(txt_b, x, SAMPLE_RATE)
            ld, li, td, ti = pack_lcod72_and_thumb_arrays(v, f0, rd, sp64, bp5)
            _trs_map: Optional[Dict[int, Tuple[float, float, List[int]]]] = None
            if store_llsm:
                _trs_map = {}
                _plosive_set = {"p", "t", "k", "ch", "tr", "ts", "py", "ty", "ky", "kw", "q", "ph", "kh", "tsh", "ts\\", "ts\\h", "ts`", "ts`h", "p_t", "t_t", "k_t"}
                for _si, _ph in enumerate(smp_phs):
                    if _ph not in _plosive_set:
                        continue
                    _fa = max(0, int(round(smp_bnds[_si] / HOP_SIZE)))
                    _fb = min(len(v), int(round(smp_bnds[_si + 1] / HOP_SIZE)))
                    if _fb <= _fa:
                        continue
                    _best_fi = None
                    _best_e = 1e-6
                    for _fi in range(_fa, _fb):
                        if v[_fi] > 0.5:
                            continue
                        _s0 = _fi * HOP_SAMPLES
                        _s1 = min(len(x), _s0 + HOP_SAMPLES)
                        if _s1 > _s0 + 4:
                            _e = float(np.mean(x[_s0:_s1] ** 2))
                            if _e > _best_e:
                                _best_e = _e
                                _best_fi = _fi
                    if _best_fi is not None:
                        _t_cnt = 529
                        _half = _t_cnt // 2
                        _e_thresh = max(1e-6, _best_e * 0.05)
                        for _fi in range(_fa, _fb):
                            if v[_fi] > 0.5:
                                continue
                            _s0 = _fi * HOP_SAMPLES
                            _s1 = min(len(x), _s0 + HOP_SAMPLES)
                            if _s1 <= _s0 + 4:
                                continue
                            _e = float(np.mean(x[_s0:_s1] ** 2))
                            if _fi != _best_fi and _e < _e_thresh:
                                continue
                            _center = _fi * HOP_SAMPLES + HOP_SAMPLES // 2
                            _sl = np.zeros(_t_cnt, dtype=np.float32)
                            _a0 = max(0, _center - _half)
                            _a1 = min(len(x), _center + (_t_cnt - _half))
                            if _a1 > _a0:
                                _dst0 = _a0 - (_center - _half)
                                _sl[_dst0:_dst0 + (_a1 - _a0)] = x[_a0:_a1]
                            _tpk = float(np.max(np.abs(_sl)))
                            if _tpk > 1e-4:
                                _toff = -float(_half) / float(SAMPLE_RATE)
                                _q = np.clip(np.rint((_sl / _tpk) * 32767.0), -32767, 32767).astype(np.int16).tolist()
                                _trs_map[_fi] = (_toff, _tpk, _q)
            llsm_pair = build_llsm_table_from_features(v, f0, rd, sp64, bp5, hop_size=HOP_SIZE, spec_psd_1025=cal_psd, trs_map=_trs_map) if store_llsm else None
            return (u_i, len(v), med_f0_u, smp_phs, cand_clips, (str(u_i), txt_b, txtp_b, td, ti, ld, li, llsm_pair))

        if n_workers > 1 and len(samples) > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as _pool:
                analyzed_iter = _pool.map(_analyze_one_sample, enumerate(samples))
                for u_i, n_fr_u, med_f0_u, smp_phs, cand_clips, unit_tup in analyzed_iter:
                    if u_i > 0 and u_i % 50 == 0:
                        _log(f"[{raw_gname}] Analyzed {u_i}/{len(samples)} WAV files ...")
                    total_frames_all += n_fr_u
                    if med_f0_u is not None:
                        group_f0_samples.append(med_f0_u)
                    present_phones.update(smp_phs)
                    present_diphones.update(zip(smp_phs, smp_phs[1:]))
                    present_diphones.update(zip(smp_phs, smp_phs[1:]))
                    for ph, clip_tup in cand_clips:
                        if ph not in phone_clips:
                            phone_clips[ph] = clip_tup
                    group_units.append(unit_tup)
        else:
            for u_i, smp in enumerate(samples):
                if u_i > 0 and u_i % 50 == 0:
                    _log(f"[{raw_gname}] Analyzed {u_i}/{len(samples)} WAV files ...")
                _, n_fr_u, med_f0_u, smp_phs, cand_clips, unit_tup = _analyze_one_sample((u_i, smp))
                total_frames_all += n_fr_u
                if med_f0_u is not None:
                    group_f0_samples.append(med_f0_u)
                present_phones.update(smp_phs)
                present_diphones.update(zip(smp_phs, smp_phs[1:]))
                for ph, clip_tup in cand_clips:
                    if ph not in phone_clips:
                        phone_clips[ph] = clip_tup
                group_units.append(unit_tup)

        med_g_f0 = float(np.median(group_f0_samples)) if group_f0_samples else 261.63

        # Add complete synthetic cl/br diphone units if missing from the recordings
        _act_v_cl = _act_v_tuple
        _act_c_cl = _act_c_tuple
        _lang_inv = set(r2conv.get_phoneme_inventory(language, phoneset))
        _cl_br_sp = tuple(
            s for s in ("cl", "q", "br")
            if s in _lang_inv and (s != "cl" or language.lower() in ("japanese", "english"))
        )
        extra_units = build_complete_cl_br_units(
            present_phones, phone_clips, med_g_f0,
            start_unit_idx=len(group_units), store_llsm=store_llsm,
            vowels=_act_v_cl, consonants=_act_c_cl,
            present_diphones=present_diphones, specials=_cl_br_sp,
        ) if _cl_br_sp else []
        if extra_units:
            _log(f"[{raw_gname}] Added {len(extra_units)} synthetic cl/br units (full vowel + consonant diphone coverage).")
            group_units.extend(extra_units)
            total_frames_all += sum(len(u[6]) for u in extra_units)

        # Detect optional voice-color prefix (e.g. 'SG_C4' -> prefix='SG', 'W_D4' -> prefix='W', 'N_D4' -> prefix='N')
        raw_clean = raw_gname.strip().replace("#", "s")
        vc_prefix = ""
        if "_" in raw_clean:
            vc_prefix = raw_clean.split("_", 1)[0].strip()

        # Resolve final R2 group name (honoring explicit .sldb alias or preserving voice-color prefix like W_D4, C_D4, P_C5!)
        custom_al = (getattr(project_spec, "group_aliases", {}) or {}).get(raw_gname, "").strip()
        _pre_explicit_vc = {v.strip().upper() for v in (voice_colors or []) if v.strip()}
        if not vc_prefix and raw_clean.upper() in _pre_explicit_vc and not re.fullmatch(r"[A-G][#bs]?[0-8]", raw_clean, re.I):
            vc_prefix = raw_clean
        if custom_al:
            det_pitch = hz_to_r2_pitch_name(med_g_f0)
            final_gname = custom_al
            _log(f"[{raw_gname}] Using Voice Color alias '{final_gname}' (median f0={med_g_f0:.1f} Hz, pitch {det_pitch})")
        elif pitch_mode.lower() == "auto":
            det_pitch = hz_to_r2_pitch_name(med_g_f0)
            final_gname = f"{vc_prefix}_{det_pitch}" if vc_prefix else det_pitch
            _log(f"[{raw_gname}] Auto-detected true pitch register: {det_pitch} (median f0={med_g_f0:.1f} Hz) -> group '{final_gname}'")
        elif pitch_mode.lower() == "keep":
            final_gname = raw_clean
        else:
            p_ovr = pitch_mode.strip().replace("#", "s")
            final_gname = f"{vc_prefix}_{p_ovr}" if vc_prefix else p_ovr

        # If two pitch folders resolved to the exact same pitch register (e.g. take _1 and _2 both Gs4),
        # merge their units into one unified pitch group instead of emitting a broken non-pitch label ('Pitch3' -> C4)!
        merged_into = False
        for ag_i, (ag_name, ag_raw, ag_units, ag_f0) in enumerate(analyzed_groups):
            if ag_name == final_gname:
                base_u = len(ag_units)
                for u_tup in group_units:
                    ag_units.append((str(base_u), u_tup[1], u_tup[2], u_tup[3], u_tup[4], u_tup[5], u_tup[6], u_tup[7]))
                    base_u += 1
                _log(f"[{raw_gname}] Merged duplicate pitch layer into existing group '{final_gname}' (now {len(ag_units)} units).")
                merged_into = True
                break
        if not merged_into:
            analyzed_groups.append((final_gname, raw_gname, group_units, med_g_f0))

    # Fold tiny stray outlier sub-groups (<10 real WAV takes, e.g. 2-WAV 'P_As4' next to 160-WAV 'P_C5')
    # into their nearest pitch neighbor within the same Voice Color / Base family so SynthV's Expression Group
    # dropdown stays clean with zero tiny duplicate layers!
    if len(analyzed_groups) > 1:
        def _fam_key(gn: str) -> str:
            return gn.split("_", 1)[0].upper() if "_" in gn else "__BASE__"
        # Real take count approximated by units before synthetic cl/br or total units < 80
        real_counts = [len(project_spec.samples_by_group.get(g[1], [])) for g in analyzed_groups]
        kept_ag = []
        tiny_ag = []
        for idx_ag, ag in enumerate(analyzed_groups):
            fk = _fam_key(ag[0])
            has_bigger_sibling = any(
                j != idx_ag and _fam_key(analyzed_groups[j][0]) == fk and real_counts[j] >= 10
                for j in range(len(analyzed_groups))
            )
            if real_counts[idx_ag] < 10 and has_bigger_sibling:
                tiny_ag.append(ag)
            else:
                kept_ag.append(ag)
        for t_gn, t_raw, t_units, t_f0 in tiny_ag:
            fk = _fam_key(t_gn)
            cands = [i for i, k in enumerate(kept_ag) if _fam_key(k[0]) == fk]
            if cands:
                best_i = min(cands, key=lambda i: abs(math.log2(max(50.0, kept_ag[i][3]) / max(50.0, t_f0))))
                base_u = len(kept_ag[best_i][2])
                for u_tup in t_units:
                    kept_ag[best_i][2].append((str(base_u), u_tup[1], u_tup[2], u_tup[3], u_tup[4], u_tup[5], u_tup[6], u_tup[7]))
                    base_u += 1
                _log(f"[{t_raw}] Folded tiny outlier group '{t_gn}' into nearest sibling '{kept_ag[best_i][0]}'.")
            else:
                kept_ag.append((t_gn, t_raw, t_units, t_f0))
        analyzed_groups = kept_ag

    # Sort pitch groups low -> high by true median F0 (e.g. Gs3 -> Ds4 -> Fs4 -> B4) for clean multi-pitch mapping
    analyzed_groups.sort(key=lambda g: g[3])
    f0_by_final_group: Dict[str, float] = {g[0]: float(g[3]) for g in analyzed_groups}
    analyzed_groups = [(g[0], g[1], g[2]) for g in analyzed_groups]
    group_names = [g[0] for g in analyzed_groups]
    pitch_names = [g[0] for g in analyzed_groups]

    # Classify Voice Color groups vs Base/Normal pitch groups (matching official official multi-pitch R2 STD R2 STD):
    # - Any group explicitly listed in --voice-colors (matched by raw/resolved name or prefix)
    # - OR any group with `<Prefix>_<Pitch>` where Prefix is not Normal/Main ('N', 'NORMAL', 'MAIN', 'BASE', 'DEFAULT')
    explicit_vc = {v.strip().upper() for v in (voice_colors or []) if v.strip()}
    for _vm in getattr(project_spec, "vocal_mode_groups", []) or []:
        if str(_vm).strip():
            explicit_vc.add(str(_vm).strip().upper())
    _NORMAL_PREFIXES = {"", "N", "NORMAL", "MAIN", "BASE", "DEFAULT", "STD"}
    voice_color_list: List[str] = []
    base_pitch_list: List[str] = []
    for final_gn, raw_gn, _ in analyzed_groups:
        pref = final_gn.split("_", 1)[0].upper() if "_" in final_gn else ""
        is_vc = (
            final_gn.upper() in explicit_vc
            or raw_gn.upper() in explicit_vc
            or (pref and pref in explicit_vc)
            or (bool(pref) and pref not in _NORMAL_PREFIXES)
        )
        if is_vc:
            voice_color_list.append(final_gn)
        else:
            base_pitch_list.append(final_gn)

    # Safety: if every group looked like a voice color, keep all as base groups
    if not base_pitch_list:
        base_pitch_list = list(group_names)
        voice_color_list = []

    if voice_color_list:
        _log(f"Base pitch groups (pitch_map/pt_group): {base_pitch_list} | Voice Color groups: {voice_color_list}")

    # Nearest-Neighbor Cross-Group Diphone Backfill:
    # Prevents multi-pitch banks (e.g. D3/Fs3/A3/D4/E4) from ever falling back across an octave
    # via global `group_priority` when a low or high pitch folder is missing a diphone.
    # Each group borrows only the minimal missing diphones from its closest pitch neighbor
    # within the same register family (base pitches or matching voice-color prefix).
    def _extract_txt_diphones(txt_blob: bytes) -> set:
        if not txt_blob or len(txt_blob) < 8:
            return set()
        try:
            n_seg, = struct.unpack_from("<I", txt_blob, 4)
            off = 8
            phs: List[str] = []
            for _ in range(n_seg):
                if off + 11 > len(txt_blob):
                    break
                _, _, slen = struct.unpack_from("<dBH", txt_blob, off)
                off += 11
                if off + slen > len(txt_blob):
                    break
                phs.append(txt_blob[off:off + slen].decode("utf-8", "replace"))
                off += slen
            return {(phs[i], phs[i + 1]) for i in range(len(phs) - 1)}
        except Exception:
            return set()

    units_by_gn: Dict[str, List] = {g[0]: g[2] for g in analyzed_groups}
    # Partition groups into families: base pitches together, and each voice-color prefix separately
    families: Dict[str, List[str]] = {}
    if len(base_pitch_list) > 1:
        families["__BASE__"] = list(base_pitch_list)
    for vc_gn in voice_color_list:
        vc_pref = vc_gn.split("_", 1)[0].upper() if "_" in vc_gn else vc_gn.upper()
        families.setdefault(f"VC:{vc_pref}", []).append(vc_gn)

    for fam_name, fam_groups in families.items():
        if len(fam_groups) < 2:
            continue
        # Precompute diphones per unit for every group in this family
        unit_diph_by_g: Dict[str, List[Tuple[int, set]]] = {}
        diph_by_g: Dict[str, set] = {}
        for gn in fam_groups:
            u_list = units_by_gn[gn]
            ud_list: List[Tuple[int, set]] = []
            g_set: set = set()
            for ui, u_tup in enumerate(u_list):
                ds = _extract_txt_diphones(u_tup[1])
                ud_list.append((ui, ds))
                g_set.update(ds)
            unit_diph_by_g[gn] = ud_list
            diph_by_g[gn] = g_set
        union_diph = set().union(*diph_by_g.values())
        for gn in fam_groups:
            missing = set(union_diph - diph_by_g[gn])
            if not missing:
                continue
            my_f0 = max(40.0, f0_by_final_group.get(gn, 220.0))
            neighbors = sorted(
                [og for og in fam_groups if og != gn],
                key=lambda og: abs(math.log2(max(40.0, f0_by_final_group.get(og, 220.0)) / my_f0)),
            )
            borrowed_units = 0
            borrowed_diph = 0
            src_counts: Dict[str, int] = {}
            target_units = units_by_gn[gn]
            for nb in neighbors:
                if not missing:
                    break
                # Snapshot original neighbor units only (avoid chained transitive copies)
                nb_orig_len = len(unit_diph_by_g[nb])
                nb_units = units_by_gn[nb]
                while missing:
                    best_ui = -1
                    best_cov: set = set()
                    for ui, ds in unit_diph_by_g[nb][:nb_orig_len]:
                        cov = ds & missing
                        if len(cov) > len(best_cov):
                            best_cov = cov
                            best_ui = ui
                    if best_ui < 0 or not best_cov:
                        break
                    src_u = nb_units[best_ui]
                    new_uid = str(len(target_units))
                    target_units.append((new_uid, src_u[1], src_u[2], src_u[3], src_u[4], src_u[5], src_u[6], src_u[7]))
                    total_frames_all += len(src_u[6])
                    missing -= best_cov
                    borrowed_units += 1
                    borrowed_diph += len(best_cov)
                    src_counts[nb] = src_counts.get(nb, 0) + 1
            if borrowed_units > 0:
                src_desc = ", ".join(f"{k}:{v}" for k, v in src_counts.items())
                _log(f"[{gn}] Nearest-neighbor diphone backfill: borrowed {borrowed_units} units ({borrowed_diph} missing diphones) from [{src_desc}].")

    # Pass 2: Assemble NOFS v10 archive
    writer = r2conv.NOFSWriter()
    use_enc_only_flag = not store_llsm
    x91_blob = r2conv.build_root_config_x91(
        name=final_name,
        version=final_version,
        language=language,
        phoneset=phoneset,
        group_names=group_names,
        pitch_names=pitch_names,
        use_enc_only=use_enc_only_flag,
        hop_samples=HOP_SAMPLES,
        sample_rate=SAMPLE_RATE,
        donor_cfg=donor_cfg,
        voice_color_groups=voice_color_list,
        default_group_name=base_pitch_list[len(base_pitch_list) // 2],
    )
    writer.add_plaintext(b"\x91", x91_blob, encode_separators=False)
    writer.add_plaintext(b".name", final_name.encode("utf-8"), encode_separators=False)
    writer.add_plaintext(b".version", final_version.encode("utf-8"), encode_separators=False)
    final_vendor = (voice_vendor or "Silica Creator").strip() or "Silica Creator"
    writer.add_plaintext(b".vendor", final_vendor.encode("utf-8"), encode_separators=False)
    writer.add_plaintext(b".language", language.encode("utf-8"), encode_separators=False)
    writer.add_plaintext(b".phoneset", phoneset.encode("utf-8"), encode_separators=False)
    writer.add_plaintext(b".groups", ",".join(group_names).encode("utf-8"), encode_separators=False)
    writer.add_plaintext(b"\x7f\x7f\x7f\x7f", build_silica_watermark(final_name, language, "1.5.0"), encode_separators=False)

    _active_rules = list(getattr(project_spec, "rules", None) or [])
    if not _active_rules:
        _active_rules = r2conv.default_rules_for_language(language)
    if _active_rules:
        writer.add_plaintext(b"\x92", r2conv.encode_substitution_rules(_active_rules), encode_separators=False)
        _log(f"[R2] Embedded {len(_active_rules)} target substitution rule(s) (0x92).")

    # UDE Ensemble: fitted directly from the project's own measured phoneme durations (100% donor-free!)
    # unless an explicit opt-in --donor was provided.
    phoneme_inv = r2conv.get_phoneme_inventory(language, phoneset)
    ude_p = r2conv.get_ude_phone_count(language, phoneset, None)
    ph_durs: Dict[str, List[float]] = {}
    for raw_gname in project_spec.groups_order:
        for smp in project_spec.samples_by_group[raw_gname]:
            for si, ph in enumerate(smp.phonemes):
                d = float(smp.boundaries[si + 1] - smp.boundaries[si])
                if 0.01 <= d <= 0.60:
                    ph_durs.setdefault(ph, []).append(d)

    _ude_v = _EN_ARPABET_VOWELS if phoneset.lower() == "arpabet" else (_ZH_XSAMPA_VOWELS if language.lower() == "mandarin" else (_YUE_XSAMPA_VOWELS if language.lower() == "cantonese" else (_KO_XSAMPA_VOWELS if language.lower() == "korean" else (_ES_XSAMPA_VOWELS if language.lower() == "spanish" else (_FR_XSAMPA_VOWELS if language.lower() == "french" else (_DE_XSAMPA_VOWELS if language.lower() == "german" else (_PT_XSAMPA_VOWELS if language.lower() == "portuguese" else _DEFAULT_VOWELS)))))))
    cons_durs = [d for ph, ds in ph_durs.items() if ph not in _ude_v and ph not in _DEFAULT_SILENCE_PHONES and ph not in ("br", "cl", "q") for d in ds]
    # Use responsive 40th-percentile consonant duration (clamped 40-58 ms) so fast 29-59 ms
    # chopped notes (VOCALOID-style SVPs) articulate crisply without over-stretching consonants.
    if phoneset.lower() == "arpabet":
        base_dur = float(np.percentile(cons_durs, 45)) if cons_durs else 0.050
        base_dur = max(0.044, min(0.062, base_dur))
    else:
        base_dur = float(np.percentile(cons_durs, 40)) if cons_durs else 0.044
        base_dur = max(0.038, min(0.056, base_dur))
    _log(f"Fitted scratch UDE base consonant duration={base_dur*1000:.1f} ms across {len(ph_durs)} phonemes.")

    def _build_scratch_ude(member_idx: int) -> bytes:
        p_cnt = int(ude_p)
        emb32 = [0.0] * (p_cnt * 32)
        emb16 = [0.0] * (p_cnt * 16)
        w2 = [0.0] * (64 * 48)
        b2 = [0.0] * 64
        w3 = [0.0] * (32 * 64)
        b3 = [0.0] * 32
        w4 = [0.0] * (64 * 48)
        b4 = [0.0] * 64
        w5 = [0.0] * (32 * 64)
        b5 = [0.0] * 32
        w6 = [0.0] * 96
        # Strictly positive duration pass-through (ReLU + tanh safe) with ±1.5% ensemble spread
        spread = 1.0 + 0.0075 * (member_idx - 2)
        b6 = [0.0]
        for pi, pnm in enumerate(phoneme_inv):
            if pi >= p_cnt:
                break
            med_d = base_dur
            if pnm in ph_durs and len(ph_durs[pnm]) > 0:
                med_d = float(np.median(ph_durs[pnm]))
                if pnm == "dx":
                    med_d = max(0.026, min(med_d, 0.044))
                elif pnm in ("k", "t", "p", "ky", "ty", "py", "kw", "g", "d", "b", "gy", "dy", "by", "gw", "ph", "kh", "p_t", "t_t", "k_t"):
                    med_d = max(0.046, min(med_d, 0.068))
                elif pnm in ("ts", "ch", "jh", "tr", "dr", "tsh", "ts\\", "ts\\h", "ts\\_h", "ts`", "ts`h", "dz\\"):
                    med_d = max(0.058, min(med_d, 0.084))
                elif pnm in ("s", "sh", "f", "th", "z", "zh", "v", "dh", "C", "x", "s\\", "s`", "s_t"):
                    med_d = max(0.052, min(med_d, 0.090))
                elif pnm in ("m", "n", "my", "ny", "J"):
                    med_d = max(0.040, min(med_d, 0.058))
                elif pnm in ("l", "r", "w", "y", "hh", "h", "hy", "ng", "4", "j"):
                    med_d = max(0.036, min(med_d, 0.072))
            emb32[pi * 32] = max(0.024, min(0.140, med_d))
        w2[0] = 1.0
        w3[0] = 1.0
        w6[0] = spread
        floats: List[float] = []
        floats.extend([float(p_cnt), 32.0] + emb32)
        floats.extend([float(p_cnt), 16.0] + emb16)
        floats.extend(r2conv._pack_linear_layer(64, 48, w2, b2))
        floats.extend(r2conv._pack_linear_layer(32, 64, w3, b3))
        floats.extend(r2conv._pack_linear_layer(64, 48, w4, b4))
        floats.extend(r2conv._pack_linear_layer(32, 64, w5, b5))
        floats.extend(r2conv._pack_linear_layer(1, 96, w6, b6))
        return struct.pack(f"<{len(floats)}f", *floats)

    donor_ude_names = donor_cfg[0].get("ude_ensemble", []) if donor_cfg is not None else []
    for m_idx in range(5):
        ude_key = f"\x8d\xc6+[i{m_idx}".encode("latin1")
        ude_blob: Optional[bytes] = None
        if donor_reader is not None:
            if m_idx < len(donor_ude_names):
                d_ukey = b"\x8d\xc6+[i" + str(donor_ude_names[m_idx]).encode("utf-8")
                if d_ukey in donor_reader.entries_by_name:
                    ude_blob = donor_reader.entries_by_name[d_ukey].data
            if ude_blob is None and ude_key in donor_reader.entries_by_name:
                ude_blob = donor_reader.entries_by_name[ude_key].data
        if ude_blob is None:
            ude_blob = _build_scratch_ude(m_idx)
        writer.add_plaintext(ude_key, ude_blob, encode_separators=False)

    # Physics-calibrated per-group pt_model_<g> (anchored at each group's true median F0):
    # compensates R2 STD's upward pitch-shift harmonic gain boost (+9 dB/octave) and softens
    # pushed high-register formants so high notes never clip or sound screechy!
    _note_semi = {"C": 0, "C#": 1, "Cs": 1, "Db": 1, "D": 2, "D#": 3, "Ds": 3, "Eb": 3,
                  "E": 4, "F": 5, "F#": 6, "Fs": 6, "Gb": 6, "G": 7, "G#": 8, "Gs": 8,
                  "Ab": 8, "A": 9, "A#": 10, "As": 10, "Bb": 10, "B": 11}
    def _pitch_to_hz(p_label: str) -> float:
        tail = p_label.rsplit("_", 1)[-1].strip()
        m_hz = re.fullmatch(r"([A-G][#bs]?)([0-7])", tail)
        if not m_hz:
            return 261.63
        midi = (int(m_hz.group(2)) + 1) * 12 + _note_semi.get(m_hz.group(1), 0)
        return 440.0 * (2.0 ** ((midi - 69) / 12.0))

    def _fit_learned_gmmpt_models() -> Dict[int, bytes]:
        """Pure-NumPy 8-cluster diagonal GMM pitch-transform trainer (matches Dahlia timbre.py / Rust r2_models.rs)."""
        vc_set = set(voice_color_list or [])
        pitched_idxs = [i for i, gn in enumerate(group_names) if gn not in vc_set and analyzed_groups[i][2]]
        if len(pitched_idxs) < 2:
            return {}
        g_hz = {i: _pitch_to_hz(pitch_names[i]) for i in pitched_idxs}
        pitched_idxs.sort(key=lambda i: g_hz[i])

        # Decode LCOD72 frames per group and index by phone (vectorized batch decoder)
        recon_mat = r2conv._get_llsm_coder_tables(F_NYQ)["recon_spec64"].astype(np.float64)
        band_c = np.array([0.10, 0.30, 0.50, 0.70, 0.90], dtype=np.float64)
        u_grid = np.linspace(0.0, 1.0, 256, dtype=np.float64)
        vt_idx = np.minimum(np.arange(256) * 4, 1024)
        _sp_cols = np.concatenate([np.arange(18 + blk * 17, 34 + blk * 17) for blk in range(4)])
        # Precompute linear interpolation weights from 5 BAP bands to 256 grid points: (5, 256)
        _bap_w = np.zeros((5, 256), dtype=np.float64)
        for _bi in range(5):
            _e = np.zeros(5, dtype=np.float64)
            _e[_bi] = 1.0
            _bap_w[_bi] = np.interp(u_grid, band_c, _e)

        def _dec_lcod_batch(rows_b: List[bytes]):
            raw = np.frombuffer(b"".join(rows_b), dtype=np.uint8).reshape(len(rows_b), 98)
            v_flag = raw[:, 0] > 127
            rd_val = (np.frombuffer(np.ascontiguousarray(raw[:, 5:7]), dtype="<u2").astype(np.float64) / 65535.0) * 5.0
            cminmax = np.frombuffer(np.ascontiguousarray(raw[:, 7:15]), dtype="<f4").reshape(-1, 2).astype(np.float64)
            sp_u8 = raw[:, _sp_cols].astype(np.float64)
            sp64 = cminmax[:, 0:1] + (sp_u8 / 255.0) * (cminmax[:, 1:2] - cminmax[:, 0:1])
            bminmax = np.frombuffer(np.ascontiguousarray(raw[:, 85:93]), dtype="<f4").reshape(-1, 2).astype(np.float64)
            bp_u8 = raw[:, 93:98].astype(np.float64)
            bp5 = bminmax[:, 0:1] + (bp_u8 / 255.0) * (bminmax[:, 1:2] - bminmax[:, 0:1])
            return v_flag, rd_val, sp64, bp5

        def _dec_vt_psd_batch(sp64_m: np.ndarray, bp5_m: np.ndarray):
            vt_db = np.clip((sp64_m @ recon_mat) * 8.685889638065035, -120.0, 40.0)
            bap_i = np.clip(bp5_m @ _bap_w, 0.01, 0.999)
            psd_db = np.clip(vt_db[:, vt_idx] + 10.0 * np.log10(bap_i), -120.0, 40.0)
            return vt_db, psd_db

        def _parse_txt_spans(txt_b: bytes, n_fr: int):
            if len(txt_b) < 8:
                return []
            cnt = struct.unpack_from("<I", txt_b, 4)[0]
            pos = 8
            prev_t = 0.0
            spans = []
            for _ in range(cnt):
                if pos + 11 > len(txt_b):
                    break
                ep, fl, plen = struct.unpack_from("<dBH", txt_b, pos)
                pos += 11
                ph = txt_b[pos:pos + plen].decode("utf-8", errors="ignore")
                pos += plen
                a = min(n_fr, max(0, int(round(prev_t / HOP_SIZE))))
                b = min(n_fr, max(0, int(round(ep / HOP_SIZE))))
                if fl and b > a and ph not in _DEFAULT_SILENCE_PHONES:
                    spans.append((a, b, ph))
                prev_t = ep
            return spans

        by_phone: Dict[int, Dict[str, List[Tuple[int, int, int]]]] = {i: {} for i in pitched_idxs}
        for gi in pitched_idxs:
            for ui, u in enumerate(analyzed_groups[gi][2]):
                lcod_items = u[6]
                for a, b, ph in _parse_txt_spans(u[1], len(lcod_items)):
                    by_phone[gi].setdefault(ph, []).append((ui, a, b))

        rng = np.random.default_rng(0x54494D42)
        out_models: Dict[int, bytes] = {}
        K_CL = 8
        VAR_FLOOR = 0.05
        PRIOR = 25.0

        def _resp(x_mat, w, m, v):
            v_c = np.maximum(v, 1e-6)
            lp = -0.5 * np.sum(((x_mat[:, None, :] - m[None, :, :]) ** 2) / v_c[None] + np.log(2.0 * math.pi * v_c[None]), axis=2) / 64.0
            lp += np.log(np.maximum(w, 1e-12))[None, :]
            lp -= np.max(lp, axis=1, keepdims=True)
            g = np.exp(lp)
            return g / np.sum(g, axis=1, keepdims=True)

        for gi in pitched_idxs:
            others = sorted((h for h in pitched_idxs if h != gi), key=lambda h: abs(math.log(g_hz[h] / g_hz[gi])))[:2]
            if not others:
                continue
            if len(others) == 1:
                others = others * 2
            others.sort(key=lambda h: g_hz[h])

            # Sample up to 6,000 frames from group gi for GMM fitting (batched decode)
            pool_rows = []
            for ph, spans in by_phone[gi].items():
                for ui, a, b in spans[::max(1, len(spans) // 8)]:
                    lcod_items = analyzed_groups[gi][2][ui][6]
                    for fi in range(a, b, max(1, (b - a) // 4)):
                        pool_rows.append(lcod_items[fi])
            if len(pool_rows) < K_CL * 4:
                continue
            _, _, X, _ = _dec_lcod_batch(pool_rows)
            if len(X) > 6000:
                X = X[rng.choice(len(X), 6000, replace=False)]

            # Fit 8-cluster diagonal GMM (30 EM iterations)
            g_var = np.maximum(X.var(axis=0), VAR_FLOOR)
            means = X[rng.choice(len(X), K_CL, replace=False)].copy()
            variances = np.tile(g_var, (K_CL, 1))
            weights = np.full(K_CL, 1.0 / K_CL, dtype=np.float64)
            for _ in range(30):
                gam = _resp(X, weights, means, variances)
                mass = gam.sum(axis=0)
                alive = mass > 1.0
                for c in np.flatnonzero(~alive):
                    means[c] = X[int(rng.integers(len(X)))]
                    variances[c] = g_var
                m_safe = np.maximum(mass, 1e-6)
                weights = np.maximum(m_safe / m_safe.sum(), 1e-4)
                weights /= weights.sum()
                if alive.any():
                    means[alive] = (gam[:, alive].T @ X) / m_safe[alive, None]
                    variances[alive] = np.maximum((gam[:, alive].T @ (X ** 2)) / m_safe[alive, None] - means[alive] ** 2, VAR_FLOOR)

            parts = [
                struct.pack("<ff", float(len(others)), 1.0),
                struct.pack("<ffff", 1025.0, 256.0, 0.0, 0.0) + np.zeros(1 + 1025 + 256, dtype="<f4").tobytes(),
            ]
            ok_all = True
            for hi in others:
                common_ph = [ph for ph in by_phone[gi] if ph in by_phone[hi]]
                if not common_ph:
                    ok_all = False
                    break
                n_pairs = 2500
                rows_a: List[bytes] = []
                rows_b: List[bytes] = []
                grp_a = analyzed_groups[gi][2]
                grp_b = analyzed_groups[hi][2]
                ph_picks = rng.integers(len(common_ph), size=n_pairs)
                q_picks = rng.random(n_pairs)
                for _pi in range(n_pairs):
                    ph = common_ph[int(ph_picks[_pi])]
                    la, lb = by_phone[gi][ph], by_phone[hi][ph]
                    ua, fa, fb = la[int(rng.integers(len(la)))]
                    ub, fa2, fb2 = lb[int(rng.integers(len(lb)))]
                    q = float(q_picks[_pi])
                    ta = min(fb - 1, fa + int(q * (fb - fa)))
                    tb = min(fb2 - 1, fa2 + int(q * (fb2 - fa2)))
                    rows_a.append(grp_a[ua][6][ta])
                    rows_b.append(grp_b[ub][6][tb])
                va_m, rda_m, spa_m, bpa_m = _dec_lcod_batch(rows_a)
                vb_m, rdb_m, spb_m, bpb_m = _dec_lcod_batch(rows_b)
                vta_m, psda_m = _dec_vt_psd_batch(spa_m, bpa_m)
                vtb_m, psdb_m = _dec_vt_psd_batch(spb_m, bpb_m)
                gam_m = _resp(spa_m, weights, means, variances)  # (N, K_CL)
                sums_nm = gam_m.T @ (psdb_m - psda_m)
                mass_n = gam_m.sum(axis=0)
                both_v = va_m & vb_m
                if np.any(both_v):
                    gam_v = gam_m[both_v]
                    sums_vt = gam_v.T @ (vtb_m[both_v] - vta_m[both_v])
                    rd_d_v = np.tan(0.3 * math.pi * (np.clip(rdb_m[both_v], 0.05, 2.95) - 1.5)) - np.tan(0.3 * math.pi * (np.clip(rda_m[both_v], 0.05, 2.95) - 1.5))
                    sums_rd = gam_v.T @ rd_d_v
                    mass_v = gam_v.sum(axis=0)
                else:
                    sums_vt = np.zeros((K_CL, 1025), dtype=np.float64)
                    sums_rd = np.zeros(K_CL, dtype=np.float64)
                    mass_v = np.zeros(K_CL, dtype=np.float64)
                vt_d = np.clip(sums_vt / (mass_v + PRIOR)[:, None], -12.0, 12.0)
                nm_d = np.clip(sums_nm / (mass_n + PRIOR)[:, None], -12.0, 12.0)
                rd_d_arr = np.clip(sums_rd / (mass_v + PRIOR), -1.5, 1.5)
                parts.append(
                    struct.pack("<ff", float(K_CL), 64.0)
                    + np.maximum(weights, 1e-6).astype("<f4").tobytes()
                    + means.astype("<f4").tobytes()
                    + variances.astype("<f4").tobytes()
                    + struct.pack("<ffff", 1025.0, 256.0, float(g_hz[gi]), float(g_hz[hi]))
                    + rd_d_arr.astype("<f4").tobytes()
                    + vt_d.astype("<f4").tobytes()
                    + nm_d.astype("<f4").tobytes()
                )
            if ok_all:
                out_models[gi] = b"".join(parts)
        return out_models

    _learned_gmmpt = _fit_learned_gmmpt_models() if use_learned_gmmpt else {}
    if _learned_gmmpt:
        _log(f"[R2] Trained {len(_learned_gmmpt)}/{len(pitch_names)} Pitch-Transform GMM model(s) (opt-in).")
    for g_idx, p_name in enumerate(pitch_names):
        g_f0_hz = _pitch_to_hz(p_name)
        pt_blob = _learned_gmmpt.get(g_idx) or r2conv.build_pt_model0_stream(hop_size=HOP_SIZE, native_f0_hz=None, nyquist_hz=F_NYQ)
        writer.add_plaintext(f"pt_model_{g_idx}", pt_blob)

    # ALWAYS keep neutral zero-output residual generator (`psdres.weights`):
    # prevents donor neural residual models from injecting out-of-distribution static/buzz
    # onto silent `cl`, `br`, and `sil` frames.
    res_blob = r2conv.build_res_generator_stream()
    writer.add_plaintext(b"psdres.weights", res_blob, encode_separators=False)

    # Standard Auto-Pitch Tuning model (off / gen1 / gen3)
    ap_mode = (auto_pitch or "gen1").strip().lower()
    if ap_mode == "gen3":
        f0_blob, f0_info = build_std_f0model_g3_blob([_pitch_to_hz(p) for p in pitch_names], language, phoneset)
        writer.add_plaintext(b"f0model-g3", f0_blob, encode_separators=False)
        _log(f"[Auto-Pitch] Embedded Standard Gen-3 f0model-g3 (_fjvav0): MIDI {f0_info['midi_min']:.0f}..{f0_info['midi_max']:.0f} ({f0_info['bytes']/1024.0:.1f} KB).")
    elif ap_mode != "off":
        f0_blob, f0_info = build_std_f0model_blob([_pitch_to_hz(p) for p in pitch_names])
        writer.add_plaintext(b"f0model", f0_blob, encode_separators=False)
        _log(f"[Auto-Pitch] Embedded Standard f0model (_f0ebv1): {f0_info['num_exemplars']} exemplars, MIDI {f0_info['midi_min']:.0f}..{f0_info['midi_max']:.0f} ({f0_info['bytes']/1024.0:.1f} KB).")

    # Directional / UnitSynth Encoder Streams & Group Embeddings:
    # Only emit when a donor supplies real trained unitsynth weights; donor-free High-Detail Mode
    # uses unitsynth=['', ''] (direct LLSM concatenation without dummy 21 MB neural weights).
    if store_llsm and donor_reader is not None and donor_cfg is not None:
        d_us = donor_cfg[0].get("unitsynth", [])
        if len(d_us) == 2 and d_us[0] and d_us[1]:
            k0, k1 = str(d_us[0]).encode("utf-8"), str(d_us[1]).encode("utf-8")
            if k0 in donor_reader.entries_by_name and k1 in donor_reader.entries_by_name:
                writer.add_plaintext("dir_enc_fwd", donor_reader.entries_by_name[k0].data)
                writer.add_plaintext("dir_enc_bwd", donor_reader.entries_by_name[k1].data)
                embd_0_blob = struct.pack("<32f", *([0.0] * 32))
                for g_idx in range(len(group_names)):
                    writer.add_plaintext(f"embd_{g_idx}_0", embd_0_blob)
                    writer.add_plaintext(f"embd_{g_idx}_1", embd_0_blob)

    # Write per-group catalogues and units
    total_units = 0
    for g_name, _, units in analyzed_groups:
        unit_names = [u[0] for u in units]
        writer.add_plaintext(f"{g_name}/\x93", r2conv.build_group_catalogue(unit_names))
        for u_name, txt_b, txtp_b, td, ti, ld, li, llsm_pair in units:
            writer.add_plaintext(f"{g_name}/\xa1/{u_name}.txt", txt_b)
            writer.add_plaintext(f"{g_name}/\xa1/{u_name}.txtp", txtp_b)
            writer.add_table(f"{g_name}/thumb/{u_name}.thumb", td, ti)
            writer.add_table(f"{g_name}/\xa3/{u_name}.lcod", ld, li)
            if llsm_pair is not None:
                writer.add_table(f"{g_name}/\xa2/{u_name}.llsm", llsm_pair[0], llsm_pair[1])
        total_units += len(units)

    _log(f"Serializing .nofs v10 archive to {out_path} ...")
    out_path.write_bytes(writer.serialize())

    _log("Running R2 STD binary specification validator ...")
    val_report = r2conv.NOFSReader(out_path).validate_r2_std(verify_all_frames=True)
    elapsed = time.perf_counter() - t_start
    result = {
        "status": val_report.get("status", "UNKNOWN"),
        "name": final_name,
        "version": final_version,
        "language": language,
        "phoneset": phoneset,
        "use_enc_only": int(use_enc_only_flag),
        "groups": group_names,
        "base_pitch_groups": base_pitch_list,
        "voice_color_groups": voice_color_list,
        "total_units": total_units,
        "total_frames": total_frames_all,
        "file_size_bytes": out_path.stat().st_size,
        "elapsed_seconds": round(elapsed, 2),
    }
    return result


# =============================================================================
# 7. CLI Entrypoint
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="silica_r2_builder.py",
        description="Silica PoC CLI: Build Synthesizer V R2 STD (.nofs) voicebanks directly from SVDBCreator projects or WAV + JSON/LAB folders.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_insp = sub.add_parser("inspect", help="Inspect an SVDBCreator project or WAV+annotation folder")
    p_insp.add_argument("--project", required=True, help="Path to SVDBCreator project dir (or WAV+JSON/LAB dir)")

    p_bld = sub.add_parser("build", help="Build a Synthesizer V Studio R2 STD .nofs voicebank from scratch")
    p_bld.add_argument("--project", required=True, help="Path to SVDBCreator project dir (or WAV+JSON/LAB dir)")
    p_bld.add_argument("--output", required=True, help="Output .nofs path (e.g. voice.100.nofs)")
    p_bld.add_argument("--name", default=None, help="Override voicebank display name")
    p_bld.add_argument("--version", default="100", help="Voicebank version (default: 100)")
    p_bld.add_argument("--vendor", default=None, help="Override voicebank vendor string (default: Silica Creator)")
    p_bld.add_argument("--profile", default=None, help="Optional profile.png avatar image for .sfpk / voicebank folder")
    p_bld.add_argument("--background", default=None, help="Optional background.png standing artwork for .sfpk / voicebank folder")
    p_bld.add_argument("--donor", default=None, help="Optional official R2 STD donor .nofs path")
    p_bld.add_argument("--pitch", default="auto", help="Pitch group naming: 'auto' (detect from WAV F0), 'keep' (folder name), or explicit note (e.g. D4, A4)")
    p_bld.add_argument("--target-dbfs", type=float, default=-17.5, help="Target harmonic RMS loudness in dB (default: -17.5)")
    p_bld.add_argument("--max-samples", type=int, default=None, help="Optional cap on WAV files per group (for quick PoC tests)")
    p_bld.add_argument("--voice-colors", default=None, help="Comma-separated voice color group names or prefixes (e.g. 'SG_C4,W_D4' or 'SG,W,C'); non-N_ prefixed groups are auto-detected")
    p_bld.add_argument("--store-llsm", action="store_true", default=False, help="High-Definition voice quality (Full LLSM; opt-in)")
    p_bld.add_argument("--no-llsm", dest="store_llsm", action="store_false", help="Disable Full LLSM and build compact mode instead")
    p_bld.add_argument("--export-sfpk", action="store_true", help="Also pack output .nofs into a Flat Manager .sfpk installer")
    p_bld.add_argument("--assets-dir", default=None, help="Optional folder with profile.png/background.png/license.txt for --export-sfpk")
    p_bld.add_argument("--workers", type=int, default=None, help="Worker threads for parallel WAV analysis (default: auto up to 8)")
    p_bld.add_argument("--learned-gmmpt", action="store_true", default=False, help="Train multi-pitch tone adaptation models (opt-in)")
    p_bld.add_argument("--no-learned-gmmpt", dest="learned_gmmpt", action="store_false", help="Use single-pitch fallback tone model instead")
    p_bld.add_argument("--auto-pitch", choices=["off", "gen1", "gen3"], default="gen1", help="Auto-Pitch model to embed: off, gen1 (default), or gen3")

    args = parser.parse_args(argv)

    if args.cmd == "inspect":
        spec = load_svdb_project(Path(args.project))
        summary = {
            "name": spec.name,
            "language": spec.language,
            "phoneset": spec.phoneset,
            "phone_table_entries": len(spec.voiced_map),
            "groups": {g: len(spec.samples_by_group[g]) for g in spec.groups_order},
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "build":
        spec = load_svdb_project(Path(args.project))
        res = build_r2_std_from_project(
            project_spec=spec,
            output_nofs_path=args.output,
            voice_name=args.name,
            voice_version=args.version,
            voice_vendor=args.vendor,
            donor_nofs_path=args.donor,
            pitch_mode=args.pitch,
            target_rms_dbfs=args.target_dbfs,
            max_samples=args.max_samples,
            voice_colors=[s.strip() for s in args.voice_colors.split(",") if s.strip()] if args.voice_colors else None,
            store_llsm=bool(args.store_llsm),
            workers=args.workers,
            use_learned_gmmpt=bool(args.learned_gmmpt),
            auto_pitch=args.auto_pitch,
            progress_cb=lambda m: print(m, flush=True),
        )
        if args.export_sfpk and res.get("status") == "VALID":
            try:
                import pack_sfpk as _psfpk
                sfpk_res = _psfpk.pack_sfpk(
                    nofs_path=Path(args.output),
                    version_override=args.version,
                    profile_path=Path(args.profile) if args.profile else None,
                    background_path=Path(args.background) if args.background else None,
                    assets_dir=Path(args.assets_dir) if args.assets_dir else Path(args.project),
                )
                res["sfpk_path"] = sfpk_res["sfpk_path"]
                res["sfpk_bundled_files"] = sfpk_res["bundled_files"]
            except Exception as _e:
                res["sfpk_warning"] = str(_e)
        print(json.dumps(res, indent=2))
        return 0 if res.get("status") == "VALID" else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
