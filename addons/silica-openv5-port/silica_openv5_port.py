#!/usr/bin/env python3
"""
Silica OpenV5 Reclist Port Addon v1.5.0
=======================================
Mass-renders V2-V5 (.ddi/.ddb) voicebanks across Silica Creator's built-in
default reclists (Japanese, English, Mandarin, Spanish, Korean) using headless
`openv5_render --positions`, slices sample-accurate 44.1 kHz WAV + canonical
R2 STD `.lab` takes, and compiles directly to `.nofs` (+ optional `.sfpk`).
"""
from __future__ import annotations

import argparse
import array
import concurrent.futures
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

SAMPLE_RATE = 44100
_NOTE_SEMI = {"C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11}
_WIN_FLAGS = {"creationflags": 0x08000000} if os.name == "nt" else {}

# =============================================================================
# 1. Universal V-SAMPA <-> R2 STD Phoneme Tables (All 5 V2-V5 Languages)
# =============================================================================

_VSAMPA_TO_R2: Dict[str, Dict[str, str]] = {
    "japanese": {
        "a": "a", "i": "i", "M": "u", "e": "e", "o": "o", "N\\": "N", "N": "N", "m\\": "N", "J\\": "N",
        "k": "k", "k'": "ky", "g": "g", "g'": "gy", "N'": "gy", "s": "s", "S": "sh", "z": "z", "dz": "z",
        "Z": "j", "dZ": "j", "t": "t", "t'": "ty", "ts": "ts", "tS": "ch", "d": "d", "d'": "dy", "n": "n",
        "J": "ny", "h": "h", "h\\": "h", "C": "hy", "p\\": "f", "p\\'": "f", "b": "b", "b'": "by",
        "p": "p", "p'": "py", "m": "m", "m'": "my", "j": "y", "4": "r", "4'": "ry", "w": "w", "v": "v",
    },
    "english": {
        "A:": "aa", "A": "aa", "Q": "aa", "{": "ae", "V": "ah", "O:": "ao", "aU": "aw", "@": "ax", "aI": "ay",
        "e": "eh", "@r": "er", "3:": "er", "eI": "ey", "I": "ih", "i:": "iy", "@U": "ow", "OI": "oy",
        "U": "uh", "u:": "uw", "I@": "ih", "e@": "eh", "U@": "uh", "O@": "ao", "Q@": "aa",
        "b": "b", "bh": "b", "tS": "ch", "d": "d", "dh": "d", "D": "dh", "f": "f", "g": "g", "gh": "g",
        "h": "hh", "dZ": "jh", "k": "k", "kh": "k", "l": "l", "l0": "l", "m": "m", "n": "n", "N": "ng",
        "p": "p", "ph": "p", "r": "r", "s": "s", "S": "sh", "t": "t", "th": "t", "T": "th", "v": "v",
        "w": "w", "j": "y", "z": "z", "Z": "zh",
    },
    "mandarin": {
        "p": "p", "p_h": "ph", "t": "t", "t_h": "th", "k": "k", "k_h": "kh", "m": "m", "n": "n", "l": "l",
        "f": "f", "s": "s", "x": "x", "ts": "ts", "ts_h": "tsh", "ts`": "ts`", "ts`_h": "ts`h",
        "s`": "s`", "z`": "z`", "ts\\": "ts\\", "ts\\_h": "ts\\h", "s\\": "s\\", "E": "e",
    },
    "spanish": {
        "a": "a", "e": "e", "i": "i", "o": "o", "u": "u", "I": "I", "U": "U",
        "b": "b", "B": "B", "tS": "ch", "d": "d", "D": "D", "f": "f", "g": "g", "G": "g",
        "x": "x", "k": "k", "l": "l", "L": "ll", "m": "m", "n": "n", "J": "J", "p": "p",
        "4": "r", "r": "rr", "s": "s", "T": "s", "t": "t", "j": "y", "jj": "y",
    },
    "korean": {
        "a": "6", "6": "6", "e": "e_o", "E": "e_o", "i": "i", "o": "o", "u": "u", "V": "V", "7": "V",
        "M": "M", "M_": "M_", "4": "4", "l": "l", "m": "m", "n": "n", "N": "N", "w": "w", "j": "j",
        "p": "p", "p_h": "p", "p_t": "p_t", "b": "b", "t": "t", "t_h": "t", "t_t": "t_t", "d": "d",
        "k": "k", "k_h": "k", "k_t": "k_t", "g": "g", "s": "s", "s_t": "s_t", "h": "h",
        "tS": "ts\\h", "tS_h": "ts\\h", "tS_t": "ts\\_h", "dZ": "dz\\",
    },
}

# Token -> V-SAMPA greedy tables for Silica's default English, Spanish, and Korean reclists
_EN_TOK_MAP = sorted([
    ("ch", "tS"), ("sh", "S"), ("th", "T"), ("dh", "D"), ("zh", "Z"), ("jh", "dZ"), ("ng", "N"),
    ("ah", "A:"), ("ee", "i:"), ("uu", "u:"), ("eh", "e"), ("oh", "@U"), ("ih", "I"), ("uh", "U"),
    ("ae", "{"), ("ai", "aI"), ("aw", "aU"), ("oy", "OI"), ("ey", "eI"), ("er", "@r"), ("oo", "O:"),
    ("b", "b"), ("d", "d"), ("f", "f"), ("g", "g"), ("h", "h"), ("j", "dZ"), ("k", "k"), ("l", "l"),
    ("m", "m"), ("n", "n"), ("p", "p"), ("r", "r"), ("s", "s"), ("t", "t"), ("v", "v"), ("w", "w"),
    ("y", "j"), ("z", "z"), ("a", "V"), ("e", "e"), ("i", "I"), ("o", "O:"), ("u", "V"),
], key=lambda kv: -len(kv[0]))

_ES_TOK_MAP = sorted([
    ("ch", "tS"), ("rr", "r"), ("ll", "L"), ("ny", "J"), ("ñ", "J"), ("sh", "tS"),
    ("a", "a"), ("e", "e"), ("i", "i"), ("o", "o"), ("u", "u"),
    ("b", "b"), ("d", "d"), ("f", "f"), ("g", "g"), ("j", "x"), ("x", "x"), ("k", "k"), ("c", "k"),
    ("l", "l"), ("m", "m"), ("n", "n"), ("p", "p"), ("r", "4"), ("s", "s"), ("t", "t"), ("v", "b"),
    ("w", "u"), ("y", "j"), ("z", "s"),
], key=lambda kv: -len(kv[0]))

_KO_TOK_MAP = sorted([
    ("yeo", "j V"), ("wae", "w e"), ("weo", "w V"), ("yae", "j e"), ("eui", "M i"), ("ui", "M i"),
    ("ya", "j a"), ("ye", "j e"), ("yo", "j o"), ("yu", "j u"), ("wa", "w a"), ("we", "w e"),
    ("wo", "w V"), ("wi", "w i"), ("eo", "V"), ("eu", "M"), ("ae", "e"), ("oe", "w e"),
    ("kk", "k_t"), ("tt", "t_t"), ("pp", "p_t"), ("ss", "s_t"), ("jj", "tS_t"), ("ch", "tS_h"),
    ("ng", "N"), ("kh", "k_h"), ("th", "t_h"), ("ph", "p_h"),
    ("a", "a"), ("e", "e"), ("i", "i"), ("o", "o"), ("u", "u"),
    ("g", "g"), ("k", "k"), ("n", "n"), ("d", "d"), ("t", "t"), ("r", "4"), ("l", "l"),
    ("m", "m"), ("b", "b"), ("p", "p"), ("s", "s"), ("j", "dZ"), ("h", "h"), ("w", "w"), ("y", "j"),
], key=lambda kv: -len(kv[0]))


def _greedy_vsampa(tok: str, table: List[Tuple[str, str]], bank_phones: Set[str]) -> Optional[str]:
    out: List[str] = []
    i = 0
    t = tok.lower()
    while i < len(t):
        for k, v in table:
            if t.startswith(k, i):
                for part in v.split():
                    if not bank_phones or part in bank_phones:
                        out.append(part)
                    elif part.rstrip("_ht:") in bank_phones:
                        out.append(part.rstrip("_ht:"))
                    else:
                        out.append(part)
                i += len(k)
                break
        else:
            i += 1
    return " ".join(out) if out else None


def map_vsampa_to_r2(vs_ph: str, language: str) -> str:
    if vs_ph in ("Sil", "sil", "pau", "R"):
        return "sil"
    if vs_ph in ("Asp", "br"):
        return "br"
    return _VSAMPA_TO_R2.get(language, {}).get(vs_ph, vs_ph)


_MIDI_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def note_name_to_midi(name: str) -> int:
    m = re.fullmatch(r"\s*([A-Ga-g])([#bB]?)(-?\d+)\s*", name)
    if not m:
        return 60
    return max(24, min(96, (int(m.group(3)) + 1) * 12 + _NOTE_SEMI.get((m.group(1) + m.group(2)).upper(), 0)))


def midi_to_note_name(midi: int) -> str:
    return f"{_MIDI_NAMES[midi % 12]}{(midi // 12) - 1}"


def detect_ddi_native_pitches(ddi_path: Path, max_pitches: int = 6) -> List[str]:
    """Read native recorded STAp/ARTp pitch tiers directly from a V2-V5 .ddi file.
    In .ddi chunks, part.pitch is stored as little-endian float32 cents relative to A4 (MIDI 69).
    """
    raw = ddi_path.read_bytes()
    counts: Dict[int, int] = {}
    for tag in (b"STAp", b"ARTp"):
        pos = 0
        while True:
            idx = raw.find(tag, pos)
            if idx < 0 or idx + 34 > len(raw):
                break
            pos = idx + 4
            named, stubs = struct.unpack_from("<II", raw, idx + 8)
            if named > 1 or stubs > 1:
                continue
            pitch_cents = struct.unpack_from("<f", raw, idx + 26)[0]
            if not math.isfinite(pitch_cents) or not (-3600.0 <= pitch_cents <= 3600.0):
                continue
            midi = int(round(69.0 + pitch_cents / 100.0))
            if 33 <= midi <= 96:
                counts[midi] = counts.get(midi, 0) + 1
    if not counts:
        return ["A3", "D4"]
    # Merge adjacent +/-1 semitone jitter into local histogram peaks
    peaks: List[Tuple[int, int]] = []
    for midi, cnt in sorted(counts.items(), key=lambda kv: -kv[1]):
        if any(abs(midi - pm) <= 2 for pm, _ in peaks):
            continue
        cluster_cnt = sum(c for m, c in counts.items() if abs(m - midi) <= 1)
        peaks.append((midi, cluster_cnt))
    if not peaks:
        return ["A3", "D4"]
    top_cnt = max(c for _, c in peaks)
    kept = [m for m, c in peaks if c >= max(3, int(top_cnt * 0.12))][:max_pitches]
    return [midi_to_note_name(m) for m in sorted(kept)]


# =============================================================================
# 2. Path Discovery & Bank Inspection
# =============================================================================

def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def find_openv5_binary(explicit: str = "") -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"OpenV5 binary not found: {p}")
    addon_dir = Path(__file__).resolve().parent
    names = ("openv5_render.exe", "openv5_render") if os.name == "nt" else ("openv5_render", "openv5_render.exe")
    for d in (addon_dir / "bin", addon_dir, _repo_root() / "tools" / "openv5" / "build", _repo_root()):
        for nm in names:
            if (d / nm).is_file():
                return d / nm
    for nm in names:
        if found := shutil.which(nm):
            return Path(found)
    raise FileNotFoundError("openv5_render binary not found. Place it in addons/silica-openv5-port/bin/ or pass --openv5-bin.")


def inspect_bank(openv5_bin: Path, ddi_path: Path) -> Tuple[str, str, Set[str]]:
    proc = subprocess.run([str(openv5_bin), str(ddi_path), "--list"], capture_output=True, text=True, encoding="utf-8", errors="replace", **_WIN_FLAGS)
    if proc.returncode != 0:
        rc_hex = f"0x{proc.returncode & 0xFFFFFFFF:08X}"
        hint = " (Windows STATUS_DLL_NOT_FOUND: rebuild openv5_render.exe statically)" if (proc.returncode & 0xFFFFFFFF) == 0xC0000135 else ""
        detail = (proc.stderr.strip() or proc.stdout.strip() or "(no output)")
        raise RuntimeError(f"openv5_render --list failed (code {proc.returncode} / {rc_hex}){hint}: {detail}")
    out = proc.stdout
    lines = out.splitlines()
    gen = lines[1].split(",")[0].strip() if len(lines) >= 2 else "V2-V5"
    phones: Set[str] = set()
    in_ph = False
    for ln in lines:
        if ln.strip().lower() == "phonemes:":
            in_ph = True
            continue
        if in_ph:
            if not ln.strip() or ln.strip().startswith("effect library"):
                break
            phones.update(ln.split())
    # Detect language from --list header or phoneme inventory (supports JP, EN, ZH, ES, KO)
    m = re.search(r"lyric language:\s*([A-Za-z]+)", out, re.IGNORECASE)
    lv = m.group(1).lower() if m else ""
    if "english" in lv:
        lang = "english"
    elif "mandarin" in lv or "chinese" in lv:
        lang = "mandarin"
    elif "japanese" in lv:
        lang = "japanese"
    elif {"p_t", "t_t", "k_t"} & phones:
        lang = "korean"
    elif {"B", "D", "L"} & phones or ("rr" in phones and "J" in phones):
        lang = "spanish"
    else:
        lang = "japanese"
    return gen, lang, phones


# =============================================================================
# 3. Default Reclist -> Flat-Pitch Batched OpenV5 Score
# =============================================================================

def _split_reclist_line_to_notes(line: str, language: str, bank_phones: Set[str]) -> List[Dict[str, str]]:
    toks = [t.strip() for t in re.split(r"[\s_]+", line.strip()) if t.strip()]
    notes: List[Dict[str, str]] = []
    for tok in toks:
        tl = tok.lower()
        if tl in ("sil", "pau", "r", "-", "cl", "br"):
            continue
        if language in ("japanese", "mandarin"):
            # OpenV5 natively parses JP romaji & ZH pinyin lyrics
            if language == "mandarin" and len(tok) >= 4:
                # Split 2-syllable compound prompts like `anba` -> `an`, `ba`
                parts = re.findall(r"(?:zh|ch|sh|[bpmfdtnlgkhjqxrzcsyw])?(?:iang|uang|iong|ang|eng|ing|ong|ian|uan|iao|uai|ai|ei|ao|ou|an|en|in|un|er|ia|ie|ua|uo|ue|iu|ui|yu|[aoeiu])", tl)
                for p in (parts or [tl]):
                    notes.append({"lyric": p})
            else:
                notes.append({"lyric": tok})
        elif language == "english":
            if vs := _greedy_vsampa(tok, _EN_TOK_MAP, bank_phones):
                notes.append({"phonemes": vs})
        elif language == "spanish":
            if vs := _greedy_vsampa(tok, _ES_TOK_MAP, bank_phones):
                notes.append({"phonemes": vs})
        elif language == "korean":
            if vs := _greedy_vsampa(tok, _KO_TOK_MAP, bank_phones):
                notes.append({"phonemes": vs})
    return notes


def build_batch_score(
    lines: Sequence[Tuple[int, str]],
    language: str,
    midi: int,
    bank_phones: Set[str],
    note_ticks: int = 360,
    gap_ticks: int = 960,
) -> Tuple[Dict[str, object], List[Tuple[int, str, int, int]]]:
    notes: List[Dict[str, object]] = []
    meta: List[Tuple[int, str, int, int]] = []
    tick = 0
    for idx, raw in lines:
        specs = _split_reclist_line_to_notes(raw, language, bank_phones)
        if not specs:
            continue
        n0 = len(notes)
        for sp in specs:
            notes.append({"startTick": tick, "durationTick": note_ticks, "pitch": midi, "velocity": 64, "opening": 127, **sp})
            tick += note_ticks
        meta.append((idx, raw, n0, len(notes)))
        tick += gap_ticks
    cents = midi * 100
    score: Dict[str, object] = {
        "tempoBpm": 120.0,
        "notes": notes,
        "pitchCurves": [{"ticks": [0, max(480, tick)], "cents": [cents, cents]}],
        "controllers": [
            {"name": "Dynamics", "events": [{"tick": 0, "value": 64}]},
            {"name": "Brightness", "events": [{"tick": 0, "value": 64}]},
            {"name": "Gender", "events": [{"tick": 0, "value": 64}]},
        ],
    }
    return score, meta


# =============================================================================
# 4. Float32 WAV + `--positions` Slicer -> WAV + HTK `.lab`
# =============================================================================

def _read_wav_f32(path: Path) -> Tuple[List[float], int]:
    raw = path.read_bytes()
    pos, fmt_tag, ch, sr, bits, data = 12, 1, 1, SAMPLE_RATE, 16, b""
    while pos + 8 <= len(raw):
        cid, csz = raw[pos : pos + 4], struct.unpack_from("<I", raw, pos + 4)[0]
        chunk = raw[pos + 8 : pos + 8 + csz]
        pos += 8 + csz + (csz & 1)
        if cid == b"fmt " and len(chunk) >= 16:
            fmt_tag, ch, sr, _, _, bits = struct.unpack_from("<HHIIHH", chunk, 0)
        elif cid == b"data":
            data = chunk
            break
    if fmt_tag == 3 and bits == 32:
        a = array.array("f")
        a.frombytes(data[: (len(data) // 4) * 4])
        return (list(a[::ch]) if ch > 1 else list(a)), sr
    a = array.array("h")
    a.frombytes(data[: (len(data) // 2) * 2])
    return [v / 32768.0 for v in (a[::ch] if ch > 1 else a)], sr


def _write_wav_i16(path: Path, samples: Sequence[float], sr: int) -> None:
    peak = max((abs(v) for v in samples), default=0.0)
    scale = (0.89 / peak) if peak > 0.95 else 1.0
    pcm = array.array("h", (max(-32767, min(32767, int(round(v * scale * 32767.0)))) for v in samples))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def slice_batch(batch_wav: Path, pos_json: Path, meta: Sequence[Tuple[int, str, int, int]], language: str, out_dir: Path) -> int:
    samples, sr = _read_wav_f32(batch_wav)
    by_note = {int(x["note"]): x for x in json.loads(pos_json.read_text(encoding="utf-8"))}
    total_dur, written, pad = len(samples) / float(sr), 0, 0.18

    for line_idx, raw_line, n0, n1 in meta:
        segs: List[Tuple[float, float, str]] = []
        for ni in range(n0, n1):
            it = by_note.get(ni)
            if not it:
                continue
            phs, bnds = it.get("phonemes", []), it.get("bounds", [])
            for pi, vp in enumerate(phs):
                if pi + 1 < len(bnds) and bnds[pi + 1] > bnds[pi] + 1e-4:
                    segs.append((float(bnds[pi]), float(bnds[pi + 1]), map_vsampa_to_r2(str(vp), language)))
        if not segs:
            continue

        t_start, t_end = max(0.0, segs[0][0] - pad), min(total_dur, segs[-1][1] + pad)
        s0, s1 = int(round(t_start * sr)), min(len(samples), int(round(t_end * sr)))
        if s1 - s0 < int(0.05 * sr):
            continue
        clip = samples[s0:s1]
        dur = len(clip) / float(sr)

        lab: List[Tuple[float, float, str]] = []
        cur = 0.0
        for a, b, ph in segs:
            ra, rb = max(cur, a - t_start), min(dur, b - t_start)
            if rb <= ra + 1e-4:
                continue
            if ra > cur + 0.005:
                lab.append((cur, ra, "sil"))
            elif lab:
                ra = cur
            lab.append((ra, rb, ph))
            cur = rb
        if dur > cur + 0.005:
            lab.append((cur, dur, "sil"))
        elif lab:
            lab[-1] = (lab[-1][0], dur, lab[-1][2])

        merged: List[Tuple[float, float, str]] = []
        for a, b, p in lab:
            if merged and merged[-1][2] == "sil" and p == "sil":
                merged[-1] = (merged[-1][0], b, "sil")
            else:
                merged.append((a, b, p))

        stem = re.sub(r"[^A-Za-z0-9_-]+", "", raw_line)[:48].strip("_") or f"take_{line_idx:03d}"
        fname = f"{line_idx:03d}_{stem}"
        _write_wav_i16(out_dir / f"{fname}.wav", clip, sr)
        (out_dir / f"{fname}.lab").write_text(
            "\n".join(f"{int(round(a * 1e7))} {int(round(b * 1e7))} {p}" for a, b, p in merged if b > a) + "\n",
            encoding="utf-8",
        )
        written += 1
    return written


# =============================================================================
# 5. End-to-End Runner (Render -> Project -> Silica R2 Compile)
# =============================================================================

def run_port(args: argparse.Namespace) -> int:
    ddi = Path(args.ddi).resolve()
    if ddi.is_dir():
        hits = sorted(ddi.glob("*.ddi"))
        if hits:
            ddi = hits[0]
    if not ddi.is_file():
        print(f"[Error] .ddi not found: {ddi}", flush=True)
        return 1

    ov5 = find_openv5_binary(args.openv5_bin)
    gen, det_lang, bank_phones = inspect_bank(ov5, ddi)
    lang = args.language.strip().lower() if args.language.strip().lower() in _VSAMPA_TO_R2 else det_lang
    print(f"[OpenV5 Port] {ddi.stem} ({gen}) | language={lang} | bank_phones={len(bank_phones)}", flush=True)

    if args.reclist:
        rec_path = Path(args.reclist)
    else:
        roots = [_repo_root(), _repo_root().parent, Path.cwd(), Path.cwd().parent]
        rec_path = next((r / "reclists" / lang / "reclist.txt" for r in roots if (r / "reclists" / lang / "reclist.txt").is_file()), _repo_root() / "reclists" / lang / "reclist.txt")
    if not rec_path.is_file():
        print(f"[Error] Default reclist not found: {rec_path}", flush=True)
        return 1
    lines = [(i, ln.strip()) for i, ln in enumerate(rec_path.read_text(encoding="utf-8").splitlines(), 1) if ln.strip()]

    if args.pitches.strip():
        pitches = [p.strip().upper() for p in args.pitches.split(",") if p.strip()]
    else:
        pitches = detect_ddi_native_pitches(ddi)
    print(f"[OpenV5 Port] Target pitches: {', '.join(pitches)}", flush=True)
    voice_name = (args.name or ddi.stem).strip()
    out_nofs = Path(args.output).resolve()
    out_nofs.parent.mkdir(parents=True, exist_ok=True)
    proj_dir = Path(args.project_dir).resolve() if args.project_dir else (out_nofs.parent / f"{out_nofs.stem}_project")
    workers = int(args.workers) if int(args.workers) > 0 else max(1, min(8, os.cpu_count() or 4))

    def _resolve_ddi(raw_path: str) -> Optional[Path]:
        p = Path(raw_path).resolve()
        if p.is_file() and p.suffix.lower() == ".ddi":
            return p
        if p.is_dir():
            hits = sorted(p.glob("*.ddi"))
            return hits[0] if hits else None
        return None

    def _render_bank_group(tmp: Path, bank_ddi: Path, b_phones: Set[str], group_name: str, midi: int) -> int:
        g_dir = proj_dir / "wav" / group_name
        g_dir.mkdir(parents=True, exist_ok=True)
        batches = [lines[i : i + args.batch_size] for i in range(0, len(lines), args.batch_size)]
        safe_g = re.sub(r"[^A-Za-z0-9_-]+", "_", group_name)
        print(f"[OpenV5 Port] Rendering {group_name} ({midi_to_note_name(midi)}, {len(lines)} lines in {len(batches)} batches)...", flush=True)

        def _job(bi: int, chunk: Sequence[Tuple[int, str]]) -> int:
            sc, meta = build_batch_score(chunk, lang, midi, b_phones)
            if not sc["notes"]:
                return 0
            sc_p, wav_p, pos_p = tmp / f"{safe_g}_{bi}.json", tmp / f"{safe_g}_{bi}.wav", tmp / f"{safe_g}_{bi}_pos.json"
            sc_p.write_text(json.dumps(sc, ensure_ascii=False), encoding="utf-8")
            proc = subprocess.run([str(ov5), str(bank_ddi), str(sc_p), str(wav_p), "--positions", str(pos_p)], capture_output=True, text=True, encoding="utf-8", errors="replace", **_WIN_FLAGS)
            if proc.returncode != 0 or not wav_p.is_file() or not pos_p.is_file():
                detail = (proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}")
                raise RuntimeError(f"Batch {bi} failed: {detail}")
            return slice_batch(wav_p, pos_p, meta, lang, g_dir)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            return sum(f.result() for f in [ex.submit(_job, i, ch) for i, ch in enumerate(batches)])

    sub_libs: List[Dict[str, object]] = []
    total = 0
    with tempfile.TemporaryDirectory(prefix="silica_ov5_") as td:
        tmp = Path(td)
        for pitch in pitches:
            total += _render_bank_group(tmp, ddi, bank_phones, pitch, note_name_to_midi(pitch))
            sub_libs.append({"name": pitch, "is_vocal_mode": False})
        for spec in (args.voice_color or []):
            if "=" not in spec:
                continue
            cname, cpath = [s.strip() for s in spec.split("=", 1)]
            cddi = _resolve_ddi(cpath)
            if not cname or not cddi:
                print(f"[OpenV5 Port] Skipping invalid voice color '{spec}' (no .ddi found).", flush=True)
                continue
            _, _, c_phones = inspect_bank(ov5, cddi)
            c_pitches = detect_ddi_native_pitches(cddi)
            c_midi = note_name_to_midi(c_pitches[len(c_pitches) // 2])
            total += _render_bank_group(tmp, cddi, c_phones, cname, c_midi)
            sub_libs.append({"name": cname, "is_vocal_mode": True})

    if total == 0:
        print("[Error] Rendered 0 takes.", flush=True)
        return 1

    phoneset = {"japanese": "romaji", "english": "arpabet"}.get(lang, "xsampa")
    sldb = proj_dir / f"{re.sub(r'[^A-Za-z0-9_-]+', '_', voice_name) or 'voice'}.sldb"
    sldb.write_text(json.dumps({
        "name": voice_name, "version": args.version or "100", "vendor": args.vendor or "Silica Creator",
        "language": lang, "phoneset": phoneset, "profile_png": args.profile or "", "background_png": args.background or "",
        "sub_libraries": sub_libs, "rules": [],
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OpenV5 Port] Rendered {total} takes -> {sldb}", flush=True)
    if args.project_only:
        return 0

    search_roots = [_repo_root(), _repo_root().parent, Path.cwd(), Path.cwd().parent]
    builder = next((r / rel for r in search_roots for rel in ("addons/silica-importers/silica_r2_builder.py", "python/silica_r2_builder.py") if (r / rel).is_file()), None)
    if not builder:
        print("[Error] silica_r2_builder.py not found.", flush=True)
        return 1
    cmd = [sys.executable, str(builder), "--project", str(proj_dir), "--output", str(out_nofs), "--name", voice_name, "--version", args.version or "100", "--vendor", args.vendor or "Silica Creator"]
    if args.store_llsm:
        cmd.append("--store-llsm")
    rc = subprocess.call(cmd, **_WIN_FLAGS)
    if rc != 0:
        return rc

    sfpk_py = next((r / "addons/silica-importers/pack_sfpk.py" for r in search_roots if (r / "addons/silica-importers/pack_sfpk.py").is_file()), None)
    if args.export_sfpk and sfpk_py and sfpk_py.is_file():
        scmd = [sys.executable, str(sfpk_py), "--nofs", str(out_nofs), "--output", str(out_nofs.with_suffix(".sfpk")), "--name", voice_name, "--version", args.version or "100"]
        if args.profile and Path(args.profile).is_file():
            scmd += ["--profile", args.profile]
        if args.background and Path(args.background).is_file():
            scmd += ["--background", args.background]
        subprocess.call(scmd, **_WIN_FLAGS)

    print(f"[OpenV5 Port] Done -> {out_nofs}", flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="silica_openv5_port.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    for sub_name in ("vocaloid", "port"):
        sp = sub.add_parser(sub_name)
        sp.add_argument("--ddi", required=True)
        sp.add_argument("--output", required=True)
        sp.add_argument("--name", default="")
        sp.add_argument("--vendor", default="Silica Creator")
        sp.add_argument("--profile", default="")
        sp.add_argument("--background", default="")
        sp.add_argument("--language", default="")
        sp.add_argument("--version", default="100")
        sp.add_argument("--export-sfpk", action="store_true")
        sp.add_argument("--store-llsm", action="store_true")
        sp.add_argument("--voice-color", action="append", default=[])
        sp.add_argument("--pitches", default="")
        sp.add_argument("--reclist", default="")
        sp.add_argument("--batch-size", type=int, default=16)
        sp.add_argument("--workers", type=int, default=0)
        sp.add_argument("--openv5-bin", default="")
        sp.add_argument("--project-dir", default="")
        sp.add_argument("--project-only", "--export-project-only", dest="project_only", action="store_true")
    return run_port(p.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
