#!/usr/bin/env python3
"""
Silica Experimental Direct Importers (VOCALOID .ddi/.ddb & UTAU oto.ini -> SynthV R2 STD)
==========================================================================================
Standalone experimental converter module kept completely separate from Silica's core
scripts (`silica_r2_builder.py`, `r1_to_r2_std_converter.py`, `pack_sfpk.py`).

Imports core R2 STD builder & validator routines without modifying any main code.

Supported direct inputs (100% pure Python, zero external binaries or PyYAML):
  1. VOCALOID V2/V3/V4/V5 voicebanks (`.ddi` + `.ddb`) -> R2 STD `.nofs` (+ `.sfpk`)
  2. UTAU voicebanks (CV / VCV / CVVC `oto.ini` + `prefix.map` + `.wav`) -> R2 STD `.nofs` (+ `.sfpk`)

Examples:
  python silica_exp_importers.py vocaloid --ddi "path\\to\\voice.ddi" --output out.nofs --name "My Vocaloid R2" --export-sfpk
  python silica_exp_importers.py utau --bank "path\\to\\UTAU_Voicebank" --output out.nofs --name "My UTAU R2" --export-sfpk
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure sibling core Silica modules are importable without modifying them
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import r1_to_r2_std_converter as r2conv
import silica_r2_builder as srb
import utau_multilang as _utau_ml


# =============================================================================
# 1. Shared Japanese Phoneme Mapping (VOCALOID X-SAMPA & UTAU Kana -> SynthV R2)
# =============================================================================

# VOCALOID Japanese X-SAMPA -> SynthV R2 Japanese `romaji` phoneset
XSAMPA_TO_R2_JA: Dict[str, str] = {
    "Sil": "sil",
    "sil": "sil",
    "Asp": "sil",
    "pau": "sil",
    "?": "cl",
    # Vowels & moraic nasal
    "a": "a",
    "i": "i",
    "M": "u",
    "u": "u",
    "e": "e",
    "o": "o",
    "N\\": "N",
    "N": "N",
    "N'": "N",
    # Consonants (plain & palatalized)
    "k": "k",
    "k'": "ky",
    "g": "g",
    "g'": "gy",
    "s": "s",
    "S": "sh",
    "z": "z",
    "dz": "z",
    "Z": "j",
    "dZ": "j",
    "t": "t",
    "t'": "ty",
    "tS": "ch",
    "ts": "ts",
    "d": "d",
    "d'": "dy",
    "n": "n",
    "J": "ny",
    "h": "h",
    "h\\": "h",
    "C": "hy",
    "p\\": "f",
    "p\\'": "fy",
    "f": "f",
    "b": "b",
    "b'": "by",
    "p": "p",
    "p'": "py",
    "m": "m",
    "m'": "my",
    "j": "y",
    "4": "r",
    "4'": "ry",
    "r": "r",
    "w": "w",
    "v": "v",
    "v'": "vy",
}

R2_JA_VOWELS = {"a", "i", "u", "e", "o", "N"}

# Typical consonant durations (seconds) used when splitting VCV oto.ini regions
TYPICAL_CONS_DUR_R2: Dict[str, float] = {
    "k": 0.065, "ky": 0.075, "t": 0.060, "ty": 0.070, "p": 0.060, "py": 0.070,
    "s": 0.095, "sh": 0.095, "h": 0.075, "hy": 0.080, "f": 0.085, "fy": 0.085,
    "ts": 0.090, "ch": 0.090,
    "g": 0.050, "gy": 0.060, "d": 0.045, "dy": 0.055, "b": 0.045, "by": 0.055,
    "z": 0.065, "j": 0.070, "v": 0.060, "vy": 0.065,
    "n": 0.055, "ny": 0.065, "m": 0.055, "my": 0.065,
    "r": 0.032, "ry": 0.045, "w": 0.050, "y": 0.050,
}

# Complete Japanese Hiragana -> Romaji syllable table (Katakana auto-normalized to Hiragana)
_KANA_SYLLABLE_TABLE: Dict[str, str] = {}
_KANA_RAW = """
あ a い i う u え e お o か ka き ki く ku け ke こ ko が ga ぎ gi ぐ gu げ ge ご go
さ sa し shi す su せ se そ so ざ za じ ji ず zu ぜ ze ぞ zo た ta ち chi つ tsu て te と to
だ da ぢ ji づ zu で de ど do な na に ni ぬ nu ね ne の no は ha ひ hi ふ fu へ he ほ ho
ば ba び bi ぶ bu べ be ぼ bo ぱ pa ぴ pi ぷ pu ぺ pe ぽ po ま ma み mi む mu め me も mo
や ya ゆ yu よ yo ら ra り ri る ru れ re ろ ro わ wa ゐ wi ゑ we を o ん N ゔ vu
ぁ a ぃ i ぅ u ぇ e ぉ o っ cl
きゃ kya きゅ kyu きぇ kye きょ kyo ぎゃ gya ぎゅ gyu ぎぇ gye ぎょ gyo
しゃ sha しゅ shu しぇ she しょ sho じゃ ja じゅ ju じぇ je じょ jo すぃ si ずぃ zi
ちゃ cha ちゅ chu ちぇ che ちょ cho てぃ ti てゅ tyu とぅ tu でぃ di でゅ dyu どぅ du
つぁ tsa つぃ tsi つぇ tse つぉ tso にゃ nya にゅ nyu にぇ nye にょ nyo
ひゃ hya ひゅ hyu ひぇ hye ひょ hyo ふぁ fa ふぃ fi ふぇ fe ふぉ fo ふゅ fyu
びゃ bya びゅ byu びぇ bye びょ byo ぴゃ pya ぴゅ pyu ぴぇ pye ぴょ pyo
みゃ mya みゅ myu みぇ mye みょ myo りゃ rya りゅ ryu りぇ rye りょ ryo
いぇ ye うぃ wi うぇ we うぉ wo ゔぁ va ゔぃ vi ゔぇ ve ゔぉ vo ゔゅ vyu
"""
_toks = _KANA_RAW.split()
for _i in range(0, len(_toks), 2):
    _KANA_SYLLABLE_TABLE[_toks[_i]] = _toks[_i + 1]

# Romaji syllable -> SynthV R2 Japanese phoneme list
_ROMAJI_TO_PHONES: Dict[str, List[str]] = {
    "a": ["a"], "i": ["i"], "u": ["u"], "e": ["e"], "o": ["o"], "n": ["N"], "N": ["N"],
    "cl": ["cl"], "br": ["br"], "-": ["sil"], "R": ["sil"], "sil": ["sil"],
    # Plain & palatalized CV
    "ka": ["k", "a"], "ki": ["k", "i"], "ku": ["k", "u"], "ke": ["k", "e"], "ko": ["k", "o"],
    "kya": ["ky", "a"], "kyu": ["ky", "u"], "kye": ["ky", "e"], "kyo": ["ky", "o"],
    "ga": ["g", "a"], "gi": ["g", "i"], "gu": ["g", "u"], "ge": ["g", "e"], "go": ["g", "o"],
    "gya": ["gy", "a"], "gyu": ["gy", "u"], "gye": ["gy", "e"], "gyo": ["gy", "o"],
    "sa": ["s", "a"], "si": ["s", "i"], "su": ["s", "u"], "se": ["s", "e"], "so": ["s", "o"],
    "sha": ["sh", "a"], "shi": ["sh", "i"], "shu": ["sh", "u"], "she": ["sh", "e"], "sho": ["sh", "o"],
    "za": ["z", "a"], "zi": ["z", "i"], "zu": ["z", "u"], "ze": ["z", "e"], "zo": ["z", "o"],
    "ja": ["j", "a"], "ji": ["j", "i"], "ju": ["j", "u"], "je": ["j", "e"], "jo": ["j", "o"],
    "ta": ["t", "a"], "ti": ["t", "i"], "tu": ["t", "u"], "te": ["t", "e"], "to": ["t", "o"],
    "tya": ["ty", "a"], "tyu": ["ty", "u"], "tye": ["ty", "e"], "tyo": ["ty", "o"],
    "cha": ["ch", "a"], "chi": ["ch", "i"], "chu": ["ch", "u"], "che": ["ch", "e"], "cho": ["ch", "o"],
    "tsa": ["ts", "a"], "tsi": ["ts", "i"], "tsu": ["ts", "u"], "tse": ["ts", "e"], "tso": ["ts", "o"],
    "da": ["d", "a"], "di": ["d", "i"], "du": ["d", "u"], "de": ["d", "e"], "do": ["d", "o"],
    "dya": ["dy", "a"], "dyu": ["dy", "u"], "dye": ["dy", "e"], "dyo": ["dy", "o"],
    "na": ["n", "a"], "ni": ["n", "i"], "nu": ["n", "u"], "ne": ["n", "e"], "no": ["n", "o"],
    "nya": ["ny", "a"], "nyu": ["ny", "u"], "nye": ["ny", "e"], "nyo": ["ny", "o"],
    "ha": ["h", "a"], "hi": ["h", "i"], "hu": ["h", "u"], "he": ["h", "e"], "ho": ["h", "o"],
    "hya": ["hy", "a"], "hyu": ["hy", "u"], "hye": ["hy", "e"], "hyo": ["hy", "o"],
    "fa": ["f", "a"], "fi": ["f", "i"], "fu": ["f", "u"], "fe": ["f", "e"], "fo": ["f", "o"],
    "fya": ["fy", "a"], "fyu": ["fy", "u"], "fye": ["fy", "e"], "fyo": ["fy", "o"],
    "ba": ["b", "a"], "bi": ["b", "i"], "bu": ["b", "u"], "be": ["b", "e"], "bo": ["b", "o"],
    "bya": ["by", "a"], "byu": ["by", "u"], "bye": ["by", "e"], "byo": ["by", "o"],
    "pa": ["p", "a"], "pi": ["p", "i"], "pu": ["p", "u"], "pe": ["p", "e"], "po": ["p", "o"],
    "pya": ["py", "a"], "pyu": ["py", "u"], "pye": ["py", "e"], "pyo": ["py", "o"],
    "ma": ["m", "a"], "mi": ["m", "i"], "mu": ["m", "u"], "me": ["m", "e"], "mo": ["m", "o"],
    "mya": ["my", "a"], "myu": ["my", "u"], "mye": ["my", "e"], "myo": ["my", "o"],
    "ya": ["y", "a"], "yi": ["y", "i"], "yu": ["y", "u"], "ye": ["y", "e"], "yo": ["y", "o"],
    "ra": ["r", "a"], "ri": ["r", "i"], "ru": ["r", "u"], "re": ["r", "e"], "ro": ["r", "o"],
    "rya": ["ry", "a"], "ryu": ["ry", "u"], "rye": ["ry", "e"], "ryo": ["ry", "o"],
    "wa": ["w", "a"], "wi": ["w", "i"], "wu": ["w", "u"], "we": ["w", "e"], "wo": ["w", "o"],
    "va": ["v", "a"], "vi": ["v", "i"], "vu": ["v", "u"], "ve": ["v", "e"], "vo": ["v", "o"],
    "vya": ["vy", "a"], "vyu": ["vy", "u"], "vye": ["vy", "e"], "vyo": ["vy", "o"],
    # Standalone consonants (for CVVC VC entries like `a k`, `a sh`, etc.)
    "k": ["k"], "ky": ["ky"], "g": ["g"], "gy": ["gy"], "s": ["s"], "sh": ["sh"],
    "z": ["z"], "j": ["j"], "t": ["t"], "ty": ["ty"], "ch": ["ch"], "ts": ["ts"],
    "d": ["d"], "dy": ["dy"], "ny": ["ny"], "h": ["h"], "hy": ["hy"], "f": ["f"], "fy": ["fy"],
    "b": ["b"], "by": ["by"], "p": ["p"], "py": ["py"], "m": ["m"], "my": ["my"],
    "y": ["y"], "r": ["r"], "ry": ["ry"], "w": ["w"], "v": ["v"], "vy": ["vy"],
}


def katakana_to_hiragana(text: str) -> str:
    out = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def xsampa_to_r2_ja(ph: str) -> Optional[str]:
    clean = ph.strip().lstrip("^")
    if clean in XSAMPA_TO_R2_JA:
        return XSAMPA_TO_R2_JA[clean]
    low = clean.lower()
    if low in XSAMPA_TO_R2_JA:
        return XSAMPA_TO_R2_JA[low]
    if low in ("br", "asp") or (low.startswith("br") and low[2:].isdigit()):
        return "br"
    return None

# VOCALOID V2/V3/V4/V5 English X-SAMPA -> SynthV R2 English `arpabet` phoneset
XSAMPA_TO_R2_EN: Dict[str, str] = {
    # Monophthong vowels
    "@": "ax", "@r": "er", "@`": "er", "3`": "er", "3:": "er",
    "V": "ah", "e": "eh", "E": "eh", "I": "ih", "i:": "iy", "i_": "iy", "i": "iy",
    "{": "ae", "O:": "ao", "O_": "ao", "O": "ao", "Q": "aa", "A:": "aa", "A_": "aa", "A": "aa",
    "a": "aa", "U": "uh", "u:": "uw", "u_": "uw", "u": "uw",
    # Diphthongs & centering diphthongs
    "eI": "ey", "aI": "ay", "OI": "oy", "@U": "ow", "oU": "ow", "aU": "aw",
    # NOTE: Intentionally omit R-colored centering diphthongs (I@, e@, U@, O@, Q@, a@) so they never pollute pure ih/eh/uh/ao/aa!
    # Plosives / stops
    "p": "p", "ph": "p", "p_h": "p", "b": "b", "bh": "b",
    "t": "t", "th": "t", "t_h": "t", "d": "d", "dh": "d",
    "k": "k", "kh": "k", "k_h": "k", "g": "g", "gh": "g",
    "4": "dx", "r_0": "dx", "dx": "dx", "?": "q", "q": "q",
    # Affricates
    "tS": "ch", "dZ": "jh", "tr": "tr", "dr": "dr",
    # Fricatives & aspirate
    "f": "f", "v": "v", "T": "th", "D": "dh",
    "s": "s", "z": "z", "S": "sh", "Z": "zh", "h": "hh", "hh": "hh",
    # Nasals, liquids, glides
    "m": "m", "n": "n", "N": "ng",
    "l": "l", "l0": "l", "l\\": "l", "5": "l",
    "r": "r", "r\\": "r", "w": "w", "j": "y",
    # Silence / breath
    "Sil": "sil", "sil": "sil", "#": "sil", "-": "sil", "pau": "sil", "sp": "sil", "R": "sil",
    "Asp": "br", "Br": "br", "Br1": "br", "Br2": "br", "Br3": "br", "Br4": "br", "Br5": "br",
    "br": "br", "br1": "br", "br2": "br", "br3": "br", "br4": "br", "br5": "br",
}

R2_EN_VOWELS = {"aa", "ae", "ah", "ao", "aw", "ax", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw"}
_VOC_EN_MARKER_PHONES = {"T", "D", "{", "V", "@", "@r", "eI", "aI", "OI", "@U", "aU", "i:", "u:", "l0", "I", "U", "Q", "O:"}
_VOC_JA_MARKER_PHONES = {"M", "4", "4'", "p\\", "h\\", "N\\", "k'", "t'", "p'", "b'", "d'", "g'", "m'", "n'", "ts", "dz", "J"}
_VOC_ZH_MARKER_PHONES = {"7", "i\\", "ts\\", "s\\", "i`", "ts`", "s`", "z`", "@N", "iE_n", "y{_n", "AN", "AU", "u@N", "iAN", "ts\\_h", "ts`_h"}
# Strictly Spanish VOCALOID markers (alveolar trill rr, bilabial/velar spirants B/G, palatal lateral L, voiced palatal fricative j\)
_VOC_ES_MARKER_PHONES = {"rr", "B", "G", "L", "j\\"}

_EN_ARPABET_VOICED_MAP: Dict[str, bool] = {
    "aa": True, "ae": True, "ah": True, "ao": True, "aw": True, "ax": True, "ay": True,
    "eh": True, "er": True, "ey": True, "ih": True, "iy": True, "ow": True, "oy": True,
    "uh": True, "uw": True,
    "b": True, "d": True, "dx": True, "dr": True, "dh": True, "g": True, "jh": True,
    "l": True, "m": True, "n": True, "ng": True, "r": True, "v": True, "w": True,
    "y": True, "z": True, "zh": True,
    "ch": False, "f": False, "hh": False, "k": False, "p": False, "q": False,
    "s": False, "sh": False, "t": False, "tr": False, "th": False,
    "sil": False, "pau": False, "cl": False, "br": False,
}


def xsampa_to_r2_en(ph: str) -> Optional[str]:
    clean = ph.strip().lstrip("^")
    if clean in XSAMPA_TO_R2_EN:
        return XSAMPA_TO_R2_EN[clean]
    if clean.lower().startswith("br") and clean[2:].isdigit():
        return "br"
    return None

_EN_RC_DIPH_SPLIT: Dict[str, List[str]] = {
    # Map centering diphthongs to [V, ax] instead of [V, er] so non-rhotic UK V2 banks (e.g. Sonika)
    # never pollute their real `@r -> er` inventory with schwa tails!
    "I@": ["ih", "ax"],
    "e@": ["eh", "ax"],
    "U@": ["uh", "ax"],
    "O@": ["ao", "ax"],
    "Q@": ["aa", "ax"],
    "a@": ["aa", "ax"],
}


def _append_en_missing_flap_aliases(clips: List[_RawDDBClip]) -> int:
    """
    VOCALOID English banks (like Hatsune Miku V4 English) lack SynthV's alveolar flap `dx`
    (used in 'wanted', 'waiting', 'getting', 'better') as well as `tr`/`dr` affricates.
    Clones clean `d` -> `dx`, `t` (+`r`) -> `tr`, and `d` (+`r`) -> `dr` clips when missing
    so SynthV Studio Flat never drops or slurs those consonants!
    """
    present = {ph for c in clips for ph in c.phonemes}
    added: List[_RawDDBClip] = []
    if "dx" not in present and "d" in present:
        for c in clips:
            if c.kind == "art" and "d" in c.phonemes:
                new_ph = ["dx" if ph == "d" else ph for ph in c.phonemes]
                added.append(_RawDDBClip(
                    audio=c.audio.copy(), sr=c.sr, phonemes=new_ph, boundaries=list(c.boundaries),
                    kind=c.kind, pitch_val=c.pitch_val, f0_hz=c.f0_hz,
                    starts_from_sil=c.starts_from_sil, ends_with_sil=c.ends_with_sil,
                ))
    # Synthesize REAL `tr -> V` (t->r joined with r->V) and `dr -> V` (d->r joined with r->V)
    # so words like "tree" (tr iy) and "true" (tr uw) carry the genuine /t+r/ affricate instead of bare /t/!
    for affr, stop_p in (("tr", "t"), ("dr", "d")):
        if affr in present:
            continue
        sr_clip = next((c for c in clips if c.kind == "art" and c.phonemes == [stop_p, "r"]), None)
        if sr_clip is not None:
            for rv in clips:
                if rv.kind == "art" and len(rv.phonemes) == 2 and rv.phonemes[0] == "r" and rv.phonemes[1] in R2_EN_VOWELS:
                    j = _join_two_clips(sr_clip, rv)
                    if j is not None and len(j.phonemes) == 3 and len(j.boundaries) == 4:
                        # Merge [stop_p, 'r'] into single affricate `affr` -> [affr, V]
                        added.append(_RawDDBClip(
                            audio=j.audio, sr=j.sr,
                            phonemes=[affr, j.phonemes[2]],
                            boundaries=[j.boundaries[0], j.boundaries[2], j.boundaries[3]],
                            kind="art", pitch_val=rv.pitch_val, f0_hz=rv.f0_hz or sr_clip.f0_hz,
                            starts_from_sil=False, ends_with_sil=rv.ends_with_sil,
                        ))
        else:
            for c in clips:
                if c.kind == "art" and len(c.phonemes) >= 2 and c.phonemes[0] == stop_p and c.phonemes[1] in R2_EN_VOWELS:
                    new_ph = [affr] + list(c.phonemes[1:])
                    added.append(_RawDDBClip(
                        audio=c.audio.copy(), sr=c.sr, phonemes=new_ph, boundaries=list(c.boundaries),
                        kind=c.kind, pitch_val=c.pitch_val, f0_hz=c.f0_hz,
                        starts_from_sil=c.starts_from_sil, ends_with_sil=c.ends_with_sil,
                    ))
    clips.extend(added)
    return len(added)


def _is_raw_english_dir(root: Path) -> bool:
    art_dir = root / "art"
    if not art_dir.is_dir():
        return False
    hits = 0
    for wf in list(art_dir.glob("*.wav"))[:120]:
        stem = wf.stem.rsplit("_", 1)[0]
        for tok in stem.split():
            if tok in ("@", "@r", "@U", "I@", "e@", "O_", "i_", "u_", "{", "V", "T", "D", "l0"):
                hits += 1
    return hits >= 5


def load_vocaloid_raw_en_project(
    raw_source: str,
    stage_dir: Path,
    voice_name: Optional[str] = None,
    max_samples: Optional[int] = None,
    target_dbfs: float = -23.0,
) -> srb.ProjectSpec:
    """
    Loads a raw-VOCALOID English sample folder or `.zip` (`art/` + `sta/` WAVs,
    such as Hatsune Miku V4 English) into a smooth VCV-chained R2 English `arpabet` ProjectSpec.
    """
    import zipfile as _zf
    src_p = Path(raw_source)
    if src_p.is_file() and src_p.suffix.lower() == ".zip":
        ex_dir = stage_dir / "_raw_en_extract"
        ex_dir.mkdir(parents=True, exist_ok=True)
        with _zf.ZipFile(src_p) as z:
            z.extractall(ex_dir)
        root = ex_dir
    else:
        root = src_p

    art_dir = root / "art"
    sta_dir = root / "sta"
    if not art_dir.is_dir():
        for sub in root.iterdir():
            if sub.is_dir() and (sub / "art").is_dir():
                root = sub
                art_dir = root / "art"
                sta_dir = root / "sta"
                break
    if not art_dir.is_dir():
        raise FileNotFoundError(f"No art/ folder found in English raw source: {raw_source}")

    clips_by_group: Dict[str, List[_RawDDBClip]] = {}
    groups_order: List[str] = []
    skipped = 0
    extracted = 0

    def _read_wav_pcm(wp: Path) -> Optional[Tuple[int, int, bytes]]:
        try:
            with wave.open(str(wp), "rb") as wf:
                return wf.getframerate(), wf.getnchannels(), wf.readframes(wf.getnframes())
        except Exception:
            return None

    def _map_en_tok(tok: str) -> Optional[List[str]]:
        cl = tok.strip().lstrip("^").replace("%5c", "\\").replace("%3a", ":").replace("%3A", ":")
        if cl in _EN_RC_DIPH_SPLIT:
            return list(_EN_RC_DIPH_SPLIT[cl])
        m = xsampa_to_r2_en(cl)
        return [m] if m else None

    # 1. Load STA sustained vowels per pitch suffix
    if sta_dir.is_dir():
        for wf in sorted(sta_dir.glob("*.wav")):
            parts = wf.stem.rsplit("_", 1)
            tok = parts[0]
            g_sfx = parts[1] if len(parts) == 2 and parts[1].isdigit() else "0"
            gname = f"Pitch{int(g_sfx) + 1}"
            mapped = _map_en_tok(tok)
            if not mapped or mapped == ["sil"] or len(mapped) != 1:
                continue
            info = _read_wav_pcm(wf)
            if info is None:
                continue
            sr, ch, pcm = info
            dur = (len(pcm) // (2 * ch)) / float(sr)
            if dur < 0.05:
                continue
            clip = _prepare_raw_ddb_clip(
                pcm=pcm, sr=sr, ch=ch,
                segs_ph=["sil", mapped[0], "sil"], segs_bnds=[0.0, 0.01, max(0.03, dur - 0.01), dur],
                kind="sta", pitch_val=float(g_sfx), target_dbfs=target_dbfs,
                explicit_starts_sil=False, explicit_ends_sil=False,
            )
            if clip is not None:
                if gname not in clips_by_group:
                    clips_by_group[gname] = []
                    groups_order.append(gname)
                clips_by_group[gname].append(clip)
                extracted += 1

    # 2. Load ART diphones per pitch suffix
    art_wavs = sorted(art_dir.glob("*.wav"))
    if max_samples is not None and max_samples > 0:
        art_wavs = art_wavs[:max_samples]
    for wf in art_wavs:
        parts = wf.stem.rsplit("_", 1)
        raw_toks = parts[0].split()
        g_sfx = parts[1] if len(parts) == 2 and parts[1].isdigit() else "0"
        gname = f"Pitch{int(g_sfx) + 1}"
        if len(raw_toks) < 2:
            skipped += 1
            continue
        mapped_list: List[List[str]] = []
        ok = True
        for rt in raw_toks:
            mp = _map_en_tok(rt)
            if not mp:
                ok = False
                break
            mapped_list.append(mp)
        if not ok:
            skipped += 1
            continue
        info = _read_wav_pcm(wf)
        if info is None:
            skipped += 1
            continue
        sr, ch, pcm = info
        dur = (len(pcm) // (2 * ch)) / float(sr)
        if dur < 0.03:
            skipped += 1
            continue
        flat_ph: List[str] = []
        flat_w: List[float] = []
        for mp in mapped_list:
            if len(mp) == 1:
                flat_ph.append(mp[0])
                flat_w.append(0.35 if mp[0] == "sil" else (0.55 if mp[0] not in R2_EN_VOWELS else 1.0))
            else:
                flat_ph.extend(mp)
                flat_w.extend([0.60, 0.40])
        w_sum = sum(flat_w)
        t_cur = 0.0
        bnds = [0.0]
        for wv in flat_w:
            t_cur += dur * (wv / w_sum)
            bnds.append(min(dur, t_cur))
        bnds[-1] = dur
        bnds = _refine_raw_art_boundaries_henkan(pcm, sr, ch, flat_ph, bnds)
        clip = _prepare_raw_ddb_clip(
            pcm=pcm, sr=sr, ch=ch, segs_ph=flat_ph, segs_bnds=bnds,
            kind="art", pitch_val=float(g_sfx), target_dbfs=target_dbfs,
            explicit_starts_sil=(flat_ph[0] == "sil"), explicit_ends_sil=(flat_ph[-1] == "sil"),
        )
        if clip is not None:
            if gname not in clips_by_group:
                clips_by_group[gname] = []
                groups_order.append(gname)
            clips_by_group[gname].append(clip)
            extracted += 1

    if extracted == 0:
        raise RuntimeError("No valid English VOCALOID units extracted.")

    all_en_clips = [c for g in groups_order for c in clips_by_group[g]]
    groups_order, clips_by_group = _recluster_raw_clips_by_sta_f0(all_en_clips)

    samples_by_group: Dict[str, List[srb.AnnotatedSample]] = {}
    total_written = 0
    total_aliased = 0
    for gname in groups_order:
        total_aliased += _append_en_missing_flap_aliases(clips_by_group[gname])
        smps = _build_exact_vcv_chains_for_group(
            clips=clips_by_group[gname],
            group_name=gname,
            stage_dir=stage_dir,
            target_dbfs=target_dbfs,
            vowels_set=R2_EN_VOWELS,
        )
        samples_by_group[gname] = smps
        total_written += len(smps)

    print(f"[VOCALOID/EN] Chained {extracted} English units (+{total_aliased} dx/tr/dr aliases) into {total_written} smooth VCV phrases across {len(groups_order)} pitch layer(s) (skipped {skipped}).")
    return srb.ProjectSpec(
        name=voice_name or src_p.stem,
        language="english",
        phoneset="arpabet",
        voiced_map=_EN_ARPABET_VOICED_MAP,
        category_map={},
        groups_order=groups_order,
        samples_by_group=samples_by_group,
    )


# VOCALOID V4/V5 Mandarin Chinese X-SAMPA -> SynthV R2 Mandarin `xsampa` (57-phone UDE)
# Compound nucleus+coda tokens (e.g. a_n, AN, aI, iE_n) decompose into exact [nucleus, coda] pairs
# matching official SynthV `mandarin-xsampa-dict.txt`.
XSAMPA_TO_R2_ZH: Dict[str, List[str]] = {
    # Simple vowels & finals
    "a": ["a"], "A": ["A"], "o": ["o"], "@": ["@"], "e": ["e"], "7": ["7"],
    "U": ["U"], "u": ["u"], "i": ["i"], "i\\": ["i\\"], "i%5c": ["i\\"],
    "i`": ["i`"], "y": ["y"],
    # Diphthongs & medials
    "AU": ["AU"], "@U": ["@U"], "ia": ["ia"], "iA": ["iA"], "iAU": ["iAU"],
    "ie": ["ie"], "iE_r": ["ie"], "iE": ["iE"], "iU": ["iU"], "i@U": ["i@U"],
    "y{": ["y{"], "yE": ["yE"], "yE_r": ["yE"],
    "ua": ["ua"], "uA": ["uA"], "u@": ["u@"], "ue": ["ue"], "uo": ["uo"],
    # Compound nucleus + coda (exact mandarin-xsampa-dict.txt decompositions)
    "aI": ["a", ":\\i"], "a_n": ["a", ":n"], "AN": ["A", "N"],
    "ei": ["e", ":\\i"], "@_n": ["@", ":n"], "@N": ["@", "N"],
    "@`": ["a", "r\\`"], "UN": ["U", "N"],
    "i_n": ["i", ":n"], "iN": ["i", "N"],
    "iE_n": ["iE", ":n"], "iAN": ["iA", "N"], "iUN": ["iU", "N"],
    "uaI": ["ua", ":\\i"], "ua_n": ["ua", ":n"], "uAN": ["uA", "N"],
    "uei": ["ue", ":\\i"], "u@_n": ["u@", ":n"], "u@N": ["u@", "N"],
    "y{_n": ["y{", ":n"], "y_n": ["y", ":n"],
    # Consonants (initials)
    "p": ["p"], "p_h": ["ph"], "ph": ["ph"],
    "t": ["t"], "t_h": ["th"], "th": ["th"],
    "k": ["k"], "k_h": ["kh"], "kh": ["kh"],
    "ts\\": ["ts\\"], "ts%5c": ["ts\\"],
    "ts\\_h": ["ts\\h"], "ts%5c_h": ["ts\\h"], "ts\\h": ["ts\\h"],
    "ts": ["ts"], "ts_h": ["tsh"], "tsh": ["tsh"],
    "ts`": ["ts`"], "ts`_h": ["ts`h"], "ts`h": ["ts`h"],
    "x": ["x"], "f": ["f"], "s": ["s"], "s`": ["s`"],
    "s\\": ["s\\"], "s%5c": ["s\\"],
    "m": ["m"], "n": ["n"], "l": ["l"], "z`": ["z`"], "w": ["w"], "j": ["j"],
    # Silence
    "Sil": ["sil"], "sil": ["sil"], "#": ["sil"], "-": ["sil"], "pau": ["sil"],
}

R2_ZH_VOWELS = {
    "a", "A", "o", "@", "e", "7", "U", "u", "i", "i\\", "i`", "y",
    "AU", "@U", "ia", "iA", "iAU", "ie", "iE", "iU", "i@U", "y{", "yE",
    "ua", "uA", "u@", "ue", "uo", ":\\i", "r\\`", ":n", "N",
}
_ZH_XSAMPA_VOICED_MAP: Dict[str, bool] = {
    **{v: True for v in R2_ZH_VOWELS},
    "m": True, "n": True, "l": True, "z`": True, "w": True, "j": True,
    "p": False, "ph": False, "t": False, "th": False, "k": False, "kh": False,
    "ts\\": False, "ts": False, "tsh": False, "ts`": False, "ts`h": False,
    "x": False, "f": False, "s": False, "s`": False, "ts\\h": False, "s\\": False,
    "sil": False, "pau": False, "cl": False, "br": False,
}


# VOCALOID Spanish (V3/V4: MAIKA, Bruno, Clara, etc.) X-SAMPA -> SynthV Studio R2 Spanish (`spanish` / `xsampa`)
# Note: VOCALOID splits rising glides (`j`/`w`, C->glide->V) from falling off-glides (`I`/`U`, V->glide->C),
# whereas SynthV Studio Spanish unifies both into semivowels `I` and `U` — mapping both gives 100% complementary coverage!
XSAMPA_TO_R2_ES: Dict[str, str] = {
    "Sil": "sil", "sil": "sil", "pau": "pau", "br": "br", "#": "sil", "-": "sil",
    # 5 pure Spanish vowels
    "a": "a", "e": "e", "i": "i", "o": "o", "u": "u",
    # 4 Spanish semivowels / glides
    "j": "I", "I": "I",
    "w": "U", "U": "U",
    "j\\": "y", "jj": "y", "y": "y",
    "L": "ll", "ll": "ll",
    # 21 Spanish consonants (note SynthV Spanish uses C=theta, ch=tS, sh=S, g for both g/G)
    "b": "b", "B": "B",
    "d": "d", "D": "D",
    "g": "g", "G": "g",
    "k": "k", "p": "p", "t": "t",
    "l": "l", "r": "r", "rr": "rr", "4": "r",
    "m": "m", "n": "n", "N": "N", "J": "J",
    "f": "f", "s": "s", "T": "C", "C": "C",
    "S": "sh", "sh": "sh",
    "tS": "ch", "ch": "ch",
    "x": "x",
}
R2_ES_VOWELS = {"a", "e", "i", "o", "u"}
_ES_XSAMPA_VOICED_MAP: Dict[str, bool] = {
    "a": True, "e": True, "i": True, "o": True, "u": True,
    "I": True, "U": True, "y": True, "ll": True,
    "b": True, "B": True, "d": True, "D": True, "g": True,
    "l": True, "r": True, "rr": True,
    "m": True, "n": True, "N": True, "J": True,
    "p": False, "t": False, "k": False,
    "f": False, "s": False, "C": False, "sh": False, "ch": False, "x": False,
    "sil": False, "pau": False, "cl": False, "br": False,
}


def xsampa_to_r2_es(ph: str) -> Optional[str]:
    s = ph.strip().lstrip("^")
    if not s:
        return None
    low = s.lower()
    if low in ("br", "asp") or (low.startswith("br") and low[2:].isdigit()):
        return "br"
    return XSAMPA_TO_R2_ES.get(s)


def xsampa_to_r2_zh(ph: str) -> Optional[List[str]]:
    clean = ph.strip().lstrip("^").replace("%5c", "\\").replace("%5C", "\\")
    if clean in XSAMPA_TO_R2_ZH:
        return list(XSAMPA_TO_R2_ZH[clean])
    if clean.lower().startswith("br") and clean[2:].isdigit():
        return ["br"]
    return None





def _append_zh_missing_glide_aliases(clips: List[_RawDDBClip]) -> int:
    """
    VOCALOID4 Chinese banks (e.g. Hatsune Miku V4 Chinese) do not store separate
    `w` or `j` initial consonant diphones (`wo` is `Sil->uo`, `yi` is `Sil->i`),
    whereas SynthV Mandarin G2P explicitly requires `w -> u*` and `j -> i*/y*`.
    Synthesize clean `w` and `j` glide onset aliases by splitting the initial ~45ms
    of recorded `u*` / `i*` / `y*` vowel onsets so `wo` never falls back to `s->uo`!
    """
    present = {ph for c in clips for ph in c.phonemes}
    added: List[_RawDDBClip] = []
    _u_finals = {"u", "ua", "uA", "u@", "ue", "uo", "o", "U", "a", "A", "@"}
    _i_finals = {"i", "ia", "iA", "iAU", "ie", "iE", "iU", "i@U", "y", "y{", "yE", "e", "o"}

    for glide, target_finals in (("w", _u_finals), ("j", _i_finals)):
        if glide in present:
            continue
        seen_pairs = set()
        for c in clips:
            if c.kind != "art" or len(c.phonemes) < 1 or len(c.boundaries) != len(c.phonemes) + 1:
                continue
            # Case A: sil -> u*/i* (or single-phone u*/i* onset) -> sil -> w/j -> u*/i*
            if c.phonemes[0] in target_finals and c.starts_from_sil:
                key = ("sil", glide, c.phonemes[0])
                if key in seen_pairs:
                    continue
                t0, t1 = c.boundaries[0], c.boundaries[1]
                dur = t1 - t0
                if dur >= 0.09:
                    split_t = t0 + min(0.048, dur * 0.32)
                    new_phs = [glide] + list(c.phonemes)
                    new_bnds = [t0, split_t] + list(c.boundaries[1:])
                    added.append(_RawDDBClip(
                        audio=c.audio.copy(), sr=c.sr, phonemes=new_phs, boundaries=new_bnds,
                        kind="art", pitch_val=c.pitch_val, f0_hz=c.f0_hz,
                        starts_from_sil=True, ends_with_sil=c.ends_with_sil,
                    ))
                    seen_pairs.add(key)
            # Case B: V -> u*/i* -> V -> w/j -> u*/i* (intervocalic glides like "ni wo", "a yi")
            elif len(c.phonemes) >= 2 and c.phonemes[0] in R2_ZH_VOWELS and c.phonemes[1] in target_finals:
                key = (c.phonemes[0], glide, c.phonemes[1])
                if key in seen_pairs:
                    continue
                t1, t2 = c.boundaries[1], c.boundaries[2]
                dur = t2 - t1
                if dur >= 0.09:
                    split_t = t1 + min(0.045, dur * 0.30)
                    new_phs = [c.phonemes[0], glide] + list(c.phonemes[1:])
                    new_bnds = [c.boundaries[0], t1, split_t] + list(c.boundaries[2:])
                    added.append(_RawDDBClip(
                        audio=c.audio.copy(), sr=c.sr, phonemes=new_phs, boundaries=new_bnds,
                        kind="art", pitch_val=c.pitch_val, f0_hz=c.f0_hz,
                        starts_from_sil=c.starts_from_sil, ends_with_sil=c.ends_with_sil,
                    ))
                    seen_pairs.add(key)
    clips.extend(added)
    return len(added)


def _is_raw_japanese_dir_or_zip(raw_source: str) -> bool:
    import zipfile as _zf
    sp = Path(raw_source)
    names: List[str] = []
    if sp.is_file() and sp.suffix.lower() == ".zip":
        try:
            with _zf.ZipFile(sp) as z:
                names = [n for n in z.namelist() if n.endswith(".wav")]
        except Exception:
            return False
    elif sp.is_dir():
        names = [str(p.relative_to(sp)).replace("\\", "/") for p in sp.rglob("*.wav")]
    has_art = any("/art/" in ("/" + n.lower()) for n in names)
    has_sta = any("/sta/" in ("/" + n.lower()) for n in names)
    if not (has_art and has_sta):
        return False
    # Make sure it's NOT Mandarin or English
    zh_hits = sum(1 for n in names[:250] if any(t in Path(n).stem.rsplit("_", 1)[0].split() for t in ("7", "i%5c", "ts%5c", "s%5c", "i`", "ts`", "s`", "z`", "@N", "iE_n", "y{_n", "AN", "AU")))
    en_hits = sum(1 for n in names[:250] if any(t in Path(n).stem.rsplit("_", 1)[0].split() for t in ("@", "@r", "@U", "I@", "e@", "O_", "i_", "u_", "{", "V", "T", "D", "tS", "dZ", "l0")))
    return zh_hits < 5 and en_hits < 5


def load_vocaloid_raw_jp_project(
    raw_source: str,
    stage_dir: Path,
    voice_name: Optional[str] = None,
    max_samples: Optional[int] = None,
    target_dbfs: float = -23.0,
) -> srb.ProjectSpec:
    """
    Directly loads a raw-VOCALOID Japanese sample folder or `.zip` (`art/` + `sta/` WAVs,
    such as Kagamine Rin V4X Warm, VY1, Hatsune Miku MVE) WITHOUT WSOLA distortion:
      - Keeps pure, unmodified `sta/` sustained vowels (100% authentic singer timbre!).
      - Refines `art/` diphone boundaries acoustically via Henkan.
      - Chains pitch-matched `art/` diphones with phase-aligned Hann crossfades and
        160 ms pure `sta/` vowel cushions so every vowel preserves the original voicebank's
        exact harmonic formants (no WSOLA smearing or -13 dB high-mid loss!).
    """
    import zipfile as _zf
    src_p = Path(raw_source)
    if src_p.is_file() and src_p.suffix.lower() == ".zip":
        ex_dir = stage_dir / "_raw_jp_extract"
        ex_dir.mkdir(parents=True, exist_ok=True)
        with _zf.ZipFile(src_p) as z:
            z.extractall(ex_dir)
        root = ex_dir
    else:
        root = src_p

    art_dir = root / "art"
    sta_dir = root / "sta"
    if not art_dir.is_dir():
        for sub in root.iterdir():
            if sub.is_dir() and (sub / "art").is_dir():
                root = sub
                art_dir = root / "art"
                sta_dir = root / "sta"
                break
    if not art_dir.is_dir():
        raise FileNotFoundError(f"No art/ folder found in Japanese raw source: {raw_source}")

    clips_by_group: Dict[str, List[_RawDDBClip]] = {}
    groups_order: List[str] = []
    skipped = 0
    extracted = 0

    def _read_wav_pcm(wp: Path) -> Optional[Tuple[int, int, bytes]]:
        try:
            with wave.open(str(wp), "rb") as wf:
                return wf.getframerate(), wf.getnchannels(), wf.readframes(wf.getnframes())
        except Exception:
            return None

    def _map_jp_tok(tok: str) -> Optional[str]:
        cl = tok.strip().lstrip("^").replace("%5c", "\\").replace("%5C", "\\")
        return xsampa_to_r2_ja(cl)

    # 1. Load pure STA sustained vowels per pitch suffix (_0, _1, _2, ...)
    if sta_dir.is_dir():
        for wf in sorted(sta_dir.glob("*.wav")):
            parts = wf.stem.rsplit("_", 1)
            tok = parts[0]
            g_sfx = parts[1] if len(parts) == 2 and parts[1].isdigit() else "0"
            gname = f"Pitch{int(g_sfx) + 1}"
            mp = _map_jp_tok(tok)
            if not mp or mp == "sil":
                continue
            info = _read_wav_pcm(wf)
            if info is None:
                continue
            sr, ch, pcm = info
            dur = (len(pcm) // (2 * ch)) / float(sr)
            if dur < 0.05:
                continue
            clip = _prepare_raw_ddb_clip(
                pcm=pcm, sr=sr, ch=ch,
                segs_ph=["sil", mp, "sil"], segs_bnds=[0.0, 0.015, max(0.035, dur - 0.015), dur],
                kind="sta", pitch_val=float(g_sfx), target_dbfs=target_dbfs,
                explicit_starts_sil=False, explicit_ends_sil=False,
            )
            if clip is not None:
                if gname not in clips_by_group:
                    clips_by_group[gname] = []
                    groups_order.append(gname)
                clips_by_group[gname].append(clip)
                extracted += 1

    # 2. Load ART diphones per pitch suffix with Henkan acoustic boundary refinement
    art_wavs = sorted(art_dir.glob("*.wav"))
    if max_samples is not None and max_samples > 0:
        art_wavs = art_wavs[:max_samples]

    for wf in art_wavs:
        parts = wf.stem.rsplit("_", 1)
        raw_toks = parts[0].split()
        g_sfx = parts[1] if len(parts) == 2 and parts[1].isdigit() else "0"
        gname = f"Pitch{int(g_sfx) + 1}"
        if len(raw_toks) < 2:
            skipped += 1
            continue
        flat_ph: List[str] = []
        ok = True
        for rt in raw_toks:
            mp = _map_jp_tok(rt)
            if not mp:
                ok = False
                break
            flat_ph.append(mp)
        if not ok:
            skipped += 1
            continue
        if len(flat_ph) == 2 and flat_ph[0] == flat_ph[1] and flat_ph[0] not in R2_JA_VOWELS:
            skipped += 1
            continue
        info = _read_wav_pcm(wf)
        if info is None:
            skipped += 1
            continue
        sr, ch, pcm = info
        dur = (len(pcm) // (2 * ch)) / float(sr)
        if dur < 0.03:
            skipped += 1
            continue

        if len(flat_ph) == 2 and flat_ph[0] not in R2_JA_VOWELS and flat_ph[0] != "sil" and flat_ph[1] in R2_JA_VOWELS:
            # Direct C -> V diphone: anchor hint at phoneme's real acoustic duration (k/t=45ms, r=55ms, z=60ms, s=100ms, sh=120ms)
            c_hint = min(dur * 0.48, max(0.025, TYPICAL_CONS_DUR_R2.get(flat_ph[0], 0.065)))
            bnds = [0.0, c_hint, dur]
        else:
            flat_w = [0.25 if ph == "sil" else (0.40 if ph not in R2_JA_VOWELS else 1.0) for ph in flat_ph]
            w_sum = sum(flat_w)
            t_cur = 0.0
            bnds = [0.0]
            for wv in flat_w:
                t_cur += dur * (wv / w_sum)
                bnds.append(min(dur, t_cur))
            bnds[-1] = dur
        bnds = _refine_raw_art_boundaries_henkan(pcm, sr, ch, flat_ph, bnds)

        clip = _prepare_raw_ddb_clip(
            pcm=pcm, sr=sr, ch=ch, segs_ph=flat_ph, segs_bnds=bnds,
            kind="art", pitch_val=float(g_sfx), target_dbfs=target_dbfs,
            explicit_starts_sil=(flat_ph[0] == "sil"), explicit_ends_sil=(flat_ph[-1] == "sil"),
        )
        if clip is not None:
            if gname not in clips_by_group:
                clips_by_group[gname] = []
                groups_order.append(gname)
            clips_by_group[gname].append(clip)
            extracted += 1

    if extracted == 0:
        raise RuntimeError("No valid Japanese VOCALOID units extracted.")

    all_jp_clips = [c for g in groups_order for c in clips_by_group[g]]
    groups_order, clips_by_group = _recluster_raw_clips_by_sta_f0(all_jp_clips)

    samples_by_group: Dict[str, List[srb.AnnotatedSample]] = {}
    total_written = 0
    for gname in groups_order:
        smps = _build_exact_vcv_chains_for_group(
            clips=clips_by_group[gname],
            group_name=gname,
            stage_dir=stage_dir,
            target_dbfs=target_dbfs,
            vowels_set=R2_JA_VOWELS,
        )
        samples_by_group[gname] = smps
        total_written += len(smps)

    print(f"[VOCALOID/JP-Direct] Chained {extracted} exact raw Japanese units into {total_written} smooth VCV phrases across {len(groups_order)} pitch layer(s) (skipped {skipped}).")
    return srb.ProjectSpec(
        name=voice_name or src_p.stem,
        language="japanese",
        phoneset="romaji",
        voiced_map={
            "a": True, "i": True, "u": True, "e": True, "o": True, "N": True,
            "b": True, "by": True, "d": True, "dy": True, "g": True, "gy": True,
            "j": True, "m": True, "my": True, "n": True, "ny": True, "r": True,
            "ry": True, "v": True, "vy": True, "w": True, "y": True, "z": True,
            "ch": False, "f": False, "fy": False, "h": False, "hy": False,
            "k": False, "ky": False, "p": False, "py": False, "s": False,
            "sh": False, "t": False, "ts": False, "ty": False,
            "sil": False, "pau": False, "cl": False, "br": False,
        },
        category_map={},
        groups_order=groups_order,
        samples_by_group=samples_by_group,
    )

def _is_raw_mandarin_dir(root: Path) -> bool:
    art_dir = root / "art"
    if not art_dir.is_dir():
        return False
    hits = 0
    for wf in list(art_dir.glob("*.wav"))[:120]:
        stem = wf.stem.rsplit("_", 1)[0]
        for tok in stem.split():
            if tok in ("7", "i%5c", "ts%5c", "s%5c", "i`", "ts`", "s`", "z`", "@N", "iE_n", "y{_n", "AN", "AU"):
                hits += 1
    return hits >= 5



def _refine_raw_art_boundaries_henkan(
    pcm: bytes,
    sr: int,
    ch: int,
    phs: List[str],
    init_bnds: List[float],
) -> List[float]:
    """
    Refines heuristic proportional boundaries on raw-VOCALOID `art/` WAVs (Mandarin / English)
    using Henkan acoustic feature extraction (`_henkan_extract_features` + `_henkan_find_boundary`)
    so every `Sil -> C`, `C -> V`, `V1 -> V2`, and `V -> coda` transition snaps to its true
    acoustic onset/flux peak instead of a blind 50/50 split.
    """
    if len(phs) < 2 or len(init_bnds) != len(phs) + 1:
        return init_bnds
    try:
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            x = x.reshape(-1, ch).mean(axis=1)
        dur = len(x) / float(sr)
        if dur < 0.045:
            return init_bnds
        ft = _henkan_extract_features(x, sr)
        bnds = list(init_bnds)
        for k in range(1, len(phs)):
            p_prev = phs[k - 1]
            p_next = phs[k]
            c_prev = _r2_pclass(p_prev)
            c_next = _r2_pclass(p_next)
            hint = bnds[k]
            # Search window: allow wider acoustic snap on C->V and Sil->C, tighter on compound vowel->coda
            if c_prev == "sil" or c_next == "sil":
                rad_lo, rad_hi = 0.035, 0.035
            elif c_prev != "vowel" and c_next == "vowel":
                # ALL C -> V onsets (stops, fricatives, flaps r/z/w/n/m): let Henkan snap to true vowel onset!
                rad_lo = min(0.055, max(0.012, hint - 0.020))
                rad_hi = min(0.065, max(0.012, (dur - 0.060) - hint))
            else:
                # Vowel-vowel / vowel-coda / C-C: keep near diphone center (+/-25ms)
                rad_lo, rad_hi = 0.025, 0.025
            lo = max(bnds[k - 1] + 0.014, hint - max(0.010, rad_lo))
            hi = min(bnds[k + 1] - 0.014, hint + max(0.010, rad_hi))
            if hi > lo + 0.006:
                t_best, _ = _henkan_find_boundary(ft, c_prev, c_next, hint=hint, lo=lo, hi=hi, y_ph=p_next)
                if bnds[k - 1] + 0.010 < t_best < bnds[k + 1] - 0.010:
                    bnds[k] = float(t_best)
        return bnds
    except Exception:
        return init_bnds

def load_vocaloid_raw_zh_project(
    raw_source: str,
    stage_dir: Path,
    voice_name: Optional[str] = None,
    max_samples: Optional[int] = None,
    target_dbfs: float = -23.0,
) -> srb.ProjectSpec:
    """
    Loads a raw-VOCALOID Mandarin Chinese sample folder or `.zip` (`art/` + `sta/` WAVs,
    such as Hatsune Miku V4 Chinese) into a smooth VCV-chained R2 Mandarin `xsampa` ProjectSpec.
    """
    import zipfile as _zf
    src_p = Path(raw_source)
    if src_p.is_file() and src_p.suffix.lower() == ".zip":
        ex_dir = stage_dir / "_raw_zh_extract"
        ex_dir.mkdir(parents=True, exist_ok=True)
        with _zf.ZipFile(src_p) as z:
            z.extractall(ex_dir)
        root = ex_dir
    else:
        root = src_p

    art_dir = root / "art"
    sta_dir = root / "sta"
    if not art_dir.is_dir():
        # Search one level deep
        for sub in root.iterdir():
            if sub.is_dir() and (sub / "art").is_dir():
                root = sub
                art_dir = root / "art"
                sta_dir = root / "sta"
                break
    if not art_dir.is_dir():
        raise FileNotFoundError(f"No art/ folder found in Mandarin raw source: {raw_source}")

    clips_by_group: Dict[str, List[_RawDDBClip]] = {}
    groups_order: List[str] = []
    skipped = 0
    extracted = 0

    def _read_wav_pcm(wp: Path) -> Optional[Tuple[int, int, bytes]]:
        try:
            with wave.open(str(wp), "rb") as wf:
                return wf.getframerate(), wf.getnchannels(), wf.readframes(wf.getnframes())
        except Exception:
            return None

    # 1. Load STA sustained vowels per pitch suffix (_0, _1, ...)
    if sta_dir.is_dir():
        for wf in sorted(sta_dir.glob("*.wav")):
            parts = wf.stem.rsplit("_", 1)
            tok = parts[0]
            g_sfx = parts[1] if len(parts) == 2 and parts[1].isdigit() else "0"
            gname = f"Pitch{int(g_sfx) + 1}"
            mapped = xsampa_to_r2_zh(tok)
            if not mapped or mapped == ["sil"]:
                continue
            info = _read_wav_pcm(wf)
            if info is None:
                continue
            sr, ch, pcm = info
            dur = (len(pcm) // (2 * ch)) / float(sr)
            if dur < 0.05:
                continue
            if len(mapped) == 1:
                segs_ph = ["sil", mapped[0], "sil"]
                segs_bnds = [0.0, 0.01, max(0.03, dur - 0.01), dur]
            else:
                mid = 0.01 + 0.65 * max(0.02, dur - 0.02)
                segs_ph = ["sil", mapped[0], mapped[1], "sil"]
                segs_bnds = [0.0, 0.01, mid, max(mid + 0.01, dur - 0.01), dur]
            clip = _prepare_raw_ddb_clip(
                pcm=pcm, sr=sr, ch=ch, segs_ph=segs_ph, segs_bnds=segs_bnds,
                kind="sta" if len(mapped) == 1 else "art", pitch_val=float(g_sfx),
                target_dbfs=target_dbfs, explicit_starts_sil=False, explicit_ends_sil=False,
            )
            if clip is not None:
                if gname not in clips_by_group:
                    clips_by_group[gname] = []
                    groups_order.append(gname)
                clips_by_group[gname].append(clip)
                extracted += 1

    # 2. Load ART diphones per pitch suffix (_0, _1, ...)
    art_wavs = sorted(art_dir.glob("*.wav"))
    if max_samples is not None and max_samples > 0:
        art_wavs = art_wavs[:max_samples]

    for wf in art_wavs:
        parts = wf.stem.rsplit("_", 1)
        raw_toks = parts[0].split()
        g_sfx = parts[1] if len(parts) == 2 and parts[1].isdigit() else "0"
        gname = f"Pitch{int(g_sfx) + 1}"
        if len(raw_toks) < 2:
            skipped += 1
            continue
        mapped_list: List[List[str]] = []
        ok = True
        for rt in raw_toks:
            mp = xsampa_to_r2_zh(rt)
            if not mp:
                ok = False
                break
            mapped_list.append(mp)
        if not ok:
            skipped += 1
            continue

        info = _read_wav_pcm(wf)
        if info is None:
            skipped += 1
            continue
        sr, ch, pcm = info
        dur = (len(pcm) // (2 * ch)) / float(sr)
        if dur < 0.03:
            skipped += 1
            continue

        # Flatten tokens with position-aware initial hints (refined acoustically by Henkan below!):
        # - Leading compound token (e.g. a_n -> a): tail of coda dominates (30% nucleus, 70% coda)
        # - Trailing compound token (e.g. l -> aI): nucleus dominates (65% nucleus, 35% coda)
        flat_ph: List[str] = []
        flat_w: List[float] = []
        for t_idx, mp in enumerate(mapped_list):
            if len(mp) == 1:
                flat_ph.append(mp[0])
                flat_w.append(0.30 if mp[0] == "sil" else (0.45 if mp[0] not in R2_ZH_VOWELS else 1.0))
            else:
                flat_ph.extend(mp)
                if t_idx == 0 and len(mapped_list) >= 2:
                    flat_w.extend([0.30, 0.70])
                else:
                    flat_w.extend([0.65, 0.35])

        # Also add 'j'/'w' glide variant when Sil -> i*/y* or Sil -> u* (needed by mandarin-xsampa-dict.txt!)
        variants = [(flat_ph, flat_w)]
        if len(flat_ph) >= 2 and flat_ph[0] == "sil":
            nxt = flat_ph[1]
            if nxt in ("ia", "iA", "iAU", "ie", "iE", "iU", "i@U", "y{", "yE", "i", "y"):
                variants.append((["sil", "j"] + flat_ph[1:], [0.25, 0.25] + flat_w[1:]))
            elif nxt in ("ua", "uA", "u@", "ue", "uo", "u"):
                variants.append((["sil", "w"] + flat_ph[1:], [0.25, 0.25] + flat_w[1:]))

        for v_ph, v_w in variants:
            w_sum = sum(v_w)
            t_cur = 0.0
            bnds = [0.0]
            for wv in v_w:
                t_cur += dur * (wv / w_sum)
                bnds.append(min(dur, t_cur))
            bnds[-1] = dur
            bnds = _refine_raw_art_boundaries_henkan(pcm, sr, ch, v_ph, bnds)
            starts_sil = (v_ph[0] == "sil")
            ends_sil = (v_ph[-1] == "sil")
            clip = _prepare_raw_ddb_clip(
                pcm=pcm, sr=sr, ch=ch, segs_ph=v_ph, segs_bnds=bnds,
                kind="art", pitch_val=float(g_sfx), target_dbfs=target_dbfs,
                explicit_starts_sil=starts_sil, explicit_ends_sil=ends_sil,
            )
            if clip is not None:
                if gname not in clips_by_group:
                    clips_by_group[gname] = []
                    groups_order.append(gname)
                clips_by_group[gname].append(clip)
                extracted += 1

    if extracted == 0:
        raise RuntimeError("No valid Mandarin VOCALOID units extracted.")

    all_zh_clips = [c for g in groups_order for c in clips_by_group[g]]
    groups_order, clips_by_group = _recluster_raw_clips_by_sta_f0(all_zh_clips)

    # Chain each pitch layer into smooth VCV phrases
    samples_by_group: Dict[str, List[srb.AnnotatedSample]] = {}
    total_written = 0
    for gname in groups_order:
        smps = _build_exact_vcv_chains_for_group(
            clips=clips_by_group[gname],
            group_name=gname,
            stage_dir=stage_dir,
            target_dbfs=target_dbfs,
            vowels_set=R2_ZH_VOWELS,
        )
        samples_by_group[gname] = smps
        total_written += len(smps)

    print(f"[VOCALOID/ZH] Chained {extracted} Mandarin units into {total_written} smooth VCV phrases across {len(groups_order)} pitch layer(s) (skipped {skipped}).")
    return srb.ProjectSpec(
        name=voice_name or src_p.stem,
        language="mandarin",
        phoneset="xsampa",
        voiced_map=_ZH_XSAMPA_VOICED_MAP,
        category_map={},
        groups_order=groups_order,
        samples_by_group=samples_by_group,
    )




def _write_mono16_wav(path: Path, x: np.ndarray, sr: int = 44100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(x * 32767.0, -32768.0, 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())


# =============================================================================
# 2. Pure-Python VOCALOID V2/V3/V4/V5 .ddi / .ddb Tree Reader (Zero Deps)
# =============================================================================

_DDI_SMS2 = b"SMS2"
_DDI_DBS0 = b"DBS\x00"
_DDI_CONTAINERS = {
    b"ARR ", b"DBV ", b"TDB ", b"NAT ", b"NRL ", b"NTN ", b"STA ", b"VIB ", b"ART ", b"TMM ", b"TMF ",
    b"ARTu", b"STAu", b"NATu", b"NRLu", b"NTNu", b"VIBu", b"VQMu",
    b"ARTp", b"ARTx", b"STAp", b"NATp", b"NRLp", b"NTNp", b"VIBp", b"VQMp",
    b"VQM ", b"DBS ", b"DBSe", _DDI_DBS0, b"ARR2", b"ARR3", b"ARR4",
}
_DDI_LEAVES = {
    b"EMPT", b"CODB", b"VIs ", b"ENV ", b"HMM ", b"PHDC", b"PHG2", b"PHG ",
    b"RESO", b"FRM2", b"FRM ", b"SMS2", b"SMS ", b"GEN ", b"GTRK", b"RGN ",
}
_DDI_TOPS = {b"DBS ", b"DBSe", _DDI_DBS0, b"ARR2", b"ARR3", b"ARR4"}
_DDI_PARTS = {b"ARTp", b"ARTx", b"STAp", b"NATp", b"NRLp", b"NTNp", b"VIBp", b"VQMp"}
_DDI_UNITS = {b"ARTu", b"STAu", b"NATu", b"NRLu", b"NTNu", b"VIBu", b"VQMu"}


class _DDIFormatError(Exception):
    pass


class _DDIStream:
    def __init__(self, data: bytes, version: int = 2, compact: int = 0, engine: int = 4) -> None:
        self.d = data
        self.p = 0
        self.engine = engine
        self.version = version
        self.compact = compact
        self.sms = _DDI_SMS2

    def take(self, n: int) -> bytes:
        if n < 0 or self.p + n > len(self.d):
            raise _DDIFormatError(f"read past end at 0x{self.p:x} (+{n})")
        b = self.d[self.p : self.p + n]
        self.p += n
        return b

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self.take(4))[0]

    def string(self) -> bytes:
        n = self.i32()
        return self.take(n) if n > 0 else b""


class _DDINode:
    def __init__(self) -> None:
        self.tag: bytes = b""
        self.body: bytes = b""
        self.post: bytes = b""
        self.name: bytes = b""
        self.stub: bool = False
        self.version: Optional[int] = None
        self.children: List["_DDINode"] = []

    @property
    def label(self) -> str:
        return self.name[4:].decode("latin1", errors="ignore") if len(self.name) >= 4 else ""


def _ddi_header(r: _DDIStream) -> bytes:
    r.take(8)
    tag = r.take(4)
    r.take(4)
    return tag


def _ddi_read_stub(r: _DDIStream) -> _DDINode:
    n = _DDINode()
    n.tag = _ddi_header(r)
    n.stub = True
    ns = r.p
    r.string()
    n.name = r.d[ns : r.p]
    return n


def _ddi_top_body(r: _DDIStream, n: _DDINode) -> None:
    if n.tag in (b"DBS ", b"DBSe") and r.engine >= 3:
        n.version = r.u32()
        r.version = n.version
    ps = r.p
    tag = r.take(4)
    size = r.u32()
    if tag != b"PHDC" or size < 8:
        raise _DDIFormatError(f"expected PHDC at 0x{ps:x}, found {tag!r}")
    r.p = ps
    r.take(size)
    if n.tag == b"ARR2" or (r.engine >= 3 and n.tag in (b"ARR3", b"ARR4", b"DBSe")):
        r.take(0x104)


def _ddi_container_body(r: _DDIStream, tag: bytes) -> None:
    if tag in (b"ART ", b"TMM "):
        r.take(4)
    elif tag == b"TMF ":
        r.take(8)
        _ddi_read_object(r)
    elif tag in _DDI_UNITS:
        r.take(4)
        if tag == b"ARTu":
            r.take(16)
        elif tag == b"STAu":
            r.take(8)
    elif tag in _DDI_PARTS:
        r.take(8 + 2 + 4)
        r.take(8 if r.compact else 16)
        if tag == b"STAp":
            r.take(4)
        elif tag == b"NTNp":
            r.take(12)
        elif tag == b"VIBp":
            f = r.u32()
            for bit in (1, 2, 4, 8):
                if f & bit:
                    r.take(4)
            _ddi_read_object(r)


def _ddi_part_post(r: _DDIStream, tag: bytes) -> None:
    if tag in (b"ARTp", b"ARTx") and r.version > 2:
        n = r.u32()
        r.take(8 * n)
        r.take(4 + 2 + 4 + 8 + 8)
        m = r.u32()
        r.take(16 * m)
        return
    r.take(4)
    n = r.u32()
    r.take(8 * n)
    r.take(4 + 2 + 4 + 8 + 16)
    if tag == b"ARTx":
        r.take(8)


def _ddi_flags_struct(r: _DDIStream) -> None:
    f = r.u32()
    for bit, sz in (
        (1, 4), (2, 4), (4, 4), (8, 4), (0x10, 4), (0x20, 4), (0x40, 4), (0x80, 4), (0x100, 4),
        (0x200, 4), (0x400, 0xA0), (0x800, 0xA0), (0x1000, 0x50), (0x2000, 0x50), (0x4000, 4),
        (0x8000, 4), (0x10000, 4), (0x20000, 4), (0x40000, 4), (0x80000, 4),
    ):
        if f & bit:
            r.take(sz)


def _ddi_frame(r: _DDIStream, tag: bytes) -> None:
    r.take(4 + 8)
    lo, hi = (r.u32(), 0) if tag == b"FRM " else (r.u32(), r.u32())
    if lo & 7:
        n = r.i32()
        if n >= 1:
            each = 1 if (lo & 0x40000000) else 4
            for bit in (2, 1, 4):
                if lo & bit:
                    r.take(n * each)
    if lo & 0x30:
        m = r.i32()
        each = 1 if (lo & 0x20000000) else 4
        if not (lo & 0x20):
            r.take(m * 4)
        else:
            if lo & 0x10:
                r.take(m * each)
            r.take(m * each)
    if lo & 0x40:
        k = r.i32()
        if k > 0:
            r.take(k * 2)
    for bit in (0x200, 0x100000, 0x400, 0x800, 0x1000):
        if lo & bit:
            r.take(4)
    if lo & 0x2000:
        _ddi_flags_struct(r)
        r.take(1)
    if hi & 8:
        r.take(0x34)
    if hi & 0x20:
        _ddi_read_object(r)
    if lo & 0x8000000:
        r.take(0x174 + 0x4C + 0x4C)
    if lo & 0x4000:
        r.take(0x1C + 7)
    if hi & 1:
        r.take(4 * r.i32())
    if hi & 2:
        k = r.i32()
        r.take(8 * k + 0x60 + 8)
    if hi & 4:
        r.take(4 * r.i32())
    if lo & 0x10000:
        k = r.i32()
        if k > 0:
            r.take(4 * k)
    if lo & 0x40000:
        r.take(1)
    if lo & 0x80000:
        r.take(4)
    if lo & 0x200000:
        k = r.i32()
        if k > 0:
            r.take(0x18 * k)
    if lo & 0x400000:
        r.take(4)
        if r.sms == _DDI_SMS2:
            r.take(4)
        r.take(4)
        k = r.i32()
        if k > 0:
            r.take(0x18 * k)
    for bit in (0x80, 0x100, 0x20000, 0x800000):
        if lo & bit:
            _ddi_read_object(r)


def _ddi_leaf_body(r: _DDIStream, tag: bytes) -> None:
    if tag in (b"EMPT", b"RESO"):
        return
    if tag in (b"FRM2", b"FRM "):
        _ddi_frame(r, tag)
    elif tag == b"VIs ":
        f = r.u32()
        for bit, sz in (
            (1, 4), (2, 1), (4, 8), (8, 8), (0x10, 4), (0x20, 4), (0x40, 4), (0x80, 4),
            (0x100, 4), (0x200, 4), (0x400, 4), (0x800, 4), (0x1000, 4),
        ):
            if f & bit:
                r.take(sz)
        if f & 0x2000:
            _ddi_read_object(r)
    elif tag == b"ENV ":
        r.take(4)
        n = r.i32()
        r.take(12)
        r.take(max(n, 0))
    elif tag == b"HMM ":
        n, m = r.i32(), r.i32()
        counts = struct.unpack(f"<{m}i", r.take(4 * m)) if m > 0 else ()
        if n > 0:
            r.take(n * n * 8)
            for c in counts:
                if c > 0:
                    r.take(n * c * 8)
            r.take(n * 8)
    elif tag == b"CODB":
        for _ in range(5):
            n = r.i32()
            if n >= 1:
                r.take(n * 8)
            m = r.i32()
            if m > 0:
                r.take(m * max(n, 0) * 8)
    elif tag == b"PHDC":
        flags, count = r.u32(), r.i32()
        envs = []
        for _ in range(count):
            r.take(18 + 4)
            a, b = r.u32(), r.u32()
            r.take(1)
            envs.append((a, b))
        if flags & 2:
            for a, b in envs:
                _ddi_read_object(r)
                if a:
                    _ddi_read_object(r)
                if b:
                    _ddi_read_object(r)
        if flags & 1:
            _ddi_read_object(r)
        if flags & 4:
            _ddi_read_object(r)
        if not r.compact:
            for _ in range(r.i32()):
                r.take(0x20)
                r.take(16 * r.i32())
    elif tag in (b"PHG2", b"PHG "):
        for _ in range(r.i32()):
            r.string()
            for _ in range(r.i32()):
                r.take(4)
                r.string()
            if tag == b"PHG2":
                f = r.u32()
                if f & 1:
                    _ddi_read_object(r)
    else:
        raise _DDIFormatError(f"no reader for {tag!r} at 0x{r.p:x}")


def _ddi_read_object(r: _DDIStream, top: bool = False) -> _DDINode:
    start = r.p
    tag = _ddi_header(r)
    n = _DDINode()
    n.tag = tag
    if tag in _DDI_CONTAINERS:
        named, stubs = r.u32(), r.u32()
        is_stubs = (named == 0 and stubs != 0)
        bs = r.p
        if top or tag in _DDI_TOPS:
            _ddi_top_body(r, n)
        else:
            _ddi_container_body(r, tag)
        n.body = r.d[bs : r.p]
        cnt = r.u32()
        for _ in range(cnt):
            n.children.append(_ddi_read_stub(r) if is_stubs else _ddi_read_object(r))
    elif tag in _DDI_LEAVES:
        bs = r.p
        _ddi_leaf_body(r, tag)
        n.body = r.d[bs : r.p]
    else:
        raise _DDIFormatError(f"unknown object {tag!r} at 0x{start:x}")
    ps = r.p
    if tag in _DDI_PARTS:
        _ddi_part_post(r, tag)
    n.post = r.d[ps : r.p]
    ns = r.p
    if not (top or tag in _DDI_TOPS):
        r.string()
    n.name = r.d[ns : r.p]
    return n


def parse_vocaloid_ddi_auto(data: bytes) -> Tuple[_DDINode, int]:
    """Parses any VOCALOID V2, V3, V4, or V5 (non-AI) `.ddi` file automatically."""
    last_err: Optional[Exception] = None
    for engine, compact in ((4, 0), (4, 1), (2, 0), (2, 1)):
        try:
            r = _DDIStream(data, version=2, compact=compact, engine=engine)
            root = _ddi_read_object(r, top=True)
            if r.p == len(data):
                return root, r.version
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Could not parse VOCALOID .ddi (tried V2/V3/V4/V5 release & compact): {last_err}")


def _stream_reverse_search(fp: io.BufferedReader, needle: bytes, offset: int, limit: int = 0x8000) -> int:
    start = max(0, offset - limit)
    fp.seek(start)
    chunk = fp.read(offset - start)
    idx = chunk.rfind(needle)
    return -1 if idx < 0 else start + idx


def _read_ddb_snd_chunk(ddb_fp: io.BufferedReader, snd_offset: int) -> Optional[Tuple[int, int, bytes]]:
    """Reads a VOCALOID `SND ` PCM chunk at `snd_offset` -> `(sample_rate, channels, pcm_bytes)`."""
    if snd_offset < 0:
        return None
    ddb_fp.seek(snd_offset)
    if ddb_fp.read(4) != b"SND ":
        return None
    snd_length = int.from_bytes(ddb_fp.read(4), "little")
    snd_sr = int.from_bytes(ddb_fp.read(4), "little")
    snd_ch = int.from_bytes(ddb_fp.read(2), "little")
    _ = ddb_fp.read(4)
    if snd_length <= 18 or snd_sr < 8000 or snd_ch not in (1, 2):
        return None
    pcm = ddb_fp.read(snd_length - 18)
    return snd_sr, snd_ch, pcm


def _extract_part_info(part: _DDINode, ddi_version: int) -> Optional[dict]:
    """Extracts `(pitch1, snd_offset, snd_start_offset, frame_align)` from an `ARTp`/`ARTx`/`STAp` node."""
    if part.stub or len(part.body) < 14 or len(part.post) < 22:
        return None
    pitch1 = struct.unpack_from("<f", part.body, 10)[0]
    post = part.post
    if part.tag in (b"ARTp", b"ARTx") and ddi_version > 2:
        n = struct.unpack_from("<I", post, 0)[0]
        o = 4 + 8 * n
        if o + 30 > len(post):
            return None
        _fs, _chf, _sid, w_start, w_end, m = struct.unpack_from("<IHIQQI", post, o)
        falign = []
        for k in range(m):
            ro = o + 30 + 16 * k
            if ro + 16 <= len(post):
                s0, e0, s1, e1 = struct.unpack_from("<4i", post, ro)
                falign.append({"start": s0, "end": e0, "start2": s1, "end2": e1})
        return {
            "pitch1": float(pitch1),
            "snd_offset": max(0, int(w_start) - 0x12),
            "snd_start_offset": max(0, int(w_end) - 0x12),
            "frame_align": falign,
        }
    else:
        # V2 ARTp/ARTx OR any-version STAp
        hdr0, n = struct.unpack_from("<II", post, 0)
        o = 8 + 8 * n
        if o + 18 > len(post):
            return None
        _fs, _chf, _sid, snd_off = struct.unpack_from("<IHIQ", post, o)
        falign = []
        if part.tag in (b"ARTp", b"ARTx") and o + 34 <= len(post):
            # V2 ARTp tail4i = (t0, t1, t2, t3): t0 is transition start (0 on all C->V),
            # t1 = t3 - 1 (phone1 end), t2 = transition end, t3 == hdr0 is the EXACT
            # phone1/phone2 boundary frame (in 256-sample EpR frames, symmetric 4-frame window pad).
            _t0, _t1, _t2, t3 = struct.unpack_from("<4i", post, o + 18)
            v2_split_fr = int(t3) if 0 < t3 < n else (int(hdr0) if 0 < hdr0 < n else 0)
            if v2_split_fr > 0:
                falign.append({
                    "v2_split": v2_split_fr,
                    "v2_n_frames": int(n),
                    "v2_t0": int(_t0),
                    "v2_t2": int(_t2),
                })
        return {
            "pitch1": float(pitch1),
            "snd_offset": max(0, int(snd_off) - (0x12 if part.tag != b"STAp" else 0)),
            "snd_start_offset": max(0, int(snd_off) - (0x12 if part.tag != b"STAp" else 0)),
            "frame_align": falign,
        }


def _fast_wav_f0_hz(x: np.ndarray, sr: int = 44100) -> float:
    """Accurate YIN CMND F0 detector (Hz) on the loudest vocal window — avoids octave-doubling."""
    if len(x) < int(0.04 * sr):
        return 0.0
    # Downsample 2x if >= 44.1k for speed (~22.05 kHz is plenty for 75..900 Hz F0)
    if sr >= 40000:
        xd = x[::2].astype(np.float64)
        srd = sr / 2.0
    else:
        xd = x.astype(np.float64)
        srd = float(sr)

    win = min(len(xd), int(0.075 * srd))
    if win < 256:
        return 0.0
    step = max(1, win // 4)
    best_e = -1.0
    best_s = 0
    for s in range(0, len(xd) - win + 1, step):
        seg = xd[s : s + win]
        e = float(np.mean(seg * seg))
        if e > best_e:
            best_e = e
            best_s = s
    if best_e < 1e-5:
        return 0.0

    seg = xd[best_s : best_s + win]
    seg = seg - np.mean(seg)
    w = len(seg) // 2
    max_tau = min(w - 1, int(srd / 75.0))
    min_tau = max(2, int(srd / 900.0))
    if max_tau <= min_tau:
        return 0.0

    # Fast FFT-based YIN difference function d(tau)
    nfft = 1 << int(math.ceil(math.log2(len(seg) * 2)))
    f_x = np.fft.rfft(seg[:w], n=nfft)
    f_all = np.fft.rfft(seg, n=nfft)
    # Cross-correlation r(tau) = sum_{j=0}^{w-1} seg[j] * seg[j + tau]
    acf = np.fft.irfft(np.conj(f_x) * f_all, n=nfft)[: max_tau + 1]
    sq = seg * seg
    csq = np.concatenate([[0.0], np.cumsum(sq)])
    e0 = csq[w]
    e_tau = csq[w : w + max_tau + 1] - csq[: max_tau + 1]
    diff = np.maximum(0.0, e0 + e_tau - 2.0 * acf)

    # Cumulative Mean Normalized Difference (CMND)
    cmnd = np.ones(max_tau + 1, dtype=np.float64)
    running = np.cumsum(diff[1:])
    taus = np.arange(1, max_tau + 1, dtype=np.float64)
    nz = running > 1e-12
    cmnd[1:][nz] = diff[1:][nz] * taus[nz] / running[nz]

    # Pick FIRST local minimum below threshold (eliminates octave/subharmonic jumps!)
    tau_best = -1
    for thresh in (0.15, 0.25):
        for t in range(min_tau, max_tau):
            if cmnd[t] < thresh and cmnd[t] <= cmnd[t - 1] and cmnd[t] <= cmnd[t + 1]:
                tau_best = t
                break
        if tau_best > 0:
            break
    if tau_best < 0:
        sub = cmnd[min_tau:max_tau]
        k = int(np.argmin(sub))
        if sub[k] > 0.35:
            return 0.0
        tau_best = min_tau + k

    # Parabolic interpolation around tau_best
    if 1 <= tau_best < max_tau:
        y0, y1, y2 = cmnd[tau_best - 1], cmnd[tau_best], cmnd[tau_best + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            tau_best = tau_best + 0.5 * (y0 - y2) / denom
    return float(srd / max(1.0, tau_best))


def _level_vocal_array(
    x: np.ndarray,
    sr: int,
    target_dbfs: float = -26.0,
    level_envelope: bool = True,
) -> Optional[np.ndarray]:
    """
    Levels vocal audio to studio-safe active-frame RMS (`target_dbfs`, default -26.0 dBFS),
    smoothly tames sustained-vowel volume swells (crescendo/decrescendo), and enforces a
    transparent soft peak ceiling at 0.38 so SynthV R2 renders at clean -17..-18 dBFS with 0 clips.
    """
    if len(x) < int(0.030 * sr):
        return None
    x = x.astype(np.float32, copy=True)
    x -= np.float32(np.mean(x))

    # 1. Measure active-frame RMS (top 40% of 10ms frames) so consonants/silence don't skew gain
    hop = max(64, int(0.010 * sr))
    n_f = len(x) // hop
    if n_f >= 3:
        frm_e = np.sqrt(np.mean(x[: n_f * hop].reshape(n_f, hop) ** 2, axis=1))
        top_e = np.sort(frm_e)[int(n_f * 0.60) :]
        act_rms = float(np.median(top_e)) if len(top_e) > 0 else float(np.sqrt(np.mean(x ** 2)))
    else:
        frm_e = None
        act_rms = float(np.sqrt(np.mean(x ** 2)))

    if act_rms < 1e-4:
        return None

    target_rms = 10.0 ** (target_dbfs / 20.0)
    # Wide downward attenuation (-24 dB) so peak-normalized 0.89 WAVs drop cleanly to -26 dBFS
    gain = max(0.06, min(4.0, target_rms / act_rms))
    x *= np.float32(gain)

    # 2. Gentle per-frame envelope leveling on active frames (tames diamond/mountain swells on STA/long vowels)
    if level_envelope and n_f >= 12:
        frm_e2 = np.sqrt(np.mean(x[: n_f * hop].reshape(n_f, hop) ** 2, axis=1))
        # Smooth envelope with 70 ms moving average
        k_win = min(7, n_f)
        ker = np.ones(k_win, dtype=np.float32) / float(k_win)
        env = np.convolve(frm_e2, ker, mode="same")
        # Only level frames that are genuinely vocal (> 35% of target RMS) so quiet consonants stay natural
        active_thr = target_rms * 0.35
        fgain = np.ones(n_f, dtype=np.float32)
        act_m = env > active_thr
        if np.any(act_m):
            # 70% compression toward target_rms, clamped to [-9 dB, +5 dB]
            ratio = (target_rms / np.maximum(env[act_m], 1e-6)) ** 0.70
            fgain[act_m] = np.clip(ratio, 0.35, 1.78)
            # Smooth gain curve across 50 ms to avoid any pumping or zipper artifacts
            k_g = min(5, n_f)
            fgain = np.convolve(fgain, np.ones(k_g, dtype=np.float32) / float(k_g), mode="same")
            t_frm = (np.arange(n_f, dtype=np.float32) + 0.5) * hop
            t_smp = np.arange(len(x), dtype=np.float32)
            sample_gain = np.interp(t_smp, t_frm, fgain).astype(np.float32)
            x *= sample_gain

    # 3. Transparent soft peak ceiling at 0.38 (knee 0.30 + 0.08 headroom -> impossible to clip!)
    knee = np.float32(0.30)
    head = np.float32(0.08)
    ax = np.abs(x)
    over = ax > knee
    if np.any(over):
        x = np.where(over, np.sign(x) * (knee + head * np.tanh((ax - knee) / head)), x)

    return x


def _condition_ddb_pcm(
    pcm: bytes,
    sr: int,
    ch: int,
    segs_ph: List[str],
    segs_bnds: List[float],
    target_dbfs: float = -26.0,
    pad_sec: float = 0.060,
    fade_sec: float = 0.012,
) -> Optional[Tuple[np.ndarray, int, List[str], List[float]]]:
    """
    Conditions raw VOCALOID .ddb PCM so it behaves like clean studio recordings in SynthV R2:
      1. Converts to mono float32 (preserving sample rate) & removes DC offset.
      2. Normalizes active vocal RMS strictly to -26.0 dBFS + gently levels sustained-vowel
         volume swells (cures brickwall clipping & diamond waveform swells!).
      3. Applies a soft peak ceiling (0.38) + 12 ms cosine fade-in/out + 60 ms silence padding
         on both ends (fixes hard edge clicks & choppy unit seams!).
    """
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    x = x - np.float32(np.mean(x))
    if len(x) < int(0.045 * sr):
        return None

    _has_vowel_prep = any((p in R2_JA_VOWELS) or (p in R2_EN_VOWELS) or (p in R2_ZH_VOWELS) for p in segs_ph)
    _eff_prep_db = target_dbfs if _has_vowel_prep else (target_dbfs - 14.0)
    x = _level_vocal_array(x, sr=sr, target_dbfs=_eff_prep_db, level_envelope=False)
    if x is None:
        return None

    # Smooth cosine fade-in / fade-out at clip edges
    fn = min(int(round(fade_sec * sr)), len(x) // 4)
    if fn > 2:
        t_f = np.linspace(0.0, math.pi, fn, dtype=np.float32)
        ramp = np.float32(0.5) * (np.float32(1.0) - np.cos(t_f))
        x[:fn] *= ramp
        x[-fn:] *= ramp[::-1]

    # Add clean silence padding on both ends and shift boundaries
    pad_n = int(round(pad_sec * sr))
    padded = np.concatenate([np.zeros(pad_n, dtype=np.float32), x, np.zeros(pad_n, dtype=np.float32)])
    total_padded = len(padded) / float(sr)

    new_ph = list(segs_ph)
    new_bnds = [b + pad_sec for b in segs_bnds]
    if new_ph[0] == "sil":
        new_bnds[0] = 0.0
    else:
        new_ph.insert(0, "sil")
        new_bnds.insert(0, 0.0)
    if new_ph[-1] == "sil":
        new_bnds[-1] = total_padded
    else:
        new_ph.append("sil")
        new_bnds.append(total_padded)

    if len(new_bnds) != len(new_ph) + 1 or any(new_bnds[k] <= new_bnds[k - 1] for k in range(1, len(new_bnds))):
        return None
    return padded, sr, new_ph, new_bnds



_VOICED_CONSONANTS_R2 = frozenset({
    "b", "by", "d", "dy", "g", "gy", "j", "m", "my", "n", "ny",
    "r", "ry", "v", "vy", "w", "y", "z",
})


@dataclass
class _RawDDBClip:
    """In-memory leveled `.ddb` unit with exact `.ddi` phoneme boundaries (no sil padding yet)."""
    audio: np.ndarray      # float32 mono at 44100 Hz
    sr: int
    phonemes: List[str]    # non-sil phonemes, len >= 1
    boundaries: List[float]  # len == len(phonemes) + 1, starts at 0.0, ends at len(audio)/sr
    kind: str              # "art" or "sta"
    pitch_val: float
    f0_hz: float
    starts_from_sil: bool = False
    ends_with_sil: bool = False


def _resample_to_44k(x: np.ndarray, sr: int) -> Tuple[np.ndarray, int]:
    if sr == srb.SAMPLE_RATE or len(x) < 4:
        return x.astype(np.float32, copy=False), sr
    n_out = max(4, int(round(len(x) * float(srb.SAMPLE_RATE) / float(sr))))
    t_old = np.linspace(0.0, 1.0, len(x), dtype=np.float64)
    t_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    return np.interp(t_new, t_old, x.astype(np.float64)).astype(np.float32), srb.SAMPLE_RATE


def _prepare_raw_ddb_clip(
    pcm: bytes,
    sr: int,
    ch: int,
    segs_ph: List[str],
    segs_bnds: List[float],
    kind: str,
    pitch_val: float,
    target_dbfs: float = -26.5,
    explicit_starts_sil: Optional[bool] = None,
    explicit_ends_sil: Optional[bool] = None,
) -> Optional[_RawDDBClip]:
    """
    Levels a raw `.ddb` unit to studio-safe RMS (-26.5 dBFS) WITHOUT fading out the active
    phoneme edges, strips leading/trailing `sil` while preserving 100% exact `.ddi`
    interior phoneme boundaries, and measures YIN CMND F0.
    """
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if len(x) < int(0.030 * sr):
        return None
    x, sr = _resample_to_44k(x, sr)
    x = _level_vocal_array(x, sr=sr, target_dbfs=target_dbfs, level_envelope=True)
    if x is None:
        return None

    starts_sil = bool(explicit_starts_sil) if explicit_starts_sil is not None else bool(segs_ph and segs_ph[0] == "sil")
    ends_sil = bool(explicit_ends_sil) if explicit_ends_sil is not None else bool(segs_ph and segs_ph[-1] == "sil")

    # Trim leading/trailing sil segments so active phonemes start at 0.0 and end at dur
    i0 = 0
    while i0 < len(segs_ph) and segs_ph[i0] == "sil":
        i0 += 1
    i1 = len(segs_ph)
    while i1 > i0 and segs_ph[i1 - 1] == "sil":
        i1 -= 1
    if i1 <= i0:
        return None

    t0 = max(0.0, float(segs_bnds[i0]))
    t1 = min(len(x) / float(sr), float(segs_bnds[i1]))
    s0 = int(round(t0 * sr))
    s1 = int(round(t1 * sr))
    if s1 - s0 < int(0.020 * sr):
        return None

    sub_x = x[s0:s1].copy()
    sub_dur = len(sub_x) / float(sr)
    sub_ph = list(segs_ph[i0:i1])
    sub_bnds = [max(0.0, min(sub_dur, float(b) - t0)) for b in segs_bnds[i0 : i1 + 1]]
    sub_bnds[0] = 0.0
    sub_bnds[-1] = sub_dur

    # Trim dead leading air before an initial consonant (> 75ms) so stops/fricatives stay crisp (~45-65ms)
    if len(sub_ph) >= 2 and sub_ph[0] not in R2_JA_VOWELS and sub_ph[0] not in R2_EN_VOWELS and sub_ph[0] not in R2_ZH_VOWELS:
        c0_dur = sub_bnds[1] - sub_bnds[0]
        if c0_dur > 0.075:
            hop_c = max(44, int(0.005 * sr))
            c0_n = min(len(sub_x), int(round(c0_dur * sr)))
            pk_all = float(np.max(np.abs(sub_x))) + 1e-12
            nf_c = c0_n // hop_c
            if nf_c >= 4:
                e_c = np.sqrt(np.mean(sub_x[: nf_c * hop_c].reshape(nf_c, hop_c) ** 2, axis=1))
                act_idx = np.flatnonzero(e_c > 0.025 * pk_all)
                if len(act_idx) > 0:
                    trim_t = max(0.0, float(act_idx[0] * hop_c) / float(sr) - 0.015)
                    # Never trim consonant shorter than 42ms
                    trim_t = min(trim_t, c0_dur - 0.042)
                    if trim_t > 0.012:
                        ts_n = int(round(trim_t * sr))
                        sub_x = sub_x[ts_n:].copy()
                        sub_dur = len(sub_x) / float(sr)
                        sub_bnds = [max(0.0, min(sub_dur, b - trim_t)) for b in sub_bnds]
                        sub_bnds[0] = 0.0
                        sub_bnds[-1] = sub_dur
    if len(sub_bnds) != len(sub_ph) + 1 or any(sub_bnds[k] <= sub_bnds[k - 1] + 0.001 for k in range(1, len(sub_bnds))):
        return None

    f0_hz = _fast_wav_f0_hz(sub_x, sr)
    return _RawDDBClip(
        audio=sub_x,
        sr=sr,
        phonemes=sub_ph,
        boundaries=sub_bnds,
        kind=kind,
        pitch_val=pitch_val,
        f0_hz=f0_hz,
        starts_from_sil=starts_sil,
        ends_with_sil=ends_sil,
    )


def _slice_sta_core(sta: _RawDDBClip, target_sec: float = 0.110) -> _RawDDBClip:
    """Extracts the cleanest steady middle `target_sec` from a pitch-matched STA vowel."""
    sr = sta.sr
    x = sta.audio
    n_tot = len(x)
    n_want = min(n_tot, max(int(0.050 * sr), int(round(target_sec * sr))))
    start = max(0, (n_tot - n_want) // 2)
    seg = x[start : start + n_want].copy()
    dur = len(seg) / float(sr)
    return _RawDDBClip(
        audio=seg,
        sr=sr,
        phonemes=[sta.phonemes[0]],
        boundaries=[0.0, dur],
        kind="sta",
        pitch_val=sta.pitch_val,
        f0_hz=sta.f0_hz,
    )



def _recluster_raw_clips_by_sta_f0(
    all_clips: List[_RawDDBClip],
) -> Tuple[List[str], Dict[str, List[_RawDDBClip]]]:
    """
    Re-clusters raw-VOCALOID `sta/` + `art/` clips by TRUE measured acoustic F0 instead of
    unreliable `_0/_1/_2` filename take suffixes (where `art/*_1.wav` can be 3-5 semitones
    away from `sta/*_1.wav`, causing mid-vowel pitch jumps when spliced!).
    Uses the pure `sta/` vowel F0 clusters as exact pitch anchors.
    """
    sta_f0s_by_take: Dict[int, List[float]] = {}
    for c in all_clips:
        if c.kind == "sta" and c.f0_hz > 65.0:
            tk = int(round(c.pitch_val))
            sta_f0s_by_take.setdefault(tk, []).append(float(c.f0_hz))

    # Build distinct pitch centers (>= 1.5 semitones apart) from STA anchors
    raw_centers = sorted(float(np.median(vs)) for vs in sta_f0s_by_take.values() if vs)
    centers: List[float] = []
    for cf in raw_centers:
        if not centers or abs(12.0 * math.log2(cf / centers[-1])) >= 1.5:
            centers.append(cf)

    if len(centers) <= 1:
        return ["Pitch1"], {"Pitch1": list(all_clips)}

    groups_order = [f"Pitch{i + 1}" for i in range(len(centers))]
    by_g: Dict[str, List[_RawDDBClip]] = {g: [] for g in groups_order}
    log_c = [math.log2(cf) for cf in centers]

    for c in all_clips:
        if c.f0_hz > 65.0:
            lf = math.log2(float(c.f0_hz))
            best_i = min(range(len(log_c)), key=lambda i: abs(lf - log_c[i]))
        else:
            # Pure unvoiced clip (no measurable F0): place in take index clamped to valid group
            best_i = max(0, min(len(centers) - 1, int(round(c.pitch_val))))
        by_g[groups_order[best_i]].append(c)

    # Drop any empty groups
    groups_order = [g for g in groups_order if by_g[g]]
    by_g = {g: by_g[g] for g in groups_order}
    hz_str = ", ".join(f"{g}={centers[i]:.1f}Hz({len(by_g[g])})" for i, g in enumerate(groups_order) if i < len(centers))
    print(f"[VOCALOID/F0-Sync] Matched all art+sta clips by true acoustic F0 -> {hz_str}")
    return groups_order, by_g


def _join_two_clips(a: _RawDDBClip, b: _RawDDBClip) -> Optional[_RawDDBClip]:
    """
    Phase-aligned equal-power crossfade joining `a` and `b` on their shared boundary phoneme
    (`a.phonemes[-1] == b.phonemes[0]`), preserving 100% exact `.ddi` transition timestamps!
    """
    if a.sr != b.sr or not a.phonemes or not b.phonemes or a.phonemes[-1] != b.phonemes[0]:
        return None
    sr = a.sr
    shared = a.phonemes[-1]
    is_vowel = (shared in R2_JA_VOWELS) or (shared in R2_EN_VOWELS) or (shared in R2_ZH_VOWELS)
    is_voiced = is_vowel or (shared in _VOICED_CONSONANTS_R2) or bool(_EN_ARPABET_VOICED_MAP.get(shared, False)) or bool(_ZH_XSAMPA_VOICED_MAP.get(shared, False)) or bool(_ES_XSAMPA_VOICED_MAP.get(shared, False))

    dur_a_last = a.boundaries[-1] - a.boundaries[-2]
    dur_b_first = b.boundaries[1] - b.boundaries[0]

    # Prevent consonant doubling (e.g. V->k 65ms + k->u 65ms = 115ms!):
    # Trim `a`'s trailing consonant tail to at most 24ms (preserving the exact V->C coarticulation
    # entry) before crossfading into `b`'s C->V burst/onset so merged consonants stay crisp (45-70ms)!
    a_audio = a.audio
    a_bnds = list(a.boundaries)
    _c_tail_cap = 0.012 if shared in {"r", "ry", "dx", "p", "t", "k", "b", "d", "g", "ky", "py", "ty", "by", "dy", "gy"} else (0.022 if shared in {"m", "n", "my", "ny", "ng"} else 0.028)
    if not is_vowel and dur_a_last > _c_tail_cap and len(a.phonemes) >= 2:
        keep_end_sec = a_bnds[-2] + _c_tail_cap
        keep_n = max(64, min(len(a_audio), int(round(keep_end_sec * sr))))
        a_audio = a_audio[:keep_n]
        a_bnds[-1] = len(a_audio) / float(sr)
        dur_a_last = a_bnds[-1] - a_bnds[-2]

    # Choose smooth crossfade duration:
    # - Vowels: 45ms phase-aligned Hann fade
    # - Voiceless stops: 3.5ms micro-fade inside quiet closure
    # - Voiced stops/taps/affricates: 10ms phase-aligned Hann fade (prevents phase-step snapping!)
    _vless_stops = {"p", "t", "k", "py", "ty", "ky", "ch", "ts", "q", "cl"}
    _voiced_stops = {"b", "d", "g", "by", "dy", "gy", "r", "ry", "dx", "j", "jh", "dz", "tr", "dr"}
    if is_vowel:
        max_xf = 0.045
        frac = 0.65
        min_xf = 0.008
    elif shared in _vless_stops:
        max_xf = 0.0035
        frac = 0.25
        min_xf = 0.0025
    elif shared in _voiced_stops:
        max_xf = 0.010
        frac = 0.45
        min_xf = 0.005
    else:
        max_xf = 0.018
        frac = 0.55
        min_xf = 0.006

    xf_sec = min(max_xf, frac * dur_a_last, frac * dur_b_first)
    xf_n = int(round(max(min_xf, xf_sec) * sr))
    xf_n = max(64, min(xf_n, len(a_audio) // 3, len(b.audio) // 3))

    # Phase-align voiced overlaps via normalized cross-correlation over ~1.5 pitch periods
    lag = 0
    if is_voiced and xf_n >= 64:
        max_lag = min(int(0.006 * sr), max(0, len(b.audio) - xf_n - 64))
        if max_lag >= 8 and xf_n + max_lag < len(b.audio):
            tail_a = a_audio[-xf_n:].astype(np.float64)
            na = float(np.linalg.norm(tail_a)) + 1e-12
            head_b = b.audio[: xf_n + max_lag].astype(np.float64)
            # Vectorized FFT cross-correlation for speed
            nfft = 1 << int(math.ceil(math.log2(len(head_b) + xf_n)))
            cc = np.fft.irfft(np.fft.rfft(head_b, n=nfft) * np.conj(np.fft.rfft(tail_a, n=nfft)), n=nfft)[: max_lag + 1]
            csq = np.concatenate([[0.0], np.cumsum(head_b * head_b)])
            nb = np.sqrt(np.maximum(1e-12, csq[xf_n : xf_n + max_lag + 1] - csq[: max_lag + 1]))
            scores = cc / (na * nb)
            lag = int(np.argmax(scores))

    x_a = a_audio
    x_b = b.audio[lag:] if lag > 0 else b.audio
    if len(x_b) <= xf_n + 8:
        lag = 0
        x_b = b.audio

    # Hann crossfade for phase-aligned voiced (preserves exact 1.0 peak), sqrt(Hann) for unvoiced noise
    t_w = np.linspace(0.0, math.pi, xf_n, dtype=np.float32)
    w_in = np.float32(0.5) * (np.float32(1.0) - np.cos(t_w))
    if is_voiced:
        w_out = np.float32(1.0) - w_in
    else:
        w_out = np.sqrt(np.maximum(np.float32(0.0), np.float32(1.0) - w_in))
        w_in = np.sqrt(np.maximum(np.float32(0.0), w_in))

    # Gentle gain match across the splice seam (+/-6 dB clamp) so quiet tails never pop into loud onsets
    rms_ta = float(np.sqrt(np.mean(x_a[-xf_n:] ** 2) + 1e-12))
    rms_hb = float(np.sqrt(np.mean(x_b[:xf_n] ** 2) + 1e-12))
    if rms_ta > 1e-4 and rms_hb > 1e-4:
        g_seam = max(0.70, min(1.40, rms_ta / rms_hb))
        # Apply gentle gain ramp over the first 25% of x_b to avoid step jumps
        x_b_adj = x_b.copy()
        ramp_n = min(len(x_b_adj), max(xf_n * 2, int(0.035 * sr)))
        g_curve = np.linspace(g_seam, 1.0, ramp_n, dtype=np.float32)
        x_b_adj[:ramp_n] *= g_curve
    else:
        x_b_adj = x_b
    ovl = x_a[-xf_n:] * w_out + x_b_adj[:xf_n] * w_in
    merged_x = np.concatenate([x_a[:-xf_n], ovl, x_b_adj[xf_n:]])
    merged_dur = len(merged_x) / float(sr)

    # Exact shifted boundaries: keep a's boundaries up to start of `shared`, then b's from end of `shared`
    shift_sec = (len(x_a) - xf_n - lag) / float(sr)
    merged_ph = a.phonemes[:-1] + b.phonemes
    merged_bnds = list(a_bnds[:-1]) + [shift_sec + float(tb) for tb in b.boundaries[1:]]
    merged_bnds[0] = 0.0
    merged_bnds[-1] = merged_dur

    if len(merged_bnds) != len(merged_ph) + 1 or any(
        merged_bnds[k] <= merged_bnds[k - 1] + 0.001 for k in range(1, len(merged_bnds))
    ):
        return None

    return _RawDDBClip(
        audio=merged_x,
        sr=sr,
        phonemes=merged_ph,
        boundaries=merged_bnds,
        kind="art",
        pitch_val=a.pitch_val,
        f0_hz=(b.f0_hz if (65.0 <= b.f0_hz <= 1000.0) else a.f0_hz),
        starts_from_sil=a.starts_from_sil,
        ends_with_sil=b.ends_with_sil,
    )


def _finalize_clip_to_wav(
    clip: _RawDDBClip,
    wav_out: Path,
    group_name: str,
    target_dbfs: float = -26.5,
    pad_sec: float = 0.060,
    fade_sec: float = 0.006,
) -> Optional[srb.AnnotatedSample]:
    """Final gentle edge fade + 60 ms silence pad + exact WAV write for a finished VCV chain or STA vowel."""
    sr = clip.sr
    _has_vowel_fin = any((p in R2_JA_VOWELS) or (p in R2_EN_VOWELS) or (p in R2_ZH_VOWELS) for p in clip.phonemes)
    _eff_fin_db = target_dbfs if _has_vowel_fin else (target_dbfs - 14.0)
    x = _level_vocal_array(clip.audio, sr=sr, target_dbfs=_eff_fin_db, level_envelope=False)
    if x is None:
        return None
    # Transparent high-headroom safety ceiling at 0.85..0.95 (zero harmonic waveshaping distortion!)
    knee = np.float32(0.85)
    head = np.float32(0.10)
    ax = np.abs(x)
    over = ax > knee
    if np.any(over):
        x = np.where(over, np.sign(x) * (knee + head * np.tanh((ax - knee) / head)), x)

    _all_v = R2_JA_VOWELS | R2_EN_VOWELS | R2_ZH_VOWELS
    _lead_fade_s = fade_sec if (clip.starts_from_sil or (clip.phonemes and clip.phonemes[0] in _all_v)) else min(fade_sec, 0.002)
    _tail_fade_s = fade_sec if (clip.ends_with_sil or (clip.phonemes and clip.phonemes[-1] in _all_v)) else min(fade_sec, 0.002)
    fn_l = min(int(round(_lead_fade_s * sr)), len(x) // 8)
    fn_r = min(int(round(_tail_fade_s * sr)), len(x) // 8)
    if fn_l > 2:
        t_fl = np.linspace(0.0, math.pi, fn_l, dtype=np.float32)
        x[:fn_l] *= np.float32(0.5) * (np.float32(1.0) - np.cos(t_fl))
    if fn_r > 2:
        t_fr = np.linspace(0.0, math.pi, fn_r, dtype=np.float32)
        x[-fn_r:] *= (np.float32(0.5) * (np.float32(1.0) - np.cos(t_fr)))[::-1]

    pad_n = int(round(pad_sec * sr))
    padded = np.concatenate([np.zeros(pad_n, dtype=np.float32), x, np.zeros(pad_n, dtype=np.float32)])
    total_sec = len(padded) / float(sr)

    phs = ["sil"] + list(clip.phonemes) + ["sil"]
    bnds = [0.0] + [pad_sec + float(b) for b in clip.boundaries] + [total_sec]
    if len(bnds) != len(phs) + 1 or any(bnds[k] <= bnds[k - 1] + 0.0005 for k in range(1, len(bnds))):
        return None

    _write_mono16_wav(wav_out, padded, sr)
    return srb.AnnotatedSample(
        wav_path=wav_out,
        group_name=group_name,
        sample_name=wav_out.stem,
        phonemes=phs,
        boundaries=bnds,
    )


def _build_exact_vcv_chains_for_group(
    clips: List[_RawDDBClip],
    group_name: str,
    stage_dir: Path,
    target_dbfs: float = -26.5,
    max_chain_units: int = 5,
    vowels_set: Optional[set] = None,
) -> List[srb.AnnotatedSample]:
    _vset = vowels_set if vowels_set is not None else R2_JA_VOWELS
    """
    Chains pitch-matched exact-boundary `.ddb` ART diphones into smooth, full-length VCV phrases
    (6-9 units each, ~1.2-2.2s) with phase-aligned crossfades and STA vowel cushions:
      - Preserves 100% exact `.ddi` `frame_align` phoneme boundaries (zero boundary guessing).
      - Shields every interior phoneme from SynthV R2's trailing-silence release taper (-17.4 dB).
      - Pads short interior vowels (< 135 ms) & phrase-edge vowels with pitch-matched STA vowels.
    """
    sta_cands: Dict[str, List[_RawDDBClip]] = {}
    art_clips: List[_RawDDBClip] = []
    for c in clips:
        if c.kind == "sta" and len(c.phonemes) == 1 and c.phonemes[0] in _vset:
            sta_cands.setdefault(c.phonemes[0], []).append(c)
        elif len(c.phonemes) == 2 and c.phonemes[0] == c.phonemes[1] and c.phonemes[0] in _vset:
            # Skip redundant self-vowel V->V units (clean STAp sustained vowels already cover held vowels)
            continue
        else:
            art_clips.append(c)

    # Compute true group median acoustic F0 so outlier-pitch STAp / ARTp units (e.g. D3 in a G3 layer)
    # are NEVER spliced onto a different pitch!
    _art_f0s = [float(c.f0_hz) for c in art_clips if 65.0 <= float(c.f0_hz) <= 1000.0]
    group_med_f0 = float(np.median(_art_f0s)) if _art_f0s else 0.0

    def _pitch_diff_st(f1: float, f2: float) -> float:
        if not (65.0 <= f1 <= 1000.0 and 65.0 <= f2 <= 1000.0):
            return 0.0
        return abs(12.0 * math.log2(f1 / f2))

    sta_by_vowel: Dict[str, _RawDDBClip] = {}
    for v, c_list in sta_cands.items():
        if group_med_f0 > 0.0:
            # Pick the STAp closest in pitch to group_med_f0 (strictly within +/-2.5 semitones!)
            in_range = [c for c in c_list if _pitch_diff_st(float(c.f0_hz), group_med_f0) <= 2.5]
            if not in_range:
                continue
            in_range.sort(key=lambda c: (_pitch_diff_st(float(c.f0_hz), group_med_f0), -len(c.audio)))
            sta_by_vowel[v] = in_range[0]
        else:
            c_list.sort(key=lambda c: -len(c.audio))
            sta_by_vowel[v] = c_list[0]

    used_stems: Dict[str, int] = {}

    def _reclist_wav_name(phs: Sequence[str], fallback: str) -> str:
        core = [p for p in phs if p not in ("sil", "pau", "sp")]
        raw_stem = "_".join(core) if core else fallback
        # Windows-safe filename sanitization while keeping phoneme identity readable
        safe = raw_stem.replace("\\", "bs").replace("/", "_").replace(":", "c").replace("*", "x").replace("?", "q").replace('"', "").replace("<", "").replace(">", "").replace("|", "_")
        safe = re.sub(r"[^A-Za-z0-9_\-`~@']+", "_", safe).strip("_")[:64] or fallback
        cnt = used_stems.get(safe.lower(), 0) + 1
        used_stems[safe.lower()] = cnt
        return f"{safe}.wav" if cnt == 1 else f"{safe}_{cnt}.wav"

    out_samples: List[srb.AnnotatedSample] = []

    # 1. Emit 1 clean pitch-matched STA sustained vowel per vowel in this pitch layer (for held notes!)
    for v_ph, sta_c in sorted(sta_by_vowel.items()):
        sta_long = _slice_sta_core(sta_c, target_sec=min(0.45, len(sta_c.audio) / float(sta_c.sr)))
        smp = _finalize_clip_to_wav(
            sta_long,
            stage_dir / group_name / _reclist_wav_name([v_ph], f"sta_{v_ph}"),
            group_name,
            target_dbfs=target_dbfs,
        )
        if smp is not None:
            out_samples.append(smp)

    # 2. Index ART clips by first_ph for greedy exact-boundary VCV chaining
    by_first: Dict[str, List[int]] = {}
    for idx, c in enumerate(art_clips):
        by_first.setdefault(c.phonemes[0], []).append(idx)

    # Sort each bucket so non-sil-ending units and non-palatal C->{a,u,e,o} come strictly BEFORE palatalized C->i!
    for ph_k, idxs in by_first.items():
        idxs.sort(key=lambda i: (
            1 if (ph_k not in _vset and len(art_clips[i].phonemes) >= 2 and art_clips[i].phonemes[1] == "i") else 0,
            1 if art_clips[i].ends_with_sil else 0,
            0 if art_clips[i].phonemes[-1] in _vset else 1,
        ))

    used = [False] * len(art_clips)

    # Start chains preferring `starts_from_sil` units first, then vowel-starting, then all remaining
    seed_order = sorted(
        range(len(art_clips)),
        key=lambda i: (
            0 if art_clips[i].starts_from_sil else (1 if art_clips[i].phonemes[0] in _vset else 2),
            1 if art_clips[i].ends_with_sil else 0,
        ),
    )

    chain_idx = 0
    for seed_i in seed_order:
        if used[seed_i]:
            continue
        used[seed_i] = True
        cur = art_clips[seed_i]
        chain_anchor_f0 = float(cur.f0_hz) if (65.0 <= float(cur.f0_hz) <= 1000.0) else group_med_f0
        units_in_chain = 1

        # Never splice two separate takes across non-stationary transients (stops, taps, affricates, glides):
        # splicing V->r + r->V bakes a double-tap/rolled "rr", and V->b/d/g/j + b/d/g/j->V doubles bursts!
        # Only glottal/pause markers block chaining; stops/taps now use tight 3.5ms closure-seam V-C-V joins
        # so zero dangling V->C->sil stubs or <15ms clipped stop fragments are left behind!
        _no_splice_stops = {"q", "cl"}
        while units_in_chain < max_chain_units and not cur.ends_with_sil:
            want_ph = cur.phonemes[-1]
            if want_ph in _no_splice_stops:
                break
            cands = by_first.get(want_ph)
            if not cands:
                break
            pick_i = -1
            # Prefer a unit that keeps going if we're still short, or ends cleanly if near max_chain_units
            prefer_end = (units_in_chain >= max_chain_units - 2)
            for ci in cands:
                if used[ci]:
                    continue
                _cand_f0 = float(art_clips[ci].f0_hz)
                if _pitch_diff_st(float(cur.f0_hz), _cand_f0) > 1.1 or _pitch_diff_st(chain_anchor_f0, _cand_f0) > 1.2:
                    continue
                if len(art_clips[ci].phonemes) >= 2 and art_clips[ci].phonemes[1] == want_ph:
                    continue
                # Never splice a non-palatalized V->C onto a palatalized C->i (prevents u->n->i turning "boku no" into "boku nyo"!)
                if want_ph not in _vset and len(art_clips[ci].phonemes) >= 2 and art_clips[ci].phonemes[1] == "i":
                    continue
                if prefer_end and art_clips[ci].ends_with_sil:
                    pick_i = ci
                    break
                if pick_i < 0:
                    pick_i = ci
                    if not prefer_end:
                        break
            if pick_i < 0:
                break

            nxt = art_clips[pick_i]
            # If joining on a vowel and combined vowel would be short (< 135 ms), splice a 95 ms STA cushion!
            joined: Optional[_RawDDBClip] = None
            _en_diphthongs = {"ay", "ey", "oy", "aw", "ow"}
            if want_ph in _vset and want_ph not in _en_diphthongs and want_ph in sta_by_vowel:
                dur_a_last = cur.boundaries[-1] - cur.boundaries[-2]
                dur_b_first = nxt.boundaries[1] - nxt.boundaries[0]
                # Only insert STAu cushion when combined ARTu vowel is genuinely tiny (< 110ms):
                # STAu has a different recording timbre than ARTu in VOCALOID4 (e.g. Luka/Rin),
                # so chaining ARTu -> ARTu directly avoids mid-vowel ART->STA->ART timbre jumps!
                if dur_a_last + dur_b_first < 0.110:
                    sta_mid = _slice_sta_core(sta_by_vowel[want_ph], target_sec=0.110)
                    tmp = _join_two_clips(cur, sta_mid)
                    if tmp is not None:
                        joined = _join_two_clips(tmp, nxt)
            if joined is None:
                joined = _join_two_clips(cur, nxt)
            if joined is None:
                break

            used[pick_i] = True
            cur = joined
            units_in_chain += 1

        # Never let a chain end on a dangling continuant consonant (e.g. e->n->sil, o->s->sil),
        # while still respecting _no_splice_stops so short 11ms VOCALOID stops never get smeared across V1->C->V2!
        if cur.phonemes[-1] not in _vset and cur.phonemes[-1] not in _no_splice_stops and not cur.ends_with_sil:
            last_c = cur.phonemes[-1]
            c_cands = by_first.get(last_c) or []
            for ci in c_cands:
                if art_clips[ci].phonemes[-1] in _vset and art_clips[ci].phonemes[-1] != "i" and not art_clips[ci].starts_from_sil and _pitch_diff_st(float(cur.f0_hz), float(art_clips[ci].f0_hz)) <= 1.2 and _pitch_diff_st(chain_anchor_f0, float(art_clips[ci].f0_hz)) <= 1.2:
                    joined_close = _join_two_clips(cur, art_clips[ci])
                    if joined_close is not None:
                        cur = joined_close
                        break

        # Protect phrase edges from Silica's 50ms trailing-silence release_taper (-17.4 dB)
        # and ensure edge vowels have a clean steady STA tail so held notes never stretch the onset transition.
        _en_diph_edge = {"ay", "ey", "oy", "aw", "ow"}
        end_ph = cur.phonemes[-1]
        if end_ph in _vset and end_ph not in _en_diph_edge and not cur.ends_with_sil and end_ph in sta_by_vowel and _pitch_diff_st(float(cur.f0_hz), float(sta_by_vowel[end_ph].f0_hz)) <= 2.5:
            if (cur.boundaries[-1] - cur.boundaries[-2]) < 0.130:
                sta_tail = _slice_sta_core(sta_by_vowel[end_ph], target_sec=0.120)
                padded_end = _join_two_clips(cur, sta_tail)
                if padded_end is not None:
                    cur = padded_end

        # Only pad leading monophthong vowels if genuinely tiny (< 120ms) to avoid STA timbre shifts.
        start_ph = cur.phonemes[0]
        if start_ph in _vset and start_ph not in _en_diph_edge and not cur.starts_from_sil and start_ph in sta_by_vowel and _pitch_diff_st(float(cur.f0_hz), float(sta_by_vowel[start_ph].f0_hz)) <= 2.5:
            if (cur.boundaries[1] - cur.boundaries[0]) < 0.120:
                sta_lead = _slice_sta_core(sta_by_vowel[start_ph], target_sec=0.110)
                padded_start = _join_two_clips(sta_lead, cur)
                if padded_start is not None:
                    cur = padded_start

        wav_out = stage_dir / group_name / _reclist_wav_name(cur.phonemes, f"vcv_{chain_idx:04d}")
        smp = _finalize_clip_to_wav(cur, wav_out, group_name, target_dbfs=target_dbfs)
        if smp is not None:
            out_samples.append(smp)
            chain_idx += 1

    return out_samples


def _load_reconstructed_lab_dir_to_project(
    recon_dir: Path,
    voice_name: str,
    max_samples: Optional[int] = None,
) -> srb.ProjectSpec:
    """Loads per-pitch reconstructed `.wav` + SynthV Romaji `.lab` folders into a Silica `ProjectSpec`."""
    samples_by_group: Dict[str, List[srb.AnnotatedSample]] = {}
    groups_order: List[str] = []
    pitch_dirs = sorted([d for d in recon_dir.iterdir() if d.is_dir()])
    if not pitch_dirs:
        pitch_dirs = [recon_dir]

    total = 0
    for pdir in pitch_dirs:
        m_pl = re.match(r"^Pitch_(\d+)", pdir.name, re.I)
        gname = f"Pitch{m_pl.group(1)}" if m_pl else (_sanitize_group_label(pdir.name) if pdir != recon_dir else "Main")
        wavs = sorted(pdir.glob("*.wav"))
        if not wavs:
            continue
        for wpath in wavs:
            if max_samples is not None and max_samples > 0 and total >= max_samples:
                break
            lpath = wpath.with_suffix(".lab")
            if not lpath.is_file():
                continue
            phs: List[str] = []
            bnds: List[float] = []
            for ln in lpath.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = ln.strip().split()
                if len(parts) < 3:
                    continue
                t0 = float(parts[0]) / 1e7
                t1 = float(parts[1]) / 1e7
                ph = parts[2].strip()
                if t1 <= t0:
                    continue
                if not bnds:
                    bnds.append(t0)
                if phs and phs[-1] == ph and ph in ("sil", "pau"):
                    bnds[-1] = t1
                else:
                    phs.append(ph)
                    bnds.append(t1)
            if len(phs) < 2 or len(bnds) != len(phs) + 1:
                continue
            # Post-level reconstructed WAV (ddb_reclist_reconstructor peaks at 0.89125 -> too hot for R2!)
            try:
                xw, srw = srb.load_wav_mono_44k(wpath)
                xl = _level_vocal_array(xw, sr=srw, target_dbfs=-26.0, level_envelope=True)
                if xl is not None:
                    _write_mono16_wav(wpath, xl, srw)
            except Exception:
                pass
            if gname not in samples_by_group:
                samples_by_group[gname] = []
                groups_order.append(gname)
            samples_by_group[gname].append(
                srb.AnnotatedSample(
                    wav_path=wpath,
                    group_name=gname,
                    sample_name=wpath.stem,
                    phonemes=phs,
                    boundaries=bnds,
                )
            )
            total += 1

    if total == 0:
        raise RuntimeError(f"No valid reconstructed .wav + .lab pairs found in {recon_dir}")

    return srb.ProjectSpec(
        name=voice_name,
        language="japanese",
        phoneset="romaji",
        voiced_map={
            "a": True, "i": True, "u": True, "e": True, "o": True, "N": True,
            "b": True, "by": True, "d": True, "dy": True, "g": True, "gy": True,
            "j": True, "m": True, "my": True, "n": True, "ny": True, "r": True,
            "ry": True, "v": True, "vy": True, "w": True, "y": True, "z": True,
            "ch": False, "f": False, "fy": False, "h": False, "hy": False,
            "k": False, "ky": False, "p": False, "py": False, "s": False,
            "sh": False, "t": False, "ts": False, "ty": False,
            "sil": False, "pau": False, "cl": False, "br": False,
        },
        category_map={},
        groups_order=groups_order,
        samples_by_group=samples_by_group,
    )


def _dump_ddb_for_reconstructor(
    ddi_path: Path,
    ddb_path: Optional[Path],
    raw_dir: Path,
    include_sta: bool = True,
) -> int:
    """Exports VOCALOID V2/V3/V4/V5 `.ddi` + `.ddb` into `art/` + `sta/` WAV & `.lab` sidecars for `ddb_reclist_reconstructor`."""
    import ddb_reclist_reconstructor as ddb_rec

    ddi_path = Path(ddi_path)
    if ddb_path is None:
        ddb_path = ddi_path.with_suffix(".ddb")
    if not ddi_path.is_file() or not ddb_path.is_file():
        raise FileNotFoundError(f"VOCALOID .ddi/.ddb pair not found: {ddi_path}")

    root, ddi_version = parse_vocaloid_ddi_auto(ddi_path.read_bytes())
    print(f"[VOCALOID] Parsed .ddi tree cleanly (root={root.tag.decode('latin1').strip()}, format_ver={ddi_version}).")

    raw_units: List[Tuple[List[str], float, str, dict]] = []

    def _walk_art(node: _DDINode, prefix: List[str]) -> None:
        if node.tag == b"ART ":
            cur = prefix + ([node.label] if node.label and node.label != "articulation" else [])
            for ch in node.children:
                _walk_art(ch, cur)
        elif node.tag == b"ARTu":
            phs = prefix + [node.label]
            for part in node.children:
                if part.tag in (b"ARTp", b"ARTx"):
                    info = _extract_part_info(part, ddi_version)
                    if info is not None:
                        raw_units.append((phs, info["pitch1"], "art", info))
        else:
            for ch in node.children:
                _walk_art(ch, prefix)

    def _walk_sta(node: _DDINode) -> None:
        if node.tag == b"STAu":
            ph = node.label
            for part in node.children:
                if part.tag == b"STAp":
                    info = _extract_part_info(part, ddi_version)
                    if info is not None:
                        raw_units.append(([ph], info["pitch1"], "sta", info))
        else:
            for ch in node.children:
                _walk_sta(ch)

    _walk_art(root, [])
    if include_sta:
        _walk_sta(root)

    dumped = 0
    with open(ddb_path, "rb") as ddb_fp:
        for u_idx, (raw_phs, p_val, kind, info) in enumerate(raw_units):
            snd_off = int(info["snd_offset"])
            if kind == "art":
                chunk = _read_ddb_snd_chunk(ddb_fp, snd_off)
                if chunk is None:
                    raw_off = snd_off
                    alt = _stream_reverse_search(ddb_fp, b"SND ", raw_off + 0x40, 0x8000)
                    chunk = _read_ddb_snd_chunk(ddb_fp, alt) if alt >= 0 else None
                    if chunk is not None:
                        snd_off = alt
                        if int(info.get("snd_start_offset", raw_off)) <= alt + 0x12:
                            info = dict(info)
                            info["snd_start_offset"] = raw_off
            else:
                real_off = _stream_reverse_search(ddb_fp, b"SND ", snd_off + 0x20, 0x8000)
                chunk = _read_ddb_snd_chunk(ddb_fp, real_off) if real_off >= 0 else None
                if chunk is not None:
                    snd_off = real_off
            if chunk is None:
                continue
            sr, ch, pcm = chunk
            total_sec = (len(pcm) // (2 * ch)) / float(sr)
            if total_sec < 0.025:
                continue

            sub = "sta" if kind == "sta" else ("tri" if len(raw_phs) >= 3 else "art")
            esc_phs = " ".join(ddb_rec.escape_xsampa(p.lstrip("^")) for p in raw_phs)
            pit_tag = f"pit+{p_val:.2f}" if p_val >= 0 else f"pit{p_val:.2f}"
            stem = f"[{esc_phs}]_{pit_tag}_{snd_off:08x}"
            w_out = raw_dir / sub / f"{stem}.wav"
            w_out.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(w_out), "wb") as wf:
                wf.setnchannels(ch)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm)

            # Write matching .lab sidecar if frame_align is present
            falign = info.get("frame_align", [])
            if kind == "art" and falign and "start" in falign[0]:
                offset_bytes = max(0, int(info.get("snd_start_offset", snd_off)) - snd_off)
                offset_sec = min(total_sec * 0.5, (offset_bytes / (2.0 * ch)) / float(sr))
                l_lines = [f"0 {int(round(offset_sec * 1e7))} sil"]
                lab_phs = raw_phs
                if len(raw_phs) == 3 and len(falign) >= 4:
                    c_ph = raw_phs[1].lstrip("^")
                    lab_phs = [raw_phs[0], c_ph, c_ph, raw_phs[2]]
                last_t = int(round(offset_sec * 1e7))
                for k_i, ph_k in enumerate(lab_phs):
                    if k_i >= len(falign):
                        break
                    t0 = int(round((offset_sec + falign[k_i]["start"] * 256.0 / float(sr)) * 1e7))
                    t1 = int(round((offset_sec + falign[k_i]["end"] * 256.0 / float(sr)) * 1e7))
                    t0 = max(last_t, min(int(round(total_sec * 1e7)), t0))
                    t1 = max(t0, min(int(round(total_sec * 1e7)), t1))
                    if t1 > t0:
                        l_lines.append(f"{t0} {t1} {ph_k.lstrip('^')}")
                        last_t = t1
                end_t = int(round(total_sec * 1e7))
                if end_t > last_t:
                    l_lines.append(f"{last_t} {end_t} sil")
                w_out.with_suffix(".lab").write_text("\n".join(l_lines) + "\n", encoding="utf-8")
            elif kind == "art" and falign and "v2_split" in falign[0] and len(raw_phs) == 2:
                offset_bytes = max(0, int(info.get("snd_start_offset", snd_off)) - snd_off)
                offset_sec = min(total_sec * 0.5, (offset_bytes / (2.0 * ch)) / float(sr))
                raw_sp = float(falign[0]["v2_split"])
                v2_nfr = int(falign[0].get("v2_n_frames", 0) or 0)
                pad_fr = 0  # offset_sec already equals the 4-frame EpR head pad
                active_end = min(total_sec, offset_sec + v2_nfr * 256.0 / float(sr)) if v2_nfr > 0 else total_sec
                if active_end <= offset_sec + 0.010:
                    active_end = total_sec
                split_sec = offset_sec + (raw_sp + pad_fr) * 256.0 / float(sr)
                split_sec = max(offset_sec + 0.005, min(active_end - 0.005, split_sec))
                t_start = int(round(offset_sec * 1e7))
                t_split = int(round(split_sec * 1e7))
                t_end = int(round(active_end * 1e7))
                t_total = int(round(total_sec * 1e7))
                l_lines = []
                if t_start > 0:
                    l_lines.append(f"0 {t_start} sil")
                l_lines.append(f"{t_start} {t_split} {raw_phs[0].lstrip('^')}")
                l_lines.append(f"{t_split} {t_end} {raw_phs[1].lstrip('^')}")
                if t_total > t_end + int(0.002 * 1e7):
                    l_lines.append(f"{t_end} {t_total} sil")
                w_out.with_suffix(".lab").write_text("\n".join(l_lines) + "\n", encoding="utf-8")
            dumped += 1
    print(f"[VOCALOID] Dumped {dumped} raw .ddb samples for reclist reconstruction.")
    return dumped


def load_vocaloid_reconstructed_project(
    stage_dir: Path,
    ddi_path: Optional[Path] = None,
    ddb_path: Optional[Path] = None,
    raw_source: Optional[str] = None,
    voice_name: Optional[str] = None,
    pitch_clusters: int = 0,
    include_sta: bool = True,
    max_samples: Optional[int] = None,
) -> srb.ProjectSpec:
    """
    Runs `ddb_reclist_reconstructor` (WSOLA phase-aligned crossfade + 289-word V3_list_JP
    reclist reconstruction + strict multi-pitch YIN F0 layer isolation) on either a
    `.ddi`/`.ddb` pair OR a `raw-vocaloid` `.zip`/folder, returning a smooth Silica `ProjectSpec`.
    """
    import ddb_reclist_reconstructor as ddb_rec

    if raw_source:
        in_src = str(raw_source)
        default_name = Path(in_src).stem
    elif ddi_path is not None:
        raw_dir = stage_dir / "_raw_ddb"
        _dump_ddb_for_reconstructor(ddi_path, ddb_path, raw_dir, include_sta=include_sta)
        in_src = str(raw_dir)
        default_name = ddi_path.stem
    else:
        raise ValueError("Must provide either --ddi or --raw for vocaloid mode.")

    recon_dir = stage_dir / "_reconstructed"
    ddb_rec.run_reconstruction_pipeline(
        input_dir=in_src,
        output_dir=str(recon_dir),
        strategy="reclist_auto",
        language="JPN",
        fade_mode="adaptive",
        crossfade_ms=22.0,
        target_diphones=8,
        allow_bridges=True,
        stationary_mode="separate" if include_sta else "ignore",
        pitch_grouping="auto",
        num_pitches=(int(pitch_clusters) if pitch_clusters and pitch_clusters > 0 else None),
        folder_layout="by_pitch",
        phase_align=True,
        rms_match=True,
        include_extra_metadata=False,
        lab_scheme="standard",
    )
    proj = _load_reconstructed_lab_dir_to_project(
        recon_dir=recon_dir,
        voice_name=voice_name or default_name,
        max_samples=max_samples,
    )
    if raw_source:
        proj = _refine_reconstructed_boundaries_henkan(proj)
    return proj


def _refine_reconstructed_boundaries_henkan(proj: srb.ProjectSpec) -> srb.ProjectSpec:
    """
    Refines heuristic boundaries on reconstructed raw-VOCALOID WAVs (which lack `.seg`/`.lab`
    ground truth) using Henkan's acoustic `_henkan_find_boundary` so every `V->C` and `C->V`
    transition lands on the true acoustic burst & voicing onset instead of smearing vowels.
    """
    from dataclasses import replace as _dc_replace
    refined_count = 0
    new_by_group: Dict[str, List[srb.AnnotatedSample]] = {}
    for gname in proj.groups_order:
        out_smps: List[srb.AnnotatedSample] = []
        for smp in proj.samples_by_group[gname]:
            phs = list(smp.phonemes)
            bnds = list(smp.boundaries)
            if len(bnds) == len(phs) + 1 and len(phs) >= 3:
                try:
                    x, sr = srb.load_wav_mono_44k(smp.wav_path)
                    if len(x) >= int(0.08 * sr):
                        ft = _HenkanFeatures(x, sr)
                        wav_dur = len(x) / float(sr)
                        nb = list(bnds)
                        for i in range(1, len(phs)):
                            pa, pb = phs[i - 1], phs[i]
                            ca, cb = _r2_pclass(pa), _r2_pclass(pb)
                            if ca == "vowel" and cb == "vowel":
                                continue
                            hint = nb[i]
                            prev_t = nb[i - 1]
                            nxt_t = bnds[i + 1] if i + 1 < len(bnds) else wav_dur
                            # Allow larger backward snap (-55ms) on C->V because heuristic often overshoots into vowel
                            lo_shift = 0.055 if (ca != "vowel" and cb == "vowel") else 0.040
                            hi_shift = 0.040
                            lo = max(prev_t + 0.015, hint - lo_shift)
                            hi = min(nxt_t - 0.015, hint + hi_shift)
                            if hi > lo + 0.004:
                                t_new, _ = _henkan_find_boundary(ft, ca, cb, hint=hint, lo=lo, hi=hi, y_ph=pb)
                                nb[i] = max(prev_t + 0.012, min(nxt_t - 0.012, float(t_new)))
                        # Verify strict monotonicity
                        if all(nb[k] > nb[k - 1] + 0.005 for k in range(1, len(nb))):
                            bnds = nb
                            refined_count += 1
                except Exception:
                    pass
            out_smps.append(_dc_replace(smp, boundaries=bnds))
        new_by_group[gname] = out_smps
    print(f"[VOCALOID/Henkan] Acoustically refined phoneme boundaries on {refined_count} reconstructed WAVs.")
    return srb.ProjectSpec(
        name=proj.name,
        language=proj.language,
        phoneset=proj.phoneset,
        voiced_map=proj.voiced_map,
        groups_order=proj.groups_order,
        samples_by_group=new_by_group,
    )


def load_vocaloid_ddb_project(
    ddi_path: Path,
    ddb_path: Optional[Path],
    stage_dir: Path,
    voice_name: Optional[str] = None,
    include_sta: bool = True,
    pitch_clusters: int = 0,
    max_samples: Optional[int] = None,
    chain_vcv: bool = True,
    target_dbfs: float = -26.5,
    language: str = "auto",
) -> srb.ProjectSpec:
    """
    Directly parses a VOCALOID V2/V3/V4/V5 (non-AI) `.ddi` + `.ddb` voicebank into a Silica
    `ProjectSpec`, extracting PCM WAVs into `stage_dir` with exact phoneme boundaries mapped
    to SynthV R2 `romaji`.
    """
    ddi_path = Path(ddi_path)
    if ddb_path is None:
        ddb_path = ddi_path.with_suffix(".ddb")
    if not ddi_path.is_file():
        raise FileNotFoundError(f"VOCALOID .ddi file not found: {ddi_path}")
    if not ddb_path.is_file():
        raise FileNotFoundError(f"VOCALOID .ddb file not found: {ddb_path}")

    print(f"[VOCALOID] Parsing {ddi_path.name} + {ddb_path.name} ...")
    root, ddi_version = parse_vocaloid_ddi_auto(ddi_path.read_bytes())
    print(f"[VOCALOID] Parsed .ddi tree cleanly (root={root.tag.decode('latin1').strip()}, format_ver={ddi_version}).")

    # Collect raw candidate units: (raw_phonemes, pitch_val, kind, info_dict)
    raw_units: List[Tuple[List[str], float, str, dict]] = []

    def _walk_art(node: _DDINode, prefix: List[str]) -> None:
        if node.tag == b"ART ":
            cur = prefix + ([node.label] if node.label and node.label != "articulation" else [])
            for ch in node.children:
                _walk_art(ch, cur)
        elif node.tag == b"ARTu":
            phs = prefix + [node.label]
            for part in node.children:
                if part.tag in (b"ARTp", b"ARTx"):
                    info = _extract_part_info(part, ddi_version)
                    if info is not None:
                        raw_units.append((phs, info["pitch1"], "art", info))
        else:
            for ch in node.children:
                _walk_art(ch, prefix)

    def _is_any_sta_vowel(ph_lbl: str) -> bool:
        if xsampa_to_r2_ja(ph_lbl) in R2_JA_VOWELS:
            return True
        if xsampa_to_r2_en(ph_lbl) in R2_EN_VOWELS:
            return True
        try:
            _zm = xsampa_to_r2_zh(ph_lbl)
            if _zm and len(_zm) == 1 and _zm[0] in R2_ZH_VOWELS:
                return True
        except Exception:
            pass
        return False

    def _walk_sta(node: _DDINode) -> None:
        if node.tag == b"STAu":
            ph = node.label
            if _is_any_sta_vowel(ph):
                for part in node.children:
                    if part.tag == b"STAp":
                        info = _extract_part_info(part, ddi_version)
                        if info is not None:
                            raw_units.append(([ph], info["pitch1"], "sta", info))
        else:
            for ch in node.children:
                _walk_sta(ch)

    _walk_art(root, [])
    if include_sta:
        _walk_sta(root)

    if max_samples is not None and max_samples > 0:
        raw_units = raw_units[:max_samples]

    # Smart multi-pitch clustering on VOCALOID `pitch1` (auto-detects 1..4 pitch layers if pitch_clusters == 0)
    raw_p = np.array([u[1] for u in raw_units if math.isfinite(u[1])], dtype=np.float64)
    # Filter out FLT_MAX / NaN sentinel pitch1 values and detect VOCALOID4 cents-relative-to-A4
    # (e.g. v4flower: -900=C4, -500=E4, -100=G#4; Miku V4 EN: -600=D#4, -300=F#4)
    finite_p = [float(u[1]) for u in raw_units if math.isfinite(float(u[1])) and abs(float(u[1])) < 10000.0]
    is_v4_cents = bool(finite_p) and (sum(1 for v in finite_p if -4800.0 <= v <= -50.0) >= max(5, len(finite_p) // 4))
    pos_p = [v for v in finite_p if v > 0.0]
    is_hz_pitch = (not is_v4_cents) and bool(pos_p and float(np.percentile(pos_p, 90)) > 120.0)

    def _to_semitones(val: float) -> float:
        if not math.isfinite(val) or abs(val) >= 10000.0:
            return float("nan")
        if is_v4_cents:
            if -4800.0 <= val <= 3600.0:
                return 69.0 + (float(val) / 100.0)
            return float("nan")
        if is_hz_pitch:
            return 12.0 * math.log2(max(30.0, float(val)) / 440.0) + 69.0
        return float(val)

    st_all = np.array([s for u in raw_units for s in (_to_semitones(u[1]),) if math.isfinite(s)], dtype=np.float64)

    def _kmeans_1d(vals: np.ndarray, k: int) -> Tuple[np.ndarray, float, List[int]]:
        qs = np.linspace(100.0 / (2 * k), 100.0 * (2 * k - 1) / (2 * k), k)
        centers = np.percentile(vals, qs).astype(np.float64)
        for _ in range(30):
            d = np.abs(vals[:, None] - centers[None, :])
            lbl = np.argmin(d, axis=1)
            new_c = centers.copy()
            for ci in range(k):
                m = lbl == ci
                if np.any(m):
                    new_c[ci] = float(np.mean(vals[m]))
            if np.max(np.abs(new_c - centers)) < 1e-4:
                centers = new_c
                break
            centers = new_c
        centers = np.sort(centers)
        lbl = np.argmin(np.abs(vals[:, None] - centers[None, :]), axis=1)
        sse = float(np.sum((vals - centers[lbl]) ** 2))
        counts = [int(np.sum(lbl == ci)) for ci in range(k)]
        return centers, sse, counts

    cluster_centers: List[float] = []
    if len(st_all) >= 20:
        st_span = float(np.percentile(st_all, 95) - np.percentile(st_all, 5))
        if pitch_clusters > 1:
            c_arr, _, cnts = _kmeans_1d(st_all, int(pitch_clusters))
            cluster_centers = c_arr.tolist()
            print(f"[VOCALOID] Using {len(cluster_centers)} pitch cluster(s) (span={st_span:.1f} st): centers={[round(x, 2) for x in cluster_centers]} counts={cnts}")
        elif pitch_clusters == 0 and st_span >= 3.0:
            # Auto-detect 1..4 distinct pitch layers (>= 2.5 semitones apart, >= 12% units each, >= 45% SSE drop)
            _, prev_sse, _ = _kmeans_1d(st_all, 1)
            best_c: List[float] = []
            best_cnts: List[int] = [len(st_all)]
            for k_try in (2, 3, 4):
                c_arr, sse, cnts = _kmeans_1d(st_all, k_try)
                min_gap = float(np.min(np.diff(c_arr))) if len(c_arr) > 1 else 0.0
                min_share = min(cnts) / max(1, len(st_all))
                if min_gap >= 2.5 and min_share >= 0.12 and sse <= prev_sse * 0.55:
                    best_c = c_arr.tolist()
                    best_cnts = cnts
                    prev_sse = sse
                else:
                    break
            if best_c:
                cluster_centers = best_c
                print(f"[VOCALOID] Auto-detected {len(cluster_centers)} pitch layer(s) (span={st_span:.1f} st): centers={[round(x, 2) for x in cluster_centers]} counts={best_cnts}")
            else:
                print(f"[VOCALOID] Detected single pitch layer (pitch1 span={st_span:.1f} st).")
        else:
            print(f"[VOCALOID] Single pitch layer (pitch1 span={st_span:.1f} st).")

    _NOTE_NAMES_SAFE = ("C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B")

    def _midi_to_note_label(midi_f: float) -> str:
        m = int(round(midi_f))
        return f"{_NOTE_NAMES_SAFE[m % 12]}{(m // 12) - 1}"

    _cluster_labels: List[str] = []
    if len(cluster_centers) > 1:
        _seen_lbl: Dict[str, int] = {}
        for _ci, _mc in enumerate(cluster_centers):
            base_lbl = _midi_to_note_label(_mc) if (24.0 <= _mc <= 108.0) else f"Pitch{_ci + 1}"
            _cnt = _seen_lbl.get(base_lbl, 0) + 1
            _seen_lbl[base_lbl] = _cnt
            _cluster_labels.append(base_lbl if _cnt == 1 else f"{base_lbl}_{_cnt}")

    def _cluster_name(p_val: float) -> str:
        if len(cluster_centers) <= 1:
            return _midi_to_note_label(float(np.median(st_all))) if len(st_all) >= 5 else "C4"
        st = _to_semitones(p_val)
        if not math.isfinite(st):
            return _cluster_labels[len(_cluster_labels) // 2]
        best_i = min(range(len(cluster_centers)), key=lambda ci: abs(st - cluster_centers[ci]))
        return _cluster_labels[best_i]

    samples_by_group: Dict[str, List[srb.AnnotatedSample]] = {}
    clips_by_group: Dict[str, List[_RawDDBClip]] = {}
    groups_order: List[str] = []
    skipped = 0
    extracted = 0
    unmapped_syms: set = set()

    # Auto-detect Japanese vs English vs Mandarin native .ddi/.ddb VOCALOID voicebank
    req_lang = (language or "auto").lower().strip()
    if req_lang == "auto":
        en_hits = sum(1 for (rphs, _, _, _) in raw_units for rp in rphs if rp.strip().lstrip("^") in _VOC_EN_MARKER_PHONES)
        ja_hits = sum(1 for (rphs, _, _, _) in raw_units for rp in rphs if rp.strip().lstrip("^") in _VOC_JA_MARKER_PHONES)
        zh_hits = sum(1 for (rphs, _, _, _) in raw_units for rp in rphs if rp.strip().lstrip("^") in _VOC_ZH_MARKER_PHONES)
        es_hits = sum(1 for (rphs, _, _, _) in raw_units for rp in rphs if rp.strip().lstrip("^") in _VOC_ES_MARKER_PHONES)
        es_rr_hits = sum(1 for (rphs, _, _, _) in raw_units for rp in rphs if rp.strip().lstrip("^") == "rr")
        if es_hits >= 30 and es_rr_hits >= 5:
            resolved_lang = "spanish"
        elif zh_hits >= 15 and zh_hits >= en_hits and zh_hits >= ja_hits:
            resolved_lang = "mandarin"
        elif en_hits >= 15 and en_hits > ja_hits:
            resolved_lang = "english"
        elif ja_hits >= 10:
            resolved_lang = "japanese"
        elif "esp" in ddi_path.stem.lower() or "spa" in ddi_path.stem.lower() or "spanish" in ddi_path.stem.lower() or "maika" in ddi_path.stem.lower():
            resolved_lang = "spanish"
        elif "chn" in ddi_path.stem.lower() or "chi" in ddi_path.stem.lower() or "mandarin" in ddi_path.stem.lower():
            resolved_lang = "mandarin"
        elif "eng" in ddi_path.stem.lower() and en_hits >= 2:
            resolved_lang = "english"
        else:
            resolved_lang = "japanese"
    else:
        resolved_lang = req_lang if req_lang in ("japanese", "english", "mandarin", "spanish") else "japanese"

    is_english = (resolved_lang == "english")
    is_mandarin = (resolved_lang == "mandarin")
    is_spanish = (resolved_lang == "spanish")
    resolved_phoneset = "arpabet" if is_english else ("xsampa" if (is_mandarin or is_spanish) else "romaji")
    _ph_mapper = xsampa_to_r2_en if is_english else (xsampa_to_r2_es if is_spanish else xsampa_to_r2_ja)
    _active_vowels = R2_EN_VOWELS if is_english else (R2_ZH_VOWELS if is_mandarin else (R2_ES_VOWELS if is_spanish else R2_JA_VOWELS))
    print(f"[VOCALOID] Target language: {resolved_lang} ({resolved_phoneset})")

    with open(ddb_path, "rb") as ddb_fp:
        for u_idx, (raw_phs, p_val, kind, info) in enumerate(raw_units):
            r2_phs: List[str] = []
            r2_splits: List[Optional[List[str]]] = []
            ok_map = True
            for rp in raw_phs:
                cl_rp = rp.strip().lstrip("^")
                if is_mandarin:
                    mp_zh = xsampa_to_r2_zh(cl_rp)
                    if not mp_zh:
                        unmapped_syms.add(cl_rp)
                        ok_map = False
                        break
                    r2_phs.append(mp_zh[0])
                    r2_splits.append(mp_zh if len(mp_zh) == 2 else None)
                    continue
                if is_english and cl_rp in _EN_RC_DIPH_SPLIT:
                    # Keep 1-to-1 slot for exact falign indexing, then split 60/40 after falign!
                    r2_phs.append(_EN_RC_DIPH_SPLIT[cl_rp][0])
                    r2_splits.append(_EN_RC_DIPH_SPLIT[cl_rp])
                    continue
                mp = _ph_mapper(rp)
                if mp is None:
                    unmapped_syms.add(cl_rp)
                    ok_map = False
                    break
                r2_phs.append(mp)
                r2_splits.append(None)
            if not ok_map or not r2_phs:
                skipped += 1
                continue
            # VOCALOID Japanese (V2/V3/V4/V5) encodes i-row syllables as palatalized C'->i (k' i, m' i, J i, 4' i, C i, ...)
            # with ZERO plain k-i/m-i/n-i/r-i/h-i entries, whereas SynthV R2 Japanese G2P always requests plain C->i
            # (keeping ky/my/ny/ry/hy/by/py/gy only before a/u/e/o like byu/kya/ryo).
            if not is_english and not is_mandarin and not is_spanish and kind == "art" and len(r2_phs) == 2 and r2_phs[1] == "i":
                _jp_pal_to_plain = {
                    "ky": "k", "my": "m", "ny": "n", "ry": "r",
                    "hy": "h", "by": "b", "py": "p", "gy": "g",
                    "dy": "d", "ty": "t", "fy": "f",
                }
                if r2_phs[0] in _jp_pal_to_plain:
                    r2_phs[0] = _jp_pal_to_plain[r2_phs[0]]
            # Skip redundant self-consonant C->C units (e.g. s->s, b->b) so consonants never double
            if kind == "art" and len(r2_phs) == 2 and r2_phs[0] == r2_phs[1] and r2_phs[0] not in _active_vowels and r2_phs[0] != "sil":
                skipped += 1
                continue
            # English light-L vs dark-L separation: never let coda dark-L (`l0`/`5`) overwrite onset `l -> V`
            # (fixes Miku V4 English "love" slurring into "lerv" while preserving coda "all"/"fall"/"tell")
            if is_english and kind == "art" and len(raw_phs) >= 2 and len(r2_phs) >= 2:
                _r0 = raw_phs[0].strip().lstrip("^")
                _r1 = raw_phs[1].strip().lstrip("^")
                if _r0 in ("l0", "5") and r2_phs[1] in R2_EN_VOWELS:
                    skipped += 1
                    continue
                # Skip British palatalized bare t->j / d->j ("next year" -> "next cheer") since th->j / dh->j exists
                if _r0 in ("t", "d") and _r1 == "j":
                    skipped += 1
                    continue

            if kind == "art":
                raw_snd_off = int(info["snd_offset"])
                snd_off = raw_snd_off
                chunk = _read_ddb_snd_chunk(ddb_fp, snd_off)
                if chunk is None:
                    # V2 ARTp points inside the SND PCM payload (up to 32KB after the 'SND ' header, just like STAp!)
                    alt = _stream_reverse_search(ddb_fp, b"SND ", raw_snd_off + 0x40, 0x8000)
                    chunk = _read_ddb_snd_chunk(ddb_fp, alt) if alt >= 0 else None
                    if chunk is not None:
                        snd_off = alt
                        if ddi_version <= 2 and raw_snd_off > alt + 0x12:
                            info = dict(info)
                            info["snd_start_offset"] = raw_snd_off
                if chunk is None:
                    skipped += 1
                    continue
                sr, ch, pcm = chunk
                n_samples = len(pcm) // (2 * ch)
                total_sec = n_samples / float(sr)
                if total_sec < 0.02:
                    skipped += 1
                    continue

                offset_bytes = max(0, int(info.get("snd_start_offset", snd_off)) - snd_off)
                offset_sec = min(total_sec * 0.5, (offset_bytes / (2.0 * ch)) / float(sr))
                falign = info.get("frame_align", [])

                segs_ph: List[str] = ["sil"]
                segs_bnds: List[float] = [0.0]

                if falign and "start" in falign[0]:
                    if len(r2_phs) == 3 and len(falign) >= 4:
                        pts = [
                            offset_sec + falign[0]["start"] * 256.0 / float(sr),
                            offset_sec + falign[0]["end"] * 256.0 / float(sr),
                            offset_sec + falign[2]["end"] * 256.0 / float(sr),
                            offset_sec + falign[3]["end"] * 256.0 / float(sr),
                        ]
                    elif len(falign) >= len(r2_phs):
                        pts = [offset_sec + falign[0]["start"] * 256.0 / float(sr)]
                        for k in range(len(r2_phs)):
                            pts.append(offset_sec + falign[k]["end"] * 256.0 / float(sr))
                    else:
                        pts = [offset_sec + (total_sec - offset_sec) * k / len(r2_phs) for k in range(len(r2_phs) + 1)]
                elif falign and "v2_split" in falign[0] and len(r2_phs) == 2:
                    raw_sp = float(falign[0]["v2_split"])
                    v2_nfr = int(falign[0].get("v2_n_frames", 0) or 0)
                    pad_fr = 0  # offset_sec already equals the 4-frame EpR head pad
                    active_end = min(total_sec, offset_sec + v2_nfr * 256.0 / float(sr)) if v2_nfr > 0 else total_sec
                    if active_end <= offset_sec + 0.010:
                        active_end = total_sec
                    split_t = offset_sec + (raw_sp + pad_fr) * 256.0 / float(sr)
                    split_t = max(offset_sec + 0.005, min(active_end - 0.005, split_t))
                    _c0, _c1 = _r2_pclass(r2_phs[0]), _r2_pclass(r2_phs[1])
                    _need_refine = _c0 == "vowel" and (
                        _c1 in ("vcons", "vplos", "uplos", "ufric") or _c1 == "vowel"
                    )
                    if _need_refine:
                        if _c1 == "vowel":
                            _v2_t2 = int(falign[0].get("v2_t2", 0) or 0)
                            _hi_ref = offset_sec + _v2_t2 * 256.0 / float(sr) if _v2_t2 > 0 else active_end - 0.010
                        else:
                            _hi_ref = split_t + (0.035 if is_english else 0.055)
                        _hi_ref = min(active_end - 0.010, _hi_ref)
                        if _hi_ref > split_t + 0.003:
                            try:
                                _x_v2 = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
                                if ch > 1:
                                    _x_v2 = _x_v2.reshape(-1, ch).mean(axis=1)
                                _ft_v2 = _HenkanFeatures(_x_v2, sr)
                                _ref_t, _ = _henkan_find_boundary(
                                    _ft_v2, _c0, _c1,
                                    hint=0.5 * (split_t + _hi_ref),
                                    lo=split_t,
                                    hi=_hi_ref,
                                    y_ph=r2_phs[1],
                                )
                                split_t = max(split_t, min(_hi_ref, _ref_t))
                            except Exception:
                                pass
                    elif split_t <= offset_sec + 0.005 or split_t >= active_end - 0.010:
                        try:
                            _x_v2 = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
                            if ch > 1:
                                _x_v2 = _x_v2.reshape(-1, ch).mean(axis=1)
                            _ft_v2 = _HenkanFeatures(_x_v2, sr)
                            _hint_v2 = offset_sec + (0.055 if (_c0 != "vowel" and _c1 == "vowel") else 0.5 * (active_end - offset_sec))
                            _hint_v2 = max(offset_sec + 0.015, min(active_end - 0.025, _hint_v2))
                            split_t, _ = _henkan_find_boundary(
                                _ft_v2, _c0, _c1,
                                hint=_hint_v2,
                                lo=offset_sec + 0.010,
                                hi=max(offset_sec + 0.020, active_end - 0.020),
                                y_ph=r2_phs[1],
                            )
                        except Exception:
                            split_t = offset_sec + (0.055 if r2_phs[0] not in _active_vowels else 0.5 * (active_end - offset_sec))
                        split_t = max(offset_sec + 0.005, min(active_end - 0.005, split_t))
                    pts = [offset_sec, split_t, max(split_t + 0.010, active_end)]
                else:
                    pts = [offset_sec + (total_sec - offset_sec) * k / len(r2_phs) for k in range(len(r2_phs) + 1)]

                pts = [max(0.0, min(total_sec, float(t))) for t in pts]
                for k in range(1, len(pts)):
                    if pts[k] <= pts[k - 1] + 0.002:
                        pts[k] = min(total_sec, pts[k - 1] + 0.005)
                if pts[0] > 0.002:
                    segs_bnds.append(pts[0])
                else:
                    segs_ph.pop()
                    segs_bnds = [0.0]

                for k, ph in enumerate(r2_phs):
                    if pts[k + 1] > segs_bnds[-1] + 0.001:
                        sp_pair = r2_splits[k] if k < len(r2_splits) else None
                        if sp_pair is not None and len(sp_pair) == 2 and (pts[k + 1] - segs_bnds[-1]) >= 0.030:
                            t_mid = segs_bnds[-1] + 0.60 * (pts[k + 1] - segs_bnds[-1])
                            segs_ph.append(sp_pair[0])
                            segs_bnds.append(t_mid)
                            segs_ph.append(sp_pair[1])
                            segs_bnds.append(pts[k + 1])
                        else:
                            segs_ph.append(ph)
                            segs_bnds.append(pts[k + 1])

                if total_sec > segs_bnds[-1] + 0.002:
                    segs_ph.append("sil")
                    segs_bnds.append(total_sec)
                else:
                    segs_bnds[-1] = total_sec

                if len(segs_ph) < 2 or len(segs_bnds) != len(segs_ph) + 1:
                    skipped += 1
                    continue
            else:
                snd_off = int(info["snd_offset"])
                real_off = _stream_reverse_search(ddb_fp, b"SND ", snd_off + 0x20, 0x8000)
                if real_off < 0:
                    skipped += 1
                    continue
                chunk = _read_ddb_snd_chunk(ddb_fp, real_off)
                if chunk is None:
                    skipped += 1
                    continue
                sr, ch, pcm = chunk
                total_sec = (len(pcm) // (2 * ch)) / float(sr)
                if total_sec < 0.04:
                    skipped += 1
                    continue
                off_sec = max(0.005, min(total_sec * 0.25, (snd_off - real_off) / (2.0 * ch * float(sr))))
                cut_sec = max(off_sec + 0.02, total_sec - 0.015)
                segs_ph = ["sil", r2_phs[0], "sil"]
                segs_bnds = [0.0, off_sec, cut_sec, total_sec]

            clip = _prepare_raw_ddb_clip(
                pcm=pcm,
                sr=sr,
                ch=ch,
                segs_ph=segs_ph,
                segs_bnds=segs_bnds,
                kind=kind,
                pitch_val=p_val,
                target_dbfs=target_dbfs,
                explicit_starts_sil=(kind == "art" and bool(r2_phs) and r2_phs[0] == "sil"),
                explicit_ends_sil=(kind == "art" and bool(r2_phs) and r2_phs[-1] == "sil"),
            )
            if clip is None:
                skipped += 1
                continue

            gname = _cluster_name(p_val)
            if gname not in clips_by_group:
                clips_by_group[gname] = []
                groups_order.append(gname)
            clips_by_group[gname].append(clip)
            extracted += 1

    # If pitch1 didn't separate multiple pitch layers (e.g. V4 banks with relative/zero pitch1),
    # run acoustic YIN CMND F0 clustering on the extracted clips BEFORE VCV chaining so every
    # stitched phrase is 100% pitch-matched!
    if len(groups_order) == 1 and (pitch_clusters == 0 or pitch_clusters > 1) and extracted >= 40:
        only_g = groups_order[0]
        all_c = clips_by_group[only_g]
        valid_f0 = np.array([12.0 * math.log2(c.f0_hz / 440.0) for c in all_c if 75.0 <= c.f0_hz <= 900.0], dtype=np.float64)
        if len(valid_f0) >= 30:
            f0_span = float(np.percentile(valid_f0, 95) - np.percentile(valid_f0, 5))
            ac_centers: List[float] = []
            if pitch_clusters > 1:
                c_arr, _, cnts = _kmeans_1d(valid_f0, int(pitch_clusters))
                ac_centers = c_arr.tolist()
            elif f0_span >= 3.0:
                _, prev_sse, _ = _kmeans_1d(valid_f0, 1)
                for k_try in (2, 3, 4):
                    c_arr, sse, cnts = _kmeans_1d(valid_f0, k_try)
                    min_gap = float(np.min(np.diff(c_arr))) if len(c_arr) > 1 else 0.0
                    min_share = min(cnts) / max(1, len(valid_f0))
                    if min_gap >= 2.5 and min_share >= 0.12 and sse <= prev_sse * 0.55:
                        ac_centers = c_arr.tolist()
                        prev_sse = sse
                    else:
                        break
            if len(ac_centers) > 1:
                hz_centers = [round(440.0 * (2.0 ** (c / 12.0)), 1) for c in ac_centers]
                ac_labels: List[str] = []
                _seen_ac: Dict[str, int] = {}
                for _i, _st_rel in enumerate(ac_centers):
                    _bl = _midi_to_note_label(69.0 + _st_rel)
                    _cn = _seen_ac.get(_bl, 0) + 1
                    _seen_ac[_bl] = _cn
                    ac_labels.append(_bl if _cn == 1 else f"{_bl}_{_cn}")
                new_by_g: Dict[str, List[_RawDDBClip]] = {lbl: [] for lbl in ac_labels}
                new_order: List[str] = list(ac_labels)
                mid_idx = len(ac_centers) // 2
                for c in all_c:
                    if 75.0 <= c.f0_hz <= 900.0:
                        st = 12.0 * math.log2(c.f0_hz / 440.0)
                        ci = min(range(len(ac_centers)), key=lambda i: abs(st - ac_centers[i]))
                    else:
                        ci = mid_idx
                    new_by_g[ac_labels[ci]].append(c)
                clips_by_group = {g: lst for g, lst in new_by_g.items() if lst}
                groups_order = [g for g in new_order if g in clips_by_group]
                print(f"[VOCALOID] Acoustic F0 auto-detected {len(groups_order)} pitch layer(s) (span={f0_span:.1f} st): centers_Hz={hz_centers} counts={[len(clips_by_group[g]) for g in groups_order]}")

    # Keep pitch groups strictly sorted from lowest to highest musical pitch!
    if _cluster_labels:
        groups_order = [g for g in _cluster_labels if g in clips_by_group] + [g for g in groups_order if g not in _cluster_labels]

    # Re-assign any clip whose true acoustic F0 belongs to a different pitch layer (fixes VOCALOID
    # metadata pitch1 drift where e.g. an F4=352Hz take was misfiled inside Ds4=311Hz!)
    if len(groups_order) > 1:
        _g_med_st: Dict[str, float] = {}
        for _g in groups_order:
            _f0s = [12.0 * math.log2(c.f0_hz / 440.0) + 69.0 for c in clips_by_group[_g] if 65.0 <= c.f0_hz <= 1000.0]
            if _f0s:
                _g_med_st[_g] = float(np.median(_f0s))
        if len(_g_med_st) == len(groups_order):
            _reassigned = {g: [] for g in groups_order}
            _moved = 0
            for _g in groups_order:
                _diph_cnt: Dict[Tuple[str, ...], int] = {}
                for _c in clips_by_group[_g]:
                    _k = tuple(_c.phonemes)
                    _diph_cnt[_k] = _diph_cnt.get(_k, 0) + 1
                for _c in clips_by_group[_g]:
                    _k = tuple(_c.phonemes)
                    if 65.0 <= _c.f0_hz <= 1000.0 and _diph_cnt.get(_k, 0) > 1:
                        _cst = 12.0 * math.log2(_c.f0_hz / 440.0) + 69.0
                        _best_g = min(groups_order, key=lambda gg: abs(_cst - _g_med_st[gg]))
                        if _best_g != _g and abs(_cst - _g_med_st[_best_g]) + 0.5 < abs(_cst - _g_med_st[_g]):
                            _reassigned[_best_g].append(_c)
                            _diph_cnt[_k] -= 1
                            _moved += 1
                            continue
                    _reassigned[_g].append(_c)
            if _moved > 0:
                clips_by_group = {g: lst for g, lst in _reassigned.items() if lst}
                groups_order = [g for g in groups_order if g in clips_by_group]
                print(f"[VOCALOID/F0-Sync] Re-assigned {_moved} pitch-drifted unit(s) to their true acoustic pitch layer.")

    # Build final samples: either exact-boundary VCV chains (default) or raw individual clips (--no-chain)
    total_written = 0
    for gname in groups_order:
        g_clips = clips_by_group[gname]
        if is_english:
            n_al = _append_en_missing_flap_aliases(g_clips)
            if n_al > 0:
                print(f"[VOCALOID/EN] [{gname}] Added {n_al} dx/tr/dr consonant aliases for SynthV English G2P.")
        elif is_mandarin:
            n_gl = _append_zh_missing_glide_aliases(g_clips)
            if n_gl > 0:
                print(f"[VOCALOID/ZH] [{gname}] Added {n_gl} w/j glide onset aliases for SynthV Mandarin G2P.")
        if chain_vcv:
            smps = _build_exact_vcv_chains_for_group(
                clips=g_clips,
                group_name=gname,
                stage_dir=stage_dir,
                target_dbfs=target_dbfs,
                vowels_set=_active_vowels,
            )
            samples_by_group[gname] = smps
            total_written += len(smps)
        else:
            smps = []
            for ci, c in enumerate(g_clips):
                w_out = stage_dir / gname / f"v_{ci:05d}_{'_'.join(c.phonemes)}.wav"
                smp = _finalize_clip_to_wav(c, w_out, gname, target_dbfs=target_dbfs)
                if smp is not None:
                    smps.append(smp)
            samples_by_group[gname] = smps
            total_written += len(smps)

    if unmapped_syms:
        print(f"[VOCALOID] Unmapped X-SAMPA symbols skipped: {sorted(unmapped_syms)}")
    if chain_vcv:
        print(f"[VOCALOID] Chained {extracted} exact .ddb units into {total_written} smooth VCV phrases across {len(groups_order)} pitch layer(s) (skipped {skipped}).")
    else:
        print(f"[VOCALOID] Extracted {total_written} raw units across {len(groups_order)} group(s) (skipped {skipped}).")
    if extracted == 0:
        raise RuntimeError("No valid units extracted from VOCALOID .ddi/.ddb.")

    return srb.ProjectSpec(
        name=voice_name or ddi_path.stem,
        language=resolved_lang,
        phoneset=resolved_phoneset,
        voiced_map=_EN_ARPABET_VOICED_MAP if is_english else (_ZH_XSAMPA_VOICED_MAP if is_mandarin else (_ES_XSAMPA_VOICED_MAP if is_spanish else {
            "a": True, "i": True, "u": True, "e": True, "o": True, "N": True,
            "b": True, "by": True, "d": True, "dy": True, "g": True, "gy": True,
            "j": True, "m": True, "my": True, "n": True, "ny": True, "r": True,
            "ry": True, "v": True, "vy": True, "w": True, "y": True, "z": True,
            "ch": False, "f": False, "fy": False, "h": False, "hy": False,
            "k": False, "ky": False, "p": False, "py": False, "s": False,
            "sh": False, "t": False, "ts": False, "ty": False,
            "sil": False, "pau": False, "cl": False, "br": False,
        })),
        category_map={},
        groups_order=groups_order,
        samples_by_group=samples_by_group,
    )


# =============================================================================
# 3. Henkan-Powered UTAU Voicebank Reader & Full-WAV Japanese Auto-Labeler
#    (oto.ini + prefix.map + Henkan acoustic boundary refinement -> SynthV R2)
# =============================================================================

_NOTE_SUFFIX_RE = re.compile(r"(?:_?[A-G][#b]?-?\d)$")
_NOTE_ANY_RE = re.compile(r"(?<![A-Z#])([A-G][#b]?[1-8])(?![0-9])")
_UTAU_EXTRA_FOLDER_RE = re.compile(r"extra|エクストラ|おまけ|息|吸|breath|ブレス|(?:^|[\s_\-/])etc(?:$|[\s_\-/])|特殊|子音|エッジ|edge|語尾|bonus", re.I)
_UTAU_METHOD_WORDS_RE = re.compile(r"連続音|単独音|音源|CVVC|VCV|CV", re.I)
_UTAU_NUMBERING_RE = re.compile(r"(^|/)\s*\d+\s*[.)_\-]\s*")
_UTAU_MAIN_COLOR_RE = re.compile(r"^(normal|standard|std|main|default|通常|ノーマル|標準)$", re.I)

_R2_UNV_PLOSIVE = frozenset({"p", "py", "t", "ty", "k", "ky"})
_R2_UNV_FRIC = frozenset({"s", "sh", "h", "hy", "f", "fy", "br"})
_R2_UNV_AFFR = frozenset({"ts", "ch"})
_R2_V_PLOSIVE = frozenset({"b", "by", "d", "dy", "g", "gy"})
_R2_V_CONS = frozenset({"m", "my", "n", "ny", "r", "ry", "w", "y", "z", "j", "v", "vy"})


def _r2_pclass(ph: str) -> str:
    if ph in ("sil", "pau", "cl"):
        return "sil"
    if ph in (":n", ":m", ":N", "N", "ng"):
        return "vcons"
    if ph in _utau_ml.ALL_R2_VOWELS:
        return "vowel"
    if ph in _R2_UNV_PLOSIVE or ph in ("ph", "th", "kh", "q", "kw", "kwh", ":p_}", ":t_}", ":k_}", "k_t", "t_t", "p_t"):
        return "uplos"
    if ph in _R2_UNV_FRIC or ph in _R2_UNV_AFFR or ph in ("ts\\", "ts\\h", "ts\\_h", "ts`", "ts`h", "tsh", "x", "s\\", "s`", "s_t", "hh", "tr", "C", "th"):
        return "ufric"
    if ph in _R2_V_PLOSIVE or ph in ("dx", "dr", "jh", "dz\\", "B", "D"):
        return "vplos"
    return "vcons"


def _read_text_auto(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp932", "gbk", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1", errors="replace")


def _henkan_read_wav_mono(path: Path) -> Tuple[np.ndarray, int]:
    """Reads PCM 8/16/24/32 or IEEE float32/64 WAV into mono float32 (Henkan audio.py)."""
    data = path.read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return srb.load_wav_mono_44k(path)
    pos, fmt, raw = 12, None, None
    while pos + 8 <= len(data):
        cid = data[pos : pos + 4]
        size = struct.unpack_from("<I", data, pos + 4)[0]
        body = data[pos + 8 : pos + 8 + size]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif cid == b"data":
            raw = body
        pos += 8 + size + (size & 1)
    if fmt is None or raw is None:
        return srb.load_wav_mono_44k(path)
    tag, ch, sr, _, align, bits = fmt
    if tag == 0xFFFE:
        tag = 3 if (bits == 32 and b"\x03\x00\x00\x00\x00\x00\x10\x00" in data[:200]) else 1
    n = len(raw) // max(1, align)
    raw = raw[: n * align]
    if tag == 3 and bits == 32:
        x = np.frombuffer(raw, "<f4").astype(np.float32)
    elif tag == 3 and bits == 64:
        x = np.frombuffer(raw, "<f8").astype(np.float32)
    elif bits == 8:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    elif bits == 16:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif bits == 24:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        v = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
        v = np.where(v >= (1 << 23), v - (1 << 24), v)
        x = v.astype(np.float32) / float(1 << 23)
    elif bits == 32:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
    else:
        return srb.load_wav_mono_44k(path)
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != srb.SAMPLE_RATE:
        x, sr = _resample_to_44k(x, sr)
    return x.astype(np.float32), int(sr)


class _HenkanFeatures:
    """
    Pure-NumPy acoustic frame feature extractor ported from Henkan (`u2v/audio.py`):
      - 40 ms Hann window, 5 ms hop
      - Frame energy (dB), adaptive silence threshold, 24-band log spectrum, HF/LF ratio
      - Window-compensated autocorrelation voicing & pitch lag (70..900 Hz)
    """
    HOP = 0.005

    def __init__(self, x: np.ndarray, sr: int):
        self.sr = int(sr)
        hop = max(1, int(round(self.HOP * sr)))
        win = max(16, int(round(0.040 * sr)))
        n = max(1, (len(x) - win) // hop + 1) if len(x) >= win else 1
        xp = np.pad(x, (0, max(0, win - len(x))))
        idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
        hann = np.hanning(win).astype(np.float32)
        frames = xp[idx] * hann[None, :]
        e = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
        self.energy = (20.0 * np.log10(e + 1e-9)).astype(np.float64)

        nfft = 1 << int(math.ceil(math.log2(2 * win)))
        F = np.fft.rfft(frames, nfft)
        ac = np.fft.irfft(np.abs(F) ** 2, nfft)[:, :win]
        ac0 = ac[:, :1] + 1e-12
        lo, hi = max(1, int(sr / 900)), min(win - 1, int(sr / 70))
        if hi <= lo:
            hi = min(win - 1, lo + 2)
        acn = ac[:, lo:hi] / ac0
        wac = np.correlate(hann, hann, "full")[win - 1 :][lo:hi]
        acn = acn / np.maximum(wac / max(float(wac[0]), 1e-12), 1e-6)
        best = np.max(acn, axis=1)
        self.period = np.clip(best, 0.0, 1.0)

        mag = np.abs(F[:, : nfft // 2])
        edges = np.unique(np.geomspace(4, max(8, nfft // 2), 25).astype(int))
        bands = np.stack([mag[:, a:b].mean(axis=1) for a, b in zip(edges[:-1], edges[1:]) if b > a], axis=1)
        self.spec = np.log(bands + 1e-6)
        hf_b = min(mag.shape[1] - 1, int(3000 * nfft / sr))
        lf_a = max(1, int(80 * nfft / sr))
        lf_b = max(lf_a + 1, min(mag.shape[1], int(1000 * nfft / sr)))
        hf = mag[:, hf_b:].mean(axis=1)
        lf = mag[:, lf_a:lf_b].mean(axis=1)
        self.hf_ratio = np.log((hf + 1e-9) / (lf + 1e-9))

        peak = float(np.percentile(self.energy, 99))
        floor = float(np.percentile(self.energy, 5))
        self.sil_thr = min(max(floor + 8.0, peak - 45.0), peak - 35.0)
        self.peak = peak
        k = 30
        ep = np.pad(self.energy, k, mode="edge")
        local = np.lib.stride_tricks.sliding_window_view(ep, 2 * k + 1).max(axis=1)
        self.voiced = (self.period > 0.45) & (self.energy > np.maximum(peak - 40.0, local - 20.0)) & (self.hf_ratio < 0.0)
        self.n = n

    def t2f(self, t: float) -> int:
        return int(np.clip(round((t - 0.020) / self.HOP), 0, self.n - 1))

    def f2t(self, f: int) -> float:
        return f * self.HOP + 0.020

    def smooth_energy(self, f0: int, f1: int, k: int = 3) -> np.ndarray:
        e = self.energy[f0 : f1 + 1]
        if len(e) < 2 * k + 1:
            return e
        return np.convolve(np.pad(e, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")


def _henkan_find_boundary(
    ft: _HenkanFeatures,
    x_cls: str,
    y_cls: str,
    hint: float,
    lo: float,
    hi: float,
    y_ph: Optional[str] = None,
) -> Tuple[float, bool]:
    """
    Acoustic phoneme boundary refinement ported from Henkan (`u2v/audio.py:find_boundary`).
    Snaps `hint` inside `[lo, hi]` (seconds) to the true acoustic transition for `x_cls -> y_cls`.
    """
    lo = max(0.0, float(lo))
    hi = max(lo, float(hi))
    hint = max(lo, min(hi, float(hint)))
    f0, f1, fh = ft.t2f(lo), ft.t2f(hi), ft.t2f(hint)
    if f1 - f0 < 2:
        return hint, False
    rng = range(f0 + 1, f1 + 1)
    v = ft.voiced
    s = ft.energy < ft.sil_thr
    unv = ("uplos", "ufric")

    def _nearest(cands: List[int]) -> Optional[int]:
        return min(cands, key=lambda c: abs(c - fh)) if cands else None

    cand: Optional[int] = None
    if y_cls == "sil":
        cand = _nearest([f for f in rng if not s[f - 1] and s[f] and s[f : f + 4].all()])
    elif x_cls == "sil":
        cand = _nearest([f for f in rng if s[f - 1] and not s[f] and not s[f : f + 3].any()])
        if cand is not None and y_cls == "uplos":
            cand = max(f0, cand - 4)  # plosive closure sits in silence: start 20 ms before burst
    elif x_cls in ("vowel", "vcons", "vplos") and y_cls in unv:
        cand = _nearest([f for f in rng if v[f - 1] and not v[f] and not v[f : f + 3].any()])
        closure = (y_cls == "uplos") or (y_ph in ("ts", "ch"))
        c0 = cand if cand is not None else fh
        pl = ft.energy[max(f0, c0 - 25) : max(f0 + 1, c0 - 8)]
        if closure and len(pl) >= 4:
            plateau = float(np.median(pl))
            drop = [f for f in range(max(f0 + 1, c0 - 25), min(f1 + 1, c0 + 1)) if ft.energy[f] < plateau - 6.0]
            if drop and (cand is None or drop[0] < cand):
                cand = drop[0]
    elif x_cls in unv and y_cls in ("vowel", "vcons", "vplos"):
        cand = _nearest([f for f in rng if not v[f - 1] and v[f] and v[f : f + 3].all()])
    elif x_cls == "vowel" and y_cls == "vowel":
        sp = ft.spec[f0 : f1 + 1]
        if len(sp) > 8:
            dist = np.linalg.norm(sp[4:] - sp[:-4], axis=1)
            w = np.exp(-0.5 * ((np.arange(len(dist)) + 2 + f0 - fh) / 12.0) ** 2)
            cand = f0 + 2 + int(np.argmax(dist * w))

    if cand is None and x_cls != y_cls and "sil" not in (x_cls, y_cls):
        e = ft.smooth_energy(f0, f1)
        d = np.diff(e)
        if len(d):
            w = np.exp(-0.5 * ((np.arange(len(d)) + 1 + f0 - fh) / 8.0) ** 2)
            falling = (x_cls == "vowel") or (x_cls == "vcons" and y_cls != "vowel")
            score = (-d if falling else d) * w
            if float(score.max()) > 0.5:
                cand = f0 + int(np.argmax(score)) + 1

    if cand is None:
        return hint, False
    return max(lo, min(hi, ft.f2t(cand) - ft.HOP / 2.0)), True


@dataclass
class OtoEntry:
    wav_path: Path
    alias: str
    raw_alias: str
    group: str
    pitch: str
    color: str
    dup: int
    offset: float       # seconds
    consonant: float    # absolute seconds
    cutoff_raw: float   # ms as written (negative = duration from offset)
    preutter: float     # absolute seconds
    overlap: float      # absolute seconds

    def end_sec(self, wav_dur: float) -> float:
        c = self.cutoff_raw / 1000.0
        if c < 0.0:
            return min(wav_dur, self.offset - c)
        return max(self.offset, wav_dur - c)


def _read_utau_prefix_map(bank_root: Path) -> set:
    pairs = set()
    for dirpath, _, files in os.walk(bank_root):
        for fn in files:
            if fn.lower() == "prefix.map":
                txt = _read_text_auto(Path(dirpath) / fn)
                for line in txt.splitlines():
                    parts = line.split("\t")
                    if len(parts) >= 3:
                        pre, suf = parts[1].strip(), parts[2].strip()
                        if pre or suf:
                            pairs.add((pre, suf))
    return pairs


def _henkan_common_suffix(aliases: List[str], share: float = 0.9) -> str:
    """Henkan `oto.py:common_suffix` — detects folder-wide pitch/color tag (e.g. `C3`, `C3SF`, `_強`)."""
    if len(aliases) < 3:
        return ""
    best = ""
    for k in range(1, 9):
        tails = [a[-k:] for a in aliases if len(a) > k]
        if not tails:
            break
        s = max(set(tails), key=tails.count)
        if tails.count(s) < share * len(aliases):
            break
        best = s
    if re.fullmatch(r"[\u3040-\u30ffー\s\-_]*|[a-zA-Z0-9\-_]", best):
        return ""
    return best.lstrip() if best.strip() else ""


def _strip_utau_affixes(alias: str, affixes: set) -> Tuple[str, str]:
    for pre, suf in sorted(affixes, key=lambda p: -(len(p[0]) + len(p[1]))):
        if (not pre or alias.startswith(pre)) and (not suf or alias.endswith(suf)):
            if len(alias) > len(pre) + len(suf):
                core = alias[len(pre) : (len(alias) - len(suf) if suf else None)]
                return core, (pre + suf)
    m = _NOTE_SUFFIX_RE.search(alias)
    if m and m.start() > 0:
        return alias[: m.start()], m.group(0).lstrip("_")
    return alias, ""


_NOTE_GLUED_END_RE = re.compile(r"([A-G][#b]?[1-8])(?![0-9])$")


def _henkan_split_label(label: str) -> Tuple[str, str]:
    """Henkan `oto.py:split_label` -> `(pitch, color)` cleaned of recording-method noise & glued pitch suffixes (e.g. C_A3/CA3 -> A3, C)."""
    cleaned = _UTAU_NUMBERING_RE.sub(r"\1", label)
    pitch = ""
    parts: List[str] = []
    seen_lower: set = set()
    for raw_seg in cleaned.split("/"):
        seg = raw_seg.strip()
        if not seg:
            continue
        m = _NOTE_ANY_RE.search(seg)
        if m:
            if not pitch:
                pitch = m.group(1)
            seg = _NOTE_ANY_RE.sub("", seg)
        else:
            m2 = _NOTE_GLUED_END_RE.search(seg)
            if m2 and len(seg) <= 8:
                if not pitch:
                    pitch = m2.group(1)
                seg = seg[: m2.start()]
        seg = _UTAU_METHOD_WORDS_RE.sub("", seg).strip(" _-./")
        if seg and not _UTAU_MAIN_COLOR_RE.match(seg):
            key = seg.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                parts.append(seg)
    color = "_".join(parts)
    return pitch, color


_JP_UTAU_COLOR_MAP: Tuple[Tuple[str, str], ...] = (
    # Multi-char terms first so longer matches win over single kanji
    ("ささやき", "Whisper"), ("ウィスパー", "Whisper"), ("囁き", "Whisper"), ("囁", "Whisper"),
    ("ファルセット", "Falsetto"), ("裏声", "Falsetto"), ("うらごえ", "Falsetto"),
    ("シャウト", "Shout"), ("叫び", "Shout"), ("叫", "Shout"),
    ("グロウル", "Growl"), ("デスボ", "Growl"), ("がなり", "Growl"), ("怒鳴り", "Growl"),
    ("エッジ", "Edge"), ("力み", "Edge"), ("りきみ", "Edge"), ("キレ", "Kire"), ("切れ", "Kire"),
    ("パワー", "Power"), ("強音源", "Power"), ("強", "Strong"), ("つよ", "Strong"),
    ("ソフト", "Soft"), ("弱音源", "Soft"), ("弱", "Soft"), ("よわ", "Soft"), ("優", "Soft"),
    ("スイート", "Sweet"), ("甘", "Sweet"), ("あま", "Sweet"), ("可愛", "Cute"), ("幼", "Cute"),
    ("ダーク", "Dark"), ("暗", "Dark"), ("病", "Dark"), ("低音", "Dark"),
    ("ブライト", "Bright"), ("クリア", "Clear"), ("明", "Clear"), ("爽", "Clear"),
    ("ノーマル", "Main"), ("通常", "Main"), ("普通", "Main"), ("基本", "Main"),
    ("大人", "Adult"), ("艶", "Tsuya"), ("元気", "Genki"), ("泣き", "Cry"), ("泣", "Cry"),
    ("笑い", "Smile"), ("笑", "Smile"), ("硬", "Hard"), ("柔", "Gentle"), ("濃", "Deep"), ("淡", "Light"),
    ("男", "Male"), ("女", "Female"), ("中性", "Neutral"), ("少年", "Boy"), ("少女", "Girl"),
    ("↑", "Up"), ("↓", "Down"), ("☆", "Star"), ("★", "Star"), ("♪", "Song"),
)

_KANA_SIMPLE_MAP = {
    "あ":"a","い":"i","う":"u","え":"e","お":"o",
    "か":"ka","き":"ki","く":"ku","け":"ke","こ":"ko",
    "さ":"sa","し":"shi","す":"su","せ":"se","そ":"so",
    "た":"ta","ち":"chi","つ":"tsu","て":"te","と":"to",
    "な":"na","に":"ni","ぬ":"nu","ね":"ne","の":"no",
    "は":"ha","ひ":"hi","ふ":"fu","へ":"he","ほ":"ho",
    "ま":"ma","み":"mi","む":"mu","め":"me","も":"mo",
    "や":"ya","ゆ":"yu","よ":"yo",
    "ら":"ra","り":"ri","る":"ru","れ":"re","ろ":"ro",
    "わ":"wa","を":"wo","ん":"n",
    "が":"ga","ぎ":"gi","ぐ":"gu","げ":"ge","ご":"go",
    "ざ":"za","じ":"ji","ず":"zu","ぜ":"ze","ぞ":"zo",
    "だ":"da","ぢ":"ji","づ":"zu","で":"de","ど":"do",
    "ば":"ba","び":"bi","ぶ":"bu","べ":"be","ぼ":"bo",
    "ぱ":"pa","ぴ":"pi","ぷ":"pu","ぺ":"pe","ぽ":"po",
    "ゃ":"ya","ゅ":"yu","ょ":"yo","っ":"t","ー":"",
}


def _romanize_non_ascii_label(raw: str) -> str:
    """Converts Japanese kanji/kana or arbitrary Unicode UTAU color names into clean ASCII labels."""
    s = raw.strip()
    if not s:
        return ""
    # Replace known Japanese UTAU voice-color terms first
    for jp, en in _JP_UTAU_COLOR_MAP:
        if jp in s:
            s = s.replace(jp, f"_{en}_")
    # Romanize any remaining hiragana/katakana characters
    hira = katakana_to_hiragana(s)
    out_chars: List[str] = []
    has_unmapped_non_ascii = False
    for ch in hira:
        if ch.isascii():
            out_chars.append(ch)
        elif ch in _KANA_SIMPLE_MAP:
            out_chars.append(_KANA_SIMPLE_MAP[ch])
        else:
            has_unmapped_non_ascii = True
    res = "".join(out_chars)
    res = res.replace("#", "s").replace("/", "_").replace(" ", "_")
    res = re.sub(r"[^A-Za-z0-9_]", "", res)
    res = re.sub(r"_+", "_", res).strip("_")
    if res:
        return res
    if has_unmapped_non_ascii:
        import hashlib
        h4 = hashlib.md5(raw.strip().encode("utf-8")).hexdigest()[:4].upper()
        return f"Color_{h4}"
    return ""


def _sanitize_group_label(raw_label: str) -> str:
    clean = _romanize_non_ascii_label(raw_label)
    return clean or "Main"


def _parse_utau_alias_to_r2(alias: str) -> Optional[Tuple[Optional[str], List[str], bool]]:
    """
    Henkan-style Japanese UTAU alias parser -> `(lead_vowel_or_None, target_r2_phonemes, is_initial_sil)`.
    Handles:
      - VCV: `"a か"` / `"a ka"` -> `("a", ["k", "a"], False)`
      - Initial CV / V: `"- あ"` / `"- か"` -> `(None, ["a"], True)` / `(None, ["k", "a"], True)`
      - Bare CV / V: `"か"` / `"あ"` -> `(None, ["k", "a"], False)`
      - VV: `"a あ"` -> `("a", ["a"], False)`
      - Vowel release: `"a R"` / `"a -"` -> `("a", ["sil"], False)`
      - CVVC VC: `"a k"` / `"a ky"` / `"a sh"` -> `("a", ["k"], False)`
      - Sokuon / Glottal stop: `"a っ"` -> `("a", ["cl"], False)`
      - Breaths: `"息"` / `"吸"` / `"br"` -> `(None, ["br"], True)`
    """
    a = katakana_to_hiragana(alias.strip()).rstrip("'’↑↓☆★♪")
    if not a or "・" in a:
        return None
    a = re.sub(r"(?<=[^\s\d])\d+$", "", a).strip()
    if a in ("息", "吸", "br", "breath", "br1", "br2", "br3"):
        return (None, ["br"], True)

    if " " in a:
        parts = a.split()
        if len(parts) != 2:
            return None
        left, right = parts[0], parts[1]
        is_init = False
        if left in ("-", "R", "_", "sil", "Sil"):
            lead_v = None
            is_init = True
        else:
            left_rom = _KANA_SYLLABLE_TABLE.get(left, left.lower())
            if left_rom in ("a", "i", "u", "e", "o", "n", "nn"):
                lead_v = "N" if left_rom in ("n", "nn") else left_rom
            else:
                return None

        if right in ("-", "R", "_", "sil", "Sil"):
            return (lead_v, ["sil"], is_init) if lead_v is not None else None
        if right in ("息", "吸", "br", "breath"):
            return (lead_v, ["br"], is_init)
        if right in ("っ", "q", "Q"):
            return (lead_v, ["cl"], is_init)

        right_rom = _KANA_SYLLABLE_TABLE.get(right, right.lower())
        tgt = _ROMAJI_TO_PHONES.get(right_rom)
        if tgt is None:
            return None
        return (lead_v, list(tgt), is_init)

    is_init = a.startswith("-")
    if is_init:
        a = a[1:].strip()
    if a in ("っ", "q", "Q"):
        return (None, ["cl"], is_init)
    rom = _KANA_SYLLABLE_TABLE.get(a, a.lower())
    tgt = _ROMAJI_TO_PHONES.get(rom)
    if tgt is None:
        return None
    return (None, list(tgt), is_init)


def _write_hts_lab(lab_path: Path, phonemes: Sequence[str], boundaries: Sequence[float]) -> None:
    lab_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, ph in enumerate(phonemes):
        t0 = int(round(float(boundaries[i]) * 1e7))
        t1 = int(round(float(boundaries[i + 1]) * 1e7))
        if t1 > t0:
            lines.append(f"{t0} {t1} {ph}")
    lab_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _autolabel_full_vcv_wav(
    wav_path: Path,
    x_full: np.ndarray,
    sr: int,
    ent_rows: List[Tuple[OtoEntry, Optional[str], List[str], bool]],
) -> Optional[Tuple[np.ndarray, List[str], List[float]]]:
    """
    UTAR1 + Henkan Full-WAV Japanese VCV Auto-Labeler!
    Instead of chopping a continuous 7-mora VCV recording (`_あかきくけこ.wav`) into tiny pieces,
    keeps the ENTIRE continuous recording intact and places every `sil | V | C | V | ... | sil`
    boundary acoustically via Henkan's `_HenkanFeatures` + `_henkan_find_boundary`!
    """
    wav_dur = len(x_full) / float(sr)
    if wav_dur < 0.12 or len(ent_rows) < 2:
        return None

    # Sort entries chronologically by preutterance (deduplicate near-identical timestamps < 25ms)
    ordered = sorted(ent_rows, key=lambda r: (r[0].preutter, r[0].offset))
    seq: List[Tuple[OtoEntry, Optional[str], List[str], bool]] = []
    for item in ordered:
        if seq and abs(item[0].preutter - seq[-1][0].preutter) < 0.025:
            # Prefer VCV (has lead_v) over duplicate CV at same timestamp
            if item[1] is not None and seq[-1][1] is None:
                seq[-1] = item
            continue
        seq.append(item)

    if len(seq) < 2:
        return None

    ft = _HenkanFeatures(x_full, sr)

    # Trim outer dead air to 60 ms around first offset .. last end so we don't carry 3s of silence
    raw_first = max(0.0, seq[0][0].offset)
    raw_last = min(wav_dur, max(r[0].end_sec(wav_dur) for r in seq))
    if raw_last - raw_first < 0.10:
        return None

    # Build continuous phoneme timeline + acoustic boundaries in full-WAV coordinates
    phs: List[str] = ["sil"]
    bnds: List[float] = [0.0]

    # 1. Start of first entry
    e0, lead0, tgt0, _ = seq[0]
    first_phs: List[str] = []
    if lead0 is not None:
        first_phs.append(lead0)
    if tgt0 != ["sil"]:
        first_phs.extend(tgt0)
    if not first_phs:
        return None

    t_voice_start, _ = _henkan_find_boundary(
        ft, "sil", _r2_pclass(first_phs[0]),
        hint=e0.offset, lo=max(0.0, e0.offset - 0.08), hi=min(wav_dur, e0.preutter + 0.02),
        y_ph=first_phs[0],
    )
    t_voice_start = max(0.005, min(raw_last - 0.06, t_voice_start))
    bnds.append(t_voice_start)

    # Emit first entry's phonemes
    if len(first_phs) == 1:
        phs.append(first_phs[0])
    elif len(first_phs) == 2:
        # Either [C, V] or [V1, V2]
        p_a, p_b = first_phs[0], first_phs[1]
        hint_ab = e0.preutter if (t_voice_start + 0.015 < e0.preutter < raw_last - 0.02) else (t_voice_start + TYPICAL_CONS_DUR_R2.get(p_a, 0.06))
        t_ab, _ = _henkan_find_boundary(
            ft, _r2_pclass(p_a), _r2_pclass(p_b),
            hint=hint_ab, lo=t_voice_start + 0.012, hi=min(raw_last - 0.02, max(e0.consonant, hint_ab + 0.05)),
            y_ph=p_b,
        )
        phs.extend([p_a, p_b])
        bnds.append(t_ab)
    else:
        # [V1, C, V2]
        v1, c_ph, v2 = first_phs[0], first_phs[1], first_phs[2]
        c_dur = TYPICAL_CONS_DUR_R2.get(c_ph, 0.06)
        t_cv, _ = _henkan_find_boundary(
            ft, _r2_pclass(c_ph), "vowel",
            hint=e0.preutter, lo=t_voice_start + 0.030, hi=min(raw_last - 0.02, max(e0.consonant, e0.preutter + 0.04)),
            y_ph=v2,
        )
        t_vc, _ = _henkan_find_boundary(
            ft, "vowel", _r2_pclass(c_ph),
            hint=max(t_voice_start + 0.015, t_cv - c_dur),
            lo=t_voice_start + 0.015, hi=max(t_voice_start + 0.020, t_cv - 0.015),
            y_ph=c_ph,
        )
        phs.extend([v1, c_ph, v2])
        bnds.extend([t_vc, t_cv])

    # 2. Subsequent entries along the same continuous WAV
    for idx in range(1, len(seq)):
        ent, lead_v, tgt, _ = seq[idx]
        prev_t = bnds[-1]
        nxt_limit = seq[idx + 1][0].preutter - 0.02 if idx + 1 < len(seq) else raw_last

        if tgt == ["sil"]:
            # Vowel release (`a R` / `a -`) -> find exact silence drop!
            t_end, _ = _henkan_find_boundary(
                ft, _r2_pclass(phs[-1]), "sil",
                hint=ent.preutter if ent.preutter > prev_t + 0.02 else ent.end_sec(wav_dur),
                lo=prev_t + 0.02, hi=min(wav_dur, ent.end_sec(wav_dur) + 0.08),
            )
            bnds.append(max(prev_t + 0.015, t_end))
            phs.append("sil")
            break

        if len(tgt) == 2:
            # Standard VCV mora (`a か` -> add `k`, `a` onto current vowel `a`)
            c_ph, v_ph = tgt[0], tgt[1]
            c_dur = TYPICAL_CONS_DUR_R2.get(c_ph, 0.06)
            # Trust human-oto'd ent.preutter closely (+/-25 ms max snap) so voiced consonants never jump!
            hi_cv = min(wav_dur - 0.02, nxt_limit, ent.preutter + 0.025)
            lo_cv = max(prev_t + 0.020, ent.preutter - 0.025)
            if hi_cv <= lo_cv + 0.004:
                t_cv = max(prev_t + 0.020, min(wav_dur - 0.02, ent.preutter))
            else:
                t_cv, _ = _henkan_find_boundary(
                    ft, _r2_pclass(c_ph), _r2_pclass(v_ph),
                    hint=ent.preutter, lo=lo_cv, hi=hi_cv, y_ph=v_ph,
                )
            lo_vc = max(prev_t + 0.015, t_cv - max(0.16, c_dur * 2.2))
            hi_vc = max(lo_vc + 0.005, t_cv - 0.015)
            t_vc, _ = _henkan_find_boundary(
                ft, _r2_pclass(phs[-1]), _r2_pclass(c_ph),
                hint=max(lo_vc, min(hi_vc, t_cv - c_dur)),
                lo=lo_vc, hi=hi_vc, y_ph=c_ph,
            )
            if t_vc > prev_t + 0.010 and t_cv > t_vc + 0.010:
                bnds.extend([t_vc, t_cv])
                phs.extend([c_ph, v_ph])
        elif len(tgt) == 1:
            # VV (`a い`), VC (`a k`), or glottal stop (`a っ`)
            p_new = tgt[0]
            lo_t = max(prev_t + 0.020, ent.preutter - 0.025)
            hi_t = min(wav_dur - 0.02, nxt_limit, max(lo_t + 0.005, ent.preutter + 0.025))
            t_split, _ = _henkan_find_boundary(
                ft, _r2_pclass(phs[-1]), _r2_pclass(p_new),
                hint=ent.preutter, lo=lo_t, hi=hi_t, y_ph=p_new,
            )
            if t_split > prev_t + 0.010:
                bnds.append(t_split)
                phs.append(p_new)
        elif len(tgt) >= 3:
            # Multi-phoneme syllable/cluster (e.g. EN `str`, ZH `p A N`, YUE `s a :k_}`, KO `h 6 n`)
            span_lo = max(prev_t + 0.015, ent.offset)
            span_hi = min(wav_dur - 0.02, nxt_limit)
            if span_hi > span_lo + 0.015 * len(tgt):
                w_list = [1.0 if _r2_pclass(p) == "vowel" else 0.45 for p in tgt]
                w_tot = sum(w_list) or 1.0
                t_c = span_lo
                ok_multi = True
                new_bs = []
                for pi, p_item in enumerate(tgt):
                    if pi == 0:
                        t_b = max(prev_t + 0.012, min(span_hi - 0.012 * len(tgt), span_lo))
                    else:
                        t_c += (span_hi - span_lo) * (w_list[pi - 1] / w_tot)
                        t_b = max(new_bs[-1] + 0.012, min(span_hi - 0.012 * (len(tgt) - pi), t_c))
                    new_bs.append(t_b)
                if new_bs and new_bs[0] > prev_t + 0.010:
                    bnds.extend(new_bs)
                    phs.extend(tgt)

    # 3. Trailing silence boundary
    if phs[-1] != "sil":
        t_tail, _ = _henkan_find_boundary(
            ft, _r2_pclass(phs[-1]), "sil",
            hint=raw_last, lo=max(bnds[-1] + 0.025, raw_last - 0.08), hi=min(wav_dur, raw_last + 0.15),
        )
        t_tail = max(bnds[-1] + 0.020, min(wav_dur, t_tail))
        bnds.append(t_tail)
        phs.append("sil")

    # Crop outer silence to a clean 60 ms pad on both sides & shift boundaries
    pad_sec = 0.060
    t_crop_a = max(0.0, bnds[1] - pad_sec)
    t_crop_b = min(wav_dur, bnds[-1] + pad_sec)
    s_a, s_b = int(round(t_crop_a * sr)), int(round(t_crop_b * sr))
    if s_b - s_a < int(0.10 * sr):
        return None

    x_out = x_full[s_a:s_b].copy()
    out_dur = len(x_out) / float(sr)
    out_bnds = [0.0] + [max(0.005, min(out_dur - 0.005, t - t_crop_a)) for t in bnds[1:]] + [out_dur]

    if len(out_bnds) != len(phs) + 1 or any(out_bnds[k] <= out_bnds[k - 1] + 0.001 for k in range(1, len(out_bnds))):
        return None
    return x_out, phs, out_bnds



def _append_cv_to_vcv_chains(
    gname: str,
    group_samples: List[srb.AnnotatedSample],
    stage_dir: Path,
    export_lab_dir: Optional[Path],
    sr: int = 44100,
    vowels_set: Optional[Set[str]] = None,
) -> int:
    """
    Upgrades pure-CV UTAU banks (which have 0 VCV WAVs and therefore lack `V->C` and `V->V`
    diphones) by chaining clean CV/V cores into smooth continuous `V->V` and `V->C->V`
    phrases with equal-power crossfades. Eliminates choppy `sil` gaps and `-` slur errors!
    """
    pad_sec = 0.060
    pad_n = int(round(pad_sec * sr))

    # Extract trimmed audio cores: (x_core, phs_no_sil, rel_bnds)
    vowels: Dict[str, Tuple[np.ndarray, List[str], List[float]]] = {}
    cv_units: List[Tuple[np.ndarray, List[str], List[float]]] = []
    for smp in group_samples:
        if len(smp.phonemes) < 3 or smp.phonemes[0] != "sil" or smp.phonemes[-1] != "sil":
            continue
        inner = smp.phonemes[1:-1]
        t0, t1 = smp.boundaries[1], smp.boundaries[-2]
        if (t1 - t0) < 0.08:
            continue
        try:
            x, _ = srb.load_wav_mono_44k(smp.wav_path)
        except Exception:
            continue
        s0 = max(0, int(round(t0 * sr)))
        s1 = min(len(x), int(round(t1 * sr)))
        if s1 - s0 < int(0.06 * sr):
            continue
        core = x[s0:s1].copy()
        rel_b = [b - t0 for b in smp.boundaries[1:-1]]
        _vset_ch = vowels_set if vowels_set is not None else R2_JA_VOWELS
        if len(inner) == 1 and inner[0] in _vset_ch:
            if inner[0] not in vowels or len(core) > len(vowels[inner[0]][0]):
                vowels[inner[0]] = (core, inner, rel_b)
        elif len(inner) == 2 and inner[0] not in _vset_ch and inner[1] in _vset_ch:
            cv_units.append((core, inner, rel_b))

    if len(vowels) < 3 or not cv_units:
        return 0

    def _glue_chain(pieces: List[Tuple[np.ndarray, List[str], List[float]]], xfade_ms: float) -> Optional[Tuple[np.ndarray, List[str], List[float]]]:
        if len(pieces) < 2:
            return None
        xf_n = max(64, int(round(xfade_ms * 0.001 * sr)))
        cur_x, cur_phs, cur_b = pieces[0][0].copy(), list(pieces[0][1]), list(pieces[0][2])
        for nxt_x, nxt_phs, nxt_b in pieces[1:]:
            ov = min(xf_n, len(cur_x) // 4, len(nxt_x) // 4)
            if ov < 32:
                return None
            # Equal-power Hann crossfade
            t_f = np.linspace(0.0, math.pi * 0.5, ov, dtype=np.float32)
            fade_out = np.cos(t_f)
            fade_in = np.sin(t_f)
            joined = np.empty(len(cur_x) + len(nxt_x) - ov, dtype=np.float32)
            joined[: len(cur_x) - ov] = cur_x[:-ov]
            joined[len(cur_x) - ov : len(cur_x)] = cur_x[-ov:] * fade_out + nxt_x[:ov] * fade_in
            joined[len(cur_x) :] = nxt_x[ov:]
            # Shift next boundaries cleanly around the midpoint of overlap
            splice_t = (len(cur_x) - ov * 0.5) / float(sr)
            cur_b[-1] = splice_t
            shift = (len(cur_x) - ov) / float(sr)
            for b_val in nxt_b[1:]:
                cur_b.append(max(cur_b[-1] + 0.010, shift + b_val))
            cur_phs.extend(nxt_phs)
            cur_x = joined

        # Add clean 60ms outer silence pads with 8ms edge ramps
        fn = min(int(0.008 * sr), len(cur_x) // 6)
        if fn > 1:
            r = np.float32(0.5) * (np.float32(1.0) - np.cos(np.linspace(0.0, math.pi, fn, dtype=np.float32)))
            cur_x[:fn] *= r
            cur_x[-fn:] *= r[::-1]
        padded = np.concatenate([np.zeros(pad_n, dtype=np.float32), cur_x, np.zeros(pad_n, dtype=np.float32)])
        total_sec = len(padded) / float(sr)
        out_phs = ["sil"] + cur_phs + ["sil"]
        out_bnds = [0.0] + [pad_sec + b for b in cur_b] + [total_sec]
        if len(out_bnds) != len(out_phs) + 1 or any(out_bnds[k] <= out_bnds[k - 1] + 0.002 for k in range(1, len(out_bnds))):
            return None
        return padded, out_phs, out_bnds

    added = 0
    out_dir = stage_dir / gname
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Full V->V vowel-to-vowel transition chains (covers all V1->V2 & '-' slurs!)
    v_order = [v for v in ("a", "i", "u", "e", "o", "N") if v in vowels] or sorted(vowels.keys())
    vv_seqs = [
        ["a", "i", "u", "e", "o", "a"],
        ["a", "u", "i", "o", "e", "a"],
        ["a", "e", "i", "a", "o", "u"],
        ["u", "o", "i", "e", "u", "N"],
        ["a", "N", "i", "N", "u", "N"],
        ["e", "N", "o", "N", "a", "a"],
        ["i", "i", "u", "u", "e", "e", "o", "o"],
    ]
    for si, seq in enumerate(vv_seqs):
        pcs = []
        for v in seq:
            if v not in vowels:
                continue
            vx, vp, vb = vowels[v]
            # Trim long standalone vowel to ~220ms steady core
            max_n = min(len(vx), int(0.220 * sr))
            pcs.append((vx[:max_n], vp, [0.0, max_n / float(sr)]))
        res = _glue_chain(pcs, xfade_ms=28.0)
        if res is None:
            continue
        wx, phs, bnds = res
        wpath = out_dir / f"cvchain_vv_{si:03d}.wav"
        _write_mono16_wav(wpath, wx, sr)
        if export_lab_dir is not None:
            lw = export_lab_dir / gname / wpath.name
            _write_mono16_wav(lw, wx, sr)
            _write_hts_lab(lw.with_suffix(".lab"), phs, bnds)
        group_samples.append(srb.AnnotatedSample(wav_path=wpath, group_name=gname, sample_name=wpath.stem, phonemes=phs, boundaries=bnds))
        added += 1

    # 2. V->C->V continuous chains: pair every CV unit with leading vowels in 5-mora legato phrases
    # Trim each CV unit's trailing vowel to ~200ms so chains stay crisp & compact
    trimmed_cvs = []
    for cx, cp, cb in cv_units:
        t_cv = cb[1]
        keep_sec = min(cb[-1], max(t_cv + 0.160, 0.220))
        kn = min(len(cx), int(round(keep_sec * sr)))
        if kn > int((t_cv + 0.04) * sr):
            trimmed_cvs.append((cx[:kn], cp, [0.0, t_cv, kn / float(sr)]))

    # Build 2 passes rotating leading vowels so every C gets multiple preceding vowels (a, i, u, e, o, N)
    for pass_i in range(2):
        rot = trimmed_cvs[pass_i::2] + trimmed_cvs[(pass_i + 1)::2]
        for ci in range(0, len(rot), 4):
            chunk = rot[ci : ci + 4]
            if not chunk:
                continue
            lead_v = v_order[(ci // 4 + pass_i * 2) % len(v_order)]
            vx, vp, _ = vowels[lead_v]
            vn = min(len(vx), int(0.180 * sr))
            pcs = [(vx[:vn], vp, [0.0, vn / float(sr)])] + chunk
            res = _glue_chain(pcs, xfade_ms=16.0)
            if res is None:
                continue
            wx, phs, bnds = res
            wpath = out_dir / f"cvchain_vcv_{pass_i}_{ci:04d}.wav"
            _write_mono16_wav(wpath, wx, sr)
            if export_lab_dir is not None:
                lw = export_lab_dir / gname / wpath.name
                _write_mono16_wav(lw, wx, sr)
                _write_hts_lab(lw.with_suffix(".lab"), phs, bnds)
            group_samples.append(srb.AnnotatedSample(wav_path=wpath, group_name=gname, sample_name=wpath.stem, phonemes=phs, boundaries=bnds))
            added += 1

    return added



def _autolabel_full_vcv_wav_hybrid(
    wav_path: Path,
    x_full: np.ndarray,
    sr: int,
    entries_for_wav: List[Tuple[OtoEntry, Optional[str], List[str], bool]],
) -> Optional[Tuple[np.ndarray, List[str], List[float]]]:
    """
    Hybrid UTAR1 + Henkan aligner (best of both worlds):
      1. C -> V (vowel onset): locks tightly (+/-12 ms acoustic micro-snap) around the human-oto'd
         UTAR1 `offset + preutterance` anchor so beat timing stays rock-solid.
      2. V -> C (consonant onset): uses UTAR1 `offset + overlap` as the hard left floor (preventing
         backward drift) while running Henkan's acoustic boundary finder inside `[overlap, preutter]`
         so the previous vowel tail is NEVER swallowed into unvoiced consonants!
      3. Trailing silence: anchored cleanly to UTAR1 `cutoff2` (`end_sec`) with acoustic refinement.
    """
    wav_dur = len(x_full) / float(sr)
    seq = sorted(entries_for_wav, key=lambda item: (item[0].offset, item[0].preutter))
    if not seq:
        return None

    ft = _HenkanFeatures(x_full, sr)
    phs: List[str] = ["sil"]
    bnds: List[float] = [0.0]

    e0, lead0, tgt0, is_init0 = seq[0]
    raw_last = max(e.end_sec(wav_dur) for e, _, _, _ in seq)
    raw_last = max(e0.preutter + 0.05, min(wav_dur, raw_last))

    first_phs: List[str] = []
    if lead0 is not None and not is_init0:
        first_phs.append(lead0)
    first_phs.extend([p for p in tgt0 if p != "sil"])
    if not first_phs:
        return None

    t_voice_start, _ = _henkan_find_boundary(
        ft, "sil", _r2_pclass(first_phs[0]),
        hint=max(0.0, e0.offset),
        lo=max(0.0, e0.offset - 0.05),
        hi=min(wav_dur - 0.03, max(e0.offset + 0.06, e0.preutter - 0.015)),
        y_ph=first_phs[0],
    )
    bnds.append(max(0.005, t_voice_start))

    if len(first_phs) == 1:
        phs.append(first_phs[0])
    elif len(first_phs) == 2:
        p_a, p_b = first_phs[0], first_phs[1]
        lo_cv = max(t_voice_start + 0.012, e0.preutter - 0.012)
        hi_cv = min(raw_last - 0.02, e0.preutter + 0.012)
        if hi_cv > lo_cv + 0.003:
            t_ab, _ = _henkan_find_boundary(ft, _r2_pclass(p_a), _r2_pclass(p_b), hint=e0.preutter, lo=lo_cv, hi=hi_cv, y_ph=p_b)
        else:
            t_ab = max(t_voice_start + 0.012, min(raw_last - 0.02, e0.preutter))
        phs.extend([p_a, p_b])
        bnds.append(t_ab)
    else:
        v1, c_ph, v2 = first_phs[0], first_phs[1], first_phs[2]
        c_dur = TYPICAL_CONS_DUR_R2.get(c_ph, 0.055)
        lo_cv = max(t_voice_start + 0.025, e0.preutter - 0.012)
        hi_cv = min(raw_last - 0.02, e0.preutter + 0.012)
        t_cv = _henkan_find_boundary(ft, _r2_pclass(c_ph), "vowel", hint=e0.preutter, lo=lo_cv, hi=hi_cv, y_ph=v2)[0] if hi_cv > lo_cv + 0.003 else max(t_voice_start + 0.025, e0.preutter)
        _is_vless_stop = c_ph in ("k", "t", "p", "ky", "ty", "py")
        _is_voiced_stop = c_ph in ("g", "d", "b", "gy", "dy", "by")
        _is_affr = c_ph in ("ts", "ch")
        _max_c_span = 0.072 if _is_vless_stop else (0.068 if _is_voiced_stop else (0.088 if _is_affr else max(0.115, c_dur * 1.6)))
        _c_hint_dur = min(0.056, c_dur) if _is_vless_stop else (min(0.052, c_dur) if _is_voiced_stop else (min(0.072, c_dur) if _is_affr else c_dur))
        ov_floor = e0.overlap if (t_voice_start + 0.012 < e0.overlap < t_cv - 0.015) else (t_voice_start + 0.015)
        lo_vc = max(t_voice_start + 0.015, ov_floor, t_cv - _max_c_span)
        hi_vc = max(lo_vc + 0.004, t_cv - 0.015)
        t_vc, _ = _henkan_find_boundary(ft, "vowel", _r2_pclass(c_ph), hint=max(lo_vc, min(hi_vc, t_cv - _c_hint_dur)), lo=lo_vc, hi=hi_vc, y_ph=c_ph)
        phs.extend([v1, c_ph, v2])
        bnds.extend([t_vc, t_cv])

    for idx in range(1, len(seq)):
        ent, lead_v, tgt, _ = seq[idx]
        prev_t = bnds[-1]
        nxt_limit = seq[idx + 1][0].preutter - 0.018 if idx + 1 < len(seq) else raw_last

        if tgt == ["sil"]:
            t_end, _ = _henkan_find_boundary(
                ft, _r2_pclass(phs[-1]), "sil",
                hint=ent.preutter if ent.preutter > prev_t + 0.02 else ent.end_sec(wav_dur),
                lo=prev_t + 0.02, hi=min(wav_dur, ent.end_sec(wav_dur) + 0.06),
            )
            bnds.append(max(prev_t + 0.015, t_end))
            phs.append("sil")
            break

        if len(tgt) == 2:
            c_ph, v_ph = tgt[0], tgt[1]
            c_dur = TYPICAL_CONS_DUR_R2.get(c_ph, 0.055)
            # Tight +/-12ms acoustic micro-snap around UTAR1 preutterance
            lo_cv = max(prev_t + 0.020, ent.preutter - 0.012)
            hi_cv = min(wav_dur - 0.02, nxt_limit, ent.preutter + 0.012)
            if hi_cv > lo_cv + 0.003:
                t_cv, _ = _henkan_find_boundary(ft, _r2_pclass(c_ph), _r2_pclass(v_ph), hint=ent.preutter, lo=lo_cv, hi=hi_cv, y_ph=v_ph)
            else:
                t_cv = max(prev_t + 0.020, min(wav_dur - 0.02, ent.preutter))
            # Use UTAR1 overlap as hard left floor for V -> C, with realistic SynthV stop/affricate duration caps!
            _is_vless_stop = c_ph in ("k", "t", "p", "ky", "ty", "py")
            _is_voiced_stop = c_ph in ("g", "d", "b", "gy", "dy", "by")
            _is_affr = c_ph in ("ts", "ch")
            _max_c_span = 0.072 if _is_vless_stop else (0.068 if _is_voiced_stop else (0.088 if _is_affr else max(0.115, c_dur * 1.6)))
            _c_hint_dur = min(0.056, c_dur) if _is_vless_stop else (min(0.052, c_dur) if _is_voiced_stop else (min(0.072, c_dur) if _is_affr else c_dur))
            ov_floor = ent.overlap if (prev_t + 0.015 < ent.overlap < t_cv - 0.015) else (prev_t + 0.015)
            lo_vc = max(prev_t + 0.015, ov_floor, t_cv - _max_c_span)
            hi_vc = max(lo_vc + 0.004, t_cv - 0.015)
            t_vc, _ = _henkan_find_boundary(
                ft, _r2_pclass(phs[-1]), _r2_pclass(c_ph),
                hint=max(lo_vc, min(hi_vc, t_cv - _c_hint_dur)),
                lo=lo_vc, hi=hi_vc, y_ph=c_ph,
            )
            if t_vc > prev_t + 0.010 and t_cv > t_vc + 0.010:
                bnds.extend([t_vc, t_cv])
                phs.extend([c_ph, v_ph])
        elif len(tgt) == 1:
            p_new = tgt[0]
            lo_t = max(prev_t + 0.020, ent.preutter - 0.012)
            hi_t = min(wav_dur - 0.02, nxt_limit, max(lo_t + 0.004, ent.preutter + 0.012))
            t_split = _henkan_find_boundary(ft, _r2_pclass(phs[-1]), _r2_pclass(p_new), hint=ent.preutter, lo=lo_t, hi=hi_t, y_ph=p_new)[0] if hi_t > lo_t + 0.003 else max(prev_t + 0.020, ent.preutter)
            if t_split > prev_t + 0.010:
                bnds.append(t_split)
                phs.append(p_new)
        elif len(tgt) >= 3:
            span_lo = max(prev_t + 0.015, ent.overlap if ent.overlap > prev_t + 0.012 else ent.offset)
            span_hi = min(wav_dur - 0.02, nxt_limit)
            if span_hi > span_lo + 0.014 * len(tgt):
                w_list = [1.0 if _r2_pclass(p) == "vowel" else 0.45 for p in tgt]
                w_tot = sum(w_list) or 1.0
                t_c = span_lo
                new_bs = []
                for pi, p_item in enumerate(tgt):
                    if pi == 0:
                        t_b = max(prev_t + 0.012, min(span_hi - 0.012 * len(tgt), span_lo))
                    else:
                        t_c += (span_hi - span_lo) * (w_list[pi - 1] / w_tot)
                        t_b = max(new_bs[-1] + 0.012, min(span_hi - 0.012 * (len(tgt) - pi), t_c))
                    new_bs.append(t_b)
                if new_bs and new_bs[0] > prev_t + 0.010:
                    bnds.extend(new_bs)
                    phs.extend(tgt)

    if phs[-1] != "sil":
        _tail_is_cons = _r2_pclass(phs[-1]) != "vowel"
        _tail_lo = max(bnds[-1] + 0.030, raw_last - (0.45 if _tail_is_cons else 0.08))
        _tail_hi = min(wav_dur, bnds[-1] + 0.24 if _tail_is_cons else raw_last + 0.10)
        _tail_hi = max(_tail_lo + 0.015, _tail_hi)
        _tail_hint = min(_tail_hi, bnds[-1] + 0.11) if _tail_is_cons else min(_tail_hi, raw_last)
        t_tail, _ = _henkan_find_boundary(
            ft, _r2_pclass(phs[-1]), "sil",
            hint=_tail_hint, lo=_tail_lo, hi=_tail_hi,
        )
        bnds.append(max(bnds[-1] + 0.020, min(wav_dur, t_tail)))
        phs.append("sil")

    pad_sec = 0.060
    t_crop_a = max(0.0, bnds[1] - pad_sec)
    t_crop_b = min(wav_dur, bnds[-1] + pad_sec)
    s_a, s_b = int(round(t_crop_a * sr)), int(round(t_crop_b * sr))
    if s_b - s_a < int(0.10 * sr):
        return None
    x_out = x_full[s_a:s_b].copy()
    out_dur = len(x_out) / float(sr)
    out_bnds = [0.0] + [max(0.005, min(out_dur - 0.005, t - t_crop_a)) for t in bnds[1:]] + [out_dur]
    if len(out_bnds) != len(phs) + 1 or any(out_bnds[k] <= out_bnds[k - 1] + 0.002 for k in range(1, len(out_bnds))):
        return None
    return x_out, phs, out_bnds

def _autolabel_full_vcv_wav_utar1(
    wav_path: Path,
    x_full: np.ndarray,
    sr: int,
    entries_for_wav: List[Tuple[OtoEntry, Optional[str], List[str], bool]],
) -> Optional[Tuple[np.ndarray, List[str], List[float]]]:
    """
    Exact UTAR1 v2 (`genon2wavlab` + `utaupy.otoini.monophonize` + `otoini2label`) boundary engine:
      - Directly trusts human-oto'd UTAU timestamps instead of guessing consonant lengths:
          * 2-phoneme CV (`k a`): consonant starts at `offset + overlap`, vowel starts at `offset + preutterance`.
          * 1-phoneme vowel (`a`, `N`): starts at `offset + preutterance`.
          * Release (`a R` / `a -`): silence starts at `offset + preutterance` (or `end_sec`).
      - Falls back cleanly to `preutterance - typical_cons_dur` only if `overlap >= preutterance - 10ms`.
      - Crops outer silence to clean 60ms pads on both ends.
    """
    wav_dur = len(x_full) / float(sr)
    seq = sorted(entries_for_wav, key=lambda item: (item[0].offset, item[0].preutter))
    if not seq:
        return None

    mono_pts: List[Tuple[float, str]] = []  # (start_sec, phone)
    last_end_sec = 0.0

    for idx, (ent, lead_v, tgt, is_init) in enumerate(seq):
        t_ov = ent.overlap
        t_pre = ent.preutter
        t_end = min(wav_dur, ent.end_sec(wav_dur))
        last_end_sec = max(last_end_sec, t_end)

        if idx == 0 and lead_v is not None and not is_init:
            # First entry is VCV (`a か`) with a leading vowel before consonant
            t_lead = max(0.0, min(ent.offset, t_ov - 0.04))
            mono_pts.append((t_lead, lead_v))

        if tgt == ["sil"]:
            t_sil = t_pre if (mono_pts and t_pre > mono_pts[-1][0] + 0.015) else t_end
            mono_pts.append((min(wav_dur, t_sil), "sil"))
            break
        elif len(tgt) == 1:
            t_s = t_pre if t_pre > 0.0 else ent.offset
            mono_pts.append((max(0.0, min(wav_dur - 0.015, t_s)), tgt[0]))
        elif len(tgt) == 2:
            c_ph, v_ph = tgt[0], tgt[1]
            c_start = t_ov
            v_start = t_pre
            # Guard against degenerate/inverted overlap in poorly-oto'd entries
            if c_start >= v_start - 0.012 or c_start < 0.0:
                c_dur = TYPICAL_CONS_DUR_R2.get(c_ph, 0.055)
                c_start = max(0.0, v_start - c_dur)
            mono_pts.append((max(0.0, min(wav_dur - 0.025, c_start)), c_ph))
            mono_pts.append((max(0.0, min(wav_dur - 0.015, v_start)), v_ph))
        elif len(tgt) >= 3:
            c_start = t_ov if (0.0 <= t_ov < t_end - 0.015 * len(tgt)) else max(0.0, ent.offset)
            span = max(0.015 * len(tgt), t_end - c_start)
            w_list = [1.0 if _r2_pclass(p) == "vowel" else 0.45 for p in tgt]
            w_tot = sum(w_list) or 1.0
            t_cur = c_start
            for pi, p_item in enumerate(tgt):
                mono_pts.append((max(0.0, min(wav_dur - 0.015, t_cur)), p_item))
                t_cur += span * (w_list[pi] / w_tot)

    if len(mono_pts) < 2:
        return None

    # Enforce strict monotonic timestamps (minimum 12 ms per phoneme)
    phs: List[str] = ["sil"]
    bnds: List[float] = [0.0]
    for t_s, ph in mono_pts:
        if ph == "sil":
            if phs[-1] != "sil":
                bnds.append(max(bnds[-1] + 0.015, min(wav_dur, t_s)))
                phs.append("sil")
            break
        t_clamped = max(bnds[-1] + 0.012, min(wav_dur - 0.015, t_s)) if len(bnds) > 1 else max(0.005, t_s)
        bnds.append(t_clamped)
        phs.append(ph)

    if phs[-1] != "sil":
        t_tail = max(bnds[-1] + 0.025, min(wav_dur, last_end_sec))
        bnds.append(t_tail)
        phs.append("sil")

    pad_sec = 0.060
    t_crop_a = max(0.0, bnds[1] - pad_sec)
    t_crop_b = min(wav_dur, bnds[-1] + pad_sec)
    s_a, s_b = int(round(t_crop_a * sr)), int(round(t_crop_b * sr))
    if s_b - s_a < int(0.10 * sr):
        return None

    x_out = x_full[s_a:s_b].copy()
    out_dur = len(x_out) / float(sr)
    out_bnds = [0.0] + [max(0.005, min(out_dur - 0.005, t - t_crop_a)) for t in bnds[1:]] + [out_dur]
    if len(out_bnds) != len(phs) + 1 or any(out_bnds[k] <= out_bnds[k - 1] + 0.002 for k in range(1, len(out_bnds))):
        return None
    return x_out, phs, out_bnds

def _convert_image_to_png(src_path: Path, out_png: Path) -> Optional[Path]:
    """Converts BMP/JPG/WEBP/GIF/etc. to PNG (uses Pillow if available, plus pure-Python BMP->PNG fallback)."""
    if not src_path.is_file():
        return None
    if src_path.suffix.lower() == ".png":
        return src_path
    try:
        from PIL import Image  # type: ignore
        with Image.open(src_path) as im:
            im.convert("RGBA").save(out_png, format="PNG")
        return out_png
    except Exception:
        pass
    # Pure-Python BMP (24-bit / 32-bit / 8-bit palette) -> PNG fallback
    if src_path.suffix.lower() == ".bmp":
        try:
            import zlib
            data = src_path.read_bytes()
            if len(data) < 54 or data[:2] != b"BM":
                return None
            px_off = struct.unpack_from("<I", data, 10)[0]
            dib_sz = struct.unpack_from("<I", data, 14)[0]
            w, h = struct.unpack_from("<ii", data, 18)
            bpp = struct.unpack_from("<H", data, 28)[0]
            comp = struct.unpack_from("<I", data, 30)[0]
            if comp != 0 or w <= 0 or h == 0 or bpp not in (8, 24, 32):
                return None
            top_down = h < 0
            h_abs = abs(h)
            row_stride = ((w * bpp + 31) // 32) * 4
            palette = None
            if bpp == 8:
                pal_off = 14 + dib_sz
                palette = data[pal_off:px_off]
            raw_rows = bytearray()
            for y in range(h_abs):
                src_y = y if top_down else (h_abs - 1 - y)
                r0 = px_off + src_y * row_stride
                raw_rows.append(0)  # PNG filter type 0
                if bpp == 24:
                    for x in range(w):
                        p = r0 + x * 3
                        raw_rows.extend((data[p + 2], data[p + 1], data[p], 255))
                elif bpp == 32:
                    for x in range(w):
                        p = r0 + x * 4
                        a = data[p + 3]
                        raw_rows.extend((data[p + 2], data[p + 1], data[p], a if a > 0 else 255))
                else:
                    for x in range(w):
                        idx = data[r0 + x] * 4
                        if palette and idx + 3 <= len(palette):
                            raw_rows.extend((palette[idx + 2], palette[idx + 1], palette[idx], 255))
                        else:
                            raw_rows.extend((0, 0, 0, 255))
            def _png_chunk(tag: bytes, payload: bytes) -> bytes:
                crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
                return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)
            ihdr = struct.pack(">IIBBBBB", w, h_abs, 8, 6, 0, 0, 0)
            png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", zlib.compress(bytes(raw_rows), 6)) + _png_chunk(b"IEND", b"")
            out_png.write_bytes(png)
            return out_png
        except Exception:
            return None
    return None


def read_utau_character_metadata(bank_root: Path) -> Dict[str, str]:
    """Reads UTAU character.txt (Shift-JIS/UTF-8) & OpenUtau character.yaml and converts non-PNG icons to PNG."""
    meta = {"name": "", "vendor": "", "profile_png": "", "background_png": ""}
    bank_root = Path(bank_root)
    char_txt = bank_root / "character.txt"
    img_rel = ""
    bg_rel = ""
    if char_txt.is_file():
        txt = _read_text_auto(char_txt)
        for raw_line in txt.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                kl = k.strip().lower()
                val = v.strip()
                if kl == "name" and val:
                    meta["name"] = val
                elif kl in ("author", "vendor", "creator", "voice", "cv") and val and not meta["vendor"]:
                    meta["vendor"] = val
                elif kl == "image" and val:
                    img_rel = val
                elif kl in ("portrait", "background") and val:
                    bg_rel = val
            elif ":" in line or "：" in line:
                sep = ":" if ":" in line else "："
                k, v = line.split(sep, 1)
                kl = re.sub(r"\s+", "", k).lower()
                val = v.strip()
                if kl in ("cv", "author", "vendor", "音声提供", "中の人") and val and not meta["vendor"]:
                    meta["vendor"] = val
    char_yaml = bank_root / "character.yaml"
    if char_yaml.is_file():
        ytxt = _read_text_auto(char_yaml)
        for raw_line in ytxt.splitlines():
            s = raw_line.strip()
            if not s or s.startswith("#") or s.startswith("-"):
                continue
            if ":" in s:
                k, v = s.split(":", 1)
                kl = k.strip().lower()
                val = v.strip().strip("'\"")
                if kl == "name" and val and not meta["name"]:
                    meta["name"] = val
                elif kl in ("author", "vendor") and val and not meta["vendor"]:
                    meta["vendor"] = val
                elif kl == "image" and val and not img_rel:
                    img_rel = val
                elif kl == "portrait" and val and not bg_rel:
                    bg_rel = val
    if img_rel:
        src_img = (bank_root / img_rel.replace("\\", "/")).resolve()
        conv = _convert_image_to_png(src_img, bank_root / ".silica_profile.png")
        if conv is not None:
            meta["profile_png"] = str(conv)
    if bg_rel:
        src_bg = (bank_root / bg_rel.replace("\\", "/")).resolve()
        conv_bg = _convert_image_to_png(src_bg, bank_root / ".silica_background.png")
        if conv_bg is not None:
            meta["background_png"] = str(conv_bg)
    return meta


def _disambiguate_color_label(raw_color: str, seen_raw_to_clean: Dict[str, str], used_clean_lower: set) -> str:
    """Ensures two distinct non-Latin folder names that romanize to the same word never silently collide."""
    rk = raw_color.strip()
    if not rk:
        return "Main"
    if rk in seen_raw_to_clean:
        return seen_raw_to_clean[rk]
    base = _sanitize_group_label(rk)
    cand = base
    n = 2
    while cand.lower() in used_clean_lower:
        cand = f"{base}{n}"
        n += 1
    seen_raw_to_clean[rk] = cand
    used_clean_lower.add(cand.lower())
    return cand


def scan_utau_voice_colors(
    bank_root: Path,
    include_extras: bool = False,
) -> List[Dict[str, object]]:
    """Fast oto.ini-only scanner returning all detected UTAU Voice Colors & pitches (no WAV decoding)."""
    bank_root = Path(bank_root)
    if not bank_root.is_dir():
        return []
    affixes = _read_utau_prefix_map(bank_root)
    pitch_tags = {pre + suf for pre, suf in affixes if pre + suf}
    by_color: Dict[str, Dict[str, object]] = {}
    seen_raw_to_clean: Dict[str, str] = {}
    used_clean_lower: set = set()
    for dirpath, _, files in os.walk(bank_root):
        for fn in files:
            if fn.lower() != "oto.ini":
                continue
            sub = os.path.relpath(dirpath, bank_root)
            sub = "" if sub == "." else sub.replace("\\", "/")
            if not include_extras and _UTAU_EXTRA_FOLDER_RE.search(sub):
                continue
            txt = _read_text_auto(Path(dirpath) / fn)
            rows = []
            for line in txt.splitlines():
                if "=" not in line:
                    continue
                wav_fn, rest = line.split("=", 1)
                parts = rest.split(",")
                if len(parts) < 6:
                    continue
                raw_alias = parts[0].strip() or Path(wav_fn).stem
                rows.append((wav_fn, raw_alias))
            folder_tag = _henkan_common_suffix([r[1] for r in rows])
            for _, raw_alias in rows:
                if folder_tag and raw_alias.endswith(folder_tag) and len(raw_alias) > len(folder_tag):
                    tag = folder_tag
                else:
                    _, tag = _strip_utau_affixes(raw_alias, affixes)
                raw_group = "/".join(x for x in (sub, tag) if x) or "Main"
                label_for_split = sub if (tag and tag in pitch_tags) else raw_group
                pitch, color = _henkan_split_label(label_for_split if label_for_split != "Main" else "")
                if not pitch and tag in pitch_tags:
                    pitch = tag
                c_key = _disambiguate_color_label(color, seen_raw_to_clean, used_clean_lower) if color else "Main"
                p_clean = _sanitize_group_label(pitch) if pitch else ""
                is_base_c = c_key.upper() in ("MAIN", "N", "NORMAL", "BASE", "DEFAULT", "STD")
                rec = by_color.setdefault(c_key, {"name": c_key, "pitches": set(), "entries": 0, "is_base": is_base_c})
                if p_clean:
                    rec["pitches"].add(p_clean)
                rec["entries"] = int(rec["entries"]) + 1
    out: List[Dict[str, object]] = []
    for k in sorted(by_color.keys(), key=lambda s: (s != "Main", s.lower())):
        rec = by_color[k]
        out.append({
            "name": rec["name"],
            "pitches": sorted(rec["pitches"]),
            "entries": int(rec["entries"]),
            "is_base": bool(rec["is_base"]),
        })
    return out


def load_utau_bank_project(
    bank_root: Path,
    stage_dir: Path,
    voice_name: Optional[str] = None,
    max_samples: Optional[int] = None,
    colors_include: Optional[Sequence[str]] = None,
    colors_exclude: Optional[Sequence[str]] = None,
    color_aliases: Optional[Dict[str, str]] = None,
    base_colors: Optional[Sequence[str]] = None,
    export_lab_dir: Optional[Path] = None,
    include_extras: bool = False,
    aligner: str = "hybrid",
    language: str = "auto",
) -> Tuple[srb.ProjectSpec, Optional[List[str]]]:
    """
    Henkan + UTAR1-style Japanese UTAU voicebank importer:
      1. Walks all `oto.ini` + `prefix.map` files (auto-detects folder tags, pitch layers, & Voice Colors).
      2. Groups multi-entry VCV WAVs by `(group, wav_path)` and auto-labels the FULL continuous WAV
         via Henkan's acoustic `find_boundary` (zero VCV chopping, smooth Teto-like transitions!).
      3. Handles CV / CVVC / standalone vowels / breaths with acoustic boundary snapping & clean padding.
      4. Optionally exports standard `.wav` + `.lab` pairs (`--export-lab`) for inspection/vLabeler.
    """
    bank_root = Path(bank_root)
    if not bank_root.is_dir():
        raise FileNotFoundError(f"UTAU voicebank folder not found: {bank_root}")

    affixes = _read_utau_prefix_map(bank_root)
    pitch_tags = {pre + suf for pre, suf in affixes if pre + suf}
    entries: List[OtoEntry] = []
    seen_raw_to_clean: Dict[str, str] = {}
    used_clean_lower: set = set()

    for dirpath, _, files in os.walk(bank_root):
        for fn in files:
            if fn.lower() != "oto.ini":
                continue
            sub = os.path.relpath(dirpath, bank_root)
            sub = "" if sub == "." else sub.replace("\\", "/")
            if not include_extras and _UTAU_EXTRA_FOLDER_RE.search(sub):
                continue
            on_disk = {unicodedata.normalize("NFC", f): f for f in files}
            txt = _read_text_auto(Path(dirpath) / fn)
            rows = []
            for line in txt.splitlines():
                if "=" not in line:
                    continue
                wav_fn, rest = line.split("=", 1)
                parts = rest.split(",")
                if len(parts) < 6:
                    continue
                raw_alias = parts[0].strip() or Path(wav_fn).stem
                try:
                    vals = tuple(float(x or 0.0) for x in parts[1:6])
                except ValueError:
                    continue
                rows.append((wav_fn, raw_alias, vals))

            folder_tag = _henkan_common_suffix([r[1] for r in rows])
            for wav_fn, raw_alias, (off_ms, con_ms, cut_ms, pre_ms, ovl_ms) in rows:
                if folder_tag and raw_alias.endswith(folder_tag) and len(raw_alias) > len(folder_tag):
                    alias, tag = raw_alias[: -len(folder_tag)], folder_tag
                else:
                    alias, tag = _strip_utau_affixes(raw_alias, affixes)
                dup = 0
                m_dup = re.search(r"(?:_|\s)(\d+)$", alias)
                if m_dup:
                    dup = int(m_dup.group(1))
                    alias = alias[: m_dup.start()]

                raw_group = "/".join(x for x in (sub, tag) if x) or "Main"
                label_for_split = sub if (tag and tag in pitch_tags) else raw_group
                pitch, color = _henkan_split_label(label_for_split if label_for_split != "Main" else "")
                if not pitch and tag in pitch_tags:
                    pitch = tag

                clean_color = _disambiguate_color_label(color, seen_raw_to_clean, used_clean_lower) if color else ""
                # Apply optional custom Voice Color alias (e.g. Whisper -> W so group becomes W_D4)
                eff_color = clean_color
                if color_aliases:
                    c_lookup = (clean_color if clean_color else "Main").lower()
                    if c_lookup in color_aliases and color_aliases[c_lookup]:
                        eff_color = color_aliases[c_lookup]
                # Clean group name: `<Color>_<Pitch>` or `<Pitch>` or `<Color>` or `Main`
                if eff_color and pitch:
                    gname = _sanitize_group_label(f"{eff_color}_{pitch}")
                elif pitch:
                    gname = _sanitize_group_label(pitch)
                elif eff_color:
                    gname = _sanitize_group_label(eff_color)
                else:
                    gname = "Main"

                wav_disk = Path(dirpath) / on_disk.get(unicodedata.normalize("NFC", wav_fn), wav_fn)
                if not wav_disk.is_file():
                    continue
                entries.append(
                    OtoEntry(
                        wav_path=wav_disk,
                        alias=alias.strip(),
                        raw_alias=raw_alias,
                        group=gname,
                        pitch=_sanitize_group_label(pitch) if pitch else "",
                        color=clean_color,
                        dup=dup,
                        offset=off_ms / 1000.0,
                        consonant=(off_ms + con_ms) / 1000.0,
                        cutoff_raw=cut_ms,
                        preutter=(off_ms + pre_ms) / 1000.0,
                        overlap=(off_ms + ovl_ms) / 1000.0,
                    )
                )

    # Optional Voice Color filtering (--color / --exclude-color)
    if colors_include:
        inc_set = {c.strip().lower() for c in colors_include if c.strip()}
        entries = [e for e in entries if (e.color.lower() in inc_set) or (not e.color and "main" in inc_set)]
    if colors_exclude:
        exc_set = {c.strip().lower() for c in colors_exclude if c.strip()}
        entries = [e for e in entries if e.color.lower() not in exc_set]

    detected_colors = sorted({e.color for e in entries if e.color})
    detected_pitches = sorted({e.pitch for e in entries if e.pitch})
    print(f"[UTAU/Henkan] Found {len(entries)} oto.ini entries across {len(detected_pitches) or 1} pitch(es) {detected_pitches or ['auto']} & colors={detected_colors or ['Main']}.")

    # Detect UTAU language & reclist style across all aliases (supports JP, EN X-SAMPA/ARPAsing/VCCV, ZH, YUE, ES, KO)
    resolved_lang, resolved_style = _utau_ml.detect_utau_language_and_style(
        [e.alias for e in entries], requested_language=language
    )
    resolved_phoneset = _utau_ml.phoneset_for_language(resolved_lang)
    active_vowels = _utau_ml.vowels_for_language(resolved_lang)
    utau_alias_parser = _utau_ml.make_utau_alias_parser(resolved_lang, resolved_style, _parse_utau_alias_to_r2)
    allow_bare_digit_dup = not _utau_ml.language_uses_digit_phonemes(resolved_lang, resolved_style)
    print(f"[UTAU/Henkan] Language='{resolved_lang}' (reclist='{resolved_style}', phoneset='{resolved_phoneset}')")

    # Group parsed entries by (group, wav_path) to detect continuous full-length VCV WAVs!
    by_group_wav: Dict[Tuple[str, Path], List[Tuple[OtoEntry, Optional[str], List[str], bool]]] = {}
    skipped_parse = 0
    for ent in entries:
        eff_alias = ent.alias
        eff_dup = ent.dup
        if allow_bare_digit_dup and eff_dup == 0 and resolved_lang not in ("mandarin", "cantonese", "korean"):
            m_d2 = re.search(r"(?<=[^\s\d])(\d+)$", eff_alias)
            if m_d2:
                eff_dup = int(m_d2.group(1))
                eff_alias = eff_alias[: m_d2.start()]
        if eff_dup > 1:
            continue
        parsed = utau_alias_parser(eff_alias)
        if parsed is None:
            skipped_parse += 1
            continue
        lead_v, tgt_phs, is_init = parsed
        by_group_wav.setdefault((ent.group, ent.wav_path), []).append((ent, lead_v, tgt_phs, is_init))

    samples_by_group: Dict[str, List[srb.AnnotatedSample]] = {}
    groups_order: List[str] = []
    full_vcv_count = 0
    single_slice_count = 0
    skipped = skipped_parse
    pad_sec = 0.060
    pad_n = int(round(pad_sec * srb.SAMPLE_RATE))
    fade_n = int(round(0.008 * srb.SAMPLE_RATE))
    total_out = 0

    for (gname, wav_path), rows in sorted(by_group_wav.items(), key=lambda kv: (kv[0][0], kv[0][1].name)):
        if max_samples is not None and max_samples > 0 and total_out >= max_samples:
            break
        try:
            x_full, sr = _henkan_read_wav_mono(wav_path)
        except Exception:
            skipped += len(rows)
            continue

        # Path A: Multi-entry continuous VCV / CVVC WAV ->
        # Step 1: Deduplicate alternate-spelling aliases at the same recording timestamp
        #         (e.g. `- bE`/`- be`, `- D3`/`- D`, `3 D`/`r D`, `@ @`/`@`, `- baU`/`- ba`).
        # Step 2: Merge overlapping CVVC half-consonant pairs `VC(V, C)` + `CV(C, V2)`
        #         into a single true VCV mora `(V, [C, V2])` with VC.preutter as overlap anchor
        #         and CV.preutter as C->V anchor — eliminates doubled `C C` consonants!
        # Step 3: Partition into strictly contiguous runs (split on vowel mismatch or time gap).
        if len(rows) >= 2:
            wav_dur_all = len(x_full) / float(sr)

            def _entry_richness(it: Tuple[OtoEntry, Optional[str], List[str], bool]) -> Tuple[int, int, int, int]:
                e_it, ld_it, tg_it, _ = it
                # Prefer: non-sil, has vowel, has lead (VCV), more phonemes, longer raw alias (diphthong over split)
                is_sil = 0 if tg_it == ["sil"] else 1
                has_v = 1 if any(ph in active_vowels for ph in tg_it) else 0
                has_l = 1 if ld_it is not None else 0
                return (is_sil, has_v, len(tg_it), has_l * 10 + len(e_it.alias))

            # Step 1: Offset + preutterance deduplication (alternate spellings of same audio segment)
            by_off = sorted(rows, key=lambda r: (r[0].offset, r[0].preutter))
            deduped: List[Tuple[OtoEntry, Optional[str], List[str], bool]] = []
            for item in by_off:
                if deduped:
                    pe, pld, ptg, _ = deduped[-1]
                    ce, cld, ctg, _ = item
                    same_off = abs(ce.offset - pe.offset) < 0.045
                    same_pre = abs(ce.preutter - pe.preutter) < 0.032
                    # Don't collapse a true VC (`@ b`, off=410) + CV (`b@`, off=668) here; those are >45ms apart in offset
                    if same_off or same_pre:
                        # Keep whichever is richer (e.g. `- D3` over `- D`, `@ @` over `@`, `- baU` over `- ba`, `a か` over `か`)
                        if _entry_richness(item) > _entry_richness(deduped[-1]):
                            deduped[-1] = item
                        continue
                deduped.append(item)

            # Step 2: Merge adjacent CVVC VC + CV pairs sharing the same consonant (`@ b` + `b@` -> `(@, [b, @])`)
            ordered_d = sorted(deduped, key=lambda r: (r[0].preutter, r[0].offset))
            merged_r: List[Tuple[OtoEntry, Optional[str], List[str], bool]] = []
            idx_m = 0
            while idx_m < len(ordered_d):
                cur_it = ordered_d[idx_m]
                if idx_m + 1 < len(ordered_d):
                    nxt_it = ordered_d[idx_m + 1]
                    ce, cld, ctg, cis_init = cur_it
                    ne, nld, ntg, nis_init = nxt_it
                    # VC (`lead=V`, `tgt=[C]` consonant) followed by CV (`lead=None`, `tgt=[C, V2...]` starting with same C)
                    # where CV starts near VC's preutterance (same physical consonant!)
                    if (
                        cld is not None
                        and len(ctg) == 1
                        and ctg[0] != "sil"
                        and ctg[0] not in active_vowels
                        and nld is None
                        and len(ntg) >= 2
                        and ntg[0] == ctg[0]
                        and abs(ne.offset - ce.preutter) < 0.120
                        and (ne.preutter - ce.preutter) < 0.250
                    ):
                        # Build unified VCV OtoEntry: overlap = VC.preutter (V->C anchor!), preutter = CV.preutter (C->V anchor!)
                        comb_ent = OtoEntry(
                            wav_path=ne.wav_path,
                            alias=f"{ce.alias}+{ne.alias}",
                            raw_alias=ne.raw_alias,
                            group=ne.group,
                            pitch=ne.pitch,
                            color=ne.color,
                            dup=0,
                            offset=ce.offset,
                            consonant=ne.consonant,
                            cutoff_raw=-max(50.0, (ne.end_sec(wav_dur_all) - ce.offset) * 1000.0),
                            preutter=ne.preutter,
                            overlap=min(ce.preutter, max(ce.offset + 0.015, ne.preutter - 0.020)),
                        )
                        merged_r.append((comb_ent, cld, list(ntg), False))
                        idx_m += 2
                        continue
                merged_r.append(cur_it)
                idx_m += 1

            # Step 3: Partition into strictly contiguous runs (no skipped moras in oto.ini!)
            runs: List[List[Tuple[OtoEntry, Optional[str], List[str], bool]]] = []
            cur_run: List[Tuple[OtoEntry, Optional[str], List[str], bool]] = []
            for item in merged_r:
                if cur_run:
                    prev_e, _, prev_tgt, _ = cur_run[-1]
                    cur_e, cur_lead, cur_tgt, _ = item
                    if abs(cur_e.preutter - prev_e.preutter) < 0.025:
                        if cur_lead is not None and cur_run[-1][1] is None:
                            cur_run[-1] = item
                        continue
                    prev_last_ph = prev_tgt[-1] if prev_tgt else ""
                    prev_end = prev_e.end_sec(wav_dur_all)
                    # Detect skipped mora in oto.ini:
                    # 1. Lead vowel of next entry != last phoneme of previous entry (e.g. `a ye` -> `i ye` skipped `e i`!)
                    # 2. Next entry starts well after previous entry ended (gap > 80 ms) or preutter jump > 680 ms
                    vowel_mismatch = (cur_lead is not None and prev_last_ph and cur_lead != prev_last_ph)
                    time_gap = (cur_e.offset > prev_end + 0.08) or ((cur_e.preutter - prev_e.preutter) > 0.68)
                    # Avoid emitting identical repeated phoneme if an unmerged duplicate slipped through
                    dup_same_single = (len(cur_tgt) == 1 and cur_tgt[0] == prev_last_ph and cur_lead is None)
                    if dup_same_single:
                        continue
                    if vowel_mismatch or time_gap or prev_tgt == ["sil"]:
                        runs.append(cur_run)
                        cur_run = [item]
                        continue
                cur_run.append(item)
            if cur_run:
                runs.append(cur_run)

            leftover_singles: List[Tuple[OtoEntry, Optional[str], List[str], bool]] = []
            any_vcv_ok = False
            for r_idx, sub_run in enumerate(runs):
                if len(sub_run) < 2:
                    leftover_singles.extend(sub_run)
                    continue
                if aligner == "hybrid":
                    vcv_res = _autolabel_full_vcv_wav_hybrid(wav_path, x_full, sr, sub_run)
                elif aligner == "utar1":
                    vcv_res = _autolabel_full_vcv_wav_utar1(wav_path, x_full, sr, sub_run)
                else:
                    vcv_res = _autolabel_full_vcv_wav(wav_path, x_full, sr, sub_run)
                if vcv_res is None:
                    leftover_singles.extend(sub_run)
                    continue
                x_vcv, phs, bnds = vcv_res
                if gname not in samples_by_group:
                    samples_by_group[gname] = []
                    groups_order.append(gname)
                safe_stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", wav_path.stem).strip("_") or f"vcv_{total_out:04d}"
                wav_out = stage_dir / gname / f"vcv_{total_out:04d}_p{r_idx}_{safe_stem[:24]}.wav"
                _write_mono16_wav(wav_out, x_vcv, sr)
                if export_lab_dir is not None:
                    lab_wav = export_lab_dir / gname / wav_out.name
                    _write_mono16_wav(lab_wav, x_vcv, sr)
                    _write_hts_lab(lab_wav.with_suffix(".lab"), phs, bnds)
                samples_by_group[gname].append(
                    srb.AnnotatedSample(
                        wav_path=wav_out,
                        group_name=gname,
                        sample_name=wav_out.stem,
                        phonemes=phs,
                        boundaries=bnds,
                    )
                )
                full_vcv_count += 1
                total_out += 1
                any_vcv_ok = True

            # Skip redundant single-entry slices on WAVs that already produced full continuous VCV runs:
            # prevents choppy `sil -> C -> V -> sil` slices from competing with smooth VCV transitions!
            if any_vcv_ok or not leftover_singles:
                continue
            rows = leftover_singles

        # Path B: Single-entry CV / CVVC / standalone vowel / breath -> Henkan acoustic boundary slice
        ft = _HenkanFeatures(x_full, sr)
        wav_dur = len(x_full) / float(sr)
        for ent, lead_v, tgt_phs, _ in rows:
            if max_samples is not None and max_samples > 0 and total_out >= max_samples:
                break
            # Skip standalone UTAU vowel-release/end-breath aliases (`a R`, `o R`, `o -`):
            # their oto window is mostly decayed silence/breath tail, which poisons `sil -> V -> sil`
            # and causes held standalone vowels (e.g. `o`) to drop to silence mid-note!
            if lead_v is not None and tgt_phs == ["sil"]:
                skipped += 1
                continue

            t_start = max(0.0, min(wav_dur, ent.offset))
            t_end = max(t_start, min(wav_dur, ent.end_sec(wav_dur)))
            dur = t_end - t_start
            if dur < 0.04:
                skipped += 1
                continue

            s0, s1 = int(round(t_start * sr)), int(round(t_end * sr))
            seg_x = x_full[s0:s1].copy()
            if len(seg_x) < 160:
                skipped += 1
                continue

            # Trim decayed trailing silence inside vowel-ending CV/V slices so held notes never stretch silence
            if tgt_phs and tgt_phs[-1] != "sil" and len(seg_x) > int(0.090 * sr):
                hop_t = max(64, int(0.010 * sr))
                nf_t = len(seg_x) // hop_t
                if nf_t >= 6:
                    fe_t = np.sqrt(np.mean(seg_x[: nf_t * hop_t].reshape(nf_t, hop_t) ** 2, axis=1))
                    top_t = np.sort(fe_t)[int(nf_t * 0.50) :]
                    med_t = float(np.median(top_t)) if len(top_t) else 0.0
                    if med_t > 1e-4:
                        act_t = np.flatnonzero(fe_t >= med_t * 0.14)
                        if len(act_t) > 0:
                            last_act_s = min(len(seg_x), int((act_t[-1] + 2) * hop_t))
                            min_keep_s = max(int(0.060 * sr), int(round((ent.preutter - t_start + 0.045) * sr)))
                            if min_keep_s < last_act_s < len(seg_x) - int(0.025 * sr):
                                seg_x = seg_x[:last_act_s].copy()
                                dur = len(seg_x) / float(sr)
                                t_end = t_start + dur

            fn = min(fade_n, len(seg_x) // 4)
            if fn > 1:
                t_f = np.linspace(0.0, math.pi, fn, dtype=np.float32)
                ramp = np.float32(0.5) * (np.float32(1.0) - np.cos(t_f))
                seg_x[:fn] *= ramp
                seg_x[-fn:] *= ramp[::-1]
            padded = np.concatenate([np.zeros(pad_n, dtype=np.float32), seg_x, np.zeros(pad_n, dtype=np.float32)])
            total_sec = len(padded) / float(sr)

            phs: List[str] = ["sil"]
            bnds: List[float] = [0.0, pad_sec]

            if False:
                pass
            elif lead_v is not None and len(tgt_phs) == 1:
                hint_s = ent.preutter if (t_start + 0.015 < ent.preutter < t_end - 0.015) else (t_start + dur * 0.5)
                t_sp, _ = _henkan_find_boundary(
                    ft, _r2_pclass(lead_v), _r2_pclass(tgt_phs[0]),
                    hint=hint_s, lo=t_start + 0.012, hi=t_end - 0.012, y_ph=tgt_phs[0],
                )
                phs.extend([lead_v, tgt_phs[0], "sil"])
                bnds.extend([pad_sec + (t_sp - t_start), pad_sec + dur, total_sec])
            elif lead_v is not None and len(tgt_phs) == 2:
                c_ph, v2_ph = tgt_phs[0], tgt_phs[1]
                c_dur = TYPICAL_CONS_DUR_R2.get(c_ph, 0.06)
                t_cv, _ = _henkan_find_boundary(
                    ft, _r2_pclass(c_ph), _r2_pclass(v2_ph),
                    hint=ent.preutter, lo=t_start + 0.025, hi=t_end - 0.018, y_ph=v2_ph,
                )
                t_vc, _ = _henkan_find_boundary(
                    ft, _r2_pclass(lead_v), _r2_pclass(c_ph),
                    hint=max(t_start + 0.015, t_cv - c_dur),
                    lo=t_start + 0.012, hi=max(t_start + 0.018, t_cv - 0.012), y_ph=c_ph,
                )
                phs.extend([lead_v, c_ph, v2_ph, "sil"])
                bnds.extend([pad_sec + (t_vc - t_start), pad_sec + (t_cv - t_start), pad_sec + dur, total_sec])
            elif lead_v is None and len(tgt_phs) == 2:
                c_ph, v_ph = tgt_phs[0], tgt_phs[1]
                c_dur = TYPICAL_CONS_DUR_R2.get(c_ph, 0.06)
                hint_cv = ent.preutter if (t_start + 0.015 < ent.preutter < t_end - 0.018) else min(ent.consonant, t_start + min(dur * 0.45, c_dur))
                t_cv, _ = _henkan_find_boundary(
                    ft, _r2_pclass(c_ph), _r2_pclass(v_ph),
                    hint=hint_cv, lo=t_start + 0.012, hi=t_end - 0.015, y_ph=v_ph,
                )
                phs.extend([c_ph, v_ph, "sil"])
                bnds.extend([pad_sec + (t_cv - t_start), pad_sec + dur, total_sec])
            elif lead_v is None and len(tgt_phs) == 1 and tgt_phs[0] != "sil":
                phs.extend([tgt_phs[0], "sil"])
                bnds.extend([pad_sec + dur, total_sec])
            elif len(tgt_phs) >= 1 and tgt_phs != ["sil"]:
                # General multi-phoneme CVVC/VCCV/cluster alignment (len >= 3 or lead + >=3)
                seq_all = ([lead_v] if lead_v is not None else []) + list(tgt_phs)
                w_all = [1.0 if p in active_vowels else 0.45 for p in seq_all]
                w_sum = sum(w_all) or 1.0
                # Anchor the first vowel (or second phoneme) near ent.preutter if inside window
                t_cursor = t_start
                inner_bnds = []
                for pi in range(len(seq_all) - 1):
                    t_cursor += dur * (w_all[pi] / w_sum)
                    hint_i = t_cursor
                    if (pi == 0 and lead_v is not None) or (seq_all[pi + 1] in active_vowels and seq_all[pi] not in active_vowels):
                        if t_start + 0.012 < ent.preutter < t_end - 0.012:
                            hint_i = ent.preutter
                    lo_i = (inner_bnds[-1] + 0.010) if inner_bnds else (t_start + 0.010)
                    hi_i = t_end - 0.010 * (len(seq_all) - 1 - pi)
                    if hi_i > lo_i + 0.004:
                        t_b, _ = _henkan_find_boundary(
                            ft, _r2_pclass(seq_all[pi]), _r2_pclass(seq_all[pi + 1]),
                            hint=max(lo_i, min(hi_i, hint_i)), lo=lo_i, hi=hi_i, y_ph=seq_all[pi + 1],
                        )
                    else:
                        t_b = max(lo_i, min(hi_i, hint_i))
                    inner_bnds.append(t_b)
                phs.extend(seq_all + ["sil"])
                bnds.extend([pad_sec + (tb - t_start) for tb in inner_bnds] + [pad_sec + dur, total_sec])
            else:
                skipped += 1
                continue

            if len(bnds) != len(phs) + 1 or any(bnds[k] <= bnds[k - 1] + 0.0005 for k in range(1, len(bnds))):
                skipped += 1
                continue

            if gname not in samples_by_group:
                samples_by_group[gname] = []
                groups_order.append(gname)
            safe_ph_tag = re.sub(r"[^A-Za-z0-9_]+", "_", "_".join(phs[1:-1])).strip("_")[:40] or "seg"
            wav_out = stage_dir / gname / f"u_{total_out:05d}_{safe_ph_tag}.wav"
            _write_mono16_wav(wav_out, padded, sr)
            if export_lab_dir is not None:
                lab_wav = export_lab_dir / gname / wav_out.name
                _write_mono16_wav(lab_wav, padded, sr)
                _write_hts_lab(lab_wav.with_suffix(".lab"), phs, bnds)
            samples_by_group[gname].append(
                srb.AnnotatedSample(
                    wav_path=wav_out,
                    group_name=gname,
                    sample_name=wav_out.stem,
                    phonemes=phs,
                    boundaries=bnds,
                )
            )
            single_slice_count += 1
            total_out += 1

    # If this is a pure-CV UTAU bank (0 full-length VCV WAVs), automatically synthesize smooth
    # V->V and V->C->V legato chains so CV banks sing smoothly without choppy gaps or '-' slur errors!
    cv_chains_added = 0
    if full_vcv_count == 0 and single_slice_count >= 20:
        for gn in groups_order:
            cv_chains_added += _append_cv_to_vcv_chains(gn, samples_by_group[gn], stage_dir, export_lab_dir, sr=44100, vowels_set=active_vowels)
        if cv_chains_added > 0:
            total_out += cv_chains_added
            print(f"[UTAU/CV->VCV] Synthesized {cv_chains_added} smooth V->V & V->C->V legato chains for pure-CV bank.")

    print(
        f"[UTAU/Henkan] Auto-labeled {total_out} samples ({full_vcv_count} full-length VCV WAVs, "
        f"{single_slice_count} CV/CVVC slices) across {len(groups_order)} group(s) {groups_order} (skipped {skipped})."
    )
    if export_lab_dir is not None:
        print(f"[UTAU/Henkan] Exported UTAR1-style .wav + .lab dataset to: {export_lab_dir}")
    if total_out == 0:
        raise RuntimeError(f"No valid {resolved_lang} ({resolved_style}) UTAU oto.ini entries could be parsed.")

    proj = srb.ProjectSpec(
        name=voice_name or bank_root.name,
        language=resolved_lang,
        phoneset=resolved_phoneset,
        voiced_map=_utau_ml.voiced_map_for_language(resolved_lang),
        category_map={},
        groups_order=groups_order,
        samples_by_group=samples_by_group,
    )
    _default_base = {"", "MAIN", "N", "NORMAL", "BASE", "DEFAULT", "STD"}
    if base_colors:
        base_set = {b.strip().upper() for b in base_colors if b.strip()}
    else:
        base_set = _default_base
    # Resolve aliased color names when classifying Voice Colors vs Base Pitch Layers
    vc_groups_out: List[str] = []
    for gn in proj.groups_order:
        pref = gn.split("_", 1)[0].upper() if "_" in gn else gn.upper()
        # Check both aliased prefix and original color name against base_set
        is_base_grp = (gn.upper() in base_set) or (pref in base_set)
        if not is_base_grp and color_aliases:
            for orig_k, al_v in color_aliases.items():
                if al_v.strip().upper() == pref and orig_k.strip().upper() in base_set:
                    is_base_grp = True
                    break
        if not is_base_grp:
            vc_groups_out.append(gn)
    # Only emit voice_color_groups if at least one group remains as Base!
    if len(vc_groups_out) >= len(proj.groups_order):
        vc_groups_out = []
    return proj, (vc_groups_out if vc_groups_out else None)


# =============================================================================
# 4. CLI Entrypoint (Completely Isolated from Main Silica CLI)
# =============================================================================

def _add_common_build_args(p: argparse.ArgumentParser, output_required: bool = True) -> None:
    p.add_argument("--output", "-o", required=output_required, default=None, help="Output R2 STD .nofs path")
    p.add_argument("--name", default=None, help="Voicebank display name")
    p.add_argument("--version", default="100", help="Voicebank version string (default: 100)")
    p.add_argument("--vendor", default=None, help="Voicebank vendor name (default: Silica Creator)")
    p.add_argument("--profile", default=None, help="Optional profile.png avatar image for .sfpk / voicebank folder")
    p.add_argument("--background", default=None, help="Optional background.png standing artwork for .sfpk / voicebank folder")
    p.add_argument("--donor", default=None, help="Optional official R2 STD .nofs donor")
    p.add_argument("--pitch-mode", choices=("auto", "project"), default="auto", help="Pitch group detection mode")
    p.add_argument("--target-dbfs", type=float, default=None, help="Target vocal loudness in dBFS (default: -26.0 for vocaloid, -22.0 for utau)")
    p.add_argument("--store-llsm", action="store_true", help="Build full 10-column LLSM bank (use_enc_only = 0)")
    p.add_argument("--export-sfpk", action="store_true", help="Also package a Flat Manager .sfpk file")
    p.add_argument("--max-samples", type=int, default=None, help="Limit sample count for quick test builds")
    p.add_argument("--keep-wavs", default=None, help="Optional folder to keep staged WAVs instead of deleting temp dir")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="silica_exp_importers.py",
        description="Silica Experimental Direct Importers: VOCALOID (.ddi/.ddb) & UTAU (oto.ini) -> SynthV R2 STD (.nofs / .sfpk)",
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    p_voc = sub.add_parser("vocaloid", help="Convert VOCALOID V2/V3/V4/V5 (.ddi/.ddb OR raw-vocaloid .zip/folder) to R2 STD")
    p_voc.add_argument("--ddi", default=None, help="Path to VOCALOID .ddi file")
    p_voc.add_argument("--ddb", default=None, help="Optional path to .ddb file (defaults to <ddi>.ddb)")
    p_voc.add_argument("--raw", default=None, help="Path to raw-vocaloid .zip archive or extracted sample folder (e.g. MVE_VY1_FULL.zip)")
    p_voc.add_argument("--pitch-clusters", type=int, default=0, help="Expected pitch layers (0 = auto-detect, default: 0)")
    p_voc.add_argument("--no-sta", action="store_true", help="Skip stationary (STA) units")
    p_voc.add_argument("--no-chain", action="store_true", help="Disable exact-boundary VCV phrase chaining and feed isolated .ddb units")
    p_voc.add_argument("--language", choices=("auto", "japanese", "english", "mandarin", "spanish"), default="auto", help="VOCALOID language (default: auto-detect Japanese, English, Mandarin, or Spanish)")
    p_voc.add_argument("--vocal-mode", "--voice-color", dest="vocal_mode", action="append", default=[], help="Repeatable 'ColorName=path/to/voice.ddi_or_dir' to merge additional VOCALOID banks as Voice Colors")
    p_voc.add_argument("--reconstruct", action="store_true", help="Opt-in experimental WSOLA reclist reconstruction for --ddi (default: direct exact .ddi/.ddb extraction)")
    p_voc.add_argument("--no-reconstruct", action="store_true", help=argparse.SUPPRESS)
    p_voc.add_argument("--export-project-only", action="store_true", help="Export an editable Silica Creator project folder without building .nofs")
    _add_common_build_args(p_voc)

    p_utau = sub.add_parser("utau", help="Convert UTAU voicebank folder (oto.ini + prefix.map + wavs) directly to R2 STD using Henkan + full-WAV VCV autolabeling")
    p_utau.add_argument("--bank", "--input-dir", dest="bank", required=True, help="Path to UTAU voicebank folder containing oto.ini")
    p_utau.add_argument("--color", default=None, help="Comma-separated Voice Colors to include (e.g. 'Main,Soft' or 'Main')")
    p_utau.add_argument("--exclude-color", default=None, help="Comma-separated Voice Colors to skip")
    p_utau.add_argument("--export-lab", default=None, help="Optional folder to also export UTAR1-style auto-labeled .wav + .lab files")
    p_utau.add_argument("--include-extras", action="store_true", help="Also scan extra/breath subfolders")
    p_utau.add_argument("--aligner", choices=("hybrid", "henkan", "utar1"), default="hybrid", help="UTAU boundary aligner: hybrid (UTAR1 preutter/overlap anchor + Henkan acoustic snap, default), henkan, or utar1")
    p_utau.add_argument("--language", default="auto", help="Target language (default: auto)")
    p_utau.add_argument("--scan-colors", action="store_true", help="Scan oto.ini and print detected Voice Colors as JSON without building")
    p_utau.add_argument("--color-alias", action="append", default=[], help="Repeatable 'OrigColor=Alias' to rename/alias a detected UTAU Voice Color (e.g. 'Whisper=W')")
    p_utau.add_argument("--base-color", default=None, help="Comma-separated color name(s) to use as Main/Base pitch layers (others become Voice Colors)")
    p_utau.add_argument("--vocal-mode", "--voice-color", dest="vocal_mode", action="append", default=[], help="Repeatable 'ColorName=path/to/utau_bank' to merge additional UTAU voicebanks as Voice Colors")
    p_utau.add_argument("--export-project-only", action="store_true", help="Export an editable Silica Creator project folder (.sldb + .wav + .lab) without building .nofs")
    _add_common_build_args(p_utau, output_required=False)

    args = parser.parse_args(argv)

    if args.mode == "utau" and getattr(args, "scan_colors", False):
        colors = scan_utau_voice_colors(Path(args.bank), include_extras=bool(args.include_extras))
        meta = read_utau_character_metadata(Path(args.bank))
        print(json.dumps({"colors": colors, "meta": meta}, ensure_ascii=True))
        return 0
    if not args.output:
        parser.error("the following arguments are required: --output/-o")

    keep_dir = Path(args.keep_wavs) if args.keep_wavs else None
    stage_dir = keep_dir if keep_dir else Path(tempfile.mkdtemp(prefix="silica_exp_stage_"))
    stage_dir.mkdir(parents=True, exist_ok=True)

    try:
        if args.mode == "vocaloid":
            if not args.ddi and not args.raw:
                parser.error("vocaloid mode requires either --ddi <file.ddi> or --raw <archive_or_folder>")
            use_reconstruct = bool(args.raw) or (bool(args.reconstruct) and not bool(args.no_reconstruct))
            eff_dbfs = (args.target_dbfs if args.target_dbfs is not None else -22.0)
            if not use_reconstruct and args.ddi:
                proj = load_vocaloid_ddb_project(
                    ddi_path=Path(args.ddi),
                    ddb_path=Path(args.ddb) if args.ddb else None,
                    stage_dir=stage_dir,
                    voice_name=args.name,
                    include_sta=(not args.no_sta),
                    pitch_clusters=args.pitch_clusters,
                    max_samples=args.max_samples,
                    chain_vcv=(not args.no_chain),
                    target_dbfs=eff_dbfs,
                    language=args.language,
                )
            elif args.raw and (args.language == "english" or (args.language == "auto" and Path(args.raw).is_dir() and _is_raw_english_dir(Path(args.raw)))):
                proj = load_vocaloid_raw_en_project(
                    raw_source=args.raw,
                    stage_dir=stage_dir,
                    voice_name=args.name,
                    max_samples=args.max_samples,
                    target_dbfs=eff_dbfs,
                )
            elif args.raw and (args.language == "mandarin" or (args.language == "auto" and Path(args.raw).is_dir() and _is_raw_mandarin_dir(Path(args.raw)))):
                proj = load_vocaloid_raw_zh_project(
                    raw_source=args.raw,
                    stage_dir=stage_dir,
                    voice_name=args.name,
                    max_samples=args.max_samples,
                    target_dbfs=eff_dbfs,
                )
            elif args.raw and not args.reconstruct and _is_raw_japanese_dir_or_zip(args.raw):
                proj = load_vocaloid_raw_jp_project(
                    raw_source=args.raw,
                    stage_dir=stage_dir,
                    voice_name=args.name,
                    max_samples=args.max_samples,
                    target_dbfs=eff_dbfs,
                )
            else:
                proj = load_vocaloid_reconstructed_project(
                    stage_dir=stage_dir,
                    ddi_path=Path(args.ddi) if args.ddi else None,
                    ddb_path=Path(args.ddb) if args.ddb else None,
                    raw_source=args.raw,
                    voice_name=args.name,
                    pitch_clusters=args.pitch_clusters,
                    include_sta=(not args.no_sta),
                    max_samples=args.max_samples,
                )
            detected_vcolors: List[str] = []
            for vm_spec in (getattr(args, "vocal_mode", None) or []):
                if "=" not in vm_spec:
                    print(f"[VOCALOID/VocalMode] Skipping invalid --vocal-mode '{vm_spec}' (expected ModeName=Path)")
                    continue
                raw_mname, raw_mpath = vm_spec.split("=", 1)
                mname = re.sub(r"[^A-Za-z0-9]+", "", raw_mname.strip())
                mpath = Path(raw_mpath.strip())
                if not mname or not mpath.exists():
                    print(f"[VOCALOID/VocalMode] Skipping '{vm_spec}': invalid name or path not found.")
                    continue
                vm_ddi: Optional[Path] = None
                vm_raw: Optional[str] = None
                if mpath.is_file() and mpath.suffix.lower() == ".ddi":
                    vm_ddi = mpath
                elif mpath.is_dir():
                    cands = sorted(mpath.glob("*.ddi"))
                    if cands:
                        vm_ddi = cands[0]
                    else:
                        vm_raw = str(mpath)
                elif mpath.is_file() and mpath.suffix.lower() == ".zip":
                    vm_raw = str(mpath)
                vm_stage = stage_dir / f"vm_{mname}"
                vm_stage.mkdir(parents=True, exist_ok=True)
                print(f"[VOCALOID/VocalMode] Loading Vocal Mode '{mname}' from {mpath} ...")
                if vm_ddi is not None:
                    vm_proj = load_vocaloid_ddb_project(
                        ddi_path=vm_ddi,
                        ddb_path=None,
                        stage_dir=vm_stage,
                        voice_name=f"{proj.name}_{mname}",
                        include_sta=(not args.no_sta),
                        pitch_clusters=args.pitch_clusters,
                        max_samples=args.max_samples,
                        chain_vcv=(not args.no_chain),
                        target_dbfs=eff_dbfs,
                        language=args.language,
                    )
                elif vm_raw is not None:
                    if args.language == "english" or (args.language == "auto" and Path(vm_raw).is_dir() and _is_raw_english_dir(Path(vm_raw))):
                        vm_proj = load_vocaloid_raw_en_project(raw_source=vm_raw, stage_dir=vm_stage, voice_name=f"{proj.name}_{mname}", max_samples=args.max_samples, target_dbfs=eff_dbfs)
                    elif args.language == "mandarin" or (args.language == "auto" and Path(vm_raw).is_dir() and _is_raw_mandarin_dir(Path(vm_raw))):
                        vm_proj = load_vocaloid_raw_zh_project(raw_source=vm_raw, stage_dir=vm_stage, voice_name=f"{proj.name}_{mname}", max_samples=args.max_samples, target_dbfs=eff_dbfs)
                    else:
                        vm_proj = load_vocaloid_raw_jp_project(raw_source=vm_raw, stage_dir=vm_stage, voice_name=f"{proj.name}_{mname}", max_samples=args.max_samples, target_dbfs=eff_dbfs)
                else:
                    print(f"[VOCALOID/VocalMode] Unsupported source for '{mname}': {mpath}")
                    continue
                proj.voiced_map.update(vm_proj.voiced_map)
                merged_cnt = 0
                for vg in vm_proj.groups_order:
                    vsmps = vm_proj.samples_by_group.get(vg, [])
                    if not vsmps:
                        continue
                    pref_g = vg if vg.upper().startswith(f"{mname.upper()}_") else f"{mname}_{vg}"
                    if pref_g not in proj.groups_order:
                        proj.groups_order.append(pref_g)
                    for vs in vsmps:
                        vs.group_name = pref_g
                    proj.samples_by_group.setdefault(pref_g, []).extend(vsmps)
                    if pref_g not in detected_vcolors:
                        detected_vcolors.append(pref_g)
                    merged_cnt += len(vsmps)
                print(f"[VOCALOID/VocalMode] Merged Vocal Mode '{mname}': {len(vm_proj.groups_order)} pitch group(s), {merged_cnt} takes.")
            if not detected_vcolors:
                detected_vcolors = None
            if getattr(args, "export_project_only", False):
                out_p = Path(args.output)
                base_p = out_p.with_suffix("") if out_p.suffix.lower() == ".nofs" else out_p
                voice_title = (args.name or proj.name or base_p.name).strip()
                safe_title = re.sub(r"[^A-Za-z0-9_\-]+", "_", voice_title).strip("_") or "SilicaVoice"
                proj_export_dir = base_p.parent / f"{safe_title}_Project"
                wav_root_dir = proj_export_dir / "wav"
                wav_root_dir.mkdir(parents=True, exist_ok=True)
                for gname in proj.groups_order:
                    gdir = wav_root_dir / gname
                    gdir.mkdir(parents=True, exist_ok=True)
                    for smp in proj.samples_by_group.get(gname, []):
                        shutil.copy2(smp.wav_path, gdir / f"{smp.sample_name}.wav")
                        ann_obj = {
                            "filename": f"{smp.sample_name}.wav",
                            "phonemes": list(smp.phonemes),
                            "boundaries": [round(float(t), 6) for t in smp.boundaries],
                        }
                        (gdir / f"{smp.sample_name}.json").write_text(json.dumps(ann_obj, indent=2), encoding="utf-8")
                        lab_lines = [
                            f"{int(round(smp.boundaries[bi] * 1e7))} {int(round(smp.boundaries[bi + 1] * 1e7))} {ph}"
                            for bi, ph in enumerate(smp.phonemes)
                        ]
                        (gdir / f"{smp.sample_name}.lab").write_text("\n".join(lab_lines) + "\n", encoding="utf-8")
                phones_json = []
                for pnm, is_v in sorted(proj.voiced_map.items()):
                    cat = "silence" if pnm in ("sil", "pau", "sp", "cl", "br") else ("vowel" if pnm in _utau_ml.vowels_for_language(proj.language) else "consonant")
                    phones_json.append({"name": pnm, "category": cat, "voiced": bool(is_v)})
                vc_set = {str(v).strip().upper() for v in (detected_vcolors or []) if str(v).strip()}
                base_gs = [g for g in proj.groups_order if g.strip().upper() not in vc_set]
                default_g = base_gs[len(base_gs) // 2] if base_gs else (proj.groups_order[0] if proj.groups_order else "")
                sldb_manifest = {
                    "format": "silica-sldb-v1",
                    "name": voice_title,
                    "version": str(args.version or "100"),
                    "vendor": str(args.vendor or "Silica Creator"),
                    "language": proj.language,
                    "phoneset": proj.phoneset,
                    "profile_png": str(args.profile or ""),
                    "background_png": str(args.background or ""),
                    "phone_table": {
                        "language": proj.language,
                        "phoneset": proj.phoneset,
                        "phones": phones_json,
                    },
                    "sub_libraries": [
                        {
                            "name": g,
                            "pitch": g,
                            "is_default": (g == default_g),
                            "is_vocal_mode": (g.strip().upper() in vc_set),
                        }
                        for g in proj.groups_order
                    ],
                }
                (proj_export_dir / f"{safe_title}.sldb").write_text(json.dumps(sldb_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
                total_smps = sum(len(v) for v in proj.samples_by_group.values())
                print(f"[VOCALOID] Exported Silica .sldb project ({len(proj.groups_order)} pitch groups: {proj.groups_order}, {total_smps} takes) -> {proj_export_dir}")
                return 0
        else:
            proj_export_dir = None
            if getattr(args, "export_project_only", False):
                out_p = Path(args.output)
                base_p = out_p.with_suffix("") if out_p.suffix.lower() == ".nofs" else out_p
                utau_title = (args.name or base_p.name).strip()
                safe_utau = re.sub(r"[^A-Za-z0-9_\-]+", "_", utau_title).strip("_") or "SilicaVoice"
                proj_export_dir = base_p.parent / f"{safe_utau}_Project"
                (proj_export_dir / "wav").mkdir(parents=True, exist_ok=True)
            eff_export_lab = (proj_export_dir / "wav") if proj_export_dir is not None else (Path(args.export_lab) if args.export_lab else None)
            parsed_color_aliases: Dict[str, str] = {}
            for ca in (getattr(args, "color_alias", None) or []):
                if "=" in ca:
                    ck, cv = ca.split("=", 1)
                    if ck.strip() and cv.strip():
                        parsed_color_aliases[ck.strip().lower()] = cv.strip()
            proj, detected_vcolors = load_utau_bank_project(
                bank_root=Path(args.bank),
                stage_dir=stage_dir,
                voice_name=args.name,
                max_samples=args.max_samples,
                colors_include=([s.strip() for s in args.color.split(",") if s.strip()] if args.color else None),
                colors_exclude=([s.strip() for s in args.exclude_color.split(",") if s.strip()] if args.exclude_color else None),
                color_aliases=(parsed_color_aliases or None),
                base_colors=([s.strip() for s in args.base_color.split(",") if s.strip()] if getattr(args, "base_color", None) else None),
                export_lab_dir=eff_export_lab,
                include_extras=bool(args.include_extras),
                aligner=args.aligner,
                language=getattr(args, "language", "auto"),
            )
            for vm_spec in (getattr(args, "vocal_mode", None) or []):
                if "=" not in vm_spec:
                    print(f"[UTAU/VocalMode] Skipping invalid --vocal-mode '{vm_spec}' (expected ModeName=Path)")
                    continue
                raw_mname, raw_mpath = vm_spec.split("=", 1)
                mname = re.sub(r"[^A-Za-z0-9]+", "", raw_mname.strip())
                mpath = Path(raw_mpath.strip())
                if not mname or not mpath.is_dir():
                    print(f"[UTAU/VocalMode] Skipping '{vm_spec}': invalid name or directory not found.")
                    continue
                vm_stage = stage_dir / f"utau_vm_{mname}"
                vm_stage.mkdir(parents=True, exist_ok=True)
                print(f"[UTAU/VocalMode] Loading extra Vocal Mode '{mname}' from {mpath} ...")
                vm_proj, _ = load_utau_bank_project(
                    bank_root=mpath,
                    stage_dir=vm_stage,
                    voice_name=f"{proj.name}_{mname}",
                    max_samples=args.max_samples,
                    export_lab_dir=None,
                    include_extras=bool(args.include_extras),
                    aligner=args.aligner,
                    language=(proj.language if getattr(args, "language", "auto") == "auto" else args.language),
                )
                proj.voiced_map.update(vm_proj.voiced_map)
                if detected_vcolors is None:
                    detected_vcolors = []
                for vg in vm_proj.groups_order:
                    vsmps = vm_proj.samples_by_group.get(vg, [])
                    if not vsmps:
                        continue
                    pref_g = vg if vg.upper().startswith(f"{mname.upper()}_") else f"{mname}_{vg}"
                    if pref_g not in proj.groups_order:
                        proj.groups_order.append(pref_g)
                    for vs in vsmps:
                        vs.group_name = pref_g
                    proj.samples_by_group.setdefault(pref_g, []).extend(vsmps)
                    if pref_g not in detected_vcolors:
                        detected_vcolors.append(pref_g)
                    if proj_export_dir is not None:
                        gdir = proj_export_dir / "wav" / pref_g
                        gdir.mkdir(parents=True, exist_ok=True)
                        for vs in vsmps:
                            shutil.copy2(vs.wav_path, gdir / f"{vs.sample_name}.wav")
                            lab_lines = [
                                f"{int(round(vs.boundaries[bi] * 1e7))} {int(round(vs.boundaries[bi + 1] * 1e7))} {ph}"
                                for bi, ph in enumerate(vs.phonemes)
                            ]
                            (gdir / f"{vs.sample_name}.lab").write_text("\n".join(lab_lines) + "\n", encoding="utf-8")
            if proj_export_dir is not None:
                voice_title = (args.name or proj.name or "SilicaVoice").strip()
                safe_title = re.sub(r"[^A-Za-z0-9_\-]+", "_", voice_title).strip("_") or "SilicaVoice"
                vc_set = {str(v).strip().upper() for v in (detected_vcolors or []) if str(v).strip()}
                phones_json = []
                for pnm, is_v in sorted(proj.voiced_map.items()):
                    cat = "silence" if pnm in ("sil", "pau", "sp", "cl", "br") else ("vowel" if pnm in ("a","e","i","o","u","N") else "consonant")
                    phones_json.append({"name": pnm, "category": cat, "voiced": bool(is_v)})
                base_gs = [g for g in proj.groups_order if g.strip().upper() not in vc_set]
                default_g = base_gs[len(base_gs) // 2] if base_gs else (proj.groups_order[0] if proj.groups_order else "")
                sldb_manifest = {
                    "format": "silica-sldb-v1",
                    "name": voice_title,
                    "version": str(args.version or "100"),
                    "vendor": str(args.vendor or "Silica Creator"),
                    "language": proj.language,
                    "phoneset": proj.phoneset,
                    "profile_png": str(args.profile or ""),
                    "background_png": str(args.background or ""),
                    "phone_table": {
                        "language": proj.language,
                        "phoneset": proj.phoneset,
                        "phones": phones_json,
                    },
                    "sub_libraries": [
                        {
                            "name": g,
                            "pitch": g,
                            "is_default": (g == default_g),
                            "is_vocal_mode": (g.strip().upper() in vc_set),
                        }
                        for g in proj.groups_order
                    ],
                }
                (proj_export_dir / f"{safe_title}.sldb").write_text(json.dumps(sldb_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
                total_smps = sum(len(v) for v in proj.samples_by_group.values())
                print(f"[UTAU] Exported Silica .sldb project ({len(proj.groups_order)} groups, {total_smps} takes) -> {proj_export_dir}")
                return 0

        res = srb.build_r2_std_from_project(
            project_spec=proj,
            output_nofs_path=Path(args.output),
            voice_name=args.name or proj.name,
            voice_version=args.version,
            voice_vendor=args.vendor,
            donor_nofs_path=Path(args.donor) if args.donor else None,
            pitch_mode=args.pitch_mode,
            target_rms_dbfs=(args.target_dbfs if args.target_dbfs is not None else -22.0),
            voice_colors=detected_vcolors,
            store_llsm=args.store_llsm,
            progress_cb=print,
        )

        if args.export_sfpk:
            import pack_sfpk
            out_nofs = Path(args.output)
            safe_name = re.sub(r"[^A-Za-z0-9_\-]+", "_", (args.name or proj.name).strip()).strip("_") or "Voicebank"
            sfpk_path = out_nofs.parent / f"{safe_name}_v{args.version}.sfpk"
            sfpk_info = pack_sfpk.pack_sfpk(
                nofs_path=out_nofs,
                output_sfpk=sfpk_path,
                profile_path=Path(args.profile) if args.profile else None,
                background_path=Path(args.background) if args.background else None,
                name_override=args.name or proj.name,
                version_override=args.version,
            )
            res["sfpk_path"] = str(sfpk_path)
            res["sfpk_bundled_files"] = sfpk_info.get("bundled_files", [])

        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    finally:
        if keep_dir is None and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())