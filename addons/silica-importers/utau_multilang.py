#!/usr/bin/env python3
"""
Multilingual UTAU oto.ini Language/Reclist Auto-Detector & Phoneme Parser
for Silica Creator Addon (`addons/silica-importers/`).

Supports all 6 Synthesizer V R2 STD languages and major UTAU reclists:
  - Japanese  (`japanese` / `romaji`): CV, VCV, CVVC (Hiragana, Katakana, Romaji)
  - English   (`english` / `arpabet`): X-SAMPA CVVC (Kasane Teto, DELTA 1-7, MEL, SEL,
              S-CVVC, Salem, GrayGlish, Syo CVC, SRS VCV), ARPAsing, C+V, Cz VCCV (C-ZAMPA)
  - Mandarin  (`mandarin` / `xsampa`): Pinyin CV, CV+VV (Rentan/October/Mitsuki), CVVC, VCV,
              apical `-i`/`h-i`, tone digits 1-5, direct X-SAMPA
  - Cantonese (`cantonese` / `xsampa`): Jyutping CV/CVVC/VCV, Yale, O+NC, checked codas
              (`:p_}`, `:t_}`, `:k_}`), syllabic nasals (`m=`, `N=`), tone digits 1-6
  - Spanish   (`spanish` / `xsampa`): nJokis VCCV, nJoki-S, text_to_death VCCV, Teren000
              CVVC/VCV, Aku-P VCCV, Nezuh Kun VCV (Castilian & Latin American)
  - Korean    (`korean` / `xsampa`): Hangul CV/VCV/CVVC/CVC (full Jamo decomposition),
              Romanized CVVC/VCV/CVC, CBNN
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

# =============================================================================
# 1. Official Synthesizer V R2 STD Phoneme Sets & Voiced Maps (All 6 Languages)
# =============================================================================

R2_JA_VOWELS: Set[str] = {"a", "i", "u", "e", "o", "N"}

R2_EN_VOWELS: Set[str] = {
    "aa", "ae", "ah", "ao", "aw", "ax", "ay",
    "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw",
}

R2_ZH_VOWELS: Set[str] = {
    "a", "A", "o", "@", "e", "7", "U", "u", "i", "i\\", "i`", "y",
    "AU", "@U", "ia", "iA", "iAU", "ie", "iE", "iU", "i@U", "y{", "yE",
    "ua", "uA", "u@", "ue", "uo", ":\\i", "r\\`", ":n", "N",
    "aI", "an", "aN", "eI", "en", "eN", "@`", "in", "iN", "io", "iOU",
    "OU", "uaI", "uan", "uaN", "ueI", "u@n", "yn",
}

R2_YUE_VOWELS: Set[str] = {
    "a", "6", "E", "e", "i", "I", "O", "o", "u", "U", "9", "8", "y",
    "m=", "N=", ":i", ":u",
}

R2_ES_VOWELS: Set[str] = {"a", "e", "i", "o", "u", "I", "U"}

R2_KO_VOWELS: Set[str] = {"6", "V", "o", "u", "M", "M_", "i", "e_o"}

ALL_R2_VOWELS: Set[str] = (
    R2_JA_VOWELS | R2_EN_VOWELS | R2_ZH_VOWELS | R2_YUE_VOWELS | R2_ES_VOWELS | R2_KO_VOWELS
)

R2_VOICED_MAPS: Dict[str, Dict[str, bool]] = {
    "japanese": {
        "a": True, "i": True, "u": True, "e": True, "o": True, "N": True,
        "b": True, "by": True, "d": True, "dy": True, "g": True, "gy": True, "gw": True,
        "j": True, "m": True, "my": True, "n": True, "ny": True, "r": True,
        "ry": True, "v": True, "vy": True, "w": True, "y": True, "z": True,
        "ch": False, "f": False, "fy": False, "h": False, "hy": False,
        "k": False, "kw": False, "ky": False, "p": False, "py": False, "s": False,
        "sh": False, "t": False, "ts": False, "ty": False,
        "sil": False, "pau": False, "cl": False, "br": False,
    },
    "english": {
        **{v: True for v in R2_EN_VOWELS},
        "b": True, "d": True, "dh": True, "dr": True, "dx": True, "g": True,
        "jh": True, "l": True, "m": True, "n": True, "ng": True, "r": True,
        "v": True, "w": True, "y": True, "z": True, "zh": True,
        "ch": False, "f": False, "hh": False, "k": False, "p": False,
        "q": False, "s": False, "sh": False, "t": False, "th": False, "tr": False,
        "sil": False, "pau": False, "cl": False, "br": False,
    },
    "mandarin": {
        **{v: True for v in R2_ZH_VOWELS},
        "m": True, "n": True, "l": True, "z`": True, "w": True, "j": True,
        "p": False, "ph": False, "t": False, "th": False, "k": False, "kh": False,
        "ts\\": False, "ts": False, "tsh": False, "ts`": False, "ts`h": False, "tsh`": False,
        "x": False, "f": False, "s": False, "s`": False, "ts\\h": False, "s\\": False,
        "sil": False, "pau": False, "cl": False, "br": False,
    },
    "cantonese": {
        **{v: True for v in R2_YUE_VOWELS},
        "m": True, ":m": True, "n": True, ":n": True, "N": True, ":N": True,
        "l": True, "w": True, "j": True,
        "p": False, "ph": False, ":p_}": False,
        "t": False, "th": False, ":t_}": False,
        "k": False, "kh": False, ":k_}": False,
        "kw": False, "kwh": False,
        "ts": False, "tsh": False, "f": False, "s": False, "h": False,
        "sil": False, "pau": False, "cl": False, "br": False,
    },
    "spanish": {
        **{v: True for v in R2_ES_VOWELS},
        "y": True, "ll": True, "b": True, "B": True, "d": True, "D": True, "g": True,
        "l": True, "rr": True, "r": True, "m": True, "n": True, "N": True, "J": True,
        "k": False, "p": False, "t": False, "f": False, "s": False,
        "C": False, "sh": False, "ch": False, "x": False,
        "sil": False, "pau": False, "cl": False, "br": False,
    },
    "korean": {
        **{v: True for v in R2_KO_VOWELS},
        "4": True, "b": True, "d": True, "dz\\": True, "g": True, "j": True,
        "l": True, "m": True, "n": True, "N": True, "w": True,
        "h": False, "k": False, "k_t": False, "p": False, "p_t": False,
        "s": False, "s_t": False, "t": False, "t_t": False,
        "ts\\h": False, "ts\\_h": False,
        "sil": False, "pau": False, "cl": False, "br": False,
    },
}

R2_PHONESETS: Dict[str, str] = {
    "japanese": "romaji",
    "english": "arpabet",
    "mandarin": "xsampa",
    "cantonese": "xsampa",
    "spanish": "xsampa",
    "korean": "xsampa",
}


def vowels_for_language(language: str) -> Set[str]:
    lang = (language or "japanese").lower()
    if lang == "english":
        return R2_EN_VOWELS
    if lang == "mandarin":
        return R2_ZH_VOWELS
    if lang == "cantonese":
        return R2_YUE_VOWELS
    if lang == "spanish":
        return R2_ES_VOWELS
    if lang == "korean":
        return R2_KO_VOWELS
    return R2_JA_VOWELS


def phoneset_for_language(language: str) -> str:
    return R2_PHONESETS.get((language or "japanese").lower(), "romaji")


def voiced_map_for_language(language: str) -> Dict[str, bool]:
    return dict(R2_VOICED_MAPS.get((language or "japanese").lower(), R2_VOICED_MAPS["japanese"]))


def language_uses_digit_phonemes(language: str, style: str = "") -> bool:
    """True when digits like 3, 6, 8, 9, 0, 1 are real vowel symbols (never strip as dup suffix!)."""
    lang = (language or "").lower()
    st = (style or "").lower()
    if lang == "english" and st in ("vccv", "xsampa", ""):
        return True
    if lang in ("cantonese", "mandarin", "korean") and st == "xsampa":
        return True
    return False


# =============================================================================
# 2. English UTAU Parsers (X-SAMPA / Teto / DELTA / MEL / SEL / ARPAsing / Cz VCCV)
# =============================================================================

_ARPA_VOWELS = {
    "aa", "ae", "ah", "ao", "aw", "ax", "ay",
    "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw",
}
_ARPA_CONSONANTS = {
    "b", "ch", "d", "dh", "dr", "dx", "f", "g", "hh", "jh", "k", "l",
    "m", "n", "ng", "p", "q", "r", "s", "sh", "t", "th", "tr", "v",
    "w", "y", "z", "zh",
}
_ARPA_EXTRAS: Dict[str, List[str]] = {
    "ix": ["ih"], "ux": ["uw"], "axr": ["er"], "ax-h": ["ax"],
    "el": ["ax", "l"], "em": ["ax", "m"], "en": ["ax", "n"], "eng": ["ax", "ng"],
    "nx": ["n"], "wh": ["w"], "h": ["hh"], "j": ["jh"], "c": ["k"],
    "cc": ["ch"], "flap": ["dx"], "?": ["q"], "cl": ["cl"], "br": ["br"],
    "hv": ["hh"], "ngg": ["ng", "g"], "nk": ["n", "k"],
}

# English X-SAMPA (Kasane Teto CVVC, DELTA 1-7, MEL, SEL, S-CVVC, Salem, GrayGlish, Syo CVC, SRS VCV)
_EN_XSAMPA_TOKENS: List[Tuple[str, List[str]]] = sorted([
    # Multi-character diphthongs / affricates / '+'-encoded uppercase (SRS / vccvtoarpa)
    ("o+i+", ["oy"]), ("a+i+", ["ay"]), ("a+u+", ["aw"]), ("e+i+", ["ey"]), ("o+u+", ["ow"]),
    ("ai+", ["ay"]), ("au+", ["aw"]), ("ei+", ["ey"]), ("ou+", ["ow"]),
    ("dz+", ["jh"]), ("ts+", ["ch"]), ("d+", ["dh"]), ("n+", ["ng"]),
    ("s+", ["sh"]), ("t+", ["th"]), ("z+", ["zh"]),
    ("a+", ["aa"]), ("e+", ["eh"]), ("i+", ["ih"]), ("o+", ["ao"]), ("u+", ["uh"]), ("v+", ["ah"]),
    ("aI:", ["ay"]), ("aI", ["ay"]), ("ai", ["ay"]),
    ("aU", ["aw"]), ("au", ["aw"]),
    ("eI", ["ey"]), ("ei", ["ey"]),
    ("oU", ["ow"]), ("@U", ["ow"]), ("ou", ["ow"]),
    ("OI", ["oy"]), ("oI", ["oy"]), ("oi", ["oy"]),
    ("3`", ["er"]), ("@`", ["er"]), ("3r", ["er"]), ("@r", ["er"]), ("3:", ["er"]),
    ("i:", ["iy"]), ("u:", ["uw"]), ("A:", ["aa"]), ("O:", ["ao"]), ("Q:", ["ao"]),
    ("I@", ["ih", "ax"]), ("e@", ["eh", "ax"]), ("U@", ["uh", "ax"]),
    ("dZ", ["jh"]), ("tS", ["ch"]),
    ("tr", ["t", "r"]), ("dr", ["d", "r"]),
    ("ng", ["ng"]), ("sh", ["sh"]), ("ch", ["ch"]), ("th", ["th"]), ("dh", ["dh"]), ("zh", ["zh"]),
    ("hh", ["hh"]), ("jh", ["jh"]), ("dx", ["dx"]),
    # Single-character X-SAMPA vowels
    ("@", ["ax"]), ("{", ["ae"]), ("3", ["er"]), ("A", ["aa"]), ("a", ["aa"]),
    ("Q", ["aa"]), ("E", ["eh"]), ("e", ["eh"]), ("i", ["iy"]), ("I", ["ih"]),
    ("O", ["ao"]), ("o", ["ow"]), ("u", ["uw"]), ("U", ["uh"]), ("V", ["ah"]),
    # Single-character X-SAMPA consonants
    ("S", ["sh"]), ("Z", ["zh"]), ("T", ["th"]), ("D", ["dh"]), ("N", ["ng"]),
    ("h", ["hh"]), ("j", ["y"]), ("4", ["dx"]), ("?", ["q"]), ("R", ["r"]),
    ("b", ["b"]), ("d", ["d"]), ("f", ["f"]), ("g", ["g"]), ("k", ["k"]),
    ("l", ["l"]), ("m", ["m"]), ("n", ["n"]), ("p", ["p"]), ("r", ["r"]),
    ("s", ["s"]), ("t", ["t"]), ("v", ["v"]), ("w", ["w"]), ("y", ["y"]), ("z", ["z"]),
], key=lambda kv: -len(kv[0]))

# Cz's VCCV English (C-ZAMPA) — exact PaintedCz table
_EN_VCCV_TOKENS: List[Tuple[str, List[str]]] = sorted([
    # Multi-char Cz vowel/syllabic combos & digraph consonants
    ("nng", ["ng"]), ("Ang", ["ae", "ng"]), ("&n", ["ae", "n"]), ("8n", ["aw", "n"]),
    ("9l", ["ao", "l"]), ("3r", ["er"]), ("ar", ["aa", "r"]), ("Ar", ["eh", "r"]),
    ("Er", ["ih", "r"]), ("Ir", ["ay", "r"]), ("0r", ["ao", "r"]), ("0l", ["ao", "l"]),
    ("ll", ["l"]), ("mm", ["m"]), ("nn", ["n"]),
    ("ch", ["ch"]), ("dh", ["dh"]), ("sh", ["sh"]), ("th", ["th"]), ("zh", ["zh"]),
    ("ng", ["ng"]), ("nk", ["n", "k"]), ("dd", ["dx"]), ("hh", ["hh"]), ("jh", ["jh"]),
    # Single-char Cz vowels (case-sensitive!)
    ("a", ["aa"]), ("e", ["eh"]), ("i", ["ih"]), ("o", ["uw"]), ("u", ["ah"]),
    ("E", ["iy"]), ("9", ["ao"]), ("3", ["er"]), ("@", ["ae"]), ("A", ["ey"]),
    ("I", ["ay"]), ("O", ["ow"]), ("8", ["aw"]), ("Q", ["oy"]), ("6", ["uh"]),
    ("x", ["ax"]), ("&", ["ae"]), ("1", ["ih"]), ("0", ["ao"]), ("U", ["y", "uw"]),
    # Single-char Cz consonants
    ("b", ["b"]), ("d", ["d"]), ("f", ["f"]), ("g", ["g"]), ("h", ["hh"]),
    ("j", ["jh"]), ("k", ["k"]), ("l", ["l"]), ("m", ["m"]), ("n", ["n"]),
    ("p", ["p"]), ("r", ["r"]), ("s", ["s"]), ("t", ["t"]), ("v", ["v"]),
    ("w", ["w"]), ("y", ["y"]), ("z", ["z"]), ("?", ["q"]),
], key=lambda kv: -len(kv[0]))


def _greedy_tokenize(s: str, table: List[Tuple[str, List[str]]]) -> Optional[List[str]]:
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in ("_", "'", "`", "~"):
            i += 1
            continue
        matched = False
        for key, vals in table:
            if s.startswith(key, i):
                out.extend(vals)
                i += len(key)
                matched = True
                break
        if not matched:
            return None
    return out if out else None


def _parse_en_arpasing_token(tok: str) -> Optional[List[str]]:
    t = tok.strip().strip("_").rstrip("-")
    if not t:
        return None
    tl = t.lower()
    if tl in ("-", "r", "sil", "pau", "sp"):
        return ["sil"]
    if tl in ("br", "breath", "inhale", "exhale", "hh_br"):
        return ["br"]
    if tl in _ARPA_VOWELS or tl in _ARPA_CONSONANTS:
        return [tl]
    if tl in _ARPA_EXTRAS:
        return list(_ARPA_EXTRAS[tl])
    # Sometimes ARPAsing aliases concatenate two ARPAbet tokens without space (e.g. "meh", "bax", "st")
    out: List[str] = []
    i = 0
    all_arpa = sorted(
        list(_ARPA_VOWELS) + list(_ARPA_CONSONANTS) + list(_ARPA_EXTRAS.keys()),
        key=len,
        reverse=True,
    )
    while i < len(tl):
        matched = False
        for k in all_arpa:
            if tl.startswith(k, i):
                out.extend(_ARPA_EXTRAS[k] if k in _ARPA_EXTRAS else [k])
                i += len(k)
                matched = True
                break
        if not matched:
            return None
    return out if out else None


def _parse_en_arpasing(alias: str) -> Optional[Tuple[Optional[str], List[str], bool]]:
    a = alias.strip()
    if not a:
        return None
    if a.lower() in ("br", "breath", "br1", "br2", "br3", "inhale", "exhale"):
        return (None, ["br"], True)

    if " " in a:
        parts = a.split()
        if len(parts) < 2 or len(parts) > 4:
            return None
        left = parts[0]
        is_init = left in ("-", "_", "R", "sil", "Sil")
        lead_ph: Optional[str] = None
        if not is_init:
            lp = _parse_en_arpasing_token(left)
            if not lp or lp == ["sil"]:
                return None
            lead_ph = lp[-1]
        rest_phs: List[str] = []
        for p in parts[1:]:
            if p in ("-", "R", "_", "sil", "Sil"):
                if len(parts) == 2 and lead_ph is not None:
                    return (lead_ph, ["sil"], is_init)
                continue
            rp = _parse_en_arpasing_token(p)
            if not rp:
                return None
            rest_phs.extend(rp)
        if not rest_phs:
            return None
        return (lead_ph, rest_phs, is_init)

    is_init = a.startswith("-")
    core = a.lstrip("-_").rstrip("-")
    if not core:
        return None
    phs = _parse_en_arpasing_token(core)
    if not phs:
        return None
    return (None, phs, is_init)


def _parse_en_symbolic(
    alias: str,
    table: List[Tuple[str, List[str]]],
) -> Optional[Tuple[Optional[str], List[str], bool]]:
    a = alias.strip()
    if not a:
        return None
    if a.lower() in ("br", "breath", "br1", "br2", "br3", "inhale", "exhale", "息", "吸"):
        return (None, ["br"], True)

    if " " in a:
        parts = a.split()
        if len(parts) < 2 or len(parts) > 4:
            return None
        left = parts[0]
        is_init = left in ("-", "_", "sil", "Sil")
        lead_ph: Optional[str] = None
        if not is_init:
            left_clean = left.lstrip("-_").rstrip("-")
            lp = _greedy_tokenize(left_clean, table)
            if not lp:
                return None
            lead_ph = lp[-1]

        # Handle `@ -` or `i: -` vowel release
        if len(parts) == 2 and parts[1] in ("-", "R", "_", "sil", "Sil"):
            return (lead_ph, ["sil"], is_init) if lead_ph is not None else None

        rest_phs: List[str] = []
        for p in parts[1:]:
            if p in ("-", "R", "_", "sil", "Sil"):
                continue
            if p.lower() in ("br", "breath"):
                rest_phs.append("br")
                continue
            p_clean = p.lstrip("_").rstrip("-")
            rp = _greedy_tokenize(p_clean, table)
            if not rp:
                return None
            rest_phs.extend(rp)
        if not rest_phs:
            return None
        return (lead_ph, rest_phs, is_init)

    is_init = a.startswith("-")
    core = a.lstrip("-_").rstrip("-")
    if not core:
        return None
    phs = _greedy_tokenize(core, table)
    if not phs:
        return None
    return (None, phs, is_init)


def detect_english_utau_style(aliases: Sequence[str]) -> str:
    """Distinguishes `arpasing`, `vccv` (Cz C-ZAMPA), and `xsampa` (Teto/DELTA/MEL/SEL/SRS)."""
    arpa_hits = 0
    vccv_hits = 0
    xsampa_hits = 0
    xsampa_excl = 0
    vccv_excl = 0

    for raw in aliases:
        a = raw.strip()
        if not a:
            continue
        toks = a.split()
        # ARPAsing: 2-letter lowercase ARPAbet vowels as standalone tokens
        if any(t.rstrip("-").lower() in _ARPA_VOWELS for t in toks):
            arpa_hits += 1
        # Exclusive X-SAMPA markers (Kasane Teto / DELTA / MEL / SEL / SRS)
        if any(m in a for m in ("{", "dZ", "tS", "aI", "aU", "eI", "oU", "OI", "i:", "u:", "a+", "s+", "d+", "t+", "n+")):
            xsampa_excl += 1
            xsampa_hits += 2
        elif any(ch in a for ch in ("@", "3", "V", "N", "S", "T", "D", "Z")):
            xsampa_hits += 1
        # Exclusive Cz VCCV markers (6, 8, 9, 0, 1, &, Q, _CV, dd, nkth)
        if re.search(r"(?:^|[\s_-])[bcdfghjklmnprstvwyz]*[68901&Q]", a) or a.startswith("_"):
            vccv_excl += 1
            vccv_hits += 2
        if any(m in a for m in ("dd", "nkth", "nch", "sht", "dhd", "Ang")):
            vccv_excl += 1
            vccv_hits += 2
        if re.search(r"(?:^|\s)[bcdfghjklmnprstvwyz]x(?:\s|$|-)|(?:^|\s)x\s+[bcdfghjklmnprstvwyz]", a):
            vccv_excl += 1
            vccv_hits += 2

    if arpa_hits >= max(8, len(aliases) * 0.15) and arpa_hits > xsampa_excl and arpa_hits > vccv_excl:
        return "arpasing"
    if xsampa_excl > vccv_excl and xsampa_hits >= vccv_hits:
        return "xsampa"
    if vccv_excl > xsampa_excl and vccv_hits > 0:
        return "vccv"
    if xsampa_hits >= arpa_hits and xsampa_hits > 0:
        return "xsampa"
    if arpa_hits > 0:
        return "arpasing"
    return "xsampa"


def parse_utau_en_alias(alias: str, style: str = "xsampa") -> Optional[Tuple[Optional[str], List[str], bool]]:
    if style == "arpasing":
        return _parse_en_arpasing(alias) or _parse_en_symbolic(alias, _EN_XSAMPA_TOKENS)
    if style == "vccv":
        return _parse_en_symbolic(alias, _EN_VCCV_TOKENS) or _parse_en_arpasing(alias)
    # Default: X-SAMPA (Teto / DELTA / MEL / SEL / S-CVVC / SRS)
    return _parse_en_symbolic(alias, _EN_XSAMPA_TOKENS) or _parse_en_arpasing(alias)


# =============================================================================
# 3. Mandarin Chinese UTAU Parser (Pinyin CV / CV+VV / CVVC / VCV + X-SAMPA)
# =============================================================================

_ZH_PINYIN_INITIALS: Dict[str, str] = {
    "zh": "ts`", "ch": "ts`h", "sh": "s`",
    "b": "p", "p": "ph", "m": "m", "f": "f",
    "d": "t", "t": "th", "n": "n", "l": "l",
    "g": "k", "k": "kh", "h": "x",
    "j": "ts\\", "q": "ts\\h", "x": "s\\",
    "z": "ts", "c": "tsh", "s": "s",
    "r": "z`", "w": "w", "y": "j",
}

_ZH_PINYIN_FINALS: Dict[str, List[str]] = {
    "a": ["A"], "o": ["o"], "e": ["7"], "i": ["i"], "u": ["u"], "v": ["y"], "ü": ["y"],
    "er": ["@", "r\\`"], "r": ["r\\`"],
    "-i": ["i\\"], "ii": ["i\\"], "i0": ["i\\"],
    "h-i": ["i`"], "ih": ["i`"], "ir": ["i`"], "i1": ["i`"],
    "ai": ["a", ":\\i"], "ei": ["e", ":\\i"], "ao": ["AU"], "ou": ["@U"],
    "an": ["a", ":n"], "en": ["@", ":n"], "ang": ["A", "N"], "eng": ["7", "N"], "ong": ["U", "N"],
    "ia": ["ia"], "ie": ["iE"], "iao": ["iAU"], "iu": ["i@U"], "iou": ["i@U"],
    "ian": ["iE", ":n"], "in": ["i", ":n"], "iang": ["iA", "N"], "ing": ["i", "N"], "iong": ["iU", "N"],
    "ua": ["ua"], "uo": ["uo"], "uai": ["ua", ":\\i"], "ui": ["ue", ":\\i"], "uei": ["ue", ":\\i"],
    "uan": ["ua", ":n"], "un": ["u@", ":n"], "uen": ["u@", ":n"], "uang": ["uA", "N"], "ueng": ["u@", "N"],
    "ve": ["yE"], "üe": ["yE"], "van": ["y{", ":n"], "üan": ["y{", ":n"], "vn": ["y", ":n"], "ün": ["y", ":n"],
    # Standalone coda / CVVC vowel-tail shorthands
    "n": [":n"], "ng": ["N"],
}

_ZH_SPECIAL_SYLLABLES: Dict[str, List[str]] = {
    "zi": ["ts", "i\\"], "ci": ["tsh", "i\\"], "si": ["s", "i\\"],
    "zhi": ["ts`", "i`"], "chi": ["ts`h", "i`"], "shi": ["s`", "i`"], "ri": ["z`", "i`"],
    "yi": ["i"], "ya": ["ia"], "ye": ["iE"], "yao": ["iAU"], "you": ["i@U"],
    "yan": ["iE", ":n"], "yin": ["i", ":n"], "yang": ["iA", "N"], "ying": ["i", "N"], "yong": ["iU", "N"],
    "wu": ["u"], "wa": ["ua"], "wo": ["uo"], "wai": ["ua", ":\\i"], "wei": ["ue", ":\\i"],
    "wan": ["ua", ":n"], "wen": ["u@", ":n"], "wang": ["uA", "N"], "weng": ["u@", "N"],
    "yu": ["y"], "yue": ["yE"], "yuan": ["y{", ":n"], "yun": ["y", ":n"],
    "ju": ["ts\\", "y"], "jue": ["ts\\", "yE"], "juan": ["ts\\", "y{", ":n"], "jun": ["ts\\", "y", ":n"],
    "qu": ["ts\\h", "y"], "que": ["ts\\h", "yE"], "quan": ["ts\\h", "y{", ":n"], "qun": ["ts\\h", "y", ":n"],
    "xu": ["s\\", "y"], "xue": ["s\\", "yE"], "xuan": ["s\\", "y{", ":n"], "xun": ["s\\", "y", ":n"],
    "bo": ["p", "uo"], "po": ["ph", "uo"], "mo": ["m", "uo"], "fo": ["f", "uo"],
    "hm": ["x", "m"], "hng": ["x", "N"], "ng": ["N"], "m": ["m"], "n": [":n"],
}


def _pinyin_token_to_r2_zh(tok: str) -> Optional[List[str]]:
    t = tok.strip().rstrip("-")
    if not t:
        return None
    # Strip Pinyin tone digit 1-5 if attached to a Latin syllable (not `-i` or `i0`/`i1`)
    tl = t.lower()
    if tl not in ("i0", "i1"):
        tl = re.sub(r"(?<=[a-zü])[1-5]$", "", tl)
    if tl in _ZH_SPECIAL_SYLLABLES:
        return list(_ZH_SPECIAL_SYLLABLES[tl])
    if tl in _ZH_PINYIN_FINALS:
        return list(_ZH_PINYIN_FINALS[tl])
    if tl in _ZH_PINYIN_INITIALS:
        return [_ZH_PINYIN_INITIALS[tl]]
    # Try longest initial + final split
    for ini in ("zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "z", "c", "s", "r", "w", "y"):
        if tl.startswith(ini) and len(tl) > len(ini):
            rem = tl[len(ini):]
            if rem in _ZH_PINYIN_FINALS:
                return [_ZH_PINYIN_INITIALS[ini]] + list(_ZH_PINYIN_FINALS[rem])
    # Direct R2 Mandarin X-SAMPA token fallback
    if t in R2_VOICED_MAPS["mandarin"]:
        return [t]
    return None


def parse_utau_zh_alias(alias: str) -> Optional[Tuple[Optional[str], List[str], bool]]:
    a = alias.strip()
    if not a:
        return None
    if a.lower() in ("br", "breath", "br1", "br2", "br3", "息", "吸", "气"):
        return (None, ["br"], True)

    if " " in a:
        parts = a.split()
        if len(parts) != 2:
            return None
        left, right = parts[0], parts[1]
        is_init = left in ("-", "_", "R", "sil", "Sil")
        lead_ph: Optional[str] = None
        if not is_init:
            lp = _pinyin_token_to_r2_zh(left)
            if not lp:
                return None
            lead_ph = lp[-1]
        if right in ("-", "R", "_", "sil", "Sil"):
            return (lead_ph, ["sil"], is_init) if lead_ph is not None else None
        if right.lower() in ("br", "breath", "息", "吸"):
            return (lead_ph, ["br"], is_init)
        rp = _pinyin_token_to_r2_zh(right)
        if not rp:
            return None
        return (lead_ph, rp, is_init)

    is_init = a.startswith("-")
    core = a.lstrip("-_").rstrip("-")
    if not core:
        return None
    phs = _pinyin_token_to_r2_zh(core)
    if not phs:
        return None
    return (None, phs, is_init)


# =============================================================================
# 4. Cantonese UTAU Parser (Jyutping / Yale / CVVC / VCV / O+NC + X-SAMPA)
# =============================================================================

_YUE_INITIALS: Dict[str, str] = {
    "gw": "kw", "kw": "kwh", "ng": "N",
    "ch": "tsh", "ts": "ts",  # Yale variants
    "b": "p", "p": "ph", "m": "m", "f": "f",
    "d": "t", "t": "th", "n": "n", "l": "l",
    "g": "k", "k": "kh", "h": "h", "w": "w",
    "z": "ts", "c": "tsh", "s": "s", "j": "j", "y": "j",
}

_YUE_FINALS: Dict[str, List[str]] = {
    # aa-series
    "aa": ["a"], "aai": ["a", ":i"], "aau": ["a", ":u"],
    "aam": ["a", ":m"], "aan": ["a", ":n"], "aang": ["a", ":N"],
    "aap": ["a", ":p_}"], "aat": ["a", ":t_}"], "aak": ["a", ":k_}"],
    # short a-series (ɐ = 6)
    "a": ["6"], "ai": ["6", ":i"], "au": ["6", ":u"],
    "am": ["6", ":m"], "an": ["6", ":n"], "ang": ["6", ":N"],
    "ap": ["6", ":p_}"], "at": ["6", ":t_}"], "ak": ["6", ":k_}"],
    # e-series
    "e": ["E"], "ei": ["e", ":i"], "eu": ["E", ":u"],
    "em": ["E", ":m"], "en": ["E", ":n"], "eng": ["E", ":N"],
    "ep": ["E", ":p_}"], "et": ["E", ":t_}"], "ek": ["E", ":k_}"],
    # i-series
    "i": ["i"], "iu": ["i", ":u"],
    "im": ["i", ":m"], "in": ["i", ":n"], "ing": ["I", ":N"],
    "ip": ["i", ":p_}"], "it": ["i", ":t_}"], "ik": ["I", ":k_}"],
    # o-series
    "o": ["O"], "oi": ["O", ":i"], "ou": ["o", ":u"],
    "on": ["O", ":n"], "ong": ["O", ":N"], "ot": ["O", ":t_}"], "ok": ["O", ":k_}"],
    # u-series
    "u": ["u"], "ui": ["u", ":i"],
    "un": ["u", ":n"], "ung": ["U", ":N"], "ut": ["u", ":t_}"], "uk": ["U", ":k_}"],
    # oe / eo / yu (Jyutping + Yale equivalents)
    "oe": ["9"], "oeng": ["9", ":N"], "oek": ["9", ":k_}"], "oet": ["9", ":t_}"],
    "eoi": ["8", ":i"], "eon": ["8", ":n"], "eot": ["8", ":t_}"], "eo": ["8"],
    "eui": ["8", ":i"], "eun": ["8", ":n"], "eut": ["8", ":t_}"],
    "yu": ["y"], "yun": ["y", ":n"], "yut": ["y", ":t_}"],
}

_YUE_CODA_STANDALONE: Dict[str, str] = {
    "p": ":p_}", "t": ":t_}", "k": ":k_}", "m": ":m", "n": ":n", "ng": ":N",
}


def _jyutping_token_to_r2_yue(tok: str, is_coda: bool = False) -> Optional[List[str]]:
    t = tok.strip().rstrip("-")
    if not t:
        return None
    tl = re.sub(r"(?<=[a-z])[1-6]$", "", t.lower())
    if is_coda and tl in _YUE_CODA_STANDALONE:
        return [_YUE_CODA_STANDALONE[tl]]
    if tl == "m":
        return ["m="] if not is_coda else [":m"]
    if tl == "ng":
        return ["N="] if not is_coda else [":N"]
    if tl in _YUE_FINALS:
        return list(_YUE_FINALS[tl])
    if tl in _YUE_INITIALS:
        return [_YUE_INITIALS[tl]]
    for ini in ("gw", "kw", "ng", "ch", "ts", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "w", "z", "c", "s", "j", "y"):
        if tl.startswith(ini) and len(tl) > len(ini):
            rem = tl[len(ini):]
            if rem in _YUE_FINALS:
                return [_YUE_INITIALS[ini]] + list(_YUE_FINALS[rem])
    if t in R2_VOICED_MAPS["cantonese"]:
        return [t]
    return None


def parse_utau_yue_alias(alias: str) -> Optional[Tuple[Optional[str], List[str], bool]]:
    a = alias.strip()
    if not a:
        return None
    if a.lower() in ("br", "breath", "br1", "br2", "br3", "息", "吸"):
        return (None, ["br"], True)

    if " " in a:
        parts = a.split()
        if len(parts) != 2:
            return None
        left, right = parts[0], parts[1]
        is_init = left in ("-", "_", "R", "sil", "Sil")
        lead_ph: Optional[str] = None
        if not is_init:
            lp = _jyutping_token_to_r2_yue(left, is_coda=False)
            if not lp:
                return None
            lead_ph = lp[-1]
        if right in ("-", "R", "_", "sil", "Sil"):
            return (lead_ph, ["sil"], is_init) if lead_ph is not None else None
        if right.lower() in ("br", "breath", "息", "吸"):
            return (lead_ph, ["br"], is_init)
        # If left is a vowel and right is a single coda consonant (e.g. "aa k", "aa p", "aa t", "aa m", "aa n", "aa ng")
        is_vc_coda = (lead_ph in R2_YUE_VOWELS) and (right.rstrip("-").lower() in _YUE_CODA_STANDALONE)
        rp = _jyutping_token_to_r2_yue(right, is_coda=is_vc_coda)
        if not rp:
            return None
        return (lead_ph, rp, is_init)

    is_init = a.startswith("-")
    core = a.lstrip("-_").rstrip("-")
    if not core:
        return None
    phs = _jyutping_token_to_r2_yue(core, is_coda=False)
    if not phs:
        return None
    return (None, phs, is_init)


# =============================================================================
# 5. Spanish UTAU Parser (nJokis VCCV / Teren000 CVVC+VCV / Aku-P / Nezuh Kun)
# =============================================================================

_ES_TOKENS: List[Tuple[str, List[str]]] = sorted([
    ("nJ", ["J"]), ("nh", ["J"]), ("ny", ["J"]), ("gn", ["J"]), ("ñ", ["J"]), ("Ñ", ["J"]),
    ("rr", ["rr"]), ("ch", ["ch"]), ("tS", ["ch"]), ("cx", ["ch"]),
    ("sh", ["sh"]), ("sx", ["sh"]), ("ll", ["ll"]), ("jj", ["y"]),
    ("ng", ["N"]), ("th", ["C"]), ("ks", ["k", "s"]), ("x", ["x"]),
    ("B", ["B"]), ("D", ["D"]), ("G", ["g"]), ("J", ["J"]), ("N", ["N"]),
    ("R", ["rr"]), ("T", ["C"]), ("Z", ["C"]), ("C", ["C"]), ("S", ["sh"]),
    ("L", ["ll"]), ("I", ["I"]), ("U", ["U"]), ("4", ["r"]),
    ("a", ["a"]), ("e", ["e"]), ("i", ["i"]), ("o", ["o"]), ("u", ["u"]),
    ("A", ["a"]), ("E", ["e"]), ("O", ["o"]),
    ("p", ["p"]), ("t", ["t"]), ("k", ["k"]), ("c", ["k"]), ("q", ["k"]),
    ("b", ["b"]), ("v", ["B"]), ("d", ["d"]), ("g", ["g"]),
    ("f", ["f"]), ("s", ["s"]), ("z", ["C"]), ("h", ["x"]), ("j", ["x"]),
    ("m", ["m"]), ("n", ["n"]), ("l", ["l"]), ("r", ["r"]), ("y", ["y"]), ("w", ["U"]),
], key=lambda kv: -len(kv[0]))


def parse_utau_es_alias(alias: str) -> Optional[Tuple[Optional[str], List[str], bool]]:
    a = alias.strip()
    if not a:
        return None
    if a.lower() in ("br", "breath", "br1", "br2", "br3", "resp", "息"):
        return (None, ["br"], True)

    if " " in a:
        parts = a.split()
        if len(parts) < 2 or len(parts) > 3:
            return None
        left = parts[0]
        is_init = left in ("-", "_", "sil", "Sil")
        lead_ph: Optional[str] = None
        if not is_init:
            lp = _greedy_tokenize(left.lstrip("-_").rstrip("-"), _ES_TOKENS)
            if not lp:
                return None
            lead_ph = lp[-1]
        if len(parts) == 2 and parts[1] in ("-", "R", "_", "sil", "Sil"):
            return (lead_ph, ["sil"], is_init) if lead_ph is not None else None
        rest_phs: List[str] = []
        for p in parts[1:]:
            if p in ("-", "R", "_", "sil", "Sil"):
                continue
            if p.lower() in ("br", "breath"):
                rest_phs.append("br")
                continue
            rp = _greedy_tokenize(p.lstrip("_").rstrip("-"), _ES_TOKENS)
            if not rp:
                return None
            rest_phs.extend(rp)
        if not rest_phs:
            return None
        return (lead_ph, rest_phs, is_init)

    is_init = a.startswith("-")
    core = a.lstrip("-_").rstrip("-")
    if not core:
        return None
    phs = _greedy_tokenize(core, _ES_TOKENS)
    if not phs:
        return None
    return (None, phs, is_init)


# =============================================================================
# 6. Korean UTAU Parser (Hangul CV/VCV/CVVC/CVC + Romanized CVVC/VCV/CVC/CBNN)
# =============================================================================

_KO_CHOSEONG: List[List[str]] = [
    ["g"], ["k_t"], ["n"], ["d"], ["t_t"], ["4"], ["m"], ["b"], ["p_t"],
    ["s"], ["s_t"], [], ["dz\\"], ["ts\\_h"], ["ts\\h"], ["k"], ["t"], ["p"], ["h"],
]
_KO_JUNGSEONG: List[List[str]] = [
    ["6"], ["e_o"], ["j", "6"], ["j", "e_o"], ["V"], ["e_o"], ["j", "V"], ["j", "e_o"],
    ["o"], ["w", "6"], ["w", "e_o"], ["w", "e_o"], ["j", "o"],
    ["u"], ["w", "V"], ["w", "e_o"], ["w", "i"], ["j", "u"],
    ["M"], ["M_", "i"], ["i"],
]
_KO_JONGSEONG: List[List[str]] = [
    [], ["k"], ["k"], ["k"], ["n"], ["n"], ["n"], ["t"],
    ["l"], ["k"], ["m"], ["p"], ["l"], ["l"], ["p"], ["l"],
    ["m"], ["p"], ["p"], ["t"], ["t"], ["N"], ["t"], ["t"],
    ["k"], ["t"], ["p"], ["t"],
]

_KO_JAMO_SINGLE: Dict[str, List[str]] = {
    "ㄱ": ["k"], "ㄲ": ["k_t"], "ㄴ": ["n"], "ㄷ": ["t"], "ㄸ": ["t_t"],
    "ㄹ": ["l"], "ㅁ": ["m"], "ㅂ": ["p"], "ㅃ": ["p_t"], "ㅅ": ["s"],
    "ㅆ": ["s_t"], "ㅇ": ["N"], "ㅈ": ["dz\\"], "ㅉ": ["ts\\_h"], "ㅊ": ["ts\\h"],
    "ㅋ": ["k"], "ㅌ": ["t"], "ㅍ": ["p"], "ㅎ": ["h"],
    "ㅏ": ["6"], "ㅐ": ["e_o"], "ㅑ": ["j", "6"], "ㅒ": ["j", "e_o"],
    "ㅓ": ["V"], "ㅔ": ["e_o"], "ㅕ": ["j", "V"], "ㅖ": ["j", "e_o"],
    "ㅗ": ["o"], "ㅘ": ["w", "6"], "ㅙ": ["w", "e_o"], "ㅚ": ["w", "e_o"],
    "ㅛ": ["j", "o"], "ㅜ": ["u"], "ㅝ": ["w", "V"], "ㅞ": ["w", "e_o"],
    "ㅟ": ["w", "i"], "ㅠ": ["j", "u"], "ㅡ": ["M"], "ㅢ": ["M_", "i"], "ㅣ": ["i"],
}

_KO_ROM_TOKENS: List[Tuple[str, List[str]]] = sorted([
    # Diphthongs / glides / multi-char vowels
    ("yeo", ["j", "V"]), ("yae", ["j", "e_o"]), ("wae", ["w", "e_o"]), ("weo", ["w", "V"]),
    ("eui", ["M_", "i"]), ("ui", ["M_", "i"]),
    ("ya", ["j", "6"]), ("ye", ["j", "e_o"]), ("yo", ["j", "o"]), ("yu", ["j", "u"]),
    ("wa", ["w", "6"]), ("wo", ["w", "V"]), ("we", ["w", "e_o"]), ("wi", ["w", "i"]),
    ("oe", ["w", "e_o"]), ("oi", ["w", "e_o"]),
    ("eo", ["V"]), ("eu", ["M"]), ("ae", ["e_o"]),
    # Multi-char consonants
    ("kk", ["k_t"]), ("gg", ["k_t"]), ("tt", ["t_t"]), ("dd", ["t_t"]),
    ("pp", ["p_t"]), ("bb", ["p_t"]), ("ss", ["s_t"]), ("jj", ["ts\\_h"]),
    ("ch", ["ts\\h"]), ("kh", ["k"]), ("th", ["t"]), ("ph", ["p"]),
    ("ng", ["N"]), ("sh", ["s"]),
    # Single vowels
    ("a", ["6"]), ("e", ["e_o"]), ("i", ["i"]), ("o", ["o"]), ("u", ["u"]),
    # Single consonants
    ("g", ["g"]), ("k", ["k"]), ("n", ["n"]), ("d", ["d"]), ("t", ["t"]),
    ("r", ["4"]), ("l", ["l"]), ("m", ["m"]), ("b", ["b"]), ("p", ["p"]),
    ("s", ["s"]), ("j", ["dz\\"]), ("h", ["h"]), ("w", ["w"]), ("y", ["j"]),
], key=lambda kv: -len(kv[0]))


def _ko_token_to_r2(tok: str, is_coda: bool = False) -> Optional[List[str]]:
    t = tok.strip().rstrip("-")
    if not t:
        return None
    # Strip CBNN batchim vowel-class suffix digits 1-4 (e.g. `ga3`, `ma1`, `sa2`, `mu4`)
    t = re.sub(r"(?<=[A-Za-z\uAC00-\uD7A3])[1-4]$", "", t)
    # 1. Hangul syllables / standalone Jamo
    if any(("\uAC00" <= ch <= "\uD7A3") or ("\u3131" <= ch <= "\u318E") for ch in t):
        out: List[str] = []
        for ch in t:
            code = ord(ch)
            if 0xAC00 <= code <= 0xD7A3:
                s_idx = code - 0xAC00
                cho = s_idx // 588
                jung = (s_idx % 588) // 28
                jong = s_idx % 28
                out.extend(_KO_CHOSEONG[cho])
                out.extend(_KO_JUNGSEONG[jung])
                out.extend(_KO_JONGSEONG[jong])
            elif ch in _KO_JAMO_SINGLE:
                out.extend(_KO_JAMO_SINGLE[ch])
            else:
                return None
        return out if out else None

    # 2. Direct R2 Korean X-SAMPA token
    if t in R2_VOICED_MAPS["korean"]:
        return [t]

    # 3. Romanized Korean (case-insensitive, since KO VCV uses uppercase batchim like `N`, `M`, `NG`, `L`, `K`, `P`, `T`)
    tl = t.lower()
    if is_coda and tl in ("k", "g", "kk"):
        return ["k"]
    if is_coda and tl in ("t", "d", "s", "ss", "j", "ch"):
        return ["t"]
    if is_coda and tl in ("p", "b"):
        return ["p"]
    if is_coda and tl in ("l", "r"):
        return ["l"]
    if is_coda and tl == "ng":
        return ["N"]
    return _greedy_tokenize(tl, _KO_ROM_TOKENS)


def parse_utau_ko_alias(alias: str) -> Optional[Tuple[Optional[str], List[str], bool]]:
    a = alias.strip()
    if not a:
        return None
    if a.lower() in ("br", "breath", "br1", "br2", "br3", "숨", "息"):
        return (None, ["br"], True)

    if " " in a:
        parts = a.split()
        if len(parts) < 2 or len(parts) > 4:
            return None
        left = parts[0]
        is_init = left in ("-", "_", "R", "sil", "Sil")
        lead_ph: Optional[str] = None
        if not is_init:
            lp = _ko_token_to_r2(left, is_coda=False)
            if not lp:
                return None
            lead_ph = lp[-1]
        if len(parts) == 2 and parts[1] in ("-", "R", "_", "sil", "Sil"):
            return (lead_ph, ["sil"], is_init) if lead_ph is not None else None
        if len(parts) == 2 and parts[1].lower() in ("br", "breath", "숨"):
            return (lead_ph, ["br"], is_init)
        rest_phs: List[str] = []
        for idx, p in enumerate(parts[1:]):
            if p in ("-", "R", "_", "sil", "Sil"):
                continue
            is_coda_tok = (idx == len(parts) - 2) and (lead_ph in R2_KO_VOWELS or any(x in R2_KO_VOWELS for x in rest_phs)) and (p.lower() in ("k", "g", "t", "d", "p", "b", "l", "r", "m", "n", "ng"))
            rp = _ko_token_to_r2(p, is_coda=is_coda_tok)
            if not rp:
                return None
            rest_phs.extend(rp)
        if not rest_phs:
            return None
        return (lead_ph, rest_phs, is_init)

    is_init = a.startswith("-")
    core = a.lstrip("-_").rstrip("-")
    if not core:
        return None
    phs = _ko_token_to_r2(core, is_coda=False)
    if not phs:
        return None
    return (None, phs, is_init)


# =============================================================================
# 7. Bank-Level Auto-Detection Across All 6 Languages & Reclist Styles
# =============================================================================

_KANA_RE = re.compile(r"[\u3040-\u30FF]")
_HANGUL_RE = re.compile(r"[\uAC00-\uD7A3\u3131-\u318E]")
_HANZI_RE = re.compile(r"[\u4E00-\u9FFF]")

_CANTONESE_MARKERS = frozenset({
    "aa", "aai", "aau", "aam", "aan", "aang", "aap", "aat", "aak",
    "oe", "oeng", "oek", "eoi", "eon", "eot", "gw", "kw", "yut", "yun",
    "ap", "at", "ak", "ip", "it", "ik", "ot", "ok", "ut", "uk", "ep", "et", "ek",
    "im", "am", "em", "gwaa", "kwaa", "saak", "zing", "hoeng", "seot", "syut", "ngoi",
})

_MANDARIN_MARKERS = frozenset({
    "zh", "zhi", "cha", "chi", "sha", "shi", "ri", "zi", "ci", "si",
    "ang", "eng", "ong", "iang", "ing", "iong", "uang", "uan", "uen",
    "iao", "iou", "uai", "uei", "ve", "van", "vn", "er", "-i", "h-i",
    "bang", "pang", "mang", "fang", "dang", "tang", "nang", "lang",
    "gang", "kang", "hang", "zhang", "chang", "shang", "zang", "cang", "sang",
    "jia", "qia", "xia", "jiao", "qiao", "xiao", "jian", "qian", "xian",
    "zhua", "chua", "shua", "zhuang", "chuang", "shuang",
})

_SPANISH_MARKERS = frozenset({
    "nJ", "nho", "nha", "nhe", "nhi", "nhu", "nyo", "nya", "nye", "nyi", "nyu",
    "rr", "rra", "rre", "rri", "rro", "rru", "jj", "ll", "cx", "sx",
    "tra", "tre", "tri", "tro", "tru", "dra", "dre", "dri", "dro", "dru",
    "pra", "pre", "pri", "pro", "pru", "bra", "bre", "bri", "bro", "bru",
    "gra", "gre", "gri", "gro", "gru", "fra", "fre", "fri", "fro", "fru",
    "ks", "ñ",
})

_KOREAN_ROM_MARKERS = frozenset({
    "eo", "eu", "yeo", "weo", "eui", "yae", "wae",
    "kk", "tt", "pp", "jj", "ss",
    "eul", "eun", "eum", "eup", "eot", "eong",
    "geo", "neo", "deo", "reo", "meo", "beo", "seo", "jeo", "cheo", "keo", "teo", "peo", "heo",
    "geu", "neu", "deu", "reu", "meu", "beu", "seu", "jeu", "cheu", "keu", "teu", "peu", "heu",
})


def detect_utau_language_and_style(
    aliases: Sequence[str],
    requested_language: str = "auto",
) -> Tuple[str, str]:
    """
    Returns `(language, style)` where:
      - `language` in `("japanese", "english", "mandarin", "cantonese", "spanish", "korean")`
      - `style` is a sub-reclist hint (e.g., `"xsampa"`, `"arpasing"`, `"vccv"`, `"kana"`, `"romaji"`,
        `"pinyin"`, `"jyutping"`, `"nJokis"`, `"hangul"`, `"romanized"`).
    """
    req = (requested_language or "auto").strip().lower()
    sample = [a.strip() for a in aliases if a and a.strip()][:2500]

    if req in ("english", "en"):
        return ("english", detect_english_utau_style(sample))
    if req in ("japanese", "ja", "jp"):
        has_kana = any(_KANA_RE.search(a) for a in sample)
        return ("japanese", "kana" if has_kana else "romaji")
    if req in ("mandarin", "chinese", "zh", "zh-cn"):
        return ("mandarin", "pinyin")
    if req in ("cantonese", "yue", "zh-hk"):
        return ("cantonese", "jyutping")
    if req in ("spanish", "es"):
        return ("spanish", "vccv")
    if req in ("korean", "ko", "kr"):
        has_hangul = any(_HANGUL_RE.search(a) for a in sample)
        return ("korean", "hangul" if has_hangul else "romanized")

    if not sample:
        return ("japanese", "kana")

    n_tot = len(sample)
    kana_cnt = sum(1 for a in sample if _KANA_RE.search(a))
    hangul_cnt = sum(1 for a in sample if _HANGUL_RE.search(a))

    if hangul_cnt >= max(3, int(n_tot * 0.08)):
        return ("korean", "hangul")
    if kana_cnt >= max(3, int(n_tot * 0.08)):
        return ("japanese", "kana")

    # Tokenize Latin/symbolic aliases for language scoring
    en_score = 0
    zh_score = 0
    yue_score = 0
    es_score = 0
    ko_score = 0
    ja_rom_score = 0

    en_style_guess = detect_english_utau_style(sample)

    for a in sample:
        toks = a.split()
        low_toks = [re.sub(r"[1-6]$", "", t.lstrip("-_").rstrip("-")).lower() for t in toks if t not in ("-", "_", "R")]
        raw_toks = [t.lstrip("-_").rstrip("-") for t in toks if t not in ("-", "_", "R")]

        # English strong signals
        if any(m in a for m in ("{", "dZ", "tS", "aI", "aU", "eI", "oU", "OI", "i:", "u:", "a+", "s+", "d+", "t+", "n+")):
            en_score += 4
        elif any(t in _ARPA_VOWELS for t in low_toks) and any(t in _ARPA_CONSONANTS for t in low_toks):
            en_score += 3
        elif re.search(r"(?:^|[\s_-])[bcdfghjklmnprstvwyz]*[68901&Q]", a) or any(m in a for m in ("dd", "nkth", "dhd")):
            en_score += 3
        elif any(ch in a for ch in ("@", "3", "V", "S", "T", "D", "Z")):
            en_score += 2

        # Cantonese strong signals
        if any(t in _CANTONESE_MARKERS for t in low_toks):
            yue_score += 3
        if any(re.fullmatch(r"[a-z]*(?:aa|oe|eo|yu)[ptkmng]*", t) for t in low_toks):
            yue_score += 2

        # Mandarin strong signals
        if any(t in _MANDARIN_MARKERS for t in low_toks):
            zh_score += 3
        if any(t.startswith(("zh", "ch", "sh", "q", "x")) and len(t) >= 2 for t in low_toks):
            zh_score += 2

        # Spanish strong signals
        if any(t in _SPANISH_MARKERS for t in raw_toks) or any(t in _SPANISH_MARKERS for t in low_toks):
            es_score += 3
        if "ñ" in a.lower() or "nJ" in a:
            es_score += 5

        # Korean romanized strong signals
        if any(t in _KOREAN_ROM_MARKERS for t in low_toks):
            ko_score += 3
        if any(re.search(r"(?:eo|eu|yeo|weo|eui)", t) for t in low_toks):
            ko_score += 2

        # Japanese romaji signals
        if all(re.fullmatch(r"[aiueon]|(?:[kstnhmyrwgzdbp]|sh|ch|ts|ky|gy|sy|zy|ty|ny|hy|by|py|my|ry)[aiueo]", t) for t in low_toks) and low_toks:
            ja_rom_score += 1

    scores = {
        "english": en_score,
        "cantonese": yue_score,
        "mandarin": zh_score,
        "spanish": es_score,
        "korean": ko_score,
        "japanese": ja_rom_score,
    }
    best_lang = max(scores.items(), key=lambda kv: kv[1])[0]
    if scores[best_lang] == 0:
        return ("japanese", "romaji")
    if best_lang == "english":
        return ("english", en_style_guess)
    if best_lang == "mandarin":
        return ("mandarin", "pinyin")
    if best_lang == "cantonese":
        return ("cantonese", "jyutping")
    if best_lang == "spanish":
        return ("spanish", "vccv")
    if best_lang == "korean":
        return ("korean", "romanized")
    return ("japanese", "romaji")


def make_utau_alias_parser(
    language: str,
    style: str,
    jp_parser: Callable[[str], Optional[Tuple[Optional[str], List[str], bool]]],
) -> Callable[[str], Optional[Tuple[Optional[str], List[str], bool]]]:
    """Returns the alias parser function for `(language, style)`."""
    lang = (language or "japanese").lower()
    if lang == "english":
        return lambda a: parse_utau_en_alias(a, style=style)
    if lang == "mandarin":
        return parse_utau_zh_alias
    if lang == "cantonese":
        return parse_utau_yue_alias
    if lang == "spanish":
        return parse_utau_es_alias
    if lang == "korean":
        return parse_utau_ko_alias
    return jp_parser
