#!/usr/bin/env python3
"""Silica Creator Addon: Guide Audio Generator (.svp + WAV Auto-Slicer)

Generates v196/SV2-compatible .svp projects with every reclist take separated into
its own named Note Group and pre-configured with the best first-party voice database
for each language (or any user-specified singer), plus a built-in WAV auto-slicer
for Silica Creator's Guide Pronounce mode.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
import uuid
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BLICKS_PER_BEAT = 705_600_000

NOTE_OFFSETS = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3,
    "E": 4, "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8,
    "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11,
}

RECOMMENDATION_FILE = Path.home() / ".silica_pitch_recommendation.json"


def build_pitch_presets() -> Tuple[Dict[str, str], str]:
    """Builds non-restrictive pitch suggestions, prioritizing Silica Pitch Analyzer results."""
    presets: Dict[str, str] = {}
    default_key = "Custom (Enter Any Pitch)"
    if RECOMMENDATION_FILE.is_file():
        try:
            rec = json.loads(RECOMMENDATION_FILE.read_text(encoding="utf-8"))
            sel = rec.get("selected") or []
            if sel:
                k = f"Silica Recommended ({', '.join(sel)})"
                presets[k] = ", ".join(sel)
                default_key = k
            for n, lbl in [(1, "1-Pitch"), (2, "2-Pitch"), (3, "3-Pitch")]:
                arr = rec.get(f"recommended_{n}") or []
                if arr:
                    k = f"Analyzed {lbl} ({', '.join(arr)})"
                    presets.setdefault(k, ", ".join(arr))
        except Exception:
            pass
    presets["Custom (Enter Any Pitch)"] = ""
    presets["Suggested Single (D4)"] = "D4"
    presets["Suggested 3-Pitch (G3, D4, A4)"] = "G3, D4, A4"
    presets["Suggested 5-Pitch (G3, C4, D4, F4, A4)"] = "G3, C4, D4, F4, A4"
    if default_key == "Custom (Enter Any Pitch)":
        default_key = "Suggested 3-Pitch (G3, D4, A4)"
    return presets, default_key


# Language metadata: (svp_language, svp_phoneset, best_default_v205_singer, preset_singers)
LANGUAGE_PROFILES: Dict[str, Tuple[str, str, str, List[str]]] = {
    "Japanese": (
        "japanese", "romaji", "Saki 2",
        ["Saki 2", "Mai 2", "Ryo 2", "Yuma 2", "Ayame 2", "Eri 2", "Jin 2", "Shun", "Lina", "Nanami", "Kohki"],
    ),
    "English": (
        "english", "arpabet", "Natalie 2",
        ["Natalie 2", "Kevin 2", "Liam", "Felicia 2", "Ritchy 2", "Hayden 2", "Ninezero 2", "Amara", "Archie", "Etta", "Danny", "Marvin", "Rochelle"],
    ),
    "Mandarin": (
        "mandarin", "xsampa", "An Xiao 2",
        ["An Xiao 2", "Qing Su 2", "Feng Yi 2", "Mo Chen 2", "Weina 2", "Cong Zheng 2", "D-Lin 2", "Lin Lai 2", "Mo Xu", "Lang Chuan", "Yun Hua"],
    ),
    "Cantonese": (
        "cantonese", "xsampa", "Ling Wan 2",
        ["Ling Wan 2", "Wei Shu 2"],
    ),
    "Spanish": (
        "spanish", "xsampa", "Camila",
        ["Camila", "Thiago", "Natalie 2", "Kevin 2"],
    ),
    "Korean": (
        "korean", "xsampa", "Nea",
        ["Nea", "Toi", "Kaion", "Selvi"],
    ),
    "French": (
        "french", "xsampa", "Natalie 2",
        ["Natalie 2", "Rochelle", "Kevin 2", "Saki 2"],
    ),
    "German": (
        "german", "xsampa", "Natalie 2",
        ["Natalie 2", "Kevin 2", "Hayden 2", "Saki 2"],
    ),
    "Portuguese": (
        "portuguese", "xsampa", "Camila",
        ["Camila", "Thiago", "Natalie 2"],
    ),
}


def script_dir() -> Path:
    return Path(__file__).resolve().parent


def pitch_to_midi(name: str) -> int:
    m = re.match(r"^([A-Ga-g][#bB]?)(-?\d+)$", name.strip())
    if not m:
        raise ValueError(f"Invalid pitch '{name}' (expected e.g. D4, F#3, A4)")
    note = m.group(1).upper()
    octave = int(m.group(2))
    return (octave + 1) * 12 + NOTE_OFFSETS[note]


def load_reclist(language: str, custom_reclist_path: Optional[str]) -> Tuple[str, List[str], Dict[str, str]]:
    """Loads custom reclist (folder or reclist.txt) or falls back to bundled default reclist."""
    if custom_reclist_path and custom_reclist_path.strip():
        p = Path(custom_reclist_path.strip())
        if p.is_file():
            reclist_file = p
            base_dir = p.parent
            name = base_dir.name
        else:
            reclist_file = p / "reclist.txt"
            base_dir = p
            name = p.name
        if not reclist_file.is_file():
            raise FileNotFoundError(f"reclist.txt not found at {reclist_file}")
        entries = [
            l.strip()
            for l in reclist_file.read_text(encoding="utf-8-sig").splitlines()
            if l.strip() and not l.strip().startswith("#")
        ]
        ph_map: Dict[str, str] = {}
        ph_file = base_dir / "phonemes.tsv"
        if ph_file.is_file():
            for l in ph_file.read_text(encoding="utf-8-sig").splitlines():
                l = l.strip()
                if l and not l.startswith("#") and "\t" in l:
                    k, v = l.split("\t", 1)
                    ph_map[k.strip()] = v.strip()
        return name, entries, ph_map

    lang_key = language.lower().strip()
    bundled = script_dir() / "default_reclists.json"
    if bundled.is_file():
        all_rec = json.loads(bundled.read_text(encoding="utf-8"))
        if lang_key in all_rec:
            rec = all_rec[lang_key]
            return lang_key, list(rec["entries"]), dict(rec.get("phonemes", {}))

    for rel in [Path("reclists") / lang_key, script_dir().parent.parent / "reclists" / lang_key]:
        if (rel / "reclist.txt").is_file():
            return load_reclist(language, str(rel))

    raise FileNotFoundError(f"Default reclist for '{language}' not found.")


def split_take_tokens(take_name: str) -> List[str]:
    toks = [t for t in re.split(r"[_\-\s]+", take_name.strip()) if t]
    return toks if toks else [take_name.strip()]


def empty_sv2_parameters() -> dict:
    return {
        "pitchDelta": {"mode": "cubic", "points": []},
        "vibratoEnv": {"mode": "cubic", "points": []},
        "loudness": {"mode": "cubic", "points": []},
        "tension": {"mode": "cubic", "points": []},
        "breathiness": {"mode": "cubic", "points": []},
        "voicing": {"mode": "cubic", "points": []},
        "gender": {"mode": "cubic", "points": []},
        "toneShift": {"mode": "cubic", "points": []},
        "mouthOpening": {"mode": "cubic", "points": []},
    }


def make_database_block(singer: str, lang_code: str, phoneset: str) -> dict:
    return {
        "name": singer.strip(),
        "language": lang_code,
        "phoneset": phoneset,
        "languageOverride": lang_code,
        "phonesetOverride": phoneset,
        "backendType": "",
        "version": "",
    }


def make_group_ref(group_uuid: str, blick_offset: int, blick_end: int, db_block: dict) -> dict:
    return {
        "uuid": str(uuid.uuid4()),
        "groupID": group_uuid,
        "blickAbsoluteBegin": blick_offset,
        "blickAbsoluteEnd": blick_end,
        "blickOffset": blick_offset,
        "pitchOffset": 0,
        "mute": False,
        "isInstrumental": False,
        "database": dict(db_block),
        "dictionary": "",
        "voice": {
            "vocalModeInherited": True,
            "vocalModePreset": "",
            "vocalModeParams": {},
            "choirSeatingSeparation": 0.699999988079071,
        },
        "voicePresetName": "",
        "takes": {
            "activeTakeId": 0,
            "takes": [
                {
                    "id": 0,
                    "seedDuration": 0,
                    "seedPitch": 0,
                    "seedTimbre": 0,
                    "liked": False,
                }
            ],
        },
        "timestampLMR": 0,
        "timestampLRSR": 0,
    }


def make_sv2_mixer() -> dict:
    return {
        "gainDecibel": 0.0,
        "pan": 0.0,
        "mute": False,
        "solo": False,
        "display": True,
        "fxPresetName": "",
        "fxParams": {
            "room": {
                "enabled": False,
                "positionX": 0.0,
                "positionY": 0.0,
                "size": 15.0,
                "reflectionGain": 0.0,
            },
            "postRoomEq": {
                "enabled": False,
                "filters": [
                    {"freq": 117.69999694824219, "gain": 0.0, "q": 0.709999978542328},
                    {"freq": 692.7999877929688, "gain": 0.0, "q": 0.709999978542328},
                    {"freq": 4077.699951171875, "gain": 0.0, "q": 0.709999978542328},
                ],
                "lowShelf": {"freq": 25.0, "gain": 0.0},
            },
            "compressor": {
                "enabled": False,
                "attack": 0.0,
                "ratio": 4.0,
                "threshold": -10.0,
            },
            "reverb": {
                "enabled": False,
                "type": "clean",
                "preDelay": 0.050000000745058,
                "decay": 1.0,
                "dryWetRatio": 0.5,
            },
        },
    }


def generate_svp(
    language: str,
    pitches: List[str],
    singer: str,
    custom_reclist: Optional[str],
    bpm: float,
    out_svp: Path,
    beats_per_syllable: float = 0.5,
    gap_beats: float = 2.0,
    lead_in_beats: float = 4.0,
) -> Tuple[Path, Path, int, str]:
    lang_title = next(
        (k for k in LANGUAGE_PROFILES if k.lower() == language.lower().strip()),
        "Japanese",
    )
    lang_code, phoneset, default_singer, _ = LANGUAGE_PROFILES[lang_title]
    chosen_singer = singer.strip() if singer and singer.strip() else default_singer

    rec_name, entries, phoneme_map = load_reclist(lang_title, custom_reclist)
    sec_per_beat = 60.0 / bpm
    syl_blicks = int(round(beats_per_syllable * BLICKS_PER_BEAT))
    gap_blicks = int(round(gap_beats * BLICKS_PER_BEAT))
    lead_blicks = int(round(lead_in_beats * BLICKS_PER_BEAT))

    take_spans: List[dict] = []
    cursor = lead_blicks
    for entry in entries:
        tokens = split_take_tokens(entry)
        dur = len(tokens) * syl_blicks
        take_spans.append({
            "name": entry,
            "tokens": tokens,
            "phoneme": phoneme_map.get(entry, ""),
            "start_blicks": cursor,
            "end_blicks": cursor + dur,
            "start_sec": round((cursor / BLICKS_PER_BEAT) * sec_per_beat, 6),
            "end_sec": round(((cursor + dur) / BLICKS_PER_BEAT) * sec_per_beat, 6),
        })
        cursor += dur + gap_blicks

    db_block = make_database_block(chosen_singer, lang_code, phoneset)
    library_groups: List[dict] = []
    tracks: List[dict] = []
    track_colors = ["ff7db235", "ff4ea8de", "ff9b72cf", "ffe09f3e", "ffe06c75"]

    for t_idx, pitch_name in enumerate(pitches):
        midi = pitch_to_midi(pitch_name)
        main_uuid = str(uuid.uuid4())
        group_refs: List[dict] = []

        for span in take_spans:
            grp_uuid = str(uuid.uuid4())
            grp_notes = []
            local_onset = 0
            for tok in span["tokens"]:
                grp_notes.append({
                    "onset": local_onset,
                    "duration": syl_blicks,
                    "lyrics": tok,
                    "phonemes": span["phoneme"] if (len(span["tokens"]) == 1 and span["phoneme"]) else "",
                    "pitch": midi,
                    "detune": 0,
                    "attributes": {},
                    "musicalType": "singing",
                    "systemAttributes": {},
                })
                local_onset += syl_blicks

            grp_title = span["name"] if len(pitches) == 1 else f"{span['name']} [{pitch_name}]"
            library_groups.append({
                "name": grp_title,
                "uuid": grp_uuid,
                "parameters": empty_sv2_parameters(),
                "vocalModes": {},
                "pitchControls": [],
                "notes": grp_notes,
                "musicalScale": {"type": "Major", "root": "C"},
            })

            group_refs.append(
                make_group_ref(
                    grp_uuid,
                    span["start_blicks"],
                    span["end_blicks"],
                    db_block,
                )
            )

        main_ref = make_group_ref(main_uuid, 0, -1, db_block)
        tracks.append({
            "name": f"{rec_name}_{pitch_name}",
            "dispColor": track_colors[t_idx % len(track_colors)],
            "dispOrder": t_idx,
            "renderEnabled": True,
            "mixer": make_sv2_mixer(),
            "mainGroup": {
                "name": "main",
                "uuid": main_uuid,
                "parameters": empty_sv2_parameters(),
                "vocalModes": {},
                "pitchControls": [],
                "notes": [],
                "musicalScale": {"type": "Major", "root": "C"},
            },
            "mainRef": main_ref,
            "groups": group_refs,
        })

    svp = {
        "version": 196,
        "uuid": str(uuid.uuid4()),
        "time": {
            "meter": [{"index": 0, "numerator": 4, "denominator": 4}],
            "tempo": [{"position": 0, "bpm": float(bpm)}],
            "startTimeSeconds": 0.0,
        },
        "library": library_groups,
        "tracks": tracks,
        "renderConfig": {
            "destination": str(out_svp.parent.resolve()),
            "filename": out_svp.stem,
            "numChannels": 1,
            "aspirationFormat": "noAspiration",
            "bitDepth": 16,
            "sampleRate": 44100,
            "exportMixDown": len(pitches) == 1,
            "exportPitch": False,
            "bypassPan": False,
            "bypassGain": False,
            "bypassEffects": False,
        },
        "projectMixer": {
            "linkRoomSettings": True,
        },
    }

    out_svp.parent.mkdir(parents=True, exist_ok=True)
    out_svp.write_text(json.dumps(svp, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest_path = out_svp.with_name(out_svp.stem + "_manifest.json")
    manifest = {
        "language": lang_code,
        "singer": chosen_singer,
        "reclist": rec_name,
        "bpm": bpm,
        "pitches": pitches,
        "takes": [
            {
                "name": sp["name"],
                "start_sec": sp["start_sec"],
                "end_sec": sp["end_sec"],
            }
            for sp in take_spans
        ],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_svp, manifest_path, len(take_spans), chosen_singer


def read_wav_mono_f32(wav_path: Path) -> Tuple[List[float], int]:
    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sw == 2:
        vals = struct.unpack(f"<{n_frames * ch}h", raw)
        scale = 1.0 / 32768.0
        if ch == 1:
            return [v * scale for v in vals], sr
        return [
            sum(vals[i * ch + c] for c in range(ch)) * (scale / ch)
            for i in range(n_frames)
        ], sr
    if sw == 3:
        scale = 1.0 / 8388608.0
        mono: List[float] = []
        stride = 3 * ch
        for f in range(n_frames):
            acc = 0.0
            base = f * stride
            for c in range(ch):
                off = base + c * 3
                v = raw[off] | (raw[off + 1] << 8) | (raw[off + 2] << 16)
                if v & 0x800000:
                    v -= 0x1000000
                acc += v * scale
            mono.append(acc / ch)
        return mono, sr
    raise ValueError(f"Unsupported WAV bit depth ({sw * 8}-bit). Export as 16-bit or 24-bit PCM.")


def write_wav_mono_i16(wav_path: Path, samples: List[float], sr: int) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = bytearray(len(samples) * 2)
    for i, s in enumerate(samples):
        v = int(round(max(-1.0, min(1.0, s)) * 32767.0))
        struct.pack_into("<h", pcm, i * 2, v)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)


def slice_rendered_wav(
    wav_path: Path,
    manifest_path: Path,
    out_dir: Path,
    pad_ms: float = 45.0,
    target_rms_db: float = -16.0,
) -> int:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples, sr = read_wav_mono_f32(wav_path)
    pad_n = int(round((pad_ms / 1000.0) * sr))
    written = 0

    for take in manifest["takes"]:
        s0 = max(0, int(round(take["start_sec"] * sr)) - pad_n)
        s1 = min(len(samples), int(round(take["end_sec"] * sr)) + pad_n)
        if s1 <= s0:
            continue
        clip = list(samples[s0:s1])
        rms = math.sqrt(sum(x * x for x in clip) / len(clip))
        peak = max(abs(x) for x in clip)
        if rms > 1e-6 and peak > 1e-6:
            gain = min((10.0 ** (target_rms_db / 20.0)) / rms, 0.89 / peak)
            clip = [x * gain for x in clip]
        fade_n = min(int(round(0.005 * sr)), len(clip) // 4)
        for i in range(fade_n):
            g = i / max(1, fade_n)
            clip[i] *= g
            clip[len(clip) - 1 - i] *= g
        write_wav_mono_i16(out_dir / f"{take['name']}.wav", clip, sr)
        written += 1
    return written


def _apply_windows_polish(root) -> None:
    if os.name != "nt":
        return
    try:
        import ctypes
        # Hide background Python console window
        hwnd_con = ctypes.windll.kernel32.GetConsoleWindow()
        if hwnd_con:
            ctypes.windll.user32.ShowWindow(hwnd_con, 0)
        # Enable dark title bar on Windows 10/11
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        val = ctypes.c_int(1)
        for attr in (20, 19):
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, attr, ctypes.byref(val), ctypes.sizeof(val)
            )
    except Exception:
        pass


def launch_gui() -> None:
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    # Silica Creator native dark palette
    BG = "#191919"
    SURFACE = "#222222"
    INPUT_BG = "#151515"
    BORDER = "#333333"
    BTN_BG = "#2D2D2D"
    BTN_HOVER = "#3A3A3A"
    PRIMARY = "#2E623B"
    PRIMARY_HOVER = "#397848"
    MINT = "#90EE91"
    FG = "#ECECEC"
    MUTED = "#9A9A9A"

    root = tk.Tk()
    root.title("Silica Creator — Guide Audio Generator")
    root.configure(bg=BG)
    root.resizable(False, False)
    _apply_windows_polish(root)

    # Style combobox popdown listbox dark
    root.option_add("*TCombobox*Listbox.background", INPUT_BG)
    root.option_add("*TCombobox*Listbox.foreground", FG)
    root.option_add("*TCombobox*Listbox.selectBackground", PRIMARY)
    root.option_add("*TCombobox*Listbox.selectForeground", "#FFFFFF")
    root.option_add("*TCombobox*Listbox.font", ("Segoe UI", 10))

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(
        "Silica.TCombobox",
        fieldbackground=INPUT_BG,
        background=BTN_BG,
        foreground=FG,
        arrowcolor=MUTED,
        bordercolor=BORDER,
        lightcolor=BORDER,
        darkcolor=BORDER,
        padding=(8, 5),
        font=("Segoe UI", 10),
    )
    style.map(
        "Silica.TCombobox",
        fieldbackground=[("readonly", INPUT_BG), ("focus", "#1B1B1B"), ("!disabled", INPUT_BG)],
        foreground=[("readonly", FG), ("!disabled", FG)],
        selectbackground=[("readonly", INPUT_BG)],
        selectforeground=[("readonly", FG)],
        background=[("active", BTN_HOVER), ("pressed", BTN_HOVER)],
        arrowcolor=[("active", MINT)],
    )

    def make_entry(parent, var, width=None):
        wrap = tk.Frame(parent, bg=BORDER, padx=1, pady=1)
        e = tk.Entry(
            wrap,
            textvariable=var,
            bg=INPUT_BG,
            fg=FG,
            insertbackground=MINT,
            selectbackground=PRIMARY,
            selectforeground="#FFFFFF",
            relief="flat",
            font=("Segoe UI", 10),
            width=width or 28,
        )
        e.pack(fill="both", expand=True, ipady=4, ipadx=6)
        e.bind("<FocusIn>", lambda _: wrap.config(bg=PRIMARY))
        e.bind("<FocusOut>", lambda _: wrap.config(bg=BORDER))
        return wrap

    def make_btn(parent, text, cmd, primary=False, padx=12, pady=6):
        bg = PRIMARY if primary else BTN_BG
        hov = PRIMARY_HOVER if primary else BTN_HOVER
        fg = "#F2FFF2" if primary else FG
        fnt = ("Segoe UI", 10, "bold") if primary else ("Segoe UI", 9)
        b = tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=bg,
            fg=fg,
            activebackground=hov,
            activeforeground=fg,
            relief="flat",
            bd=0,
            cursor="hand2",
            font=fnt,
            padx=padx,
            pady=pady,
        )
        b.bind("<Enter>", lambda _: b.config(bg=hov))
        b.bind("<Leave>", lambda _: b.config(bg=bg))
        return b

    # Outer layout
    outer = tk.Frame(root, bg=BG, padx=18, pady=16)
    outer.pack(fill="both", expand=True)

    # Header
    tk.Label(
        outer, text="Guide Audio Generator", bg=BG, fg=FG, font=("Segoe UI", 14, "bold")
    ).pack(anchor="w")
    tk.Label(
        outer,
        text="Create grouped .svp pronunciation guides or auto-slice rendered WAVs for Recording Mode.",
        bg=BG, fg=MUTED, font=("Segoe UI", 9),
    ).pack(anchor="w", pady=(2, 12))

    # Segmented tab bar (matches Silica Recording Settings pills)
    tab_bar = tk.Frame(outer, bg=INPUT_BG, padx=4, pady=4, highlightbackground=BORDER, highlightthickness=1)
    tab_bar.pack(fill="x", pady=(0, 12))

    content_border = tk.Frame(outer, bg=BORDER, padx=1, pady=1)
    content_border.pack(fill="both", expand=True)
    content = tk.Frame(content_border, bg=SURFACE, padx=18, pady=16)
    content.pack(fill="both", expand=True)

    tab_gen = tk.Frame(content, bg=SURFACE)
    tab_slice = tk.Frame(content, bg=SURFACE)

    active_tab = {"idx": 0}
    tab_btns: List[tk.Button] = []

    def switch_tab(idx: int):
        active_tab["idx"] = idx
        tab_gen.pack_forget()
        tab_slice.pack_forget()
        (tab_gen if idx == 0 else tab_slice).pack(fill="both", expand=True)
        for i, b in enumerate(tab_btns):
            if i == idx:
                b.config(bg=PRIMARY, fg=MINT, font=("Segoe UI", 9, "bold"))
            else:
                b.config(bg=INPUT_BG, fg=MUTED, font=("Segoe UI", 9))

    for i, title in enumerate(["1. Generate .svp Project", "2. Slice Rendered WAV"]):
        tb = tk.Button(
            tab_bar,
            text=title,
            command=lambda x=i: switch_tab(x),
            relief="flat",
            bd=0,
            cursor="hand2",
            pady=6,
        )
        tb.pack(side="left", fill="x", expand=True, padx=2)
        tab_btns.append(tb)

    # Shared state
    pitch_presets, default_preset_key = build_pitch_presets()
    lang_var = tk.StringVar(value="Japanese")
    preset_var = tk.StringVar(value=default_preset_key)
    pitches_var = tk.StringVar(value=pitch_presets.get(default_preset_key, "D4") or "D4")
    singer_var = tk.StringVar(value="")
    reclist_var = tk.StringVar(value="")
    bpm_var = tk.StringVar(value="110")
    out_svp_var = tk.StringVar(value=str(Path.home() / "Downloads" / "japanese_guide.svp"))
    status_var = tk.StringVar(value="Leave Voice Base or Reclist empty to use the recommended defaults.")

    wav_var = tk.StringVar(value="")
    manifest_var = tk.StringVar(value="")
    slice_out_var = tk.StringVar(value=str(Path.home() / "Downloads" / "guide_audio"))

    def lbl(parent, text, row):
        tk.Label(parent, text=text, bg=SURFACE, fg="#D8D8D8", font=("Segoe UI", 9)).grid(
            row=row, column=0, sticky="w", pady=7, padx=(0, 12)
        )

    # --- TAB 1: GENERATE .SVP ---
    lbl(tab_gen, "Language", 0)
    lang_cb = ttk.Combobox(
        tab_gen, textvariable=lang_var, values=list(LANGUAGE_PROFILES.keys()),
        state="readonly", style="Silica.TCombobox",
    )
    lang_cb.grid(row=0, column=1, sticky="ew", pady=6)

    lbl(tab_gen, "Suggested Pitches", 1)
    preset_cb = ttk.Combobox(
        tab_gen, textvariable=preset_var, values=list(pitch_presets.keys()),
        state="readonly", style="Silica.TCombobox",
    )
    preset_cb.grid(row=1, column=1, sticky="ew", pady=6)

    def reload_recommendations():
        nonlocal pitch_presets
        pitch_presets, def_k = build_pitch_presets()
        preset_cb["values"] = list(pitch_presets.keys())
        preset_var.set(def_k)
        if pitch_presets.get(def_k):
            pitches_var.set(pitch_presets[def_k])
        status_var.set("Reloaded pitch recommendations.")

    make_btn(tab_gen, "↻", reload_recommendations, padx=10, pady=5).grid(row=1, column=2, padx=(8, 0), sticky="ew")

    lbl(tab_gen, "Pitch Register(s)", 2)
    make_entry(tab_gen, pitches_var).grid(row=2, column=1, sticky="ew", pady=6)
    tk.Label(tab_gen, text="Any (e.g. E2, D4)", bg=SURFACE, fg=MUTED, font=("Segoe UI", 9)).grid(
        row=2, column=2, sticky="w", padx=(8, 0)
    )

    lbl(tab_gen, "Voice Base", 3)
    singer_cb = ttk.Combobox(
        tab_gen, textvariable=singer_var, values=LANGUAGE_PROFILES["Japanese"][3],
        style="Silica.TCombobox",
    )
    singer_cb.grid(row=3, column=1, sticky="ew", pady=6)
    singer_hint = tk.Label(tab_gen, text="Auto: Saki 2", bg=SURFACE, fg=MINT, font=("Segoe UI", 9))
    singer_hint.grid(row=3, column=2, sticky="w", padx=(8, 0))

    lbl(tab_gen, "Reclist Folder", 4)
    make_entry(tab_gen, reclist_var).grid(row=4, column=1, sticky="ew", pady=6)

    def browse_reclist():
        d = filedialog.askdirectory(title="Select Reclist Folder (contains reclist.txt)")
        if d:
            reclist_var.set(d)

    make_btn(tab_gen, "Browse...", browse_reclist, padx=10, pady=5).grid(row=4, column=2, padx=(8, 0), sticky="ew")

    lbl(tab_gen, "Tempo (BPM)", 5)
    make_entry(tab_gen, bpm_var, width=10).grid(row=5, column=1, sticky="w", pady=6)

    lbl(tab_gen, "Output .svp", 6)
    make_entry(tab_gen, out_svp_var).grid(row=6, column=1, sticky="ew", pady=6)

    def browse_out_svp():
        f = filedialog.asksaveasfilename(
            title="Save .svp Guide Project",
            defaultextension=".svp",
            filetypes=[("SVP Project", "*.svp")],
            initialfile=f"{lang_var.get().lower()}_guide.svp",
        )
        if f:
            out_svp_var.set(f)

    make_btn(tab_gen, "Save As...", browse_out_svp, padx=10, pady=5).grid(row=6, column=2, padx=(8, 0), sticky="ew")

    tab_gen.columnconfigure(1, weight=1, minsize=290)

    def on_lang_change(_evt=None):
        l = lang_var.get()
        _, _, def_s, presets = LANGUAGE_PROFILES[l]
        singer_cb["values"] = presets
        singer_hint.config(text=f"Auto: {def_s}")
        cur_out = Path(out_svp_var.get())
        out_svp_var.set(str(cur_out.parent / f"{l.lower()}_guide.svp"))

    def on_preset_change(_evt=None):
        val = pitch_presets.get(preset_var.get(), "")
        if val:
            pitches_var.set(val)

    lang_cb.bind("<<ComboboxSelected>>", on_lang_change)
    preset_cb.bind("<<ComboboxSelected>>", on_preset_change)

    def do_generate():
        try:
            pitches = [p.strip() for p in pitches_var.get().split(",") if p.strip()]
            if not pitches:
                raise ValueError("Enter at least one pitch register (e.g. D4 or G3, D4, A4).")
            bpm = float(bpm_var.get().strip())
            out_p = Path(out_svp_var.get().strip())
            svp_p, man_p, n_takes, used_singer = generate_svp(
                language=lang_var.get(),
                pitches=pitches,
                singer=singer_var.get(),
                custom_reclist=reclist_var.get().strip() or None,
                bpm=bpm,
                out_svp=out_p,
            )
            manifest_var.set(str(man_p))
            slice_out_var.set(str(svp_p.parent / f"guide_audio_{lang_var.get().lower()}"))
            status_var.set(f"Saved {svp_p.name} ({n_takes} groups x {len(pitches)} track(s), {used_singer})")
            messagebox.showinfo(
                "Guide .svp Created",
                f"Saved:\n{svp_p}\n\n"
                f"Language: {lang_var.get()}\n"
                f"Voice Base: {used_singer}\n"
                f"Pitch Tracks: {', '.join(pitches)}\n"
                f"Separate Take Groups: {n_takes}\n\n"
                f"Open the .svp, click Render, then slice the WAV in Tab 2.",
            )
        except Exception as e:
            messagebox.showerror("Error", str(e))

    make_btn(tab_gen, "Generate .svp Guide Project", do_generate, primary=True, pady=9).grid(
        row=7, column=0, columnspan=3, sticky="ew", pady=(16, 8)
    )
    tk.Label(
        tab_gen, textvariable=status_var, bg=SURFACE, fg=MUTED, font=("Segoe UI", 9),
        wraplength=500, justify="left",
    ).grid(row=8, column=0, columnspan=3, sticky="w", pady=(2, 0))

    # --- TAB 2: SLICE RENDERED WAV ---
    lbl(tab_slice, "Rendered WAV", 0)
    make_entry(tab_slice, wav_var).grid(row=0, column=1, sticky="ew", pady=8)
    make_btn(
        tab_slice, "Browse...",
        lambda: wav_var.set(filedialog.askopenfilename(filetypes=[("WAV Audio", "*.wav")]) or wav_var.get()),
        padx=10, pady=5,
    ).grid(row=0, column=2, padx=(8, 0), sticky="ew")

    lbl(tab_slice, "Manifest JSON", 1)
    make_entry(tab_slice, manifest_var).grid(row=1, column=1, sticky="ew", pady=8)
    make_btn(
        tab_slice, "Browse...",
        lambda: manifest_var.set(filedialog.askopenfilename(filetypes=[("Manifest JSON", "*.json")]) or manifest_var.get()),
        padx=10, pady=5,
    ).grid(row=1, column=2, padx=(8, 0), sticky="ew")

    lbl(tab_slice, "Output Folder", 2)
    make_entry(tab_slice, slice_out_var).grid(row=2, column=1, sticky="ew", pady=8)
    make_btn(
        tab_slice, "Browse...",
        lambda: slice_out_var.set(filedialog.askdirectory() or slice_out_var.get()),
        padx=10, pady=5,
    ).grid(row=2, column=2, padx=(8, 0), sticky="ew")

    tab_slice.columnconfigure(1, weight=1, minsize=290)

    def do_slice():
        try:
            n = slice_rendered_wav(
                Path(wav_var.get().strip()),
                Path(manifest_var.get().strip()),
                Path(slice_out_var.get().strip()),
            )
            messagebox.showinfo(
                "Slicing Complete",
                f"Sliced {n} normalized Guide Pronounce WAV clips into:\n{slice_out_var.get()}\n\n"
                f"Load this folder in Recording Mode -> Settings -> Guide Pronounce.",
            )
        except Exception as e:
            messagebox.showerror("Slice Error", str(e))

    make_btn(tab_slice, "Slice into Guide Pronounce Clips", do_slice, primary=True, pady=9).grid(
        row=3, column=0, columnspan=3, sticky="ew", pady=(18, 8)
    )
    tk.Label(
        tab_slice,
        text="Each take is cut using exact manifest timestamps, faded (5 ms), and RMS-normalized to -16 dBFS.",
        bg=SURFACE, fg=MUTED, font=("Segoe UI", 9), wraplength=500, justify="left",
    ).grid(row=4, column=0, columnspan=3, sticky="w", pady=(2, 0))

    switch_tab(0)
    root.update_idletasks()
    w = max(590, root.winfo_reqwidth())
    h = root.winfo_reqheight()
    root.geometry(f"{w}x{h}")
    _apply_windows_polish(root)
    root.mainloop()


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] == "gui":
        launch_gui()
        return

    parser = argparse.ArgumentParser(description="Silica Creator Guide Audio Generator Addon")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gui", help="Launch graphical interface")

    g = sub.add_parser("generate", help="Generate grouped SV2 .svp guide project")
    g.add_argument("--language", default="Japanese")
    g.add_argument("--pitches", default="G3,D4,A4")
    g.add_argument("--singer", default="")
    g.add_argument("--reclist", default="")
    g.add_argument("--bpm", type=float, default=110.0)
    g.add_argument("--out", required=True)

    s = sub.add_parser("slice", help="Slice rendered WAV into per-take Guide Pronounce clips")
    s.add_argument("--wav", required=True)
    s.add_argument("--manifest", required=True)
    s.add_argument("--out-dir", required=True)

    args = parser.parse_args()
    if args.cmd == "gui":
        launch_gui()
    elif args.cmd == "generate":
        pitches = [p.strip() for p in args.pitches.split(",") if p.strip()]
        svp_p, man_p, n, used_singer = generate_svp(
            language=args.language,
            pitches=pitches,
            singer=args.singer,
            custom_reclist=args.reclist or None,
            bpm=args.bpm,
            out_svp=Path(args.out),
        )
        print(f"Generated {svp_p} ({n} groups x {len(pitches)} tracks, singer={used_singer})")
        print(f"Manifest: {man_p}")
    elif args.cmd == "slice":
        n = slice_rendered_wav(Path(args.wav), Path(args.manifest), Path(args.out_dir))
        print(f"Sliced {n} clips into {args.out_dir}")


if __name__ == "__main__":
    main()
