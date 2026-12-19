#!/usr/bin/env python3
"""Generate multi-register .svp guide projects and auto-slice rendered WAVs into
per-take Guide Pronounce clips for Silica Creator Recording Mode.

Zero external dependencies (Python 3 standard library only).

Examples:
  # 1. Generate a .svp project for Japanese across 3 pitch registers:
  python tools/generate_guide_audio.py generate \\
      --reclist reclists/japanese \\
      --pitches G3,D4,A4 \\
      --bpm 110 \\
      --out guide_build/japanese_guide.svp

  # 2. After rendering a track from the .svp to WAV, auto-slice into guide_audio/:
  python tools/generate_guide_audio.py slice \\
      --wav guide_build/japanese_D4.wav \\
      --manifest guide_build/japanese_guide_manifest.json \\
      --out-dir reclists/japanese/guide_audio
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import uuid
import wave
from pathlib import Path
from typing import Dict, List, Tuple

BLICKS_PER_BEAT = 705_600_000

NOTE_OFFSETS = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3,
    "E": 4, "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8,
    "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11,
}

ALL_REGISTERS = ["G3", "C4", "D4", "F4", "A4"]

LANG_SETTINGS = {
    "japanese": ("japanese", "romaji"),
    "english": ("english", "arpabet"),
    "mandarin": ("mandarin", "xsampa"),
    "cantonese": ("cantonese", "xsampa"),
    "spanish": ("spanish", "xsampa"),
    "korean": ("korean", "xsampa"),
    "french": ("french", "xsampa"),
    "german": ("german", "xsampa"),
    "portuguese": ("portuguese", "xsampa"),
}


def pitch_to_midi(name: str) -> int:
    m = re.match(r"^([A-Ga-g][#bB]?)(-?\d+)$", name.strip())
    if not m:
        raise ValueError(f"Invalid pitch name: {name!r} (expected e.g. D4, F#3, A4)")
    note = m.group(1).upper()
    octave = int(m.group(2))
    return (octave + 1) * 12 + NOTE_OFFSETS[note]


def load_reclist(reclist_dir: Path) -> Tuple[List[str], Dict[str, str]]:
    rec_file = reclist_dir / "reclist.txt"
    if not rec_file.is_file():
        raise FileNotFoundError(f"reclist.txt not found in {reclist_dir}")
    entries = [
        line.strip()
        for line in rec_file.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    phonemes: Dict[str, str] = {}
    ph_file = reclist_dir / "phonemes.tsv"
    if ph_file.is_file():
        for line in ph_file.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "\t" not in line:
                continue
            k, v = line.split("\t", 1)
            phonemes[k.strip()] = v.strip()
    return entries, phonemes


def split_take_tokens(take_name: str) -> List[str]:
    raw = [t for t in re.split(r"[_\-\s]+", take_name.strip()) if t]
    return raw if raw else [take_name.strip()]


def build_svp_project(
    reclist_dir: Path,
    language: str,
    pitches: List[str],
    bpm: float,
    beats_per_syllable: float,
    gap_beats: float,
    lead_in_beats: float,
) -> Tuple[dict, dict]:
    entries, phoneme_map = load_reclist(reclist_dir)
    lang_key = language.lower().strip()
    lang_code, phoneset = LANG_SETTINGS.get(lang_key, ("japanese", "romaji"))

    sec_per_beat = 60.0 / bpm
    syl_blicks = int(round(beats_per_syllable * BLICKS_PER_BEAT))
    gap_blicks = int(round(gap_beats * BLICKS_PER_BEAT))
    lead_blicks = int(round(lead_in_beats * BLICKS_PER_BEAT))

    # Build canonical note timing timeline once (shared across all pitch tracks)
    timeline: List[dict] = []
    cursor_blicks = lead_blicks
    for entry in entries:
        tokens = split_take_tokens(entry)
        ph_override = phoneme_map.get(entry, "")
        take_start_blicks = cursor_blicks
        note_specs = []
        for idx, tok in enumerate(tokens):
            note_specs.append({
                "onset": cursor_blicks,
                "duration": syl_blicks,
                "lyrics": tok,
                "phonemes": ph_override if (len(tokens) == 1 and ph_override) else "",
            })
            cursor_blicks += syl_blicks
        take_end_blicks = cursor_blicks
        timeline.append({
            "name": entry,
            "start_sec": round((take_start_blicks / BLICKS_PER_BEAT) * sec_per_beat, 6),
            "end_sec": round((take_end_blicks / BLICKS_PER_BEAT) * sec_per_beat, 6),
            "notes": note_specs,
        })
        cursor_blicks += gap_blicks

    tracks = []
    for t_idx, pitch_name in enumerate(pitches):
        midi = pitch_to_midi(pitch_name)
        notes = []
        for item in timeline:
            for ns in item["notes"]:
                notes.append({
                    "onset": ns["onset"],
                    "duration": ns["duration"],
                    "lyrics": ns["lyrics"],
                    "phonemes": ns["phonemes"],
                    "pitch": midi,
                    "detune": 0,
                    "attributes": {},
                })
        tracks.append({
            "name": f"{reclist_dir.name}_{pitch_name}",
            "dispColor": "ff90ee91",
            "dispOrder": t_idx,
            "renderEnabled": True,
            "mixer": {
                "gainDecibel": 0.0,
                "pan": 0.0,
                "mute": False,
                "solo": False,
                "display": True,
            },
            "mainGroup": {
                "name": "main",
                "uuid": str(uuid.uuid4()),
                "parameters": {
                    "pitchDelta": {"mode": "cubic", "points": []},
                    "vibratoEnv": {"mode": "cubic", "points": []},
                    "loudness": {"mode": "cubic", "points": []},
                    "tension": {"mode": "cubic", "points": []},
                    "breathiness": {"mode": "cubic", "points": []},
                    "voicing": {"mode": "cubic", "points": []},
                    "gender": {"mode": "cubic", "points": []},
                },
                "notes": notes,
            },
            "mainRef": {
                "groupID": "",
                "blickOffset": 0,
                "pitchOffset": 0,
                "isInstrumental": False,
                "database": {
                    "name": "",
                    "language": lang_code,
                    "phoneset": phoneset,
                    "languageOverride": lang_code,
                    "phonesetOverride": phoneset,
                },
                "dictionary": "",
                "voice": {
                    "vocalModeInherited": True,
                    "vocalModePreset": "",
                    "vocalModeParams": {},
                },
            },
            "groups": [],
        })
        tracks[-1]["mainRef"]["groupID"] = tracks[-1]["mainGroup"]["uuid"]

    svp = {
        "version": 115,
        "time": {
            "meter": [{"index": 0, "numerator": 4, "denominator": 4}],
            "tempo": [{"position": 0, "bpm": bpm}],
        },
        "library": [],
        "tracks": tracks,
        "renderConfig": {
            "destination": "./",
            "filename": f"{reclist_dir.name}_guide",
            "numChannels": 1,
            "aspirationFormat": "noAspiration",
            "bitDepth": 16,
            "sampleRate": 44100,
            "exportMixDown": False,
        },
    }

    manifest = {
        "reclist_dir": str(reclist_dir),
        "language": lang_code,
        "bpm": bpm,
        "pitches": pitches,
        "takes": [
            {
                "name": item["name"],
                "start_sec": item["start_sec"],
                "end_sec": item["end_sec"],
            }
            for item in timeline
        ],
    }
    return svp, manifest


def read_wav_mono_f32(wav_path: Path) -> Tuple[List[float], int]:
    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sw == 2:
        total = n_frames * ch
        vals = struct.unpack(f"<{total}h", raw)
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
                b0, b1, b2 = raw[off], raw[off + 1], raw[off + 2]
                v = b0 | (b1 << 8) | (b2 << 16)
                if v & 0x800000:
                    v -= 0x1000000
                acc += v * scale
            mono.append(acc / ch)
        return mono, sr
    raise ValueError(f"Unsupported WAV sample width: {sw * 8}-bit (export as 16-bit or 24-bit PCM)")


def write_wav_mono_i16(wav_path: Path, samples: List[float], sr: int) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = bytearray(len(samples) * 2)
    for i, s in enumerate(samples):
        clamped = max(-1.0, min(1.0, s))
        v = int(round(clamped * 32767.0))
        struct.pack_into("<h", pcm, i * 2, v)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)


def normalize_and_fade(samples: List[float], sr: int, target_rms_db: float = -16.0) -> List[float]:
    if not samples:
        return samples
    out = list(samples)
    rms = math.sqrt(sum(s * s for s in out) / len(out))
    peak = max(abs(s) for s in out)
    if rms > 1e-6 and peak > 1e-6:
        target_rms = 10.0 ** (target_rms_db / 20.0)
        gain = min(target_rms / rms, 0.89 / peak)
        out = [s * gain for s in out]

    fade_n = min(int(round(0.005 * sr)), len(out) // 4)
    for i in range(fade_n):
        g = i / max(1, fade_n)
        out[i] *= g
        out[len(out) - 1 - i] *= g
    return out


def cmd_generate(args: argparse.Namespace) -> None:
    reclist_dir = Path(args.reclist)
    language = args.language or reclist_dir.name
    pitches = ALL_REGISTERS if args.all_registers else [p.strip() for p in args.pitches.split(",") if p.strip()]
    if not pitches:
        raise ValueError("Specify at least one pitch via --pitches or --all-registers")

    svp, manifest = build_svp_project(
        reclist_dir=reclist_dir,
        language=language,
        pitches=pitches,
        bpm=args.bpm,
        beats_per_syllable=args.beats_per_syllable,
        gap_beats=args.gap_beats,
        lead_in_beats=args.lead_in_beats,
    )

    out_svp = Path(args.out)
    out_svp.parent.mkdir(parents=True, exist_ok=True)
    out_svp.write_text(json.dumps(svp, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest_path = out_svp.with_name(out_svp.stem + "_manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Generated {out_svp} ({len(manifest['takes'])} takes x {len(pitches)} pitch track(s): {', '.join(pitches)})")
    print(f"Manifest saved to {manifest_path}")


def cmd_slice(args: argparse.Namespace) -> None:
    wav_path = Path(args.wav)
    manifest_path = Path(args.manifest)
    out_dir = Path(args.out_dir)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples, sr = read_wav_mono_f32(wav_path)
    pad_n = int(round((args.pad_ms / 1000.0) * sr))

    written = 0
    for take in manifest["takes"]:
        name = take["name"]
        s0 = max(0, int(round(take["start_sec"] * sr)) - pad_n)
        s1 = min(len(samples), int(round(take["end_sec"] * sr)) + pad_n)
        if s1 <= s0:
            continue
        clip = normalize_and_fade(samples[s0:s1], sr, target_rms_db=args.target_rms_db)
        write_wav_mono_i16(out_dir / f"{name}.wav", clip, sr)
        written += 1

    print(f"Sliced {written} Guide Pronounce WAV clip(s) into {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate .svp reference pronunciation projects and slice rendered WAVs for Silica Creator."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="Generate a multi-register .svp project + slice manifest from a reclist")
    g.add_argument("--reclist", required=True, help="Path to reclist directory containing reclist.txt")
    g.add_argument("--language", default="", help="Language name (defaults to reclist folder name)")
    g.add_argument("--pitches", default="D4", help="Comma-separated pitch registers, e.g. G3,D4,A4")
    g.add_argument("--all-registers", action="store_true", help="Include all 5 default registers (G3,C4,D4,F4,A4)")
    g.add_argument("--bpm", type=float, default=110.0, help="Project tempo in BPM (default: 110)")
    g.add_argument("--beats-per-syllable", type=float, default=0.5, help="Beats per sung syllable (default: 0.5)")
    g.add_argument("--gap-beats", type=float, default=2.0, help="Rest beats between takes (default: 2.0)")
    g.add_argument("--lead-in-beats", type=float, default=4.0, help="Initial lead-in rest beats (default: 4.0)")
    g.add_argument("--out", required=True, help="Output .svp file path")
    g.set_defaults(func=cmd_generate)

    s = sub.add_parser("slice", help="Auto-slice a rendered guide WAV into per-take guide_audio/*.wav clips")
    s.add_argument("--wav", required=True, help="Rendered mono/stereo 16-bit or 24-bit PCM WAV file")
    s.add_argument("--manifest", required=True, help="Manifest JSON produced by the generate command")
    s.add_argument("--out-dir", required=True, help="Output directory for per-take WAV clips (e.g. guide_audio/)")
    s.add_argument("--pad-ms", type=float, default=45.0, help="Leading/trailing safety padding in ms (default: 45)")
    s.add_argument("--target-rms-db", type=float, default=-16.0, help="Target RMS normalization in dBFS (default: -16)")
    s.set_defaults(func=cmd_slice)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
