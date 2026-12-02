#!/usr/bin/env python3
"""
Silica .SVP Preview & Hybrid Renderer Addon v1.0.0
- Parses real Synthesizer V (.svp) JSON files (tracks, tempo map, notes, lyrics, phonemes, pitch).
- Hybrid render backend:
    1) Local R2 engine binary (if configured via config.json `r2_engine_path` or --engine)
    2) Built-in lightweight concatenative previewer (zero external deps, pitch-shifts real
       project WAV phoneme segments or synthesizes clean formant-filtered preview tones).
- Audio QA analyzer (RMS/Peak dBFS, clipping, active speech %, spectral jump detection).
- Lightweight SynthV-style Tkinter piano-roll UI (`ui` subcommand).
"""

import argparse
import array
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import wave

BLICKS_PER_QUARTER = 705_600_000.0
SR = 44100


def load_config():
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"r2_engine_path": "", "default_svp": "", "sample_rate": SR}


def parse_svp(svp_path):
    with open(svp_path, "rb") as f:
        raw = f.read()
    # SynthV .svp files occasionally end with trailing NUL bytes
    raw = raw.rstrip(b"\x00").lstrip(b"\xef\xbb\xbf")
    data = json.loads(raw.decode("utf-8", errors="replace"))

    time_obj = data.get("time", {})
    tempos = sorted(time_obj.get("tempo", [{"position": 0, "bpm": 120.0}]), key=lambda x: x.get("position", 0))
    meters = time_obj.get("meter", [{"index": 0, "numerator": 4, "denominator": 4}])
    beats_per_bar = meters[0].get("numerator", 4) if meters else 4

    def blick_to_sec(b):
        sec = 0.0
        prev_b = 0.0
        prev_bpm = tempos[0].get("bpm", 120.0) if tempos else 120.0
        for t in tempos:
            tb = float(t.get("position", 0))
            if tb >= b:
                break
            sec += ((tb - prev_b) / BLICKS_PER_QUARTER) * (60.0 / max(1.0, prev_bpm))
            prev_b = tb
            prev_bpm = float(t.get("bpm", 120.0))
        sec += ((b - prev_b) / BLICKS_PER_QUARTER) * (60.0 / max(1.0, prev_bpm))
        return sec

    # Library groups by uuid
    lib_groups = {}
    for g in data.get("library", []):
        if isinstance(g, dict) and g.get("uuid"):
            lib_groups[g["uuid"]] = g

    tracks_out = []
    for idx, tr in enumerate(data.get("tracks", [])):
        tname = tr.get("name") or f"Track {idx + 1}"
        notes = []

        def collect_group(grp, offset_blicks=0, pitch_offset=0):
            if not isinstance(grp, dict):
                return
            for n in grp.get("notes", []):
                onset = float(n.get("onset", 0)) + offset_blicks
                dur = float(n.get("duration", 0))
                if dur <= 0:
                    continue
                pitch = int(n.get("pitch", 60)) + int(pitch_offset)
                lyric = str(n.get("lyrics", "a") or "a").strip()
                phonemes = str(n.get("phonemes", "") or "").strip()
                t0 = blick_to_sec(onset)
                t1 = blick_to_sec(onset + dur)
                bar_num = int((onset / BLICKS_PER_QUARTER) / max(1, beats_per_bar)) + 1
                notes.append({
                    "onset_blicks": onset,
                    "duration_blicks": dur,
                    "start_sec": round(t0, 4),
                    "end_sec": round(t1, 4),
                    "dur_sec": round(max(0.01, t1 - t0), 4),
                    "pitch": pitch,
                    "lyric": lyric,
                    "phonemes": phonemes,
                    "bar": bar_num,
                })

        if "mainGroup" in tr:
            collect_group(tr["mainGroup"], 0, 0)
        for ref in tr.get("groups", []):
            gid = ref.get("groupID")
            if gid and gid in lib_groups:
                collect_group(lib_groups[gid], float(ref.get("blickOffset", 0)), int(ref.get("pitchOffset", 0)))

        notes.sort(key=lambda x: x["start_sec"])
        tracks_out.append({
            "index": idx,
            "name": tname,
            "note_count": len(notes),
            "notes": notes,
        })

    return {
        "svp_path": svp_path,
        "version": data.get("version", 0),
        "bpm": tempos[0].get("bpm", 120.0) if tempos else 120.0,
        "beats_per_bar": beats_per_bar,
        "tracks": tracks_out,
    }


def midi_to_hz(midi_note):
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def read_wav_mono_float(wav_path):
    with wave.open(wav_path, "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw == 2:
        arr = array.array("h")
        arr.frombytes(raw)
        scale = 1.0 / 32768.0
    elif sw == 4:
        arr = array.array("i")
        arr.frombytes(raw)
        scale = 1.0 / 2147483648.0
    else:
        return [], sr
    if ch == 1:
        samples = [x * scale for x in arr]
    else:
        samples = [arr[i] * scale for i in range(0, len(arr), ch)]
    return samples, sr


def write_wav_mono_16(wav_path, samples, sr=SR):
    os.makedirs(os.path.dirname(os.path.abspath(wav_path)), exist_ok=True)
    peak = max((abs(x) for x in samples), default=1.0)
    gain = 0.89 / peak if peak > 0.95 else 1.0
    pcm = array.array("h", (max(-32767, min(32767, int(x * gain * 32767.0))) for x in samples))
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def load_project_vowel_bank(project_dir):
    """Collect a small cache of real vowel segments from a Silica project folder for fast preview."""
    bank = {}
    if not project_dir or not os.path.isdir(project_dir):
        return bank
    vowels = {"a", "i", "u", "e", "o"}
    wav_root = os.path.join(project_dir, "wav")
    scan_root = wav_root if os.path.isdir(wav_root) else project_dir
    for root, _, files in os.walk(scan_root):
        for fn in sorted(files):
            if not fn.lower().endswith(".wav"):
                continue
            stem = os.path.splitext(fn)[0]
            wav_p = os.path.join(root, fn)
            lab_p = os.path.join(root, stem + ".lab")
            json_p = os.path.join(root, stem + ".json")
            segs = []
            if os.path.isfile(lab_p):
                try:
                    with open(lab_p, "r", encoding="utf-8", errors="replace") as f:
                        for ln in f:
                            parts = ln.strip().split()
                            if len(parts) >= 3:
                                t0, t1, ph = float(parts[0]), float(parts[1]), parts[2]
                                if t1 > 1000.0:
                                    t0 *= 1e-7
                                    t1 *= 1e-7
                                segs.append((t0, t1, ph))
                except Exception:
                    pass
            elif os.path.isfile(json_p):
                try:
                    with open(json_p, "r", encoding="utf-8", errors="replace") as f:
                        jd = json.load(f)
                    phs = jd.get("phonemes", [])
                    bds = jd.get("boundaries", [])
                    if len(bds) == len(phs) + 1:
                        for i, ph in enumerate(phs):
                            segs.append((float(bds[i]), float(bds[i + 1]), str(ph)))
                except Exception:
                    pass
            for t0, t1, ph in segs:
                if ph in vowels and ph not in bank and (t1 - t0) >= 0.08:
                    samples, sr = read_wav_mono_float(wav_p)
                    if samples and sr > 0:
                        i0 = max(0, int(t0 * sr))
                        i1 = min(len(samples), int(t1 * sr))
                        seg = samples[i0:i1]
                        if len(seg) >= int(0.05 * sr):
                            bank[ph] = (seg, sr)
            if len(bank) >= len(vowels):
                return bank
    return bank


def lyric_to_vowel(lyric):
    s = lyric.lower()
    for ch in ("a", "i", "u", "e", "o"):
        if ch in s:
            return ch
    kana_map = {
        "あ": "a", "か": "a", "さ": "a", "た": "a", "な": "a", "は": "a", "ま": "a", "や": "a", "ら": "a", "わ": "a",
        "い": "i", "き": "i", "し": "i", "ち": "i", "に": "i", "ひ": "i", "み": "i", "り": "i",
        "う": "u", "く": "u", "す": "u", "つ": "u", "ぬ": "u", "ふ": "u", "む": "u", "ゆ": "u", "る": "u",
        "え": "e", "け": "e", "せ": "e", "て": "e", "ね": "e", "へ": "e", "め": "e", "れ": "e",
        "お": "o", "こ": "o", "そ": "o", "と": "o", "の": "o", "ほ": "o", "も": "o", "よ": "o", "ろ": "o", "を": "o",
    }
    for ch in lyric:
        if ch in kana_map:
            return kana_map[ch]
    return "a"


_ARPABET_VOWEL = {
    "aa": "a", "ae": "a", "ah": "a", "ao": "o", "aw": "o", "ay": "a",
    "eh": "e", "er": "e", "ey": "e", "ih": "i", "iy": "i",
    "ow": "o", "oy": "o", "uh": "u", "uw": "u",
}
_STOP_CONSONANTS = {"p", "t", "k", "ch", "tr"}
_FRICATIVE_CONSONANTS = {"f", "th", "s", "sh", "hh"}
_VOICED_OBSTRUENTS = {"b", "d", "g", "v", "z", "dh", "jh"}
_BREATH_TOKENS = {"br"}


def _clean_phoneme(tok):
    t = str(tok).strip().lower()
    while t[:1] in (".", "-"):
        t = t[1:]
    while t and t[-1].isdigit():
        t = t[:-1]
    return t


def _is_vowel_token(t):
    return t in _ARPABET_VOWEL or t in ("a", "i", "u", "e", "o")


def _phoneme_to_vowel(t):
    if t in _ARPABET_VOWEL:
        return _ARPABET_VOWEL[t]
    if t in ("a", "i", "u", "e", "o"):
        return t
    return lyric_to_vowel(t)


def _split_note_tokens(n):
    raw = str(n.get("phonemes") or "").strip()
    tokens = [_clean_phoneme(t) for t in raw.split()] if raw else []
    tokens = [t for t in tokens if t and t != "sil"]
    if tokens:
        return tokens
    lyrics = str(n.get("lyric") or "").strip().lower()
    if lyrics.strip(".-") == "br":
        return ["br"]
    vowel_idx = next((i for i, ch in enumerate(lyrics) if ch in "aiueo"), -1)
    if vowel_idx >= 0:
        onset = "".join(ch for ch in lyrics[:vowel_idx] if ch.isalpha())
        return ([onset] if onset else []) + [lyrics[vowel_idx]]
    return []


def _lcg_noise(seed, n):
    out = [0.0] * n
    state = (int(seed) * 2654435761 + 1013904223) & 0xFFFFFFFF
    for i in range(n):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = (state / 2147483648.0) - 1.0
    return out


def _shaped_noise(seed, n, sr, lo_hz, hi_hz, amp, attack=0.008, release=0.012, stop=False):
    if n <= 0:
        return []
    raw = _lcg_noise(seed, n)
    hp_a = math.exp(-2.0 * math.pi * lo_hz / sr)
    lp_a = 1.0 - math.exp(-2.0 * math.pi * hi_hz / sr)
    y = [0.0] * n
    hp_prev = 0.0
    hp_x_prev = 0.0
    lp_prev = 0.0
    for i, x in enumerate(raw):
        hp = hp_a * (hp_prev + x - hp_x_prev)
        hp_prev, hp_x_prev = hp, x
        lp_prev += lp_a * (hp - lp_prev)
        y[i] = lp_prev
    if stop:
        decay = math.exp(-1.0 / max(0.001, 0.004 * sr))
        env = [amp * (decay ** i) for i in range(n)]
    else:
        atk = max(1, min(n, int(attack * sr)))
        rel = max(1, min(n, int(release * sr)))
        env = []
        for i in range(n):
            if i < atk:
                e = i / float(atk)
            elif i > n - rel:
                e = max(0.0, (n - i) / float(rel))
            else:
                e = 1.0
            env.append(amp * e * e)
    return [v * e for v, e in zip(y, env)]


def _add_segment(buf, i0, seg, total_samples):
    for k, v in enumerate(seg):
        idx = i0 + k
        if 0 <= idx < total_samples:
            buf[idx] += v


def _render_consonant(buf, i0, dur_samples, sr, token, seed, total_samples, coda=False):
    if dur_samples <= 1:
        return
    if token in _STOP_CONSONANTS:
        closure = 0 if coda else max(1, int(dur_samples * 0.55))
        burst_len = max(3, min(dur_samples - closure, int(0.012 * sr)))
        if token == "p":
            lo_hz, hi_hz = 500.0, 4200.0
        elif token in ("t", "tr"):
            lo_hz, hi_hz = 1800.0, 8000.0
        else:
            lo_hz, hi_hz = 1200.0, 6500.0
        seg = _shaped_noise(seed, burst_len, sr, lo_hz, hi_hz, 0.32, stop=True)
        _add_segment(buf, i0 + closure, seg, total_samples)
    elif token in _FRICATIVE_CONSONANTS:
        if token == "hh":
            lo_hz, hi_hz, amp = 400.0, 3200.0, 0.10
        elif token in ("f", "th"):
            lo_hz, hi_hz, amp = 800.0, 5000.0, 0.13
        else:
            lo_hz, hi_hz, amp = 2200.0, 6800.0, 0.13
        if coda:
            amp *= 0.75
        seg = _shaped_noise(seed, dur_samples, sr, lo_hz, hi_hz, amp, attack=0.010, release=0.015)
        _add_segment(buf, i0, seg, total_samples)
    elif token in _VOICED_OBSTRUENTS:
        seg = _shaped_noise(seed, max(3, int(0.014 * sr)), sr, 250.0, 3000.0, 0.07, stop=True)
        _add_segment(buf, i0, seg, total_samples)


def _render_breath(buf, i0, dur_samples, sr, seed, total_samples):
    seg = _shaped_noise(seed, dur_samples, sr, 350.0, 5200.0, 0.16, attack=0.045, release=0.070)
    _add_segment(buf, i0, seg, total_samples)


def _normalize_preview(buf, target_rms_dbfs=-16.0, peak_ceiling=0.70):
    if not buf:
        return
    peak = max((abs(x) for x in buf), default=0.0)
    if peak < 1e-6:
        return
    rms = math.sqrt(sum(x * x for x in buf) / len(buf))
    gain = 1.0
    if rms > 1e-9:
        gain = min(6.0, (10.0 ** (target_rms_dbfs / 20.0)) / rms)
    if peak * gain > peak_ceiling:
        gain *= peak_ceiling / (peak * gain)
    for i in range(len(buf)):
        v = buf[i] * gain
        buf[i] = max(-peak_ceiling, min(peak_ceiling, v))


def render_builtin_preview(notes, out_wav, project_dir=None):
    if not notes:
        write_wav_mono_16(out_wav, [0.0] * SR, SR)
        return "builtin-concatenative"

    t_offset = max(0.0, notes[0]["start_sec"] - 0.15)
    total_sec = max(n["end_sec"] for n in notes) - t_offset + 0.35
    total_samples = max(SR, int(total_sec * SR))
    buf = [0.0] * total_samples

    vowel_bank = load_project_vowel_bank(project_dir)
    prev_vowel = None

    for ni, n in enumerate(notes):
        i0 = max(0, int((n["start_sec"] - t_offset) * SR))
        nlen = max(int(0.02 * SR), int(n["dur_sec"] * SR))
        f0 = midi_to_hz(n["pitch"])
        tokens = _split_note_tokens(n)
        if str(n.get("lyric") or "").strip() == "+" and prev_vowel:
            tokens = [prev_vowel]
        vowel_idx = next((i for i, t in enumerate(tokens) if _is_vowel_token(t)), None)
        seed = (ni + 1) * 7919 + n["pitch"] * 13

        if vowel_idx is None and any(t in _BREATH_TOKENS for t in tokens):
            _render_breath(buf, i0, nlen, SR, seed, total_samples)
            continue

        v = _phoneme_to_vowel(tokens[vowel_idx]) if vowel_idx is not None else lyric_to_vowel(n["lyric"])
        prev_vowel = v

        onset_tok = ""
        if vowel_idx is not None:
            for t in reversed(tokens[:vowel_idx]):
                if t in _STOP_CONSONANTS or t in _FRICATIVE_CONSONANTS or t in _VOICED_OBSTRUENTS or t in _BREATH_TOKENS:
                    onset_tok = t
                    break
        coda_tok = ""
        if vowel_idx is not None:
            for t in tokens[vowel_idx + 1:]:
                if t in _STOP_CONSONANTS or t in _FRICATIVE_CONSONANTS or t in _VOICED_OBSTRUENTS:
                    coda_tok = t
                    break

        onset_len = 0
        if onset_tok in _STOP_CONSONANTS:
            onset_len = min(int(0.045 * SR), max(6, int(0.22 * nlen)))
        elif onset_tok in _FRICATIVE_CONSONANTS:
            onset_len = min(int(0.075 * SR), max(6, int(0.30 * nlen)))
        elif onset_tok in _BREATH_TOKENS:
            onset_len = min(int(0.090 * SR), max(6, int(0.30 * nlen)))
        coda_len = 0
        if coda_tok in _STOP_CONSONANTS:
            coda_len = min(int(0.012 * SR), max(3, int(0.08 * nlen)))
        elif coda_tok in _FRICATIVE_CONSONANTS:
            coda_len = min(int(0.060 * SR), max(3, int(0.22 * nlen)))
        if onset_len + coda_len > nlen - 4:
            scale = (nlen - 4) / float(onset_len + coda_len)
            onset_len = int(onset_len * scale)
            coda_len = int(coda_len * scale)
        vowel_len = max(4, nlen - onset_len - coda_len)

        if onset_tok in _BREATH_TOKENS:
            _render_breath(buf, i0, onset_len, SR, seed, total_samples)
        elif onset_tok:
            _render_consonant(buf, i0, onset_len, SR, onset_tok, seed, total_samples)

        fade = min(int(0.015 * SR), vowel_len // 4)
        v_start = i0 + onset_len
        if v in vowel_bank:
            seg, seg_sr = vowel_bank[v]
            # Pitch-shift real vowel segment relative to nominal C4 (261.63 Hz)
            ratio = (f0 / 261.63) * (seg_sr / float(SR))
            seg_len = len(seg)
            pos = 0.0
            for k in range(vowel_len):
                idx = v_start + k
                if idx >= total_samples:
                    break
                p_int = int(pos) % seg_len
                p_nxt = (p_int + 1) % seg_len
                frac = pos - math.floor(pos)
                val = seg[p_int] * (1.0 - frac) + seg[p_nxt] * frac
                env = 1.0
                if k < fade:
                    env = k / max(1, fade)
                elif k > vowel_len - fade:
                    env = (vowel_len - k) / max(1, fade)
                buf[idx] += val * env * 0.55
                pos += ratio
        else:
            # Clean formant-weighted harmonic preview tone when no project WAVs are loaded
            formants = {
                "a": (730.0, 1090.0),
                "i": (270.0, 2290.0),
                "u": (300.0, 870.0),
                "e": (530.0, 1840.0),
                "o": (570.0, 840.0),
            }.get(v, (730.0, 1090.0))
            f1, f2 = formants
            for k in range(vowel_len):
                idx = v_start + k
                if idx >= total_samples:
                    break
                t = k / float(SR)
                val = 0.0
                for h in range(1, 9):
                    fh = f0 * h
                    if fh > 4500.0:
                        break
                    w = math.exp(-((fh - f1) / 320.0) ** 2) + 0.65 * math.exp(-((fh - f2) / 420.0) ** 2) + 0.12
                    val += (w / h) * math.sin(2.0 * math.pi * fh * t)
                env = 1.0
                if k < fade:
                    env = k / max(1, fade)
                elif k > vowel_len - fade:
                    env = (vowel_len - k) / max(1, fade)
                buf[idx] += val * env * 0.22

        if coda_tok:
            _render_consonant(buf, v_start + vowel_len, coda_len, SR, coda_tok, seed + 31, total_samples, coda=True)

    _normalize_preview(buf)
    write_wav_mono_16(out_wav, buf, SR)
    return "builtin-project-wavs" if vowel_bank else "builtin-formant-preview"


def try_render_with_engine(engine_path, voice_nofs, notes, out_wav):
    if not engine_path or not os.path.isfile(engine_path):
        return None
    if not voice_nofs or not os.path.isfile(voice_nofs):
        return None
    # Export standard score JSON compatible with R2 CLI renderers (e.g. rynthv-synth render-score)
    score_notes = []
    for n in notes:
        score_notes.append({
            "start_sec": n["start_sec"],
            "dur_sec": n["dur_sec"],
            "pitch": n["pitch"],
            "lyric": n["lyric"],
            "phonemes": n["phonemes"],
        })
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump({"notes": score_notes}, tf, indent=2)
        score_path = tf.name
    try:
        cmd = [engine_path, "render-score", "--voice", voice_nofs, "--input", score_path, "--wav", out_wav]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode == 0 and os.path.isfile(out_wav) and os.path.getsize(out_wav) > 44:
            return f"external-r2-engine ({os.path.basename(engine_path)})"
    except Exception:
        pass
    finally:
        try:
            os.remove(score_path)
        except OSError:
            pass
    return None


def analyze_wav(wav_path):
    samples, sr = read_wav_mono_float(wav_path)
    if not samples or sr <= 0:
        return {"ok": False, "error": "Empty or unsupported WAV"}
    n = len(samples)
    dur = n / float(sr)
    peak = max(abs(x) for x in samples)
    rms = math.sqrt(sum(x * x for x in samples) / n)
    clips = sum(1 for x in samples if abs(x) >= 0.999)
    peak_db = 20.0 * math.log10(peak) if peak > 1e-9 else -120.0
    rms_db = 20.0 * math.log10(rms) if rms > 1e-9 else -120.0

    # Frame-level active speech % & zero-crossing rate jumps (proxy for sudden timbre flips)
    hop = max(1, int(0.05 * sr))
    active_frames = 0
    total_frames = 0
    zcr_vals = []
    for i in range(0, n - hop, hop):
        seg = samples[i:i + hop]
        f_rms = math.sqrt(sum(x * x for x in seg) / len(seg))
        total_frames += 1
        if f_rms > 0.01:
            active_frames += 1
            zc = sum(1 for k in range(1, len(seg)) if (seg[k - 1] < 0) != (seg[k] < 0))
            zcr_vals.append(zc * (sr / float(len(seg))) * 0.5)

    max_timbre_jump_hz = 0.0
    if len(zcr_vals) >= 2:
        max_timbre_jump_hz = max(abs(zcr_vals[i] - zcr_vals[i - 1]) for i in range(1, len(zcr_vals)))

    return {
        "ok": True,
        "wav_path": wav_path,
        "sample_rate": sr,
        "duration_sec": round(dur, 3),
        "rms_dbfs": round(rms_db, 2),
        "peak_dbfs": round(peak_db, 2),
        "clipped_samples": clips,
        "active_speech_pct": round(100.0 * active_frames / max(1, total_frames), 1),
        "max_spectral_jump_hz": round(max_timbre_jump_hz, 1),
    }


def filter_notes_by_bars(notes, bars_str):
    if not bars_str:
        return notes
    if "-" in bars_str:
        a, b = bars_str.split("-", 1)
        b0, b1 = int(a), int(b)
    else:
        b0 = b1 = int(bars_str)
    return [n for n in notes if b0 <= n["bar"] <= b1]


def cmd_render(args):
    cfg = load_config()
    svp = parse_svp(args.svp)
    tracks = svp["tracks"]
    if not tracks:
        return {"ok": False, "error": "No tracks found in .svp"}
    t_idx = min(max(0, args.track), len(tracks) - 1)
    notes = filter_notes_by_bars(tracks[t_idx]["notes"], args.bars)

    engine = args.engine or cfg.get("r2_engine_path", "")
    backend = try_render_with_engine(engine, args.voice, notes, args.out)
    if not backend:
        backend = render_builtin_preview(notes, args.out, project_dir=args.project)

    qa = analyze_wav(args.out)
    return {
        "ok": True,
        "backend": backend,
        "svp": args.svp,
        "track": tracks[t_idx]["name"],
        "notes_rendered": len(notes),
        "output_wav": args.out,
        "qa": qa,
    }


def launch_ui(args):
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
    except Exception as e:
        print(f"Tkinter UI unavailable ({e}). Use `render` or `analyze` CLI commands instead.", file=sys.stderr)
        sys.exit(1)

    cfg = load_config()
    state = {
        "svp_path": args.svp or cfg.get("default_svp", ""),
        "voice_path": args.voice or "",
        "project_dir": args.project or "",
        "svp_data": None,
        "last_wav": os.path.join(tempfile.gettempdir(), "silica_svp_preview.wav"),
    }

    root = tk.Tk()
    root.title("Silica .SVP Previewer (Hybrid Lightweight Renderer)")
    root.geometry("1040x620")
    root.configure(bg="#181B22")

    top = tk.Frame(root, bg="#1F242E", pady=6, padx=8)
    top.pack(fill=tk.X)

    status_var = tk.StringVar(value="Load a .svp file to preview your voicebank.")
    bars_var = tk.StringVar(value="1-8")

    canvas = tk.Canvas(root, bg="#111419", highlightthickness=0)
    canvas.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

    bottom = tk.Frame(root, bg="#1F242E", pady=5, padx=8)
    bottom.pack(fill=tk.X)
    tk.Label(bottom, textvariable=status_var, bg="#1F242E", fg="#A3BE8C", anchor="w").pack(fill=tk.X)

    def draw_piano_roll():
        canvas.delete("all")
        if not state["svp_data"] or not state["svp_data"]["tracks"]:
            canvas.create_text(500, 240, text="Open an .SVP project to inspect notes & preview audio", fill="#8892A6", font=("Segoe UI", 13))
            return
        notes = filter_notes_by_bars(state["svp_data"]["tracks"][0]["notes"], bars_var.get().strip())
        if not notes:
            notes = state["svp_data"]["tracks"][0]["notes"][:64]
        if not notes:
            return
        t0 = notes[0]["start_sec"]
        t1 = max(n["end_sec"] for n in notes)
        span = max(1.0, t1 - t0)
        p_min = min(n["pitch"] for n in notes) - 3
        p_max = max(n["pitch"] for n in notes) + 3
        w = max(800, canvas.winfo_width())
        h = max(400, canvas.winfo_height())
        key_w = 56
        row_h = max(12, (h - 24) / max(1, (p_max - p_min + 1)))

        for p in range(p_min, p_max + 1):
            y = h - 12 - (p - p_min + 1) * row_h
            is_black = (p % 12) in (1, 3, 6, 8, 10)
            canvas.create_rectangle(0, y, key_w, y + row_h, fill="#1B1F27" if is_black else "#2B313E", outline="#111419")
            canvas.create_line(key_w, y, w, y, fill="#1E232D")
            if p % 12 == 0:
                canvas.create_text(28, y + row_h * 0.5, text=f"C{p // 12 - 1}", fill="#9CA3AF", font=("Segoe UI", 8))

        for n in notes:
            x0 = key_w + ((n["start_sec"] - t0) / span) * (w - key_w - 16)
            x1 = key_w + ((n["end_sec"] - t0) / span) * (w - key_w - 16)
            y0 = h - 12 - (n["pitch"] - p_min + 1) * row_h + 1
            y1 = y0 + row_h - 2
            canvas.create_rectangle(x0, y0, max(x0 + 4, x1), y1, fill="#3B82F6", outline="#93C5FD")
            canvas.create_text(x0 + 4, (y0 + y1) * 0.5, text=n["lyric"], fill="#FFFFFF", anchor="w", font=("Segoe UI", 8, "bold"))

    def open_svp():
        p = filedialog.askopenfilename(title="Open Synthesizer V Project", filetypes=[("SynthV Project", "*.svp"), ("All Files", "*.*")])
        if p:
            state["svp_path"] = p
            state["svp_data"] = parse_svp(p)
            status_var.set(f"Loaded {os.path.basename(p)} | BPM {state['svp_data']['bpm']:.1f} | {state['svp_data']['tracks'][0]['note_count']} notes")
            draw_piano_roll()

    def open_voice():
        p = filedialog.askopenfilename(title="Select .NOFS Voicebank", filetypes=[("NOFS Voicebank", "*.nofs"), ("All Files", "*.*")])
        if p:
            state["voice_path"] = p
            status_var.set(f"Voicebank set: {os.path.basename(p)}")

    def do_render_and_play():
        if not state["svp_path"] or not os.path.isfile(state["svp_path"]):
            messagebox.showinfo("Open .SVP", "Select an .svp file first.")
            return
        ns = argparse.Namespace(
            svp=state["svp_path"],
            voice=state["voice_path"],
            project=state["project_dir"],
            out=state["last_wav"],
            track=0,
            bars=bars_var.get().strip(),
            engine="",
        )
        res = cmd_render(ns)
        qa = res.get("qa", {})
        status_var.set(
            f"Rendered [{res['backend']}] | {res['notes_rendered']} notes | RMS {qa.get('rms_dbfs')} dBFS | Peak {qa.get('peak_dbfs')} dBFS | Clips {qa.get('clipped_samples')}"
        )
        draw_piano_roll()
        if sys.platform.startswith("win"):
            import winsound
            winsound.PlaySound(state["last_wav"], winsound.SND_FILENAME | winsound.SND_ASYNC)

    def stop_audio():
        if sys.platform.startswith("win"):
            import winsound
            winsound.PlaySound(None, winsound.SND_PURGE)

    tk.Button(top, text="Open .SVP...", command=open_svp, bg="#272D3A", fg="#E5E9F0", relief="flat", padx=10).pack(side=tk.LEFT, padx=3)
    tk.Button(top, text="Select .NOFS...", command=open_voice, bg="#272D3A", fg="#E5E9F0", relief="flat", padx=10).pack(side=tk.LEFT, padx=3)
    tk.Label(top, text="Bars:", bg="#1F242E", fg="#9CA3AF").pack(side=tk.LEFT, padx=(10, 2))
    tk.Entry(top, textvariable=bars_var, width=8, bg="#111419", fg="#E5E9F0", insertbackground="#E5E9F0").pack(side=tk.LEFT)
    tk.Button(top, text="Render & Play", command=do_render_and_play, bg="#3B82F6", fg="#FFFFFF", relief="flat", padx=12).pack(side=tk.LEFT, padx=6)
    tk.Button(top, text="Stop", command=stop_audio, bg="#374151", fg="#E5E9F0", relief="flat", padx=8).pack(side=tk.LEFT, padx=2)

    if state["svp_path"] and os.path.isfile(state["svp_path"]):
        state["svp_data"] = parse_svp(state["svp_path"])
        root.after(150, draw_piano_roll)
    else:
        root.after(150, draw_piano_roll)

    root.mainloop()


def main():
    ap = argparse.ArgumentParser(description="Silica .SVP Preview & Hybrid Renderer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ren = sub.add_parser("render")
    p_ren.add_argument("--svp", required=True)
    p_ren.add_argument("--out", required=True)
    p_ren.add_argument("--voice", default="")
    p_ren.add_argument("--project", default="")
    p_ren.add_argument("--track", type=int, default=0)
    p_ren.add_argument("--bars", default="")
    p_ren.add_argument("--engine", default="")

    p_ana = sub.add_parser("analyze")
    p_ana.add_argument("--wav", required=True)

    p_ui = sub.add_parser("ui")
    p_ui.add_argument("--svp", default="")
    p_ui.add_argument("--voice", default="")
    p_ui.add_argument("--project", default="")

    args = ap.parse_args()
    if args.cmd == "render":
        res = cmd_render(args)
        print(json.dumps(res, indent=2))
    elif args.cmd == "analyze":
        res = analyze_wav(args.wav)
        print(json.dumps(res, indent=2))
    elif args.cmd == "ui":
        launch_ui(args)


if __name__ == "__main__":
    main()
