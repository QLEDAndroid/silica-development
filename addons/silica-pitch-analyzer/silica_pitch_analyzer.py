#!/usr/bin/env python3
"""Silica Creator Addon: Pitch Register Analyzer

Analyzes a 5-15 second singing sample (WAV) to measure comfortable vocal range
and recommend optimal 1-pitch, 2-pitch, and 3-pitch recording registers.
Uses SwiftF0 ONNX (models/f0_estimator.onnx) when onnxruntime + numpy are available,
and falls back automatically to a zero-dependency YIN pitch tracker.

Saves recommendations to ~/.silica_pitch_recommendation.json so both Recording Mode
and the Guide Audio Generator addon display your recommended sweet spots while
keeping full chromatic pitch freedom.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import wave
from pathlib import Path
from typing import List, Optional, Tuple

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
RECOMMENDATION_FILE = Path.home() / ".silica_pitch_recommendation.json"


def hz_to_midi(hz: float) -> float:
    return 69.0 + 12.0 * math.log2(max(hz, 1e-6) / 440.0)


def midi_to_note_name(midi: int) -> str:
    note = NOTE_NAMES[midi % 12]
    octv = (midi // 12) - 1
    return f"{note}{octv}"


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
    raise ValueError(f"Unsupported WAV format ({sw * 8}-bit). Use 16-bit or 24-bit PCM WAV.")


def find_swiftf0_onnx() -> Optional[Path]:
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent.parent / "models" / "f0_estimator.onnx",
        here.parent.parent.parent / "models" / "f0_estimator.onnx",
        Path("models") / "f0_estimator.onnx",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def track_f0_swiftf0(samples: List[float], sr: int) -> Optional[List[float]]:
    model_path = find_swiftf0_onnx()
    if model_path is None:
        return None
    try:
        import numpy as np  # type: ignore
        import onnxruntime as ort  # type: ignore
    except Exception:
        return None

    try:
        arr = np.asarray(samples, dtype=np.float32)
        target_sr = 16000
        if sr != target_sr and len(arr) > 0:
            n_out = max(1, int(round(len(arr) * (target_sr / float(sr)))))
            xp = np.linspace(0.0, 1.0, len(arr), dtype=np.float32)
            x = np.linspace(0.0, 1.0, n_out, dtype=np.float32)
            arr = np.interp(x, xp, arr).astype(np.float32)

        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        outs = sess.run(None, {in_name: arr.reshape(1, -1)})
        f0 = np.asarray(outs[0]).reshape(-1)
        conf = np.asarray(outs[1]).reshape(-1) if len(outs) > 1 else np.ones_like(f0)
        voiced = [
            float(hz)
            for hz, c in zip(f0, conf)
            if 65.0 <= float(hz) <= 1100.0 and float(c) >= 0.45
        ]
        return voiced if len(voiced) >= 10 else None
    except Exception:
        return None


def track_f0_yin_pure_python(samples: List[float], sr: int) -> List[float]:
    """Zero-dependency YIN pitch estimator (downsampled to ~11 kHz for fast analysis)."""
    # Cap analysis to first 30s to keep UI instant
    max_samples = min(len(samples), sr * 30)
    # Decimate to ~11025 Hz
    decim = max(1, int(round(sr / 11025.0)))
    ds = samples[:max_samples:decim]
    ds_sr = sr / float(decim)

    frame_len = int(round(0.040 * ds_sr))  # 40 ms window
    hop = int(round(0.020 * ds_sr))        # 20 ms hop
    tau_min = max(2, int(ds_sr / 950.0))   # ~B5
    tau_max = min(frame_len // 2, int(ds_sr / 70.0))  # ~C#2

    voiced_hz: List[float] = []
    if len(ds) < frame_len + 1 or tau_max <= tau_min:
        return voiced_hz

    for start in range(0, len(ds) - frame_len, hop):
        frame = ds[start : start + frame_len]
        rms = math.sqrt(sum(x * x for x in frame) / frame_len)
        if rms < 0.015:
            continue

        # YIN difference function & cumulative mean normalized difference
        diff = [0.0] * (tau_max + 1)
        n_half = frame_len - tau_max
        for tau in range(1, tau_max + 1):
            acc = 0.0
            for i in range(n_half):
                d = frame[i] - frame[i + tau]
                acc += d * d
            diff[tau] = acc

        cmnd = [1.0] * (tau_max + 1)
        running = 0.0
        for tau in range(1, tau_max + 1):
            running += diff[tau]
            cmnd[tau] = (diff[tau] * tau / running) if running > 1e-12 else 1.0

        # Find first local minimum below threshold
        thresh = 0.18
        best_tau = -1
        for tau in range(tau_min, tau_max):
            if cmnd[tau] < thresh:
                while tau + 1 <= tau_max and cmnd[tau + 1] < cmnd[tau]:
                    tau += 1
                best_tau = tau
                break

        if best_tau > 0:
            # Parabolic interpolation around best_tau
            if 1 < best_tau < tau_max:
                s0, s1, s2 = cmnd[best_tau - 1], cmnd[best_tau], cmnd[best_tau + 1]
                denom = 2.0 * (2.0 * s1 - s2 - s0)
                shift = ((s2 - s0) / denom) if abs(denom) > 1e-12 else 0.0
                tau_refined = best_tau + max(-0.5, min(0.5, shift))
            else:
                tau_refined = float(best_tau)
            hz = ds_sr / tau_refined
            if 70.0 <= hz <= 950.0:
                voiced_hz.append(hz)

    return voiced_hz


def percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 62.0
    idx = (len(sorted_vals) - 1) * p
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def analyze_sample(wav_path: Path) -> dict:
    samples, sr = read_wav_mono_f32(wav_path)
    duration_sec = len(samples) / float(max(sr, 1))

    engine_used = "SwiftF0"
    voiced_hz = track_f0_swiftf0(samples, sr)
    if voiced_hz is None:
        engine_used = "YIN"
        voiced_hz = track_f0_yin_pure_python(samples, sr)

    if len(voiced_hz) < 8:
        raise ValueError(
            "Not enough pitched singing detected. Record or load a 5–15 second clear singing sample."
        )

    midis = sorted(hz_to_midi(hz) for hz in voiced_hz)
    # Trim extreme 5% outliers
    lo_cut = max(0, int(len(midis) * 0.05))
    hi_cut = max(lo_cut + 1, int(len(midis) * 0.95))
    core = midis[lo_cut:hi_cut]

    p10 = int(round(percentile(core, 0.10)))
    p18 = int(round(percentile(core, 0.18)))
    p25 = int(round(percentile(core, 0.25)))
    p50 = int(round(percentile(core, 0.50)))
    p75 = int(round(percentile(core, 0.75)))
    p82 = int(round(percentile(core, 0.82)))
    p90 = int(round(percentile(core, 0.90)))

    # Ensure sensible minimum spacing for multi-pitch sets
    rec_1 = [midi_to_note_name(p50)]

    m2_lo, m2_hi = p25, p75
    if m2_hi - m2_lo < 4:
        m2_lo = max(36, p50 - 3)
        m2_hi = min(84, p50 + 3)
    rec_2 = [midi_to_note_name(m2_lo), midi_to_note_name(m2_hi)]

    m3_lo, m3_mid, m3_hi = p18, p50, p82
    if m3_mid - m3_lo < 3:
        m3_lo = max(36, m3_mid - 4)
    if m3_hi - m3_mid < 3:
        m3_hi = min(84, m3_mid + 4)
    rec_3 = [
        midi_to_note_name(m3_lo),
        midi_to_note_name(m3_mid),
        midi_to_note_name(m3_hi),
    ]

    span_semi = max(0, p90 - p10)
    return {
        "engine": engine_used,
        "duration_sec": round(duration_sec, 2),
        "voiced_frames": len(voiced_hz),
        "voice_range": f"{midi_to_note_name(p10)} - {midi_to_note_name(p90)}",
        "span_semitones": span_semi,
        "center": midi_to_note_name(p50),
        "recommended_1": rec_1,
        "recommended_2": rec_2,
        "recommended_3": rec_3,
        "selected": rec_3 if span_semi >= 9 else (rec_2 if span_semi >= 5 else rec_1),
    }


def save_recommendation(data: dict, selected: List[str]) -> Path:
    payload = dict(data)
    payload["selected"] = selected
    RECOMMENDATION_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return RECOMMENDATION_FILE


def launch_gui() -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    BG = "#191919"
    PANEL = "#242424"
    ENTRY_BG = "#141414"
    FG = "#ECECEC"
    MUTED = "#A0A0A0"
    ACCENT = "#90EE91"

    root = tk.Tk()
    root.title("Silica Creator — Pitch Register Analyzer")
    root.geometry("540x430")
    root.configure(bg=BG)
    root.resizable(False, False)

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TFrame", background=PANEL)
    style.configure("TLabel", background=PANEL, foreground=FG, font=("Segoe UI", 10))
    style.configure("Title.TLabel", background=PANEL, foreground=FG, font=("Segoe UI", 12, "bold"))
    style.configure("Accent.TLabel", background=PANEL, foreground=ACCENT, font=("Segoe UI", 11, "bold"))
    style.configure("Muted.TLabel", background=PANEL, foreground=MUTED, font=("Segoe UI", 9))
    style.configure("TRadiobutton", background=PANEL, foreground=FG, font=("Segoe UI", 10))
    style.configure("TEntry", fieldbackground=ENTRY_BG, foreground=FG)

    card = ttk.Frame(root, padding=18)
    card.pack(fill="both", expand=True, padx=14, pady=14)

    ttk.Label(card, text="Pitch Register Analyzer", style="Title.TLabel").grid(row=0, column=0, columnspan=3, sticky="w")
    ttk.Label(
        card,
        text="Load a 5–15 second singing sample (WAV) to find your comfortable vocal range and recommended recording pitches.",
        style="Muted.TLabel",
        wraplength=475,
    ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(2, 12))

    wav_var = tk.StringVar(value="")
    ttk.Label(card, text="Sample WAV:").grid(row=2, column=0, sticky="w", padx=(0, 8))
    ttk.Entry(card, textvariable=wav_var).grid(row=2, column=1, sticky="ew")

    def browse_wav():
        f = filedialog.askopenfilename(title="Select Singing Sample WAV", filetypes=[("WAV Audio", "*.wav")])
        if f:
            wav_var.set(f)

    tk.Button(card, text="Browse...", command=browse_wav, bg="#333333", fg=FG, relief="flat", padx=10).grid(
        row=2, column=2, padx=(8, 0), sticky="ew"
    )

    result_state = {"data": None}
    summary_var = tk.StringVar(value="No sample analyzed yet.")
    choice_var = tk.StringVar(value="3")
    opt1_var = tk.StringVar(value="1-Pitch (Fast):  —")
    opt2_var = tk.StringVar(value="2-Pitch (Balanced):  —")
    opt3_var = tk.StringVar(value="3-Pitch (Full Range):  —")

    def do_analyze():
        p = wav_var.get().strip()
        if not p:
            messagebox.showwarning("No WAV Selected", "Choose a 5–15 second singing WAV sample first.")
            return
        try:
            res = analyze_sample(Path(p))
            result_state["data"] = res
            summary_var.set(
                f"Range: {res['voice_range']}  •  Center: {res['center']}  •  Engine: {res['engine']}"
            )
            opt1_var.set(f"1-Pitch (Fast):  {', '.join(res['recommended_1'])}")
            opt2_var.set(f"2-Pitch (Balanced):  {', '.join(res['recommended_2'])}")
            opt3_var.set(f"3-Pitch (Full Range):  {', '.join(res['recommended_3'])}")
            if res["span_semitones"] >= 9:
                choice_var.set("3")
            elif res["span_semitones"] >= 5:
                choice_var.set("2")
            else:
                choice_var.set("1")
        except Exception as e:
            messagebox.showerror("Analysis Error", str(e))

    tk.Button(
        card,
        text="Analyze Singing Sample",
        command=do_analyze,
        bg="#353535",
        fg=FG,
        font=("Segoe UI", 10, "bold"),
        relief="flat",
        pady=7,
    ).grid(row=3, column=0, columnspan=3, sticky="ew", pady=(12, 14))

    ttk.Label(card, textvariable=summary_var, style="Accent.TLabel").grid(
        row=4, column=0, columnspan=3, sticky="w", pady=(0, 8)
    )

    ttk.Radiobutton(card, textvariable=opt1_var, variable=choice_var, value="1").grid(
        row=5, column=0, columnspan=3, sticky="w", pady=3
    )
    ttk.Radiobutton(card, textvariable=opt2_var, variable=choice_var, value="2").grid(
        row=6, column=0, columnspan=3, sticky="w", pady=3
    )
    ttk.Radiobutton(card, textvariable=opt3_var, variable=choice_var, value="3").grid(
        row=7, column=0, columnspan=3, sticky="w", pady=3
    )

    def do_save():
        res = result_state["data"]
        if not res:
            messagebox.showwarning("Analyze First", "Analyze a singing sample before saving recommendations.")
            return
        key = f"recommended_{choice_var.get()}"
        selected = res[key]
        out = save_recommendation(res, selected)
        messagebox.showinfo(
            "Recommendation Saved",
            f"Saved recommended pitches: {', '.join(selected)}\n\n"
            f"Both Recording Mode (Pitch dropdown) and Guide Audio Generator will now "
            f"highlight these pitches while keeping all pitches freely selectable.\n\n({out})",
        )

    tk.Button(
        card,
        text="Save as Silica Recommended Pitches",
        command=do_save,
        bg=ACCENT,
        fg="#141414",
        font=("Segoe UI", 10, "bold"),
        relief="flat",
        pady=9,
    ).grid(row=8, column=0, columnspan=3, sticky="ew", pady=(18, 6))

    ttk.Label(
        card,
        text="Recommendations are advisory — you can always choose any pitch in Recording Mode or Guide Generator.",
        style="Muted.TLabel",
        wraplength=475,
    ).grid(row=9, column=0, columnspan=3, sticky="w")

    card.columnconfigure(1, weight=1)
    root.mainloop()


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] == "gui":
        launch_gui()
        return

    parser = argparse.ArgumentParser(description="Silica Creator Pitch Register Analyzer")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gui", help="Launch GUI")

    a = sub.add_parser("analyze", help="Analyze a singing WAV and print recommended pitch registers")
    a.add_argument("--wav", required=True, help="Path to 5-15s singing WAV sample")
    a.add_argument("--save", action="store_true", help="Save recommendation to ~/.silica_pitch_recommendation.json")

    args = parser.parse_args()
    if args.cmd == "gui":
        launch_gui()
    elif args.cmd == "analyze":
        res = analyze_sample(Path(args.wav))
        if args.save:
            save_recommendation(res, res["selected"])
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
