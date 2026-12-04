#!/usr/bin/env python3
"""
Silica GUI Launcher (Zero External Dependencies — Python Standard Library `tkinter`)
====================================================================================
Clean two-tab desktop GUI for building 100% donor-free Synthesizer V Studio R2 Standard
(`.nofs` v10 + Flat Manager `.sfpk`) voicebanks without touching the command line:

  - Tab 1 (Core Silica):
      * SVDBCreator Project (`*.s5db` + `wav/`)
      * Legacy SynthV R1 Bank (`master.s5l` + `master.s5d`)
      * Raw `.wav` + `.lab` Folder
  - Tab 2 (Experimental Importers — strictly isolated via `silica_exp_importers.py`):
      * UTAU Voicebank Folder (`oto.ini`, `--aligner hybrid | henkan | utar1`, Voice Color filter)
      * VOCALOID `.ddi` / `.ddb` (Japanese, English, Mandarin, auto-detect)
      * Raw VOCALOID `.zip` Archive OR Extracted Folder (`art/` + `sta/`, Japanese / English / Mandarin)

Place `silica_gui.py` in the same folder as `silica_r2_builder.py`, `r1_to_r2_std_converter.py`,
`silica_exp_importers.py`, and `pack_sfpk.py`, then double-click or run:
    python silica_gui.py
"""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk


SCRIPT_DIR = Path(__file__).resolve().parent


class SilicaGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Silica — SynthV R2 STD Voicebank Builder")
        self.geometry("860x720")
        self.minsize(780, 640)

        self._proc: subprocess.Popen | None = None
        self._log_q: queue.Queue[str] = queue.Queue()

        self._setup_style()
        self._build_ui()
        self.after(80, self._poll_log_queue)

    def _setup_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        self.configure(bg="#1e222a")
        style.configure(".", background="#1e222a", foreground="#e6eaf2", font=("Segoe UI", 10))
        style.configure("TFrame", background="#1e222a")
        style.configure("TLabelframe", background="#252a34", foreground="#9ec5fe")
        style.configure("TLabelframe.Label", background="#252a34", foreground="#9ec5fe", font=("Segoe UI", 10, "bold"))
        style.configure("TLabel", background="#1e222a", foreground="#e6eaf2")
        style.configure("Sub.TLabel", background="#252a34", foreground="#e6eaf2")
        style.configure("TNotebook", background="#1e222a", borderwidth=0)
        style.configure("TNotebook.Tab", background="#2c323f", foreground="#cfd6e4", padding=(14, 7))
        style.map("TNotebook.Tab", background=[("selected", "#3b82f6")], foreground=[("selected", "#ffffff")])
        style.configure("Accent.TButton", background="#3b82f6", foreground="#ffffff", font=("Segoe UI", 10, "bold"), padding=(14, 7))
        style.map("Accent.TButton", background=[("active", "#2563eb"), ("disabled", "#4b5563")])
        style.configure("TButton", background="#333a47", foreground="#e6eaf2", padding=(10, 5))
        style.map("TButton", background=[("active", "#434c5e")])
        style.configure("TEntry", fieldbackground="#14171d", foreground="#f3f4f6", insertcolor="#ffffff")
        style.configure("TCombobox", fieldbackground="#14171d", foreground="#f3f4f6")
        style.configure("TCheckbutton", background="#252a34", foreground="#e6eaf2")
        style.configure("TRadiobutton", background="#252a34", foreground="#e6eaf2")

    def _build_ui(self) -> None:
        top = ttk.Frame(self, padding=(14, 10, 14, 4))
        top.pack(fill=tk.X)
        ttk.Label(top, text="Silica — SynthV R2 STD Voicebank Builder", font=("Segoe UI", 14, "bold"), foreground="#9ec5fe").pack(side=tk.LEFT)
        ttk.Label(top, text="100% Donor-Free • Japanese / English / Mandarin", foreground="#9ca3af").pack(side=tk.RIGHT)

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill=tk.X, padx=14, pady=(4, 6))

        self.tab_core = ttk.Frame(self.nb, padding=10)
        self.tab_exp = ttk.Frame(self.nb, padding=10)
        self.nb.add(self.tab_core, text="  Core Silica (SVDB / R1 / WAV+LAB)  ")
        self.nb.add(self.tab_exp, text="  Experimental Importers (UTAU / VOCALOID)  ")

        self._build_core_tab()
        self._build_exp_tab()
        self._build_shared_output_panel()
        self._build_controls_and_console()

    # -----------------------------------------------------------------
    # Tab 1: Core Silica
    # -----------------------------------------------------------------
    def _build_core_tab(self) -> None:
        box = ttk.LabelFrame(self.tab_core, text="Core Source Selection", padding=10)
        box.pack(fill=tk.X)

        self.core_mode = tk.StringVar(value="svdb")
        r_row = ttk.Frame(box)
        r_row.pack(fill=tk.X, pady=(0, 8))
        for val, lbl in [
            ("svdb", "SVDBCreator Project (.s5db)"),
            ("r1", "SynthV R1 Voicebank (master.s5l)"),
            ("wavlab", "WAV + LAB Folder"),
        ]:
            ttk.Radiobutton(r_row, text=lbl, value=val, variable=self.core_mode, command=self._refresh_core_fields).pack(side=tk.LEFT, padx=(0, 14))

        self.core_input = tk.StringVar()
        row1 = ttk.Frame(box)
        row1.pack(fill=tk.X, pady=3)
        ttk.Label(row1, text="Input Path:", width=14, style="Sub.TLabel").pack(side=tk.LEFT)
        ttk.Entry(row1, textvariable=self.core_input).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        ttk.Button(row1, text="Browse File...", command=self._browse_core_file).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(row1, text="Browse Folder...", command=self._browse_core_dir).pack(side=tk.LEFT)

        row2 = ttk.Frame(box)
        row2.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(row2, text="Language:", width=14, style="Sub.TLabel").pack(side=tk.LEFT)
        self.core_lang = tk.StringVar(value="japanese")
        ttk.Combobox(row2, textvariable=self.core_lang, values=("japanese", "english", "mandarin"), state="readonly", width=14).pack(side=tk.LEFT, padx=(6, 16))
        ttk.Label(row2, text="Phoneset:", style="Sub.TLabel").pack(side=tk.LEFT)
        self.core_phoneset = tk.StringVar(value="romaji")
        ttk.Combobox(row2, textvariable=self.core_phoneset, values=("romaji", "arpabet", "xsampa"), state="readonly", width=12).pack(side=tk.LEFT, padx=(6, 16))
        ttk.Label(row2, text="Pitch Mode:", style="Sub.TLabel").pack(side=tk.LEFT)
        self.core_pitch_mode = tk.StringVar(value="auto")
        ttk.Combobox(row2, textvariable=self.core_pitch_mode, values=("auto", "project"), state="readonly", width=10).pack(side=tk.LEFT, padx=6)

    def _refresh_core_fields(self) -> None:
        pass

    def _browse_core_file(self) -> None:
        m = self.core_mode.get()
        ftypes = [("SVDBCreator Project", "*.s5db")] if m == "svdb" else ([("SynthV R1 .s5l", "*.s5l")] if m == "r1" else [("All Files", "*.*")])
        p = filedialog.askopenfilename(title="Select Core Input File", filetypes=ftypes + [("All Files", "*.*")])
        if p:
            self.core_input.set(p)
            self._auto_fill_name_and_out(p)

    def _browse_core_dir(self) -> None:
        p = filedialog.askdirectory(title="Select Core Input Folder")
        if p:
            self.core_input.set(p)
            self._auto_fill_name_and_out(p)

    # -----------------------------------------------------------------
    # Tab 2: Experimental Importers (UTAU & VOCALOID — Isolated)
    # -----------------------------------------------------------------
    def _build_exp_tab(self) -> None:
        box = ttk.LabelFrame(self.tab_exp, text="Experimental Importer (calls silica_exp_importers.py)", padding=10)
        box.pack(fill=tk.X)

        self.exp_mode = tk.StringVar(value="utau")
        r_row = ttk.Frame(box)
        r_row.pack(fill=tk.X, pady=(0, 8))
        for val, lbl in [
            ("utau", "UTAU Bank Folder (oto.ini)"),
            ("voc_ddi", "VOCALOID Native (.ddi + .ddb — Recommended)"),
        ]:
            ttk.Radiobutton(r_row, text=lbl, value=val, variable=self.exp_mode, command=self._refresh_exp_fields).pack(side=tk.LEFT, padx=(0, 14))

        self.exp_input = tk.StringVar()
        row1 = ttk.Frame(box)
        row1.pack(fill=tk.X, pady=3)
        ttk.Label(row1, text="Input Source:", width=14, style="Sub.TLabel").pack(side=tk.LEFT)
        ttk.Entry(row1, textvariable=self.exp_input).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        ttk.Button(row1, text="Browse File...", command=self._browse_exp_file).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(row1, text="Browse Folder...", command=self._browse_exp_dir).pack(side=tk.LEFT)

        # UTAU options row
        self.utau_opt_row = ttk.Frame(box)
        self.utau_opt_row.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(self.utau_opt_row, text="UTAU Aligner:", width=14, style="Sub.TLabel").pack(side=tk.LEFT)
        self.utau_aligner = tk.StringVar(value="hybrid")
        ttk.Combobox(self.utau_opt_row, textvariable=self.utau_aligner, values=("hybrid", "henkan", "utar1"), state="readonly", width=12).pack(side=tk.LEFT, padx=(6, 14))
        ttk.Label(self.utau_opt_row, text="Voice Color:", style="Sub.TLabel").pack(side=tk.LEFT)
        self.utau_color = tk.StringVar(value="")
        ttk.Entry(self.utau_opt_row, textvariable=self.utau_color, width=18).pack(side=tk.LEFT, padx=(6, 12))
        self.utau_extras = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.utau_opt_row, text="Include extra/breath folders", variable=self.utau_extras).pack(side=tk.LEFT)

        # VOCALOID options row
        self.voc_opt_row = ttk.Frame(box)
        ttk.Label(self.voc_opt_row, text="Language:", width=14, style="Sub.TLabel").pack(side=tk.LEFT)
        self.voc_lang = tk.StringVar(value="auto")
        ttk.Combobox(self.voc_opt_row, textvariable=self.voc_lang, values=("auto", "japanese", "english", "mandarin"), state="readonly", width=12).pack(side=tk.LEFT, padx=(6, 14))
        self.voc_reconstruct = tk.BooleanVar(value=False)
        ttk.Label(self.voc_opt_row, text="Uses exact .ddi frame_align timings (JP / EN / ZH)", foreground="#9ca3af", style="Sub.TLabel").pack(side=tk.LEFT)

        self._refresh_exp_fields()

    def _refresh_exp_fields(self) -> None:
        m = self.exp_mode.get()
        if m == "utau":
            self.voc_opt_row.pack_forget()
            self.utau_opt_row.pack(fill=tk.X, pady=(6, 0))
        else:
            self.utau_opt_row.pack_forget()
            self.voc_opt_row.pack(fill=tk.X, pady=(6, 0))

    def _browse_exp_file(self) -> None:
        m = self.exp_mode.get()
        if m == "voc_ddi":
            ftypes = [("VOCALOID .ddi", "*.ddi"), ("All Files", "*.*")]
        elif m == "voc_raw":
            ftypes = [("Raw VOCALOID .zip", "*.zip"), ("All Files", "*.*")]
        else:
            ftypes = [("UTAU oto.ini", "oto.ini"), ("All Files", "*.*")]
        p = filedialog.askopenfilename(title="Select Input File", filetypes=ftypes)
        if p:
            if m == "utau" and Path(p).is_file():
                p = str(Path(p).parent)
            self.exp_input.set(p)
            self._auto_fill_name_and_out(p)

    def _browse_exp_dir(self) -> None:
        p = filedialog.askdirectory(title="Select Voicebank Folder")
        if p:
            self.exp_input.set(p)
            self._auto_fill_name_and_out(p)

    # -----------------------------------------------------------------
    # Shared Output & Build Settings
    # -----------------------------------------------------------------
    def _build_shared_output_panel(self) -> None:
        box = ttk.LabelFrame(self, text="Output & Build Options", padding=10)
        box.pack(fill=tk.X, padx=14, pady=(0, 6))

        self.voice_name = tk.StringVar(value="")
        self.out_nofs = tk.StringVar(value="")
        self.temp_dir = tk.StringVar(value="D:\\SilicaTemp" if Path("D:/").exists() else os.environ.get("TEMP", ""))
        self.export_sfpk = tk.BooleanVar(value=True)
        self.store_llsm = tk.BooleanVar(value=False)

        r1 = ttk.Frame(box)
        r1.pack(fill=tk.X, pady=3)
        ttk.Label(r1, text="Voicebank Name:", width=15, style="Sub.TLabel").pack(side=tk.LEFT)
        ttk.Entry(r1, textvariable=self.voice_name).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)

        r2 = ttk.Frame(box)
        r2.pack(fill=tk.X, pady=3)
        ttk.Label(r2, text="Output .nofs:", width=15, style="Sub.TLabel").pack(side=tk.LEFT)
        ttk.Entry(r2, textvariable=self.out_nofs).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        ttk.Button(r2, text="Save As...", command=self._browse_out_nofs).pack(side=tk.LEFT)

        r3 = ttk.Frame(box)
        r3.pack(fill=tk.X, pady=3)
        ttk.Label(r3, text="Temp/Stage Dir:", width=15, style="Sub.TLabel").pack(side=tk.LEFT)
        ttk.Entry(r3, textvariable=self.temp_dir).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        ttk.Button(r3, text="Browse...", command=self._browse_temp_dir).pack(side=tk.LEFT)

        r4 = ttk.Frame(box)
        r4.pack(fill=tk.X, pady=(6, 0))
        ttk.Checkbutton(r4, text="Also package Flat Manager .sfpk (--export-sfpk)", variable=self.export_sfpk).pack(side=tk.LEFT, padx=(0, 18))
        ttk.Checkbutton(r4, text="Store full 10-col LLSM (--store-llsm, required for Mandarin RynthV)", variable=self.store_llsm).pack(side=tk.LEFT)

    def _auto_fill_name_and_out(self, path_str: str) -> None:
        p = Path(path_str)
        stem = p.stem if p.is_file() else p.name
        clean = stem.replace("_", " ").strip()
        if not self.voice_name.get().strip():
            self.voice_name.set(f"{clean} STD")
        if not self.out_nofs.get().strip():
            out_dir = Path("D:/SilicaOut") if Path("D:/").exists() else (p.parent / "SilicaOut")
            self.out_nofs.set(str(out_dir / f"{stem}_STD.nofs"))

    def _browse_out_nofs(self) -> None:
        p = filedialog.asksaveasfilename(title="Save Output .nofs", defaultextension=".nofs", filetypes=[("SynthV R2 STD", "*.nofs")])
        if p:
            self.out_nofs.set(p)

    def _browse_temp_dir(self) -> None:
        p = filedialog.askdirectory(title="Select Temp / Staging Folder")
        if p:
            self.temp_dir.set(p)

    # -----------------------------------------------------------------
    # Build Controls & Live Console
    # -----------------------------------------------------------------
    def _build_controls_and_console(self) -> None:
        bar = ttk.Frame(self, padding=(14, 4))
        bar.pack(fill=tk.X)
        self.btn_build = ttk.Button(bar, text="Build R2 STD Voicebank", style="Accent.TButton", command=self._start_build)
        self.btn_build.pack(side=tk.LEFT)
        self.btn_cancel = ttk.Button(bar, text="Stop", state=tk.DISABLED, command=self._stop_build)
        self.btn_cancel.pack(side=tk.LEFT, padx=8)
        self.status_lbl = ttk.Label(bar, text="Ready.", foreground="#9ca3af")
        self.status_lbl.pack(side=tk.RIGHT)

        log_box = ttk.LabelFrame(self, text="Build Log", padding=6)
        log_box.pack(fill=tk.BOTH, expand=True, padx=14, pady=(2, 12))
        self.console = scrolledtext.ScrolledText(
            log_box, bg="#111318", fg="#d1d5db", insertbackground="#ffffff",
            font=("Consolas", 9), relief=tk.FLAT, wrap=tk.WORD, state=tk.DISABLED,
        )
        self.console.pack(fill=tk.BOTH, expand=True)

    def _append_log(self, line: str) -> None:
        self.console.configure(state=tk.NORMAL)
        self.console.insert(tk.END, line)
        self.console.see(tk.END)
        self.console.configure(state=tk.DISABLED)

    def _poll_log_queue(self) -> None:
        try:
            while True:
                msg = self._log_q.get_nowait()
                if msg == "__DONE_OK__":
                    self.btn_build.configure(state=tk.NORMAL)
                    self.btn_cancel.configure(state=tk.DISABLED)
                    self.status_lbl.configure(text="Build finished successfully!", foreground="#4ade80")
                elif msg.startswith("__DONE_ERR__:"):
                    self.btn_build.configure(state=tk.NORMAL)
                    self.btn_cancel.configure(state=tk.DISABLED)
                    self.status_lbl.configure(text=msg.split(":", 1)[1], foreground="#f87171")
                else:
                    self._append_log(msg)
        except queue.Empty:
            pass
        self.after(80, self._poll_log_queue)

    def _build_command(self) -> list[str]:
        out_path = self.out_nofs.get().strip()
        vname = self.voice_name.get().strip()
        if not out_path:
            raise ValueError("Please choose an Output .nofs file path.")
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)

        tab_idx = self.nb.index(self.nb.select())
        if tab_idx == 0:
            inp = self.core_input.get().strip()
            if not inp:
                raise ValueError("Please select a Core input file or folder.")
            cm = self.core_mode.get()
            if cm == "r1":
                cmd = [sys.executable, str(SCRIPT_DIR / "r1_to_r2_std_converter.py"), "--input", inp, "--output", out_path]
                if vname:
                    cmd += ["--name", vname]
                if self.export_sfpk.get():
                    cmd += ["--export-sfpk"]
                return cmd
            cmd = [sys.executable, str(SCRIPT_DIR / "silica_r2_builder.py"), "--output", out_path, "--pitch-mode", self.core_pitch_mode.get()]
            if cm == "svdb":
                cmd += ["--svdb", inp]
            else:
                cmd += ["--wav-dir", inp, "--language", self.core_lang.get(), "--phoneset", self.core_phoneset.get()]
            if vname:
                cmd += ["--name", vname]
            if self.store_llsm.get():
                cmd += ["--store-llsm"]
            if self.export_sfpk.get():
                cmd += ["--export-sfpk"]
            return cmd

        # Tab 2: Experimental Importers (strictly isolated script)
        inp = self.exp_input.get().strip()
        if not inp:
            raise ValueError("Please select an UTAU or VOCALOID input source.")
        em = self.exp_mode.get()
        cmd = [sys.executable, str(SCRIPT_DIR / "silica_exp_importers.py")]
        if em == "utau":
            cmd += ["utau", "--bank", inp, "--output", out_path, "--aligner", self.utau_aligner.get()]
            if self.utau_color.get().strip():
                cmd += ["--color", self.utau_color.get().strip()]
            if self.utau_extras.get():
                cmd += ["--include-extras"]
        elif em == "voc_ddi":
            cmd += ["vocaloid", "--ddi", inp, "--output", out_path, "--language", self.voc_lang.get()]
            if self.voc_reconstruct.get():
                cmd += ["--reconstruct"]
        else:
            cmd += ["vocaloid", "--raw", inp, "--output", out_path, "--language", self.voc_lang.get()]
            if self.voc_reconstruct.get():
                cmd += ["--reconstruct"]

        if vname:
            cmd += ["--name", vname]
        if self.store_llsm.get():
            cmd += ["--store-llsm"]
        if self.export_sfpk.get():
            cmd += ["--export-sfpk"]
        return cmd

    def _start_build(self) -> None:
        try:
            cmd = self._build_command()
        except Exception as exc:
            messagebox.showerror("Missing Input", str(exc))
            return

        self.console.configure(state=tk.NORMAL)
        self.console.delete("1.0", tk.END)
        self.console.configure(state=tk.DISABLED)
        self._append_log(f"> {' '.join(cmd)}\n\n")

        self.btn_build.configure(state=tk.DISABLED)
        self.btn_cancel.configure(state=tk.NORMAL)
        self.status_lbl.configure(text="Building voicebank...", foreground="#60a5fa")

        env = os.environ.copy()
        tdir = self.temp_dir.get().strip()
        if tdir:
            Path(tdir).mkdir(parents=True, exist_ok=True)
            env["TEMP"] = tdir
            env["TMP"] = tdir
        env["PYTHONUNBUFFERED"] = "1"

        def _worker() -> None:
            try:
                self._proc = subprocess.Popen(
                    cmd, cwd=str(SCRIPT_DIR), env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                )
                assert self._proc.stdout is not None
                for line in self._proc.stdout:
                    self._log_q.put(line)
                rc = self._proc.wait()
                self._proc = None
                if rc == 0:
                    self._log_q.put("\n[Silica GUI] Build completed cleanly!\n")
                    self._log_q.put("__DONE_OK__")
                else:
                    self._log_q.put(f"\n[Silica GUI] Process exited with code {rc}\n")
                    self._log_q.put(f"__DONE_ERR__:Build failed (exit code {rc})")
            except Exception as ex:
                self._proc = None
                self._log_q.put(f"\n[Silica GUI] Error: {ex}\n")
                self._log_q.put(f"__DONE_ERR__:{ex}")

        threading.Thread(target=_worker, daemon=True).start()

    def _stop_build(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
            except Exception:
                pass
            self._append_log("\n[Silica GUI] Build stopped by user.\n")


if __name__ == "__main__":
    app = SilicaGUI()
    app.mainloop()