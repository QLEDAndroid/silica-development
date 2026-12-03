# AGENTS.md - Silica Creator Engineering & AI Automation Guide

This repository (`silica-development`) is the active development workspace for **Silica Creator** (v1.5.0).

## Architectural Boundaries (Mandatory)

1. **Strict Core vs. Addon Isolation:**
   - Never merge VOCALOID (`.ddi`/`.ddb`), UTAU (`oto.ini`), Neural Boundary Refiner (`boundary_refiner.*`), `.svp` preview rendering, or MCP server logic into `src/main.rs` or `src/ui.rs`.
   - Core GUI (`src/main.rs`, `src/ui.rs`, `src/audio.rs`) compiles with `#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]` so no console window opens on Windows.
   - Core headless library (`src/lib.rs`) re-exports only GUI-free modules: `addons`, `dsp`, `importer`, `nofs`, `project`, `sfpk`, `swiftf0`. Keep all 7 modules free of `eframe`, `egui`, `rfd`, and `rodio`.
   - Headless CLI & MCP server live exclusively in `src/bin/silica-cli.rs` (console subsystem, native `stdin`/`stdout` JSON-RPC 2.0).
2. **Windows `cp932` Console Safety:**
   - Keep all Python `print()` / progress log strings strictly ASCII (never emit em-dashes or non-ASCII symbols to stdout).
3. **Clean UI Copy:**
   - Keep user-facing UI labels free of internal jargon or third-party branding.
4. **Private Addon Hygiene:**
   - All companion addons live under `addons/` (`silica-importers`, `silica-cli-mcp`, `silica-preview`) and are packaged as separate GitHub Actions artifacts so a future public core repo only needs core `src/` + `docs/ADDONS.md`.

## Module Map

- `src/main.rs` - Desktop GUI entry point, CJK font loading, base dark theme.
- `src/lib.rs` - Headless Rust crate root shared by `silica-cli`.
- `src/ui.rs` - Timeline/waveform/spectrogram editor, Startup Wizard, right-side selectable Build Log (`Clear Log`, `Ctrl+A`), Vendor/Profile/Background UI fields (Native + Addons), Addon Platform v2 UI host.
- `src/addons.rs` - Addon Platform v2 manifest parser (`AddonManifest`, `AddonUiButton`, `AddonTheme`, `AddonHook`), template expansion, cross-platform binary resolution, isolated subprocess runner passing `--vendor`, `--profile`, `--background`.
- `src/project.rs` - Project/manifest/label I/O (`.lab` & `.json`), 6-language phoneme inventories, Japanese-only `n -> N` sanitizer, coverage checker, filename label drafter.
- `src/dsp.rs` - Rayon-parallel analysis, YIN / Harmonic / SwiftF0 ONNX F0 estimation, official R2 headroom (`-22.5 dB` @ `-22.0 dBFS`), custom `.vendor` emission, `.nofs` + `.sfpk` orchestration.
- `src/nofs.rs` & `src/sfpk.rs` - Donor-free R2 Standard `.nofs` v10 writer & `.sfpk` packager with optional `profile.png` + `background.png` bundling (`config.json` flags).
- `src/importer.rs` - Pure-Rust `.nofs` (compressed AR(2) `predictor8` `.lcod` + uncompressed `0x88`) and `.s5l` importer with 16 kHz `bap5` OLA resynthesis.
- `src/swiftf0.rs` - Embedded `models/f0_estimator.onnx` neural pitch estimator (`ort` without `copy-dylibs`).
- `src/bin/silica-cli.rs` - Headless CLI + 15-tool MCP server (`silica-cli mcp`) supporting `--vendor`, `--profile`, `--background`.
- `addons/silica-importers/` - VOCALOID V2/V3/V4/V5 & UTAU direct importer (`silica_exp_importers.py`), scratch R2 compiler (`silica_r2_builder.py`), and pure-NumPy v2 1D-CNN Neural Boundary Refiner (`boundary_refiner.py`, `train_boundary_refiner.py`, `boundary_refiner.npz`).

## AI Agent Closed-Loop Workflow (via MCP)

Agents connected to `silica-cli mcp` can inspect, fix, build, render, and verify voicebanks autonomously:
1. `inspect_project` / `list_warnings` / `check_coverage` / `sanitize_preview`
2. `inspect_sample` / `edit_sample_labels` / `draft_labels`
3. `build_voicebank` (`.nofs` + `.sfpk` with optional `vendor`, `profile_png`, `background_png`)
4. `inspect_nofs` (verify group count, size, tables)
5. `render_svp_preview` + `analyze_render` (render test `.svp` bars and inspect RMS/Peak dBFS, clips, active speech %, and spectral timbre jumps)
