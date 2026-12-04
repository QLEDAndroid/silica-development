# AGENTS.md - Silica Creator Engineering & AI Automation Guide

## Architectural Boundaries (Mandatory)
- **Strict Core vs. Addon Isolation**:
  - **Core (`src/`, `python/`, `models/`)**: Native Silica Creator desktop GUI, `.sldb`/`.s5db` project loader & editor, embedded pure-Rust v2 1D-CNN Neural Boundary Refiner (`src/boundary_refiner.rs` + `models/boundary_refiner.bin`), 100% donor-free R2 STD `.nofs` v10 + `.sfpk` compiler (`src/dsp.rs`, `src/nofs.rs`, `src/sfpk.rs`), Official R2 STD Benchmark CLI (`python/tools/benchmark_r2_std.py`), and Addon Platform v2 host (`src/addons.rs`). **Never** add VOCALOID `.ddi`/`.ddb` or UTAU `oto.ini` parsing to core.
  - **External Addons (`addons/`)**:
    - `addons/silica-importers/`: Direct VOCALOID V2–V5 (`.ddi`/`.ddb`, JP/EN/ZH/ES) and UTAU (`oto.ini`) importer addon.
    - `addons/silica-preview/`: SynthV-style `.svp` piano-roll preview tab.
    - `addons/silica-cli-mcp/`: Headless CLI + 15-tool MCP server (`src/bin/silica-cli.rs`).
- **Windows `cp932` Safety**: Keep all Python stdout/stderr logs strictly ASCII-safe.
- **No Local `cargo` Assumption**: Windows/Linux release binaries are built automatically by `.github/workflows/build-silica-studio.yml` on push to `main`.

## Module Map
- `src/project.rs`: `.sldb` (`silica-sldb-v1`), `.s5db`, `project.json`, and unlabelled `.wav`-only auto-draft project loader/creator; official 6-language UDE phoneme tables (including 145-symbol `es_xsampa_ude`).
- `src/boundary_refiner.rs` + `models/boundary_refiner.bin`: Pure-Rust embedded v2 1D-CNN (`SBR2`, 154 KB, `val_MAE=5.02 ms`, zero extra crates) for Native builds and unlabelled `.wav` auto-draft snapping.
- `src/dsp.rs` & `src/nofs.rs` & `src/sfpk.rs`: Native Rust R2 STD feature extraction (`LCOD72`, `Thumb32`, channel-aligned `bap5`, `-6.5 dB` parameter headroom, `concat_reg_fade=0.30`), `.nofs` v10 serializer, and `.sfpk` packer (with `version`, `vendor`, `profile.png`, `background.png`).
- `src/ui.rs` & `src/addons.rs`: Desktop GUI (Voicebank Settings + right-side selectable Build Log + Addons modal with Version/Vendor/Profile/Background fields).
- `python/silica_r2_builder.py` & `python/r1_to_r2_std_converter.py`: Reference Python R2 STD compiler (synced with `addons/silica-importers/`) calibrated to 11 official Dreamtonics R2 STD banks.
- `python/tools/benchmark_r2_std.py`: Official R2 STD Parity Benchmark CLI (`.nofs` / `.svpk` / `.sfpk` + optional `.wav` QA).

## AI Agent Closed-Loop Workflow (via MCP)
1. Inspect or create `.sldb` / `.s5db` projects via `silica-cli` / MCP (`run_addon` supports `version`, `vendor`, `profile_png`, `background_png`, `language`, `export_sfpk`).
2. Compile `.nofs` / `.sfpk` with Neural Boundary Refiner enabled (`neural_align: true`).
3. Score acoustic parity against official R2 STD references via `python/tools/benchmark_r2_std.py --target <bank.nofs> --ref <official_dir> [--wav <render.wav>]`.

## Vocal Modes & Loudness Anchor Sync (v1.5.0)

- **Yamine Renri R2 STD `voice_color_groups` Schema**: Implemented identically in `src/nofs.rs` (`build_root_config_x91`), `src/dsp.rs`, `src/project.rs` (`is_group_vocal_mode`, `save_project_manifest`), and `python/silica_r2_builder.py` / `r1_to_r2_std_converter.py`. `pt_group` contains base pitch layers only; `pitch_map`, `group_mapdir`, `pt_model`, and `unitsynth_embd` include all base + vocal mode groups; `default_group` is always the middle base pitch layer; nearest-neighbor diphone backfill is strictly partitioned per base/vocal-mode family.
- **Loudness Anchor Sync**: Both Python (`target_hrms_db = -20.0` at `-22.0 dBFS`) and Native Rust (`target_hdb = -20.6` at `-22.0 dBFS`) are anchored dead-center on the 11-bank official Dreamtonics R2 STD voiced mean (`-35.42 dB`).
- **CLI / MCP Flags**: `silica-cli build --voice-colors Soft,Dark` (`build_voicebank.voice_colors`), `silica-cli addons run ... --vocal-mode "Soft=path/to/bank.ddi"` (`run_addon.vocal_modes`).
