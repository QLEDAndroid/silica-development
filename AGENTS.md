# AGENTS.md - Silica Creator Engineering & AI Automation Guide

## Architectural Boundaries (Mandatory)
- **Strict Core vs. Addon Isolation**:
  - **Core (`src/`, `python/`, `models/`)**: Native Silica Creator desktop GUI, `.sldb`/`.s5db` project loader & editor, embedded pure-Rust v2 1D-CNN Neural Boundary Refiner (`src/boundary_refiner.rs` + `models/boundary_refiner.bin`), 100% donor-free pure-Rust R2 STD `.nofs` v10 + `.sfpk` compiler (`src/dsp.rs`, `src/nofs.rs`, `src/sfpk.rs`), Official R2 STD Benchmark CLI (`python/tools/benchmark_r2_std.py`), and Addon Platform v2 host (`src/addons.rs`). **Never** add VOCALOID `.ddi`/`.ddb` or UTAU `oto.ini` parsing to core.
  - **External Addons (`addons/`)**:
    - `addons/silica-importers/`: Direct VOCALOID V2–V5 (`.ddi`/`.ddb`, JP/EN/ZH/ES, real `br1`–`br5` breath mapping) and UTAU (`oto.ini`, `--scan-colors`, `--base-color`, `--color-alias`, `character.txt`/`character.yaml` auto-fill) importer addon.
    - `addons/silica-preview/`: SynthV-style `.svp` piano-roll preview tab.
    - `addons/silica-cli-mcp/`: Headless CLI + 15-tool MCP server (`src/bin/silica-cli.rs`).
- **Windows `cp932` Safety**: Keep all Python stdout/stderr logs strictly ASCII-safe (`ensure_ascii=True` for JSON pipes).
- **No Local `cargo` Assumption**: Windows/Linux release binaries are built automatically by `.github/workflows/build-silica-studio.yml` on push to `main`.
- **Version Discipline**: Keep version at `1.5.0` unless explicitly asked to bump.

## Module Map
- `src/project.rs`: `.sldb` (`silica-sldb-v1`), `.s5db`, `project.json`, and unlabelled `.wav`-only auto-draft project loader/creator; official 6-language UDE phoneme tables (including 145-symbol `es_xsampa_ude`); inline group rename & Voice Color / alias persistence.
- `src/boundary_refiner.rs` + `models/boundary_refiner.bin`: Pure-Rust embedded v2 1D-CNN (`SBR2`, 154 KB, `val_MAE=5.02 ms`, zero extra crates) for Native builds and unlabelled `.wav` auto-draft snapping.
- `src/dsp.rs`, `src/swiftf0.rs`, `src/nofs.rs`, `src/sfpk.rs`: Pure-Rust R2 STD compiler with full Python parity — pre-STFT `200 Hz` high-pass auto-gain & 50% vowel leveling, parabolic YIN default (`HarmonicRefined`) + linear-interpolated `SwiftF0Onnx` option, `trimObstruentVoicing`, 10 ms leading-silence pre-attack, `3.0*T0` CheapTrick + quefrency lifter, Harmonic-Comb `BAP5` + breathiness-coupled `Rd`, exact `libllsm2` Mel-DCT64 projection/inverse, exact `thumb32` (`k=1..32 * 0.25`) unit-selection basis, post-smoothing harmonic RMS calibration (`target_hdb = -21.9`), pure-unvoiced calibration & `h_mask` de-hissing, acoustic burst `.txtp` + trailing-silence `flag=0`, full 33-consonant `cl`/`br` matrix with glottal closure/onset tapers, per-class clamped UDE duration ensemble, and official FEFF `` config (`concat_force_ct=0`, `concat_reg_fade=0.5`, `voc_chanfreq=[2000,4000,8000]`, `res_db_ceil=9.0`).
- `src/ui.rs` & `src/addons.rs`: Desktop GUI (Voicebank Settings, Voice Color toggles/aliases/rename/`+ Import Color Folder...`, right-side selectable Build Log, and Addons modal with UTAU `--scan-colors` table and character metadata auto-fill).
- `python/silica_r2_builder.py` & `python/r1_to_r2_std_converter.py`: Reference Python R2 STD compiler (synced with `addons/silica-importers/`) calibrated to 11 official Dreamtonics R2 STD banks.
- `python/tools/benchmark_r2_std.py`: Official R2 STD 3-Way Parity Benchmark CLI (`--target`, `--target2`, `--official-dir`, `--wav`, `--wav2`, `--ref-wav`).

## AI Agent Closed-Loop Workflow (via MCP)
1. Inspect or create `.sldb` / `.s5db` projects via `silica-cli` / MCP (`run_addon` supports `version`, `vendor`, `profile_png`, `background_png`, `language`, `export_sfpk`, `vocal_modes`).
2. Compile `.nofs` / `.sfpk` with Neural Boundary Refiner enabled (`neural_align: true`, default parabolic YIN `harmonic`).
3. Score acoustic & render parity against official R2 STD references via `python/tools/benchmark_r2_std.py --target <py.nofs> --target2 <rust.nofs> --official-dir <official_dir> [--wav <py.wav> --wav2 <rust.wav> --ref-wav <ref.wav>]`.

## Voice Colors & Official FEFF Schema (v1.5.0)
- **Official Yamine Renri R2 STD `voice_color_groups` Schema**: Verified directly against official `yamine_renri.nofs` raw `` FEFF rows and implemented identically in `src/nofs.rs` and `python/r1_to_r2_std_converter.py`:
  - Emit **one separate 3-element `group_mapdir` row per group** (`[label, dir, ""]`) and **one separate 2-element `pt_model` row per group** (`[label, "pt_model_i"]`).
  - `pitch_map` and `pt_group` contain **base pitch layers only**; `group_priority` lists base layers center-outward followed by Voice Color groups; `default_group` is always the middle base pitch layer.
  - Nearest-neighbor diphone backfill is strictly partitioned per base/Voice Color family (`__BASE__` vs `VC:<COLOR>`).
