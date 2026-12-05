# Silica Creator (v1.5.0)

Native, cross-platform Rust (`eframe 0.29`) desktop voicebank editor, **100% donor-free Synthesizer V Studio R2 Standard (`.nofs` v10 + `.sfpk`)** compiler across 6 languages (`japanese`, `english`, `mandarin`, `cantonese`, `spanish`, `korean`), and **Addon Platform v2** host.

## Key Features
- **Pure-Rust High-Speed R2 STD Compiler (`src/dsp.rs`, `src/nofs.rs`, `src/sfpk.rs`)**: Compiles `.wav` + `.lab`/`.json` (or unlabelled `.wav`-only folders) directly into valid R2 STD `.nofs` v10 + `.sfpk` voicebanks in ~13s on multi-pitch banks (~3.6x faster than Python) with zero donor files and full DSP/UDE/unit-selection parity.
- **Voice Colors (SynthV Studio 1 Expression Groups)**: Full multi-expression support (`N_D4`, `C_D4`, `W_D4`, or cross-bank Voice Colors) using official separate per-group `group_mapdir` & `pt_model` FEFF rows, inline group rename, `.nofs` alias editing with duplicate-alias protection, `+ Import Color Folder...`, and isolated per-color diphone backfill.
- **Embedded Pure-Rust v2 1D-CNN Neural Boundary Refiner (`src/boundary_refiner.rs` + `models/boundary_refiner.bin`)**: 154 KB `SBR2` weights (`5.02 ms` val MAE across 11 official R2 STD banks) fused with unlabelled `.wav` auto-drafting and full 6-language phoneme classification (including all 30 Spanish phonemes).
- **Silica `.sldb` Project Format (`silica-sldb-v1`)**: Clean JSON project manifest (`<VoiceName>.sldb` + `wav/<Pitch>/` + reclist filenames) storing `version`, `vendor`, `profile_png`, `background_png`, `phone_table`, and `sub_libraries` (`pitch`, `is_default`, `is_vocal_mode`, `alias`), fully backward-compatible with SVDBCreator `.s5db` and legacy `project.json`.
- **Voicebank Metadata & Artwork Editor**: Edit **Name**, **Version**, **Vendor**, **Profile PNG**, and **Background PNG** across Native mode, Addons modal, CLI, and MCP (with Shift-JIS/UTF-8 `character.txt`/`character.yaml` + BMP-to-PNG auto-fill in the UTAU importer).
- **Official 11-Bank R2 STD Calibration & Benchmark CLI (`python/tools/benchmark_r2_std.py`)**: Calibrated against 11 official Dreamtonics R2 STD banks (`100.0/100` binary parity on Native Rust), with 3-way `.nofs`/`.svpk`/`.sfpk` + `.wav` render QA benchmarking.
- **Resizable Right-Side Build Log**: Full-height selectable monospace log (`Ctrl+A` / drag-select / copy) with **Clear Log** and **Hide**.
- **Addon Platform v2**: Dynamically discovers external plugins from `./addons/<name>/addon.json`.

## Companion Addons (External — Not Built Into Core)
1. **`addons/silica-importers/` (v1.5.0)**: External VOCALOID V2–V5 (`.ddi`/`.ddb`, including Japanese, English, Mandarin, and Spanish, with real `br1`–`br5` breath preservation) and UTAU (`oto.ini`) direct importer addon with musical pitch grouping (`G3`, `D4`, `G4`, `B4`), `±2.5 st` pitch-coherent VCV chaining, Japanese/CJK UTAU Voice Color scanning/romanization (`--scan-colors`, `--base-color`, `--color-alias`), reclist filenames, and `.sldb` project export.
2. **`addons/silica-preview/`**: Native Rust SynthV-style `.svp` piano-roll workspace tab (`Silica Studio`).
3. **`addons/silica-cli-mcp/` (`src/bin/silica-cli.rs`)**: Standalone headless CLI (`silica-cli`) and 15-tool JSON-RPC 2.0 `stdio` MCP server.

## Building from Source
```bash
# Build Desktop GUI
cargo build --release --bin silica-studio

# Build Headless CLI & MCP Server
cargo build --release --bin silica-cli
```

## Voice Colors (Yamine Renri R2 STD Expression Groups)

Silica Creator supports multi-expression **Voice Colors** (selectable in Synthesizer V Studio 1 under **Note Properties -> Expression Group**) across all three workflows:

- **Native Rust Mode**: Toggle any group between **Base** and **Voice Color** in the right-hand Build Inspector (persisted as `is_vocal_mode` + `alias` in `.sldb`), rename groups inline, import extra color folders via **+ Import Color Folder...**, or pass `--voice-colors Soft,Dark` via `silica-cli` / MCP.
- **External VOCALOID Importer Addon**: Merge multiple standalone VOCALOID `.ddi`/`.ddb` voicebanks (e.g., Main + `Soft` + `Dark` or cross-bank colors) into a single multi-color R2 STD `.nofs`/`.sfpk` (or editable `.sldb` project) via the **Voice Colors (Optional)** list in the Addons modal or repeatable `--vocal-mode "Soft=path/to/soft.ddi"`.
- **External UTAU Importer Addon**: Automatically scans Henkan-style multi-color subfolders inside one UTAU bank (`--scan-colors`), lets you toggle **Main / Color** (`--base-color`) and edit aliases (`--color-alias`), auto-fills `character.txt`/`character.yaml` metadata & BMP/PNG icons, and merges additional standalone UTAU banks via `--vocal-mode "ColorName=path/to/bank"`.
