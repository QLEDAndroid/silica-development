# Silica Creator (v1.5.0)

Native, cross-platform Rust (`eframe 0.29`) desktop voicebank editor, **100% donor-free Synthesizer V Studio R2 Standard (`.nofs` v10 + `.sfpk`)** compiler across 6 languages (`japanese`, `english`, `mandarin`, `cantonese`, `spanish`, `korean`), and **Addon Platform v2** host.

## Key Features
- **Native Rust R2 STD Compiler (`src/dsp.rs`, `src/nofs.rs`, `src/sfpk.rs`)**: Compiles `.wav` + `.lab`/`.json` (or unlabelled `.wav`-only folders) directly into valid R2 STD `.nofs` v10 + `.sfpk` voicebanks with zero donor files required.
- **Embedded Pure-Rust v2 1D-CNN Neural Boundary Refiner (`src/boundary_refiner.rs` + `models/boundary_refiner.bin`)**: 154 KB `SBR2` weights (`5.02 ms` val MAE across 11 official R2 STD banks) fused with unlabelled `.wav` auto-drafting and full 6-language phoneme classification (including all 30 Spanish phonemes).
- **Silica `.sldb` Project Format (`silica-sldb-v1`)**: Clean JSON project manifest (`<VoiceName>.sldb` + `wav/<Pitch>/` + reclist filenames) storing `version`, `vendor`, `profile_png`, `background_png`, `phone_table`, and `sub_libraries` (`pitch`, `is_default`, `is_vocal_mode`), fully backward-compatible with SVDBCreator `.s5db` and legacy `project.json`.
- **Voicebank Metadata & Artwork Editor**: Edit **Name**, **Version**, **Vendor**, **Profile PNG**, and **Background PNG** across Native mode, Addons modal, CLI, and MCP.
- **Official 11-Bank R2 STD Calibration & Benchmark CLI (`python/tools/benchmark_r2_std.py`)**: Calibrated against 11 official Dreamtonics R2 STD banks (`BAP5`, interior `spec64` smoothness, 8–22 kHz air, consonant-to-vowel balance, `concat_reg_fade`), with a standalone `.nofs` / `.svpk` / `.sfpk` + `.wav` parity benchmark CLI.
- **Resizable Right-Side Build Log**: Full-height selectable monospace log (`Ctrl+A` / drag-select / copy) with **Clear Log** and **Hide**.
- **Addon Platform v2**: Dynamically discovers external plugins from `./addons/<name>/addon.json`.

## Companion Addons (External — Not Built Into Core)
1. **`addons/silica-importers/` (v1.5.0)**: External VOCALOID V2–V5 (`.ddi`/`.ddb`, including Japanese, English, Mandarin, and Spanish) and UTAU (`oto.ini`) direct importer addon with musical pitch grouping (`G3`, `D4`, `G4`, `B4`), `±2.5 st` pitch-coherent VCV chaining, reclist filenames, and `.sldb` project export.
2. **`addons/silica-preview/`**: Native Rust SynthV-style `.svp` piano-roll workspace tab (`Silica Studio`).
3. **`addons/silica-cli-mcp/` (`src/bin/silica-cli.rs`)**: Standalone headless CLI (`silica-cli`) and 15-tool JSON-RPC 2.0 `stdio` MCP server.

## Building from Source
```bash
# Build Desktop GUI
cargo build --release --bin silica-studio

# Build Headless CLI & MCP Server
cargo build --release --bin silica-cli
```
