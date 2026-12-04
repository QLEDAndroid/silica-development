# Silica Creator Roadmap

## Completed (v0.3.0 - v1.5.0)
- 100% donor-free Synthesizer V Studio R2 Standard `.nofs` v10 + `.sfpk` compiler in both Native Rust and Python across 6 languages (`japanese`, `english`, `mandarin`, `cantonese`, `spanish`, `korean`).
- Addon Platform v2 (`./addons/<name>/addon.json`) with external `silica-importers` (VOCALOID V2–V5 & UTAU), `silica-preview` (Silica Studio `.svp` tab), and `silica-cli-mcp` (15-tool MCP server).
- Pure-Rust embedded v2 1D-CNN Neural Boundary Refiner (`models/boundary_refiner.bin`, `5.02 ms` MAE) fused with unlabelled `.wav`-only folder auto-drafting.
- Official 11-bank Dreamtonics R2 STD calibration (`bap5`, interior-only `spec64` smoothing, adaptive 8–22 kHz air, consonant-to-vowel balance, `-6.5 dB` parameter headroom) + standalone `benchmark_r2_std.py` parity CLI (`.nofs`/`.svpk`/`.sfpk` + `.wav`).
- Full editable **Version**, **Vendor**, **Profile PNG**, and **Background PNG** across Native mode, Addons modal, CLI, and MCP.
- Unified Silica `.sldb` (`silica-sldb-v1`) JSON project format (`<VoiceName>.sldb` + `wav/<Pitch>/` + reclist filenames), musical pitch grouping (`G3/D4/G4/B4`), and `±2.5 st` pitch-coherent VCV chaining.
- Resizable right-side selectable Build Log (`Clear Log`, `Ctrl+A`, drag-select).

## Upcoming
- **Vocal Modes (Yamine Renri R2 STD `voice_color_groups` style)** across all modes:
  - Native Rust Mode: per-group Vocal Mode tagging & `.nofs` multi-color compilation directly from `.sldb` projects.
  - External VOCALOID Importer Addon: merge multiple standalone `.ddi`/`.ddb` voice colors (e.g., Original + Soft + Dark + Sweet) into one multi-color R2 STD `.nofs`/`.sfpk`.
  - External UTAU Importer Addon: Henkan-style voice-color subfolder auto-mapping and UI override.
- Continued official R2 STD parity tuning guided by `benchmark_r2_std.py` scorecards.

### Completed in v1.5.0
- [x] **Vocal Modes (Yamine Renri R2 STD `voice_color_groups`)** across Native Rust core/UI/CLI/MCP, Python builder, External VOCALOID Importer (`--vocal-mode` multi-bank merging), and External UTAU Importer.
- [x] **Python <-> Native Rust Loudness Anchor Sync** centered on the 11-bank official Dreamtonics R2 STD `-35.42 dB` baseline.
