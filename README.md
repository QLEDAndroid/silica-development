# Silica Creator (v1.5.0)

Native Rust desktop editor, donor-free voicebank compiler, and extensible addon platform for **Synthesizer V Studio R2 Standard (`.nofs` v10 + `.sfpk`)** voicebanks.

> **Repository Note:** This private repository (`silica-development`) hosts both the core desktop application and private companion addons during active development. Public releases will ship strictly the core editor and open addon SDK.

## Key Features

- **6 Supported Languages:** Japanese (`romaji`, 41/42), English (`arpabet`, 47/48), Mandarin (`xsampa`, 57/59), Cantonese (`xsampa`, 115), Spanish (`xsampa`, 145), and Korean (`xsampa`, 33).
- **100% Donor-Free Native Rust & Python Compilers:** Multi-threaded (Rayon) acoustic analysis, built-in **SwiftF0 Neural ONNX** pitch estimator (`Harmonic Refined` and `Native YIN` also selectable), automatic leading/trailing silence trimming with label alignment, voice-color prefix isolation (e.g., `SG_C4` stays separate from `C4`), nearest-neighbor diphone backfill, and **official Dreamtonics R2 STD headroom calibration** (`-22.0 dBFS` default, `+10..+12 dB` Loudness & `+1.0` Tension safe without clipping).
- **Vendor & Voicebank Artwork Editor (All Modes):** Edit `.vendor` metadata and bundle `profile.png` (avatar) and `background.png` (standing artwork) into `.sfpk` installers directly from Native Voicebank Settings, the Addons modal, and `silica-cli` / MCP.
- **Annotation Editor & Right-Side Selectable Build Log:** Split waveform/spectrogram timeline, F0 pitch curve overlay, CJK system font fallback, Undo/Redo, coverage checker, batch filename label drafting, native `.nofs` (compressed & uncompressed) and `.s5l` importers, and a resizable right-side **Build Log** with full manual text selection, `Ctrl+A` Select All, and **Clear Log**.
- **Addon Platform v2 (`addons/*/addon.json`):** Isolated subprocess addons can natively inject toolbar/menu/File-Import/Startup-Wizard buttons, runtime UI themes (**Settings -> Theme**), and lifecycle hooks (`on_build_complete`) while keeping core Silica Creator safe.

## Companion Addons (Private Dev)

| Addon | Folder | Highlights |
|---|---|---|
| **Voicebank Importers (v1.5.0)** | `addons/silica-importers/` | Direct VOCALOID V2/V3/V4/V5 (`.ddi`/`.ddb`) & UTAU (`oto.ini`) import across all 6 languages, exact V2 `4+n+4` `t3` boundary decoding, JP `i`-row palatal mapping, pure-NumPy **v2 1D-CNN Neural Boundary Refiner** (`5.02 ms` MAE), and editable project export (`Create Project`). |
| **Headless CLI & MCP** | `addons/silica-cli-mcp/` | Standalone `silica-cli` console binary + 15-tool JSON-RPC 2.0 `stdio` MCP server for AI agents (Codex CLI, Claude Desktop, Cursor, Gemini CLI) with `--vendor`, `--profile`, and `--background` support. |
| **Silica Studio (`.SVP` Preview)** | `addons/silica-preview/` | Native Rust SynthV-style `.svp` piano-roll workspace tab with diphone coarticulation + exact `libllsm2` minimum-phase `.nofs` vocoder + audio QA metrics. |

## Building from Source

```bash
# Build Desktop GUI
cargo build --release --bin silica-creator

# Build Headless CLI & MCP Server
cargo build --release --bin silica-cli
```

See `docs/ARCHITECTURE.md`, `docs/DSP_AND_TUNING.md`, `docs/ADDONS.md`, and `AGENTS.md` for full technical documentation.
