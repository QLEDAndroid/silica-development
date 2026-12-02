# Silica Creator (v0.9.7)

Native Rust desktop editor, donor-free voicebank compiler, and extensible addon platform for **Synthesizer V Studio R2 Standard (`.nofs` v10 + `.sfpk`)** voicebanks.

> **Repository Note:** This private repository (`silica-development`) hosts both the core desktop application and private companion addons during active development. Public releases will ship strictly the core editor and open addon SDK.

## Key Features

- **6 Supported Languages:** Japanese (`romaji`, 41/42), English (`arpabet`, 47/48), Mandarin (`xsampa`, 57/59), Cantonese (`xsampa`, 115), Spanish (`xsampa`, 145), and Korean (`xsampa`, 33).
- **100% Donor-Free Native Rust Compiler:** Multi-threaded (Rayon) acoustic analysis, built-in **SwiftF0 Neural ONNX** pitch estimator (`Harmonic Refined` and `Native YIN` also selectable), automatic leading/trailing silence trimming with label boundary alignment, voice-color prefix isolation (e.g., `SG_C4` stays separate from `C4`), nearest-neighbor backfill, and `-16.0 dBFS` studio loudness targeting.
- **Annotation Editor:** Split waveform/spectrogram timeline, F0 pitch curve overlay, CJK system font fallback, Undo/Redo, coverage checker, batch filename label drafting, native `.nofs` (compressed & uncompressed) and `.s5l` importers, and one-click **Copy All** Build Log.
- **Addon Platform v2 (`addons/*/addon.json`):** Isolated subprocess addons can natively inject toolbar/menu/File-Import/Startup-Wizard buttons, runtime UI themes (**Settings → Theme**), and lifecycle hooks (`on_build_complete`) while keeping core Silica Creator safe.

## Companion Addons (Private Dev)

| Addon | Folder | Highlights |
|---|---|---|
| **External Importers** | `addons/silica-importers/` | Direct VOCALOID (`.ddi`/`.ddb`) & UTAU (`oto.ini`) import across all 6 languages; appears natively in **File** and **Startup Wizard**. |
| **Headless CLI & MCP** | `addons/silica-cli-mcp/` | Standalone `silica-cli` console binary + 15-tool JSON-RPC 2.0 `stdio` MCP server for AI agents (Claude Desktop, Cursor, Gemini CLI). |
| **Hybrid `.SVP` Previewer** | `addons/silica-preview/` | Lightweight SynthV-style `.svp` piano-roll UI + hybrid renderer (local R2 engine or built-in concatenative/formant fallback) + audio QA metrics + 2 themes. |

## Building from Source

```bash
# Build Desktop GUI
cargo build --release --bin silica-studio

# Build Headless CLI & MCP Server
cargo build --release --bin silica-cli
```

See `docs/ARCHITECTURE.md`, `docs/ADDONS.md`, and `AGENTS.md` for full technical documentation.
