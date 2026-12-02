# Silica Creator Architecture (v0.9.7)

## Multi-Target Crate Layout

```text
silica-development/
├── Cargo.toml
├── models/f0_estimator.onnx        # Embedded SwiftF0 ONNX pitch model
├── src/
│   ├── lib.rs                      # Headless core library (`silica_studio`)
│   ├── project.rs                  # 6-lang phone tables, .lab/.json I/O, sanitizer, coverage
│   ├── dsp.rs                      # Rayon DSP, silence trim, voice-color isolation, build pipeline
│   ├── swiftf0.rs                  # Embedded ONNX neural F0 estimator
│   ├── nofs.rs / sfpk.rs           # Donor-free R2 Standard .nofs v10 + .sfpk packager
│   ├── importer.rs                 # Native .nofs & .s5l decoder/resynthesizer
│   ├── addons.rs                   # Addon Platform v2 host (buttons, themes, hooks, runner)
│   ├── main.rs                     # GUI binary (`silica-studio`, windows_subsystem = "windows")
│   ├── ui.rs / audio.rs            # egui annotation editor & rodio playback
│   └── bin/silica-cli.rs           # Console binary (`silica-cli`: Headless CLI + MCP server)
└── addons/
    ├── silica-importers/           # VOCALOID (.ddi/.ddb) + UTAU (oto.ini) addon
    ├── silica-cli-mcp/             # CLI/MCP manifest + MCP client config examples
    └── silica-preview/             # Hybrid .SVP piano-roll UI + renderer + QA analyzer
```

## Why Two Binaries (`silica-studio` vs `silica-cli`)

- `silica-studio` (`Silica-Creator.exe`) uses `#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]` to prevent a console window from appearing on Windows. That detaches `stdin`/`stdout`.
- `silica-cli` (`silica-cli.exe`) compiles as a standard console binary sharing the exact same `silica_studio` core library (`src/lib.rs`), giving terminal scripts and `stdio` MCP clients clean JSON-RPC I/O and identical DSP output.

## DSP Pipeline Highlights (v0.9.5+)

- **Voice-Color Prefix Isolation:** Pitch groups with prefixes (e.g., `SG_C4`) retain their prefix after F0 auto-detection and only cross-backfill within the same voice-color prefix, preventing timbre flipping between Main and Voice Color layers.
- **Automatic Silence Trimming:** Leading/trailing silence beyond `0.25s` is trimmed (retaining `0.18s` padding) with matching phoneme boundary shifts, cutting `.nofs` size and build time up to ~4x on long-padded takes.
- **Loudness Targeting:** Default harmonic target is `-16.0 dBFS` for balanced studio output.

## SVP Preview & QA

- **Hybrid backend:** Uses the configured local R2 engine when available; otherwise the built-in Python fallback renders formant-weighted preview audio.
- **Fallback articulation:** Explicit ARPABET phonemes drive crisp stops, filtered fricatives, voiced bursts, and `br` breaths; `+` continuation notes reuse the prior vowel without a new onset.
- **Loudness and QA:** Preview output targets `-16.0 dBFS` RMS with a `0.70` peak ceiling (`-3.1 dBFS`); `analyze` reports RMS, peak, clipped samples, active speech, and frame-to-frame ZCR timbre jumps.
