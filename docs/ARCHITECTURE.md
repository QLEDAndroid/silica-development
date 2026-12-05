# Silica Creator Architecture (v1.5.0)

## Multi-Target Crate Layout

```text
silica-development/
├── Cargo.toml
├── models/
│   ├── boundary_refiner.bin        # Embedded v2 1D-CNN boundary refiner (154 KB SBR2, 5.02 ms MAE)
│   └── f0_estimator.onnx           # Optional SwiftF0 ONNX neural pitch model
├── src/
│   ├── lib.rs                      # Headless core library (`silica_studio`)
│   ├── project.rs                  # 6-lang phone tables, .sldb/.s5db/.lab/.json I/O, sanitizer, coverage
│   ├── boundary_refiner.rs         # Pure-Rust v2 1D-CNN inference + unlabelled .wav auto-drafting
│   ├── dsp.rs                      # Rayon DSP, CheapTrick, BAP5/Rd, Mel-DCT64, thumb32, acoustic txtp, cl/br
│   ├── swiftf0.rs                  # Optional ONNX neural F0 estimator (linear-interpolated, unvoiced-gated)
│   ├── nofs.rs / sfpk.rs           # Donor-free R2 Standard .nofs v10 (separate FEFF rows) + .sfpk packager
│   ├── importer.rs                 # Native .nofs & .s5l decoder/resynthesizer
│   ├── addons.rs                   # Addon Platform v2 host (buttons, themes, hooks, async scanner/runner)
│   ├── main.rs                     # GUI binary (`silica-studio`, windows_subsystem = "windows")
│   ├── ui.rs / audio.rs            # egui annotation/Voice Color editor & rodio playback
│   └── bin/silica-cli.rs           # Console binary (`silica-cli`: Headless CLI + 15-tool MCP server)
├── python/
│   ├── silica_r2_builder.py        # Reference Python R2 STD builder (synced with addons/silica-importers)
│   ├── r1_to_r2_std_converter.py   # Reference R1->R2 converter & FEFF/LCOD/LLSM encoder
│   ├── boundary_refiner.py         # Reference Python v2 1D-CNN boundary refiner
│   └── tools/benchmark_r2_std.py   # 3-way Official R2 STD .nofs + .wav parity benchmark CLI
└── addons/
    ├── silica-importers/           # External VOCALOID (.ddi/.ddb) + UTAU (oto.ini) importer addon
    ├── silica-cli-mcp/             # CLI/MCP manifest + MCP client config examples
    └── silica-preview/             # Hybrid .SVP piano-roll UI + renderer + QA analyzer
```

## Why Two Binaries (`silica-studio` vs `silica-cli`)

- `silica-studio` (`Silica-Creator.exe`) uses `#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]` so no black console window opens on Windows, which detaches `stdin`/`stdout`.
- `silica-cli` (`silica-cli.exe`) compiles as a standard console binary sharing the exact same `silica_studio` core library (`src/lib.rs`), giving terminal scripts and `stdio` MCP clients clean JSON-RPC I/O and identical pure-Rust DSP output (~13s multi-pitch builds).

## Pure-Rust DSP Pipeline Highlights (v1.5.0)

- **1-to-1 Python DSP Parity in Native Rust**: Pre-STFT `200 Hz` high-pass auto-gain & 50% sustained-vowel dynamic leveling, parabolic sub-sample YIN F0 (default in both GUI and CLI), SVDBCreator-style `trimObstruentVoicing`, 10 ms leading-silence pre-attack, `3.0*T0` CheapTrick + quefrency lifter, Harmonic-Comb `BAP5` + breathiness-coupled `Rd`, exact `libllsm2` Mel-DCT64 projection/inverse, exact `thumb32` (`k=1..32 * 0.25`) Viterbi unit-selection basis, post-smoothing harmonic RMS calibration (`-21.9 dB` @ `-22.0 dBFS`), pure-unvoiced calibration & `h_mask` de-hissing, acoustic burst `.txtp` + trailing-silence `flag=0`, full 33-consonant `cl`/`br` matrix with glottal closure/onset tapers, and per-class clamped UDE duration ensemble.
- **Voice Color Isolation**: Pitch groups tagged as Voice Colors (or prefixed like `W_D4`, `C_D4`, `Flower_E4`) emit separate per-group `group_mapdir` & `pt_model` FEFF rows, keep base-only `pitch_map`/`pt_group`, and only cross-backfill missing diphones within their own expression family.
- **Automatic Silence Trimming**: Leading/trailing silence beyond `0.25s` is trimmed (retaining `0.18s` padding) with matching phoneme boundary shifts, cutting `.nofs` size and build time up to ~4x on long-padded takes.

## SVP Preview & QA

- **Hybrid backend**: Uses the configured local R2 engine when available; otherwise the built-in Python fallback renders formant-weighted preview audio.
- **Fallback articulation**: Explicit ARPABET/Romaji phonemes drive crisp stops, filtered fricatives, voiced bursts, and `br` breaths; `+` continuation notes reuse the prior vowel without a new onset.
- **Render QA**: `benchmark_r2_std.py` supports 3-way `.wav` render QA (Peak, Clips, Active Median, 6-band spectral balance, sharp dip count, and `Match/100` vs reference).
