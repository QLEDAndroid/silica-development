# Silica Creator Roadmap

## Completed (v0.3.0 - v1.5.0)

- [x] **v0.3.0 - v0.6.6:** Native Rust GUI (`eframe`), SVDBCreator-style 2-pane editor, donor-free R2 `.nofs` v10 + `.sfpk` compiler, live RynthV synthesis verification, smart `cl`/`br` fallback, multi-pitch backfill.
- [x] **v0.7.0 - v0.8.2:** Multi-threaded Rayon DSP, Audio Output Device selector, embedded SwiftF0 Neural ONNX pitch estimator, compressed `predictor8` `.lcod` & `.s5l` importers.
- [x] **v0.9.0 - v0.9.7:** 16 kHz `bap5` OLA resynthesis, 6-language support (JP/EN/ZH/YUE/ES/KO), CJK font fallback, voice-color prefix preservation (`SG_C4`), **Addon Platform v2**, standalone **`silica-cli`** Headless CLI + 15-tool MCP server, and **Silica Studio** native Rust `.svp` piano-roll tab.
- [x] **v1.2.0 - v1.2.4:** Per-frame CheapTrick `q * f0 < 0.75` lifter, UTAU Path B vowel-release cleanup, bidirectional voiced harmonic-RMS stabilizer, and High-Detail LLSM Mode (`--store-llsm`) 24 kHz DSP fixes.
- [x] **v1.3.0 - v1.4.0:** Pure-NumPy **Neural Boundary Refiner** upgraded to **v2 3-layer 1D-CNN** (`5.02 ms` MAE, `87.4% <= 10 ms`, `143.6 KB`, trained on 11 R2 STD banks), neutral `pt_model`, clean 2048-pt Hann `bap5`, 5-frame voiced temporal smoothing, and anti-`ART->STA->ART` timbre-shift guards.
- [x] **v1.4.1 - v1.4.9:** Full **VOCALOID2** (`.ddi`/`.ddb`, `format_ver=2`) support (`32 KB` `SND ` search, exact `4+n+4` `t3` boundary decoding, `pad_fr=0`, `active_end`), Japanese palatal `i`-row restoration (`ki/mi/ni/ri/hi/bi/pi/gi/di/ti/fi`), vowel-only `15 ms` anti-click `release_taper`, bank-adaptive loudness pitch centering, and **official Dreamtonics R2 STD headroom** (`-22.0 dBFS` unified across Native, UTAU, and VOCALOID).
- [x] **v1.5.0:** Editable **Vendor**, **Profile Image (`profile.png`)**, and **Background Image (`background.png`)** across Native GUI, Addons GUI, `silica-cli`/MCP, and Python importers; right-side resizable **Build Log** with manual text selection, `Ctrl+A`, and **Clear Log**.

## Upcoming

- [ ] **Synthesizer V Vocal Modes / Voice Color Presets:** Map prefixed groups (e.g., `SG_C4`) to selectable Vocal Mode presets in Synthesizer V's Voice panel (`group_mapdir` / `voice_color_groups`).
- [ ] **Public Core Repository Release:** Split clean core `Silica Creator` + open Addon SDK into a dedicated public GitHub repository while keeping private addons in `silica-development`.
- [ ] **Batch Acoustic QA Dashboard:** Automated per-group F0 outlier and timbre consistency checks via `silica-cli`.
