# Silica Creator Roadmap

## Completed (v0.3.0 – v0.9.7)

- [x] **v0.3.0 – v0.6.6:** Native Rust GUI (`eframe`), SVDBCreator-style 2-pane editor, mLabeler controls, donor-free R2 `.nofs` v10 + `.sfpk` compiler, live RynthV synthesis verification, smart `cl`/`br` fallback, multi-pitch backfill.
- [x] **v0.7.0 – v0.8.2:** Multi-threaded Rayon DSP, Audio Output Device selector, embedded SwiftF0 Neural ONNX pitch estimator, compressed `predictor8` `.lcod` & `.s5l` importers.
- [x] **v0.9.0 – v0.9.4:** 16 kHz `bap5` OLA resynthesis, reclist-style import naming, 6-language support (JP/EN/ZH/YUE/ES/KO) across core & addons, CJK system font fallback, smart auto-fit for long takes.
- [x] **v0.9.5:** Voice-color prefix preservation (`SG_C4` isolated from `C4`), automatic leading/trailing silence trimming (~4x smaller `.nofs`), `-16.0 dBFS` loudness lift, Build Log **Copy All** button.
- [x] **v0.9.6 – v0.9.7:** **Addon Platform v2** (toolbar/menu/file-import/wizard buttons, runtime UI themes, `on_build_complete` hooks), standalone **`silica-cli`** Headless CLI + 15-tool MCP server, **Hybrid `.SVP` Previewer** (`addons/silica-preview/`), and native v2 upgrades for all 3 addons.

## Upcoming

- [ ] **Synthesizer V Vocal Modes / Voice Color Presets:** Map prefixed groups (e.g., `SG_C4`) to selectable Vocal Mode presets in Synthesizer V's Voice panel (`group_mapdir` / `voice_color_groups`).
- [ ] **Public Core Repository Release:** Split clean core `Silica Creator` + open Addon SDK into a dedicated public GitHub repository while keeping private addons in `silica-development`.
- [ ] **Batch Acoustic QA Dashboard:** Automated per-group F0 outlier and timbre consistency checks via `silica-cli`.
