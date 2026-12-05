# Silica Creator Roadmap

## Completed (v0.3.0 - v1.5.0)
- **100% Donor-Free Pure-Rust R2 STD Compiler (`v1.5.0`)**: Full 1-to-1 DSP/UDE/unit-selection parity with Python (`100.0/100` official 11-bank binary parity, ~13s multi-pitch builds, 3.6x faster than Python) across 6 languages (`japanese`, `english`, `mandarin`, `cantonese`, `spanish`, `korean`).
- **Voice Colors (SynthV Studio 1 Expression Groups)** verified live across Native Rust GUI/CLI/MCP, External VOCALOID Importer (multi-bank `--vocal-mode` merging), and External UTAU Importer (`--scan-colors`, `--base-color`, `--color-alias`, Japanese/CJK romanization, `character.txt`/`character.yaml` + BMP->PNG auto-fill), using exact official separate per-group `group_mapdir` & `pt_model` FEFF rows.
- **Official R2 STD Audio Quality Parity**: Harmonic-Comb Valley-to-Peak `BAP5` + breathiness-coupled `Rd`, `libllsm2` Mel-DCT64 projection/inverse, exact `thumb32` (`k=1..32 * 0.25`) Viterbi basis, `trimObstruentVoicing`, parabolic YIN default + fixed `SwiftF0Onnx`, acoustic burst `.txtp` + trailing-silence `flag=0`, clamped UDE consonant durations, full 33-consonant `cl`/`br` with glottal tapers, real VOCALOID `br1`–`br5` breath preservation, and official engine params (`concat_force_ct=0`, `concat_reg_fade=0.5`, `voc_chanfreq=[2000,4000,8000]`, `res_db_ceil=9.0`).
- **Embedded Pure-Rust v2 1D-CNN Neural Boundary Refiner** (`models/boundary_refiner.bin`, `5.02 ms` MAE) fused with unlabelled `.wav`-only folder auto-drafting.
- **Addon Platform v2** (`./addons/<name>/addon.json`) with external `silica-importers`, `silica-preview` (Silica Studio `.svp` tab), and `silica-cli-mcp` (15-tool MCP server).
- **Unified Silica `.sldb` (`silica-sldb-v1`) Project Format** with full metadata/artwork editor (`Version`, `Vendor`, `Profile PNG`, `Background PNG`), inline group rename, `.nofs` alias editing, `+ Import Color Folder...`, and resizable selectable Build Log.
- **Official 3-Way Parity Benchmark CLI (`python/tools/benchmark_r2_std.py`)** supporting `.nofs`/`.svpk`/`.sfpk` + 3-way `.wav` QA scoring.

## Upcoming
- Multi-language live listening verification (English, Spanish, Mandarin, Cantonese, Korean) on the v1.5.0 pure-Rust compiler.
- Automated regression test suite in CI comparing compiled `.nofs` metrics against official R2 STD bounds.
- Optional native Rust `.llsm` (`use_enc_only = 0`) encoder for Mandarin RynthV playback without Python.
