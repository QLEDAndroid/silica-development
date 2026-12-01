# Silica Creator (v0.3.0)

Native Rust desktop application for building **100% donor-free Synthesizer V Studio R2 Standard (`.nofs` v10 + Flat Manager `.sfpk`)** voicebanks from SVDBCreator (`.s5db`) or `.wav` + `.lab` projects, with a waveform/spectrogram phoneme boundary editor and an isolated external addon host.

## Architecture
- **Core App (`src/`)**: Pure Rust (`eframe`/`egui`, `rayon`, `rustfft`, `hound`, `rodio`, `zip`). Contains zero UTAU or VOCALOID importer code.
  - Updated v0.3.0 DSP & `.nofs` engine: calibrated `bap5` floor `[0.015, 0.22, 0.58, 0.82, 0.95]`, center-outward `group_priority`, and balanced `+12 st` pitch-shift `pt_model` (`-7.0 dB` gain / `-1.5 dB` hi-mid softening).
- **External Addon Host (`src/addons.rs`)**: Dynamically discovers optional addons placed in `./addons/<addon-name>/addon.json` next to `silica-studio.exe` and streams build logs into the console.
- **Optional External Addon (`addons/silica-importers/`)**: Packaged separately by CI (`Silica-Importers-Addon.zip`). Supports UTAU (`oto.ini`) and native VOCALOID (`.ddi` + `.ddb`) imports for Japanese, English, and Mandarin.

## Building Windows `.exe` via GitHub Actions
Push this repository to GitHub (private or public) on `main`, or trigger **Actions -> Build Silica Studio (.exe & Addons) -> Run workflow**.

When the workflow finishes, download from **Artifacts**:
1. **`Silica-Studio-Windows-x64`** — contains `silica-studio.exe` (pure core app).
2. **`Silica-Importers-Addon`** — optional external addon; unzip its `addons/` folder next to `silica-studio.exe` and click **Addons -> Reload** inside the app (requires Python 3 on PATH).

Tagging a commit (e.g., `git tag v0.3.0 && git push origin v0.3.0`) also publishes both `.zip` files as a GitHub Release.

## Local Build
```bash
cargo build --release
```
