# Calibrated DSP, Alignment & Anti-Artifact Constants (v1.5.0)

## 1. Official 11-Bank R2 STD Calibration (`src/dsp.rs` / `src/nofs.rs` / `silica_r2_builder.py`)
Calibrated directly against 11 official Dreamtonics R2 STD voicebanks (`AIKO`, `CANGQIONG`, `CHIYU`, `ELEANOR FORTE`, `GENBU`, `HAIYI`, `KOHARU RIKKA`, `KOTONOHA`, `KYOMACHI SEIKA`, `TSURUMAKI MAKI ENG`, `YAMINE RENRI`) via `python/tools/benchmark_r2_std.py` (Native Rust achieves **100.0/100** official binary parity):

- **Official `.nofs` Engine Parameters (`` root config)**:
  - `concat_force_ct = 0` (smooth diphone concatenation, never forced hard cuts)
  - `concat_reg_fade = 0.50` (matches official `yamine_renri.nofs` crossfade length)
  - `voc_chanfreq = [2000.0, 4000.0, 8000.0]` (matches official 4-channel LLSM vocoder crossovers, preventing 2–5 kHz buzz)
  - `res_db_ceil = 9.0`, `res_db_floor = -24.0` (matches official residual ceiling)
  - `pf_eq_voiced = [0, 0, 8000, 0, 12000, -1.5, 24000, -1.5]`, `pf_eq_unvoiced = [0, -3, 6000, -3, 8000, 0, 24000, 0]`
- **Harmonic-Comb Valley-to-Peak `BAP5` + Breathiness-Coupled `Rd`**:
  - Measures inter-harmonic valley power (`0.35 < frac < 0.65`) vs harmonic peak power (`frac < 0.22 | frac > 0.78`) across 5 bands (`[1..140, 140..279, 279..465, 465..743, 743..1024]`).
  - Voiced floor `[0.06, 0.40, 0.70, 0.85, 0.93]` eliminates sawtooth vocoder buzz while open ceiling `[0.65, 0.88, 0.96, 0.98, 0.99]` preserves Whisper/breathy Voice Color air.
  - Couples `BAP0` into glottal `Rd` (`[0.85, 1.85]`), cleanly separating Clear (`Rd ~ 1.12`), Normal (`Rd ~ 1.21`), and Whisper (`Rd ~ 1.42–1.59`).
- **Exact `libllsm2` Mel-DCT64 & `Thumb32` Unit-Selection Basis**:
  - `proj_spec64 = (IDCT64 @ C1024 @ W_mel).T` and exact inverse `recon_spec64` (eliminates formant aliasing/metallic ringing).
  - `thumb_mat`: zero-mean normalized DCT-II `k = 1..32` scaled by `sqrt(2/64) * 0.25` (excludes DC `c = 0`, matching SynthV Studio's Viterbi unit-selection & DTW concatenation cost scale 1-to-1).
- **Pre-STFT Leveling, Parabolic YIN, `trimObstruentVoicing` & Post-Smooth Loudness**:
  - Pre-STFT `200 Hz` high-pass auto-gain (`0.10 / act_rms`) + 50% sustained-vowel dynamic leveling (`[0.50, 1.78]`) keeps long belted notes steady.
  - Zero-padded, DC-removed YIN with 3-point parabolic sub-sample interpolation, linear outlier interpolation (`±4 st`), and 5-frame median smoothing (default in both GUI and `silica-cli`; optional `SwiftF0Onnx` linearly interpolates 16 ms frames and returns `0.0` on `conf < 0.85`).
  - `trimObstruentVoicing` trims interior voicing on voiced obstruents (`b`/`d`/`g`/`z`/`j`/`v`/palatals) to at most 2 vowel-coarticulation frames at each edge; leading `sil` retains 2 pre-attack frames (10 ms) before the next sound.
  - 3-frame `[0.25, 0.50, 0.25]` + 7-frame Gaussian `[0.06, 0.11, 0.18, 0.30, 0.18, 0.11, 0.06]` interior-only smoothing, followed by post-smoothing harmonic RMS calibration (`target_hdb = -21.9` @ `-22.0 dBFS` in Rust, adaptive `reg_comp_db = (-1.2 * oct).clamp(-1.5, 1.5)`, `_bin_knee = -0.30`).
  - Dedicated `h_mask` (`h`/`hy`/`hh`) breath softening (`-0.95 Np` + `0..-1.10 Np` HF rolloff), per-class consonant balancing (`plosives -4.80`, `soft fricatives -5.30`, `sibilants -4.60`, knee `-4.50`), and full `else` branch for pure-unvoiced units.
  - Vowel-only `15 ms / -6.0 dB` (`-0.70 Np`) anti-click release taper (scaled `0.35x` on English diphthongs `oy/ay/ey/ow/aw`).
- **Acoustic Stop-Burst `.txtp`, Full `cl`/`br` Matrix & Clamped UDE**:
  - `.txt` merges only consecutive silences and sets `flag = 0` on trailing silence after unvoiced consonants; `.txtp` measures real `0.92` high-pass 4 ms stop/plosive burst onsets (`20%` of peak, clamped `[5 ms .. dur - 8 ms]`).
  - Full 33-consonant Japanese `cl`/`br` fallback units (`n_cl = 8` / 40 ms, `n_br = 20` / 100 ms) with separate `sil-V-cl-sil` (15 ms glottal closure taper) and `sil-cl-V-sil` (10 ms glottal onset ramp), preserving real recorded `br` clips when present.
  - Scratch UDE ensemble uses 40th-percentile `base_dur` (`[38, 56 ms]`, ARPAbet 45th `[44, 62 ms]`) with per-class consonant duration clamps (`stops 46–68 ms`, `affricates 58–84 ms`, `fricatives 52–90 ms`, `nasals 40–58 ms`, `delta [-35, +48 ms]`).

## 2. v2 1D-CNN Neural Boundary Refiner (`src/boundary_refiner.rs` + `python/boundary_refiner.py`)
- Trained on `473,418` windows across 11 official R2 STD banks (`val_MAE = 5.02 ms`, `87.4% <= 10 ms`, `68.9% <= 5 ms`).
- Universal 8-class phoneme encoding covers all 6 languages including Spanish (`B`/`D` -> voiced fricative, `C` -> voiceless fricative, `J` -> nasal, `rr`/`ll`/`I`/`U` -> liquid/glide).
- Embedded in Native Rust (`models/boundary_refiner.bin`, `154 KB` `SBR2` float32) and fused with unlabelled `.wav`-only folder auto-drafting.

## 3. External Importer Addons (`addons/silica-importers/silica_exp_importers.py`)
- **VOCALOID V2–V5**: Exact V2 `ARTp` `4 + n + 4` EpR frame decoding (`offset_sec = 23.220 ms`) + V3/V4/V5 `DBSe`; JP/EN/ZH/ES mapping; real `br1`–`br5` -> `br` preservation; musical pitch grouping (`G3/D4/G4/B4`); `±2.5 st` pitch-coherent VCV chaining; multi-bank Voice Color merging (`--vocal-mode`).
- **UTAU (`oto.ini` + `prefix.map`)**: Henkan-style multi-color subfolder scanning (`--scan-colors`), **Main / Color** toggle (`--base-color`), alias editing (`--color-alias`), Japanese/CJK/arrow (`↑`->`Up`) romanization + glued-pitch splitting (`C_A3/CA3`, `W_D4/WD4`), Shift-JIS/UTF-8 `character.txt`/`character.yaml` metadata & BMP->PNG auto-fill, and tiny `<10`-WAV outlier group folding.

## 4. Official R2 STD 3-Way Parity Benchmark (`python/tools/benchmark_r2_std.py`)
- Scores primary (`--target`) and secondary (`--target2`) `.nofs`/`.svpk`/`.sfpk` builds against official reference banks (`0–100` Parity Score + Sync Score), plus 3-way `.wav` render QA (`--wav`, `--wav2`, `--ref-wav`).
