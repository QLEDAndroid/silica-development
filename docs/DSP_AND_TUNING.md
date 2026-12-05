# Calibrated DSP, Alignment & Anti-Artifact Constants (v1.5.0)

## 1. Official 11-Bank R2 STD Calibration (`silica_r2_builder.py` / `src/dsp.rs` / `src/nofs.rs`)
Calibrated directly against 11 official Dreamtonics R2 STD voicebanks (`AIKO`, `CANGQIONG`, `CHIYU`, `ELEANOR FORTE`, `GENBU`, `HAIYI`, `KOHARU RIKKA`, `KOTONOHA`, `KYOMACHI SEIKA`, `TSURUMAKI MAKI ENG`, `YAMINE RENRI`) via `python/tools/benchmark_r2_std.py`:
- **True `libllsm2` Channel-Aligned 5-Band Aperiodicity (`bap5`)**: Computed over exact `voc_chanfreq` edges `[0–3, 3–6, 6–10, 10–16, 16–22 kHz]` (FFT bins `[1..140, 140..279, 279..465, 465..743, 743..1024]`), with voiced floor `[0.05, 0.38, 0.68, 0.84, 0.93]` and ceiling `[0.18, 0.65, 0.86, 0.93, 0.98]` matching the 11-bank official medians (`[0.10, 0.53, 0.78, 0.88]`).
- **Interior-Only Phoneme-Preserving Smoothing**: 3-frame `[0.25, 0.50, 0.25]` + 7-frame Gaussian `[0.06, 0.11, 0.18, 0.30, 0.18, 0.11, 0.06]` applied strictly inside same-phoneme voiced interiors (zero blur across phoneme boundaries), reducing interior `spec64` L2 flux from `~2.9` toward official `0.77 ± 0.17`.
- **Adaptive 8–22 kHz Studio Air Restoration**: Gently lifts dark high-frequency rolloff in Mel bins `42..63` toward the official `-49.4 ± 4.4 dB` air floor relative to 0–1 kHz without over-brightening modern studio mics.
- **Parameter Headroom & Consonant-to-Vowel Balance**: `target_hrms_db = -16.4` (adaptive bank pitch center `ref_f0_hz`), `_bin_knee = -0.30`, unvoiced ceilings `_p_lift = -6.40`, `_f_cut = -6.80`, `_s_cut = -6.20`, `_u_knee = -5.90`, `concat_reg_fade = 0.30`, open `pf_eq_voiced = [0, 0, 8000, 0, 12000, -1.5, 24000, -1.5]`.
- **Anti-Click Release Taper**: Vowel-only `15 ms / -6.0 dB` (`-0.70 Np`) into trailing silence (never applied to voiced consonants or Spanish spirants `B`/`D`).
- **Spanish R2 STD Inventory (`r1_to_r2_std_converter.py` / `src/project.rs`)**: Full 145-symbol `("spanish", "xsampa")` engine table (`144` UDE phones), with `B`/`D` kept smoothly voiced (not stop-gated) and `C`/`x` unvoiced.

## 2. v2 1D-CNN Neural Boundary Refiner (`src/boundary_refiner.rs` + `boundary_refiner.py`)
- Trained on `473,418` windows across 11 official R2 STD banks (`val_MAE = 5.02 ms`, `87.4% <= 10 ms`, `68.9% <= 5 ms`).
- Universal 8-class phoneme encoding covers all 6 languages including Spanish (`B`/`D` → voiced fricative, `C` → voiceless fricative, `J` → nasal, `rr`/`ll`/`I`/`U` → liquid/glide).
- Embedded in Native Rust (`models/boundary_refiner.bin`, `154 KB` `SBR2` float32) and fused with unlabelled `.wav`-only folder auto-drafting (3-pass coarse-to-fine snapping).

## 3. External VOCALOID V2/V3/V4/V5 Addon (`addons/silica-importers/silica_exp_importers.py`)
- Exact V2 `ARTp` `4 + n + 4` EpR frame decoding (`offset_sec = 23.220 ms`, `t3` at `post[o+30:o+34]`) + V3/V4/V5 `DBSe` support.
- Full Japanese, English, Mandarin, and **Spanish** (`XSAMPA_TO_R2_ES`, complementary `j/I -> I`, `w/U -> U`, `T -> C`, `tS -> ch`, `S -> sh`, `j\ -> y`, `L -> ll`, `G -> g`) auto-detection and mapping.
- **Musical Pitch Grouping & `±2.5 st` Pitch-Coherent Chaining**: Clusters map directly to musical note labels (`G3`, `D4`, `G4`, `B4`); `sta_by_vowel` picks only `STAp` takes within `±2.5 st` of the group median F0; VCV chains reject cross-pitch splices (`> 2.5 st`).
- **Reclist Naming & `.sldb` Export**: Takes are named from their phoneme sequences (e.g., `s_a_B_e_s.wav`); **Create Project** exports `<VoiceName>.sldb` + `wav/<Pitch>/` (`.wav` + `.json` + `.lab`).

## 4. External UTAU Addon (`addons/silica-importers/silica_exp_importers.py`)
- Supports `oto.ini` + `prefix.map` multi-pitch and voice-color folder detection (`is_vocal_mode` in `.sldb` export) with Henkan acoustic + v2 1D-CNN boundary snapping.

## 5. Official R2 STD Parity Benchmark (`python/tools/benchmark_r2_std.py`)
- Compares any target `.nofs`/`.svpk`/`.sfpk` against official R2 STD reference banks (`0–100` Parity Score) plus optional `.wav` render QA (peak, clipping, active RMS, 5-band tilt, mid-phrase sharp dips).

## Loudness Anchor Calibration (Python <-> Rust Parity)

- Calibrated against 11 official Dreamtonics R2 STD reference voicebanks (`Voiced Mean Level = -35.42 +/- 1.60 dB`).
- Both `python/silica_r2_builder.py` (`-20.0` at `-22.0 dBFS`) and `src/dsp.rs` (`-20.6` at `-22.0 dBFS`) now share the same `-22.0 dBFS` reference point and center directly on `-35.42 dB`, eliminating the previous `+7.7 dB` voiced-level offset and aligning both `Voiced Mean Level` and `Consonant-to-Vowel` ratio across Python and Native Rust.
- Multi-expression Vocal Modes (`voice_color_groups`) run isolated nearest-neighbor diphone backfill per expression family (`__BASE__` vs `VC:<MODE>`) so vocal modes never contaminate base pitch layers or cross-borrow across different modes.

## Harmonic-Comb Valley-to-Peak BAP5 & Separate FEFF Rows (v1.5.0)

- **Harmonic-Comb `BAP5` + Breathiness-Coupled `Rd`**: Both `python/silica_r2_builder.py` and `src/dsp.rs` measure inter-harmonic valley-to-peak power (`0.35 < frac < 0.65` vs `frac < 0.22 | frac > 0.78`) across all 5 bands (`[0.03, 0.22, 0.55, 0.75, 0.88]` floor / `[0.65, 0.88, 0.96, 0.98, 0.99]` ceil) and couple `BAP0` into glottal `Rd` (`[0.85, 1.85]`), preserving genuine acoustic contrast between Clear, Normal, and Whisper Voice Colors.
- **Exact R2 STD FEFF Row Schema**: Both `r1_to_r2_std_converter.py` and `src/nofs.rs` emit one separate 3-element `group_mapdir` row and one separate 2-element `pt_model` row per group, with base-only `pitch_map` and `pt_group` rows matching official R2 STD `.nofs` binaries.
