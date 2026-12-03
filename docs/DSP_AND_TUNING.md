# Calibrated DSP, Alignment & Anti-Artifact Constants (v1.5.0)

Every constant below was empirically tuned and verified against live **Synthesizer V Studio** and **RynthV** renders across Japanese, English, and Mandarin voicebanks (UTAU, VOCALOID V2/V3/V4/V5, and Native projects). Do not alter these without A/B waveform + spectrogram listening tests.

## 1. Acoustic Envelope, Headroom & Glottal Parameters (`silica_r2_builder.py` / `src/dsp.rs`)
- **Official R2 STD Parameter Headroom (`target_hrms_db`)**:
  - Unified default `--target-dbfs -22.0` across Native Rust (`target_hdb = -22.5`), Native Python, UTAU, and VOCALOID (`target_hrms_db = -18.9 + _reg_comp_db + (target_rms_dbfs + 16.0)`).
  - Leaves `+10..+12 dB` clean headroom at `0 dB` Loudness so heavily tuned SVPs (`Loudness = +10 dB`, `Tension = +1.0`, growl pitch bends) never brickwall-clip or spike abnormally.
- **Bank-Adaptive Pitch-Center Loudness Compensation**:
  - Pre-probes every pitch layer's median F0 and centers `_reg_comp_db` (`-1.2 dB/oct`, clamped `[-1.5, +1.5] dB`) on the bank's own geometric-mean pitch (`ref_f0_hz`). Guarantees zero net volume drop on any voice range (bass, alto, soprano, 1-pitch or multi-pitch).
- **Per-Frame CheapTrick Lifter**: Vectorized per-frame `f0[v_idx]` with strict `q * f0 < 0.75` cutoff, eliminating source-pitch harmonic comb leakage on vibrato/glides.
- **Neutral Pitch-Transform Model (`pt_model`)**: Always emit neutral 0-delta pass-through (`native_f0_hz=None`) to prevent mid-note timbre warping.
- **5-Band Aperiodicity (`bap5`)**: Clean 2048-pt Hann Spectral Flatness clamped to floor `[0.015, 0.16, 0.52, 0.80, 0.95]` and ceiling `[0.10, 0.40, 0.82, 0.94, 0.99]`.
- **Temporal Smoothing**: 5-frame (`25 ms`) `[0.10, 0.20, 0.40, 0.20, 0.10]` smoothing across contiguous voiced `spec64`, `bap5`, and `rd` frames.
- **Glottal Tension (`rd`)**: Clamped to `[0.85, 1.15]` with gentle low-F0 warmth bias.
- **Vowel-Only Trailing Anti-Click Taper (`release_taper`)**: `15 ms` (`3` frames) x `-0.70 Np` (`-6.0 dB`) applied **only to trailing vowels** before `sil` (never to trailing voiced consonants `r/b/d/g/j/w/y/m/n`, and never `50 ms / -17.4 dB` which caused fake glottal-stop gaps on legato V->V transitions like `"te i"`).
- **High-Detail LLSM Mode (`--store-llsm` / `use_enc_only = 0`)**: Synchronized `build_llsm_table_from_features()` to `24000.0 Hz` (`voc_fnyq`), uses full 1025-bin CheapTrick `spec_psd_1025`, and sets `noise_dc = [1, 1, 1, 1]` on active frames.
- **UDE Consonant Duration Clamps**: Stops `46–68 ms`, affricates `58–84 ms`, fricatives `52–90 ms`, nasals (`m/n/my/ny`) `40–58 ms`.
- **Nearest-Neighbor Cross-Group Diphone Backfill**: Missing diphones borrow strictly from the closest neighboring pitch layer within the same voice-color family.

## 2. Pure-NumPy v2 1D-CNN Neural Boundary Refiner (`boundary_refiner.py` / `train_boundary_refiner.py`)
- **Architecture**: 3-layer shift-equivariant 1D-CNN (`Conv1d k=5 -> k=5 -> k=3`) over a 21-frame (`+/-50 ms`) x 21-channel window (`voiced + 16 Mel + mean_e + signed dE + flux + bap_mean`) conditioned on universal 8-class left/right phoneme embeddings, with 2-pass coarse-to-fine snapping (`<1 ms/unit`, pure NumPy).
- **Trained Weights (`boundary_refiner.npz`, `143.6 KB`)**: Trained on `473,418` windows from 11 official R2 STD banks (`.nofs` + `.svpk` archives directly), cutting raw boundary jitter MAE from `11.90 ms` -> **`5.02 ms`** (`87.4% <= 10 ms`, `68.9% <= 5 ms`).

## 3. VOCALOID V2/V3/V4/V5 Native `.ddi` + `.ddb` Importer (`silica_exp_importers.py`)
- **VOCALOID2 (`format_ver=2`) Exact Binary Layout**:
  - Reverse-searches `SND ` headers up to `32 KB` (`0x8000`) for `ARTp` / `STAp`.
  - Every V2 `ARTp` unit has private `4 + n + 4` EpR frame geometry (`offset_sec = 23.220 ms` = 4-frame head pad; `active_end = offset_sec + n * 256 / sr`).
  - Extracts exact phone-1/phone-2 split frame `t3` (at `post[o+30:o+34]`, matching `hdr0` on `99.5–100%` of units) with `pad_fr = 0` (no double-counting `offset_sec`), plus `_henkan_find_boundary` refinement on V->C and V->V transitions.
- **Japanese Palatalized `i`-Row Restoration (V2–V5)**: Maps VOCALOID `[ky/my/ny/ry/hy/by/py/gy/dy/ty/fy, i]` -> plain SynthV `[k/m/n/r/h/b/p/g/d/t/f, i]` (restoring all 11 `i`-row CV diphones while preserving all 32 `Cya/Cyu/Cyo` diphones).
- **VCV Chaining & Anti-Doubling**:
  - `_no_splice_stops` blocks splicing across stops, taps, and affricates (`p, t, k, b, d, g, ch, j, jh, ts, dz, r, ry, dx, tr, dr, ...`) while allowing smooth vowel (`45 ms` Hann) and glide (`w, y`) / continuant (`22–28 ms` tail) chaining.
  - Restricts `STA` vowel cushions to tiny vowels (`< 110 ms` interior, `< 120–130 ms` edge) and skips `STA` cushions on English diphthongs (`ay/ey/oy/aw/ow`) to prevent mid-vowel `ART->STA->ART` timbre shifts.
- **English Phoneme Rules**:
  - Skips dark-L (`l0`/`5`) onset overwrites, skips British palatalized bare `t->j`/`d->j` (keeping clean `th->j`/`dh->j`), maps non-rhotic centering diphthongs (`I@/e@/U@/O@/Q@/a@`) to `[V, ax]` so real `@r -> er` stays pure, and synthesizes `dx/tr/dr` aliases.

## 4. UTAU Importer (`silica_exp_importers.py`)
- **Aligner Modes**: `--aligner hybrid | henkan | utar1`.
- **Clean Vowel Releases**: Skips standalone UTAU vowel-release/breath aliases (`a R`, `o R`, `o -`) in Path B and trims decayed trailing silence on vowel slices.
- **Sustained `n -> N` Guard**: Only converts lowercase `n -> N` when sustained (`>= 90 ms`), preserving short `25–75 ms` `V -> n` transitions.
