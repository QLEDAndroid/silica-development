# Silica: Reverse-Engineering & Converting Synthesizer V R1 Standard Voicebanks to R2 Standard (`.nofs` v10)

## Abstract

This document presents the binary format specification, signal-processing equations, empirical calibration against official and community R2 Standard voicebanks, and bring-up root-cause analysis for **Silica** (`r1_to_r2_std_converter.py` and `r1_to_r2_std_gui.py`). Silica converts legacy Synthesizer V R1 Standard voicebanks (`.s5l` + `.s5d` + `settings.xml`, e.g., *Kasane Teto Beta*) into working Synthesizer V Studio R2 Standard `.nofs` v10 archives (`voice.100.nofs`) and Flat Manager `.sfpk` packages that synthesize singing vocals in both **Synthesizer V Studio Flat** and the open-source **RynthV** R2-STD engine ([aosumi-rena/rynthv](https://www.google.com/search?q=https://github.com/aosumi-rena/rynthv)).

## 1. Reference Voicebanks & Verification Targets

All container layouts, schema tags, and acoustic calibrations were verified against three concrete targets:

| Voicebank | Role | `use_enc_only` | Pitch Group | Hop Rate | Verification Scope | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **GENBU** (`voice.100.nofs`, 488 MB) | Official Dreamtonics R2 STD reference | `0` (`LCOD72` + `LLSM`) | `A3` | `220 / 44100` (\~4.9887 ms) | Ground-truth `.nofs` v10, `\x91`, `A3\x82\x93`, `.txt`/`.txtp`, `LCOD72`, `Thumb32` | 
| **Hatsune Miku V4X Dark** (`voice.100.nofs`, 48.2 MB) | Custom encoder-only R2 STD reference | `1` (`LCOD72` only) | `Cs4` / `Cs4-220` | `220 / 44100` | Encoder-only `\x91` schema, `Thumb32`, `.txtp` stop midpoints, zero-tail `.version` | 
| **Kasane Teto Beta** (`master.s5l` + `master.s5d`, 317 units) | R1 STD conversion target | `1` (output) | `C4` | Source `1 / 300` s -> `220 / 44100` s | End-to-end R1 -> R2 conversion, playback in Synthesizer V Studio Flat & `rynthv-std.exe` | 

## 2. Container & Metadata Specification (`.nofs` v10)

### 2.1 Binary Layout

* **16-byte preamble**: `magic = 0x53464F4E` (`"NOFS"`), `version = 10`, `declared_size = u64(file_len)`.

* **FileHeader pages (`4096` bytes each)**:

  * Head page at `0x10` (`type = 0x1000`), overflow pages (`type = 0x2000`), chained via `next_off: u64` at `+0xFF4` and `tail_size: u32 = 4096` at `+0xFFC`.

  * Up to `340` directory slots per page (`m_token: u32`, `entry_offset: u64`), where `m_token` is the 32-bit FNV-1a hash of the raw entry key bytes.

* **Entry types**:

  * `0x0001` (`PlainText`): `[size: u32][type: u16][name_len: u16][raw_name][payload][tail_size: u32]`.

  * `0x0002` (`TableHeader`): descriptor header + array of `u64` offsets to `0x0010` (`TableItem`) blocks.

  * **Zero-tail tolerance (`strict_tail`)**: Official Dreamtonics writers occasionally omit the trailing 4-byte `tail_size` (`tail_size == 0`, e.g., `.version` in *Hatsune Miku V4X Dark*). `NOFSReader(..., strict_tail=False)` tolerates `tail_size == 0` for reading donor archives, while `validate_r2_std()` enforces `tail_size == blk_size` on every entry and table item emitted by Silica.

* **Key separator encoding**: Hierarchical keys use raw single-byte Latin-1 separators (`\x81` for `.` and `\x82` for `/`), never UTF-8 double-encoded (`\xc2\x81`/`\xc2\x82`).

### 2.2 Required Top-Level Entries

* Literal ASCII metadata entries: `.name`, `.version` (numeric, e.g., `"100"`), `.vendor`, `.language` (`"japanese"`), `.phoneset` (`"romaji"`), `.groups` (comma-separated pitch groups), and `\x7f\x7f\x7f\x7f` (256 bytes of `0xFF`).

* **Omit `\x7e\x7f\x7f\x7f`**: Emitting a synthetic `\x7e\x7f\x7f\x7f` entry triggers an immediate `0xc0000005` startup access violation in Synthesizer V Studio Flat.

* **Root configuration `\x91`**: `0x0000FEFF` typed row table (`type_tag = 1` for float64, `2` for int32, `3` for string array). Critical encoder-only keys:

  * `use_enc_only = [1]` (`int32`), `unitsynth = ["", ""]`

  * `ac_thop = [220.0, 44100.0]`, `ac_order = [64.0]`, `ac_floor = [-6.0]`

  * `voc_fnyq = [22050.0]` (`24000.0` when `use_enc_only = 0`), `voc_order_spec = [64.0]`, `voc_order_bap = [5.0]`, `voc_nspec = [1025.0]`, `voc_npsd = [256.0]`, `voc_nchannel = [4.0]`, `voc_maxnhar_e = [5.0]`, `voc_lipradius = [1.5]`

  * `concat_reg_fade = [0.5]` (`float64`, **not** `int32`), `concat_force_ct = [1]`, `res_db_ceil = [24.0]`, `res_db_floor = [-24.0]`

  * `ude_ensemble = ["0","1","2","3","4"]`, `ude_arch = ["factorized"]`, `res_generator = ["psdres.weights"]`, `pt_model = [<group>, "pt_model_0"]`

* **Group catalogue `<group>\x82\x93`**: `0x0000FEFF` table with 1 row `"entries"` using **`type_tag = 3`** (string array of integer unit IDs `"0".."N-1"`). Using any other `type_tag` crashes track selection (`0x35d6eb`).

## 3. Phoneme Timelines (`.txt` & `.txtp`)

Both `<group>\x82\xa1\x82<unit>\x81txt` and `<group>\x82\xa1\x82<unit>\x81txtp` use the `0x0000FCFC` timeline format:

```
magic: u32 = 0x0000FCFC
count: u32
repeat count times:
    end_seconds: f64   (monotonically non-decreasing)
    flag:        u8    (must be 1 on candidate diphone boundaries)
    label_len:   u16
    label:       utf8[label_len]





```

### Critical Role of `.txtp` (`timing.rs::midpoint`)

Empirical inspection of *Hatsune Miku V4X Dark* and `rynthv/src/synthesis/r2_std/timing.rs` shows that `.txtp` is **not** an identical copy of `.txt`:

* For stop, plosive, affricate, and closure phonemes (`cl`, `p`, `t`, `k`, `b`, `d`, `g`, `ch`, `ts`, `j`, `dz`, etc., `kind == 2 || kind == 3`), `timing.rs::midpoint()` reads `txtp[h.phone - 1].end` as the **closure-to-burst midpoint** inside `h.phone`.

* Copying `.txt` verbatim into `.txtp` makes `midpoint - start == 0.0`, distorting consonant durations.

* Silica's `build_unit_timeline_txtp()` shifts `txtp[i - 1].end` to `0.5 * (txt[i - 1].end + txt[i].end)` before every stop/plosive/closure segment, matching *Hatsune Miku V4X Dark* within milliseconds.

## 4. Acoustic Frame Representation (`LCOD72`, `AR2 predictor8`, and `Thumb32`)

### 4.1 `LCOD72` Frame Layout (`<group>\x82\xa3\x82<unit>\x81lcod`)

Each table item payload starts at offset `0` with 5 columns totaling 72 float dimensions:

1. **`col0` (1B `u8` in `[0.0, 1.0]`)**: voicing flag (`0` unvoiced, `255` voiced).

2. **`col1` (4B `f32`)**: `f0` in Hz. Must remain strictly positive and finite (`>= 50.0 Hz`, carrying forward unit median / last voiced `f0`) even on unvoiced frames, matching *Hatsune Miku V4X Dark* (`~233–316 Hz`).

3. **`col2` (2B `u16` in `[0.0, 5.0]`)**: glottal shape parameter `rd` (`0.05..2.95`).

4. **`col3` (8B `[min, max]: f32x2` + AR2 stream)**: 64-dimensional Mel-warped DCT log-amplitude spectral envelope `spec64` in Nepers (`0.5 * ln(PSD)`).

5. **`col4` (8B `[min, max]: f32x2` + 5B `u8`)**: 5-band linear aperiodicity `bap5` in `[0.001, 1.0]`.

### 4.2 Bit-Exact `AR2 predictor8` Codec (`codec.rs::predictor8`)

Three subtle binary invariants govern `col3`:

1. **No `codes[0] == 0` short-circuit**: The decoder always reads `ceil(dim / 8) / 2` nibble tag bytes (`4` bytes for `dim = 64`) after `codes[0]: u16`. Constant vectors must emit `struct.pack("<H", 0) + b"\x00\x00\x00\x00"` (6 bytes), never 2 bytes.

2. **Exact IEEE-754 `f32` intermediate products**:

   ```
   let a = f32::from(codes[i.saturating_sub(1)]) * f32::from_bits(0x3fd33333); // 1.65f
   let b = f32::from(codes[i.saturating_sub(2)]) * f32::from_bits(0x3f266666); // 0.65f
   codes[i] = ((a - b).round() as i32).wrapping_add(residual) as u16;
   
   
   
   
   
   ```

   Computing `1.65 * y[n-1] - 0.65 * y[n-2]` in Python `float64` before rounding disagrees with `f32` on **641 pairs** in `0..255 × 0..255`. Because AR2 is a 2nd-order IIR filter, a single `±1` rounding error drifts below `0` and wraps `u16` to `65535`, spiking `spec64` to `+2500` Nepers and overflowing `exp()` in `warp::optimize` (which surfaces as `"nonfinite directional inference"`).

3. **Raw 8-bit escape (`width == 8`)**: When `width == 8`, `predictor8` reads raw 8-bit `u16` codes directly without AR2 prediction. Emitting `width == 8` whenever a block's zigzag residual bit-width reaches `>= 8` guarantees zero drift and compact size.

### 4.3 Empirical Gain Calibration Against Official GENBU & Miku

Direct measurement of decoded `LCOD72` and `Thumb32` distributions revealed the root causes of overly loud unvoiced fricatives (`"s"` bursts) and metallic voiced vowels:

| Voicebank | Voiced `spec64` Median (Max) | Voiced `bap5` Median | Unvoiced `spec64` p90 (Max) | `Thumb32[0]` / `Thumb32[12]` | 
| ----- | ----- | ----- | ----- | ----- | 
| **GENBU** (official) | `-4.39` (`-3.10`) | `0.562` | `-5.48` (`-4.64`) | `-0.12` / `+0.07` | 
| **Miku V4X Dark** | `-4.84` (`-3.44`) | `0.476` | `-5.05` (`-4.73`) | `+0.13` / `+0.13` | 
| **Teto (pre-calibration)** | `-2.95` (`-1.45`) | `0.007` | `-4.67` (`-3.89`) | `+0.12` / `-3.83` | 
| **Teto (calibrated)** | `-10.0 dB` VT offset (`~ -4.56`) | Restored natural `V_bap` | `-15.0 dB` noise offset (`~ -5.48`) | Zero-mean 32-dim DCT-II cepstrum (`~0.0`) | 

* **Voiced VT (`-10.0 dB`)**: Aligns R1 `vt_magnitude` to official GENBU/Miku `LCOD72` levels and prevents `spec_env` from drowning out `noise_psd` (which had crushed `V_bap` to `0.007`).

* **Unvoiced noise (`-15.0 dB`)**: Aligns R1 60-bin `noise_psd` to official GENBU/Miku unvoiced levels, eliminating excessive fricative bursts.

* **`Thumb32` cepstrum**: Both GENBU and Miku store zero-mean cepstral vectors centered near `0.0` across all 32 dimensions. Replacing the mixed `xgyf_hint[0..12]` + raw `spec64[12..32]` layout with a uniform normalized 32-coeff DCT-II cepstrum (`k = 1..32`) removes the `-4.0` discontinuity at dimension 12 and stabilizes `thumbnail.rs` DTW join costs.

### 4.4 Rendered Audio Loudness Verification (`rynthv-std.exe`)

Comparing rendered 48 kHz float32 WAV outputs on the same test `.svp` confirmed that pre-calibration Teto was severely clipping (`peak = 1.5814`, `+9.3 dB` hotter RMS than Miku):

| Render Target | RMS | RMS (dBFS) | Peak | Notes | 
| ----- | ----- | ----- | ----- | ----- | 
| `cli_miku.wav` (Miku V4X Dark) | `0.0755` | `-22.45 dB` | `0.2378` | Clean reference headroom | 
| `cli_G.wav` (Donor + Silica config/models) | `0.0676` | `-23.40 dB` | `0.3063` | Clean reference headroom | 
| `test_teto_v2.wav` (Teto pre-calibration) | `0.2206` | `-13.13 dB` | `1.5814` | Hard clipping (`> 1.0`) & loud `"s"` bursts | 

Applying the `-10.0 dB` VT and `-15.0 dB` noise calibration brings Teto's predicted peak (`~0.31`) and RMS (`~ -23 dBFS`) directly in line with `cli_miku.wav` and `cli_G.wav` with zero clipping.

## 5. Summary of Bring-Up Root Causes & Fixes

1. **Startup crash (`0xc0000005` at `0x0144583a`)**: Caused by invalid `\x7e\x7f\x7f\x7f` entry and incorrect FNV-1a header tokens -> fixed by exact FNV-1a hashing and removing `\x7e\x7f\x7f\x7f`.

2. **Track-selection crash (`0x35d6eb`)**: Caused by wrong `type_tag` on `<group>\x82\x93` -> fixed to `type_tag = 3` (string array).

3. **Synthesis failure (`R2 STD invalid input: nonfinite directional inference`)**: Traced via A/B isolation and `rynthv` source to `warp::optimize` overflowing `exp()` due to `u16` wraparound (`65535`) from `float64` vs. `float32` AR2 predictor rounding mismatch -> fixed with exact `f32` `PRED_LUT`, `width == 8` raw escape, constant-vector 4-byte tag emission, positive unvoiced `f0` fallback, and `bap5 >= 0.001` floor.

4. **Phoneme timing skew**: Caused by copying `.txt` verbatim into `.txtp` and nearest-neighbor `300 Hz -> 200.45 Hz` frame dropping -> fixed with `build_unit_timeline_txtp()` stop midpoints and linear frame interpolation (`_resample_r1_frames_linear`).

5. **Loud fricatives, harsh vowels, and donor timbre leakage**: Fixed via `-10 dB` VT / `-15 dB` noise calibration against official GENBU/Miku, zero-mean DCT-II `Thumb32`, matching `use_enc_only = 1` donor auto-selection, and neutral identity `pt_model_0`.

6. **Encoding speed**: Replaced \~53M per-sample `struct.pack/unpack` calls in `encode_ar2_u16_vector` with a precomputed `256 × 256` exact `f32` lookup table (`_get_ar2_pred_lut()`).

## 6. Architecture Blueprint for Future Extensions

### 6.1 Building R2 STD Voicebanks from Scratch (`.wav` + Phoneme Alignments)

A scratch builder plugs directly into Silica's existing `encode_lcod72_and_thumb_unit()`, `build_unit_timeline_txt()`, `build_unit_timeline_txtp()`, and `NOFSWriter` pipeline:

1. **Input**: Mono 44.1 kHz / 48 kHz `.wav` recordings + `.lab` / TextGrid phoneme alignments (mapped to SynthV `romaji` / `arpabet` / `xsampa` inventory) + pitch group tag (e.g., `C4`, `G4`).

2. **Acoustic Analysis (`220 / 44100` s hop)**:

   * Extract `f0` (Harvest/DIO or CREPE), spectral envelope (`CheapTrick` or `libllsm2`), and aperiodicity (`D4C` -> 5 bands `bap5`) + glottal `rd` estimation (or default `0.8`).

   * Project `0.5 * ln(PSD)` onto the 64-dim Mel-DCT basis (`_get_llsm_coder_tables(22050.0)["proj_spec64"]`) to obtain `LCOD72` directly without needing R1 `.s5d`.

3. **Packaging**: Emit `.txt` + `.txtp` (auto-computing stop midpoints or detecting plosive burst energy peaks from the WAV), `LCOD72`, `Thumb32`, neutral `pt_model_0`, and donor/trained `ude_ensemble` + `psdres.weights`.

### 6.2 Importing VOCALOID `.ddb`/`.ddi` and UTAU (`oto.ini` + `.wav`) Voicebanks

* **UTAU (`oto.ini` + `.wav`, CV / VCV / CVVC)**:

  * Parse `oto.ini` (`offset`, `consonant`, `cutoff`, `preutterance`, `overlap`) to convert each recording into a continuous `.txt` phoneme timeline (mapping `preutterance` -> consonant/vowel boundary, `offset..cutoff` -> active window, romaji/kana alias -> SynthV `romaji` phonemes).

  * Run the scratch-builder acoustic analyzer on each `.wav` and emit one R2 unit per VCV/CVVC phrase (grouped by pitch suffix such as `_C4`, `_F4`, `_A4` -> R2 multi-pitch `.groups`).

* **VOCALOID (`.ddb` + `.ddi`)**:

  * Parse `.ddi` diphone/triphone index and extract PCM/EPG waveforms from `.ddb` (`SND ` / `FRM2` chunks) into per-unit PCM + phoneme boundary timelines.

  * Normalize phoneme symbols (e.g., VOCALOID X-SAMPA `4` -> SynthV `r`, `N\` -> `N`, `p\` -> `f`, `S` -> `sh`, `tS` -> `ch`) and feed directly into the same `220/44100` acoustic analysis -> `LCOD72` / `Thumb32` / `.nofs` v10 backend.

## 7. Donor-Free Scratch R2 STD Builder & Universal Sample Adaptation (`silica_r2_builder.py`)

Silica now builds 100% donor-free R2 Standard `.nofs` v10 voicebanks directly from SVDBCreator projects (`*.s5db` + `wav/` + `*.json`) or `.wav` + `.lab` folders, fitting scratch UDE duration tables and neutral `pt_model` / `psdres.weights` without requiring any donor `.nofs` (with `--donor` remaining opt-in). Both encoder-only (`use_enc_only = 1`, `LCOD72`) and full 10-column LLSM (`use_enc_only = 0`, `--store-llsm`) modes are supported and verified against RynthV's `decoder.rs`, `spectrum.rs`, `stored_vt.rs`, and `thumbnail.rs`.

### 7.1 Full 10-Column `--store-llsm` (`use_enc_only = 0`) Fixes

1. **LF Glottal Open-Phase `alpha` vs. Return-Phase `eps` (`_get_llsm_coder_tables`)**: Previously solved only for return-phase decay `eps` (`35.21` at `rd = 0.8`) and reused `eps` as open-phase growth `alpha` (true area-balanced value `4.57`), causing a `-12.4 dB` high-frequency muffle above `3.5 kHz`. Replaced with exact separate `eps` + area-balanced `alpha` analytical Fourier transforms (verified within `0.1–0.3 dB` of numerical FFT across all 64 `rd` values `0.05..2.95`, `h = 1..32`) and raised `vt_magnitude` upper clamp from `+40 dB` to `+80 dB`.

2. **Unwrapped `lf_phase_table` Interpolation**: Storing `lf_phase_table` unwrapped (`np.unwrap`) and wrapping to `[-π, π]` *after* interpolation eliminated 180° branch-cut phase flips and glitches.

3. **Smooth `recon_spec64` Reconstruction**: Added exact [libllsm2](https://github.com/Sleepwalking/libllsm2) `coder.c` inverse matrix `recon_spec64` (`(64, 1025)`, `0.02 dB` round-trip error) so `--store-llsm` reconstructs from 3-frame temporally smoothed `spec64` rather than raw noisy 1025-bin STFT frames.

4. **Choppy VOCALOID-Style Tuning Coverage**: Expanded `build_complete_cl_br_units()` with `<cons> → cl/br`, `<vowel> → h → sil`, `<vowel> → hy → sil` (matching SynthV Japanese G2P mapping standalone `'h'` → `'hy'`), and geminate `<cons> → <cons>` holds (`t→t`, `w→w`, `r→r`, `m→m`, `b→b`, `g→g`, `s→s`), plus `concat_reg_fade = 0.45`.

### 7.2 Universal Acoustic Calibration Across Any Mic, Loudness, or Pitch Register

Direct audits of real *Kasane Teto Beta* (SVDBCreator, `D4`), *Yokune Ruko Male* (UTAU 4-pitch, `Gs3 / Ds4 / Fs4 / B4`), and *vflower V4* (VOCALOID4 `.ddi`/`.ddb`, `C4 / E4 / Gs4`) identified and resolved four universal acoustic bottlenecks in `analyze_wav_to_features()`:

1. **Vectorized FFT-YIN CMND Pitch Tracker (`65–1050 Hz`)**: Replaced raw autocorrelation `argmax` (which suffered from octave-doubling `f0/2` on bright high voices and missed low male voices below `~110 Hz`) with FFT-accelerated YIN CMND picking the *first* local minimum below `0.15` (fallback `0.25`) + parabolic interpolation. Verified within **`±0.5 cents`** from `G2` (`98 Hz`) to `C5` (`523 Hz`).

2. **Pre-STFT Active-Vocal Loudness Conditioning & Gentle Dynamic Leveler**: Removes DC offset, measures active voiced RMS above `200 Hz` (immune to low-end mic rumble), auto-gains any input (`-45` to `-6 dBFS`) to `-20 dBFS` before STFT, and applies a gentle 70 ms 50%-ratio sustained-vowel dynamic leveler (`[-6 dB, +5 dB]`).

3. **Exact `libllsm2/coder.c` Line 215 Synthesized Harmonic-RMS Calibration**: Instead of calibrating `mean(spec64)` with an empirical pitch slope (which drifted by `13.5 dB` between `Gs3` and `B4` on *Yokune Ruko*!), `analyze_wav_to_features()` reconstructs the 1025-bin amplitude spectrum via `recon_spec64` and computes the exact `libllsm2/coder.c` line 215 synthesized sinusoidal power:

   $$
   \text{RMS}_{\text{synth}}^2 = \frac{1}{2} \sum_{h=1}^{\lfloor 16000 / f_0 \rfloor} A(h \cdot f_0)^2 \cdot \frac{4 f_0}{44100}
   $$

   Calibrating every voiced frame directly to `-17.5 dBFS` (with wide `[-36, +36] dB` window and `+0.30 Np` per-frame soft transient knee) locked all four real database pitch registers within **`0.10 dB`** (`Teto D4 = -17.48 dBFS`, `Ruko Gs3 = -17.51 dBFS`, `Ruko Fs4 = -17.58 dBFS`, `Ruko B4 = -17.52 dBFS`).

4. **Anti-Metallic Lifter, Warm `rd`, & Natural High-Band Airiness (`bap5`)**:

   * Replaced over-sharpened CheapTrick lifter (`q0 = 1.30, q1 = -0.15`) with WORLD's official **`q0 = 1.18, q1 = -0.09`** (`1.18 - 0.18 * cos(2π q f0)`), removing `+2.5 dB` nasal/metallic formant ringing.

   * Raised `rd` from `[0.80, 1.08]` to warm natural singing **`[0.95, 1.32]`** to eliminate sharp LF glottal pulse buzz.

   * Raised high-frequency `bap5` floor/ceiling from `[0.015, 0.18, 0.48, 0.72, 0.88]` to **`[0.02, 0.34, 0.70, 0.88, 0.96]`** (ceil `[0.12, 0.55, 0.86, 0.95, 0.99]`), replacing metallic high-band harmonics (`4.4–22 kHz`) with natural breathy air.

## 8. Experimental Direct Importers (`silica_exp_importers.py`, Isolated from Core)

Kept strictly separate from core Silica (`silica_r2_builder.py`, `r1_to_r2_std_converter.py`, `pack_sfpk.py`), `silica_exp_importers.py` converts **UTAU** and **VOCALOID** voicebanks directly to R2 STD `.nofs` + `.sfpk` (currently Japanese `romaji`; core Silica already supports Japanese `romaji`, English `arpabet`, and Mandarin `xsampa` for SVDBCreator/R1 projects).

### 8.1 Henkan-Powered UTAU Importer & Full-WAV Contiguous VCV Auto-Labeler (`utau` mode)

* **Bank & Expression Parsing**: Inherits Henkan's `oto.py` (`oto.ini` at any folder depth, `prefix.map`, `common_suffix`, macOS NFD/NFC normalization, and `split_label` pitch + Voice Color extraction) and `audio.py` (`_HenkanFeatures` + `_henkan_find_boundary` 5 ms acoustic snapping with 24-band log-spectral change and 6 dB plosive closure-drop detection).

* **Full-WAV Contiguous VCV Auto-Labeling (UTAR1-style)**: Keeps continuous multi-mora VCV recordings intact instead of slicing them into isolated stubs, with a tight **`±25 ms`** acoustic snap window around human-verified `oto.ini` `preutter` values.

* **Critical Skipped-Mora Split Fix**: Real Japanese VCV `oto.ini` files omit duplicate moras inside 7-mora WAVs (e.g., `a いぇ` → *skip `e い`* → `i いぇ`). Partitioning each WAV into strictly contiguous runs whenever `lead_v != prev_last_ph`, `offset > prev_end + 80 ms`, or `Δpreutter > 680 ms` reduced corrupted merged-mora vowels on *Yokune Ruko `F#4`* from **`150 → 5`** (**97% reduction**). Full 4-pitch *Yokune Ruko* (`B4 / Ds4 / Fs4 / Gs3`, `1,332` samples, `1,864` units, `74.8 MB`) builds in `44.7s` and passes both `validate_r2_std` and `rynthv-synth inspect-voice` (`1.04 ms` load).

* **Optional `.lab` Export & Color Filtering**: Supports `--export-lab <dir>`, `--color`, `--exclude-color`, and `--include-extras`.

### 8.2 VOCALOID V2/V3/V4/V5 (Non-AI) Importer (`vocaloid` mode)

* **Universal `.ddi` Object-Tree Parser**: Pure-Python V2–V5 `.ddi` parser (ported from Henkan `v3v2/ddi.py`) supporting both release and compact formats (`DBSe` / `DBSi` / `DBSc`), extracting `ARTp`/`ARTx` exact `frame_align` timestamps and `STAp` stationary vowels directly from `.ddb` `SND ` chunks.

* **Pitch-First YIN CMND Clustering & Exact-Boundary VCV Chaining**: Splits `.ddb` units into true pitch layers (e.g. *vflower V4* → `C4`, `E4`, `Gs4`) before chaining pitch-matched diphones into 6–9 unit VCV phrases via FFT phase-aligned crossfades and `95 ms` `STA` vowel cushions (shielding interior vowels from trailing-silence `release_taper`). Optional `--reconstruct` / `--raw` mode supports `raw-vocaloid` archives via `ddb_reclist_reconstructor.py` with automatic `-26.0 dBFS` post-leveling.

## 11. Closed-Loop `r2-render-phrase` VM Audio Audit & Final Root-Cause Fixes

Using RynthV's headless R2 STD phrase renderer (`r2-render-phrase`, built from `src/synthesis/r2_std/render_phrase.rs`), full-scale voicebanks for **Kasane Teto Beta** (SVDBCreator, 319 WAVs) and **Yokune Ruko Male** (4-pitch UTAU `G#3 / D#4 / F#4 / B4`, 743 WAVs / 3,928 `oto.ini` entries) were built, rendered to 44.1 kHz float32 WAV, and audited both quantitatively and by direct listening:

| Bug / Symptom | Root Cause Found | Fix Applied | Verified Outcome (`r2-render-phrase`) | 
| ----- | ----- | ----- | ----- | 
| **RynthV crash on bank load (`Unsupported: phone absent from bank UDE inventory`)** | RynthV `unit_cost.rs` Japanese UDE inventory has **41 phones** (`a`..`sil`, **no `br`**); `build_complete_cl_br_units()` was emitting synthetic `"br"` units. | Removed `"br"` from `build_complete_cl_br_units()` (`for special in ("cl",):`) in `silica_r2_builder.py`. | Both Kasane Teto and 4-pitch Yokune Ruko load and synthesize cleanly in RynthV and SynthV Studio Flat. | 
| **Multi-pitch `+21 dB` low-to-high volume slope on `solfage.svp`** | `build_root_config_x91()` serialized `pitch_map` as a single flattened row with `"s"` (`"Gs3"`) instead of separate 2-element rows with `"#"` (`["Gs3", "G#3"]`); SynthV Studio Flat rejected `Gs3`/`Ds4`/`Fs4` and down-shifted `B4` by 19 semitones. | Fixed `build_root_config_x91()` in `r1_to_r2_std_converter.py` to emit separate 2-element `pitch_map` rows (`#`/`b`) and separate 3-element `unitsynth_embd` rows matching `release_modifier.rs:27` & `directional.rs:20`. | All 4 pitch groups (`Gs3`, `Ds4`, `Fs4`, `B4`) sort ascending and resolve cleanly to `G#3`, `D#4`, `F#4`, `B4`. | 
| **High-note loudness spikes & clipping (`+8 dB` jump on `か` / `B4`)** | Single-WAV YIN tracking allowed whole-file `0.5x` subharmonic (`246.8 Hz` in `B4`) and `2.0x` double-octave (`737 Hz` in `Fs4`) errors (`22/392` outliers on Ruko `B4`), causing massive pitch-shift gain distortion during synthesis. | Added a fast 15-WAV group-median F0 probe in `silica_r2_builder.py` locking YIN to `[0.65 * med, 1.55 * med]` (±7.5 semitones around the group's true median F0). | `0.5x`/`2.0x` octave outliers dropped from **`22/392` → `0/392`** on Ruko `B4`; `bansakai` bars 43–46 peak dropped `0.928` → **`0.548`** (`rms = -21.9 dBFS`, matching official Miku V4X Dark `-22.45 dBFS`). | 
| **Harsh, static-like `"h"` / `"hy"` & loud unvoiced noise** | In `libllsm2/coder.c`, unvoiced noise lacks the voiced `sqrt(4 * f0 / 44100)` attenuation; `h` measured `-3.83 Np` (louder than `s`). | Applied `-1.10 Np` unvoiced alignment plus `-0.95 Np` and high-frequency warm breath rolloff on `h`/`hy` in `silica_r2_builder.py`. | `h` dropped to `-5.28 Np`; `は ひ ふ へ ほ ひゃ さ し す せ そ` renders with soft, airy `"h"` and crisp `"s"`/`"sh"` (`peak = 0.517`, `rms = -21.1 dBFS`). | 
| **Unnatural `cl` glottal stops & swallowed pop codas** | Synthetic `cl` was `180 ms` (`36` frames) with abrupt edges and `silent_stub` replaced stop release bursts. | Shrunk `cl` to `40 ms` (`8` frames) with `15 ms` closure taper and `10 ms` onset ramp, preserved real trailing burst frames `[-12:]` for stops/plosives, and added devoiced coda consonant transitions (`s/sh/k/t/n -> C` and `-> sil`). | `bansakai` bars 43–46 (`.w o s`, `.k o sh`, `.t a cl`, `て`, `.cl e`) renders cleanly on both Teto (`peak = 0.561`, `rms = -20.2 dBFS`) and Ruko (`peak = 0.548`, `rms = -21.9 dBFS`) with 0 clips and 0 glitches. | 
| **UTAU merged-mora slurring (`F#4` 150 corrupted vowels)** | Continuous VCV WAVs with skipped moras merged two syllables into one stretched vowel. | Added skipped-mora VCV run splitting (`lead_v != prev_last_ph`, `offset > prev_end + 80 ms`, or `Δpreutter > 680 ms`) + tight `±25 ms` `preutter` snap in `silica_exp_importers.py`. | Corrupted merged-mora vowels on Yokune Ruko `F#4` dropped from **`150` → `5`** (97% reduction). | 

### 11.1 Automatic Annotation Sanitizer & 3-Engine Live Audit (SVDBCreator + UTAU + VOCALOID)

Live auditing across all three supported input engines (`Kasane_Teto_Beta` SVDBCreator, `Yokune_Ruko_Male` 4-pitch UTAU, and `MVE_VY1_FULL` 3-pitch raw VOCALOID) revealed two real-world corpus hazards now handled automatically by `sanitize_project_annotations()` in `silica_r2_builder.py`:

* **Japanese `n -> N` typo repair & unaligned placeholder filtering**: Automatically converts invalid Japanese `romaji` lowercase `n` (not followed by `a/i/u/e/o`) to moraic nasal `N` (`ん`), skips unaligned equal-grid takes (`>= 4` non-silence segments with `max - min < 5 ms` and consonant `> 220 ms`), and skips corrupted onset-consonant takes (`C -> V > 300 ms`) or vowel-less sustained consonant noise takes (`> 400 ms`).

  * *Kasane Teto Beta*: fixed **5** `n -> N` typos, skipped **3** unaligned grid takes (`sil-n-be-n-bo-nyo-sil_131`, `sil-i-jo-ja-je-jo-sil_90`, `sil-i-kyu-kya-kyo-kyu-sil_96`) and **5** corrupted-consonant takes (`sil-n-na-n-ni-tyu-sil_168`, `sil-i-pi-e-pyu-pyo-pi-e-sil_110`, etc.). Rendered `な に ぬ ね の ん な ん に ん ぬ ん ね ん の` via `r2-render-phrase` cleanly (`peak = 0.387`, `rms = -21.2 dBFS`).

  * *Yokune Ruko Male (4-pitch UTAU)*: **1,332 / 1,332** auto-labeled samples preserved with zero false positives.

* **Strict 41-Phone R2 Japanese UDE Canonicalization**: Canonicalizes out-of-inventory VOCALOID/UTAU phones (`br1..br5`/`br`/`pau` → `sil`, `fy` → `f`, `vy` → `v`, `dz` → `z`, `zy`/`dj` → `j`, `sy` → `sh`, `cy` → `ch`, `tu` → `ts`) and merges adjacent `sil` segments so no built bank can ever trigger RynthV's `phone absent from bank UDE inventory` error.

  * *VY1 Raw VOCALOID (3-pitch `A3 / D4 / G4`)*: fixed **37** `n -> N` typos, canonicalized **14** out-of-inventory phones (`br1..br5`, `fy`), skipped **6** corrupted-consonant takes; `bansakai` bars 43–46 rendered cleanly (`peak = 0.629`, `rms = -22.4 dBFS`, matching official Miku V4X Dark `-22.45 dBFS`).

### 11.2 Analytical 2-Component `pt_model` Pitch-Gain & High-Register Timbre Compensator + Multi-Color Crash Fix

Auditing **Matsudappoiyo Light** (5-pitch VCV UTAU `D3 / F#3 / A3 / D4 / E4`) on `bansakai.svp` exposed and resolved two major R2 STD issues:

1. **Multi-Color / Utility-Folder NULL-Pointer Crash (`0x0000000000000000` in `synthv-studio.mz`)**:

   * Utility subfolders (`C#3 etc`..`F4 etc`, 12 WAVs each) bypassed `_UTAU_EXTRA_FOLDER_RE`, landed at `groups[0]` with no `pitch_map` row, and emitted duplicate `.groups` names (`F3,F3,A3,A3,...`).

   * **Fixed**: Expanded `_UTAU_EXTRA_FOLDER_RE` in `silica_exp_importers.py` to exclude `etc`, `特殊`, `子音`, `edge`/`エッジ`, `語尾`, `bonus`; wrote unique `group_names` to `.groups` in `silica_r2_builder.py`; and emitted a valid 2-element `pitch_map` row for every group (including Voice Color groups) in `r1_to_r2_std_converter.py`.

2. **High-Range `+12.2 dB` Loudness Explosion, Hard Clipping (`14,149` clips), & Screechy Timbre**:

   * Spectral analysis of `matsudapoiyo_r2_test_MixDown.wav` showed mid-range sitting at `-19.8 dBFS` (`1.5–4 kHz = 2.4%`), while high chorus notes (`C5 / D5`, +8 to +10 semitones above top pitch `E4`) exploded to `-7.6 dBFS` with `14,149` hard clips and `41.1%` harsh `1.5–4 kHz` distortion because `pt_model_<g>` was a zero-delta pass-through.

   * **Fixed (`build_pt_model0_stream` in `r1_to_r2_std_converter.py` + `silica_r2_builder.py`)**: Replaced the zero-delta `pt_model` with a 100% donor-free **2-component analytical `pt_model`** anchored at each group's true median `f0`:

     * `-12 st` (`0.5 × f0_ref`): `+4.5 dB` gentle lift, `-0.08` `rd`.

     * `0 st` (`f0_ref` anchor): exact `0.0 dB` untouched original timbre.

     * `+12 st` (`2.0 × f0_ref`): `-9.0 dB` harmonic gain compensation + smooth `-2.5 dB` high-mid softening (`1.2–4.0 kHz`) + `+0.18` softer `rd`.

   * **Verified via `r2-render-phrase`**:

     * *Kasane Teto Beta (`ら ら ら` across `C4 → G4 → A4`)*: slope flattened from **`+9.3 dB`** (`-24.2` → `-14.9 dBFS`) down to **`2.8 dB`** (`-23.0` → `-20.2 dBFS`, `G4` vs `A4` within `0.1 dB`), total `rms = 0.0733` (`-22.7 dBFS`), `peak = 0.246` — matching official *Hatsune Miku V4X Dark* (`rms = 0.0755`, `peak = 0.2378`).

     * *Matsudappoiyo CV (`Fs3 = 182 Hz` pushed +6 to +15 st into `C4–A4`)*: `peak` dropped `0.994` → **`0.345`**, `rms` `-15.2` → **`-23.7 dBFS`** with zero clipping and warm high-register timbre.

### 11.3 Center-Outward `group_priority`, UTAR1+Henkan `--aligner hybrid`, & Pure-CV→VCV Legato Chainer

Continued testing across **Haruka Nana** (1-pitch VCV UTAU), **Matsudappoiyo** (pure-CV UTAU), **Yokune Ruko Male** (4-pitch VCV UTAU), and **VY1 / Hatsune Miku MVE** (3/4-pitch raw VOCALOID) resolved four remaining phoneme-timing and multi-pitch register issues:

1. **Multi-Pitch Low-Register Bleed on High Notes (`group_priority` ordering)**:

   * Previously, `group_priority` listed pitch groups from lowest to highest, causing missing fallback diphones in mid/high ranges to drop all the way down to the lowest bass group (`D3` / `G#3`).

   * **Fixed (`r1_to_r2_std_converter.py`)**: `group_priority` now sorts **center-outward** from `default_group` (e.g., `['A3', 'D4', 'Fs3', 'E4', 'D3']`), keeping fallback diphones in the nearest natural vocal register.

2. **UTAU `--aligner hybrid` (UTAR1 Human-Oto Anchors + Henkan Acoustic Refinement, Default)**:

   * Decompiled `UTAR1_v2.exe` (`genon2wavlab` + `utaupy.otoini.monophonize`: `C_start = offset + overlap`, `V_start = offset + preutterance`) and implemented all three modes in `silica_exp_importers.py` (`--aligner hybrid|henkan|utar1`, default `hybrid`).

   * `hybrid` locks the `C -> V` onset tightly (`±12 ms` acoustic micro-snap) around UTAR1's human-oto'd `preutterance`, while using UTAR1's `overlap` as a hard left floor and running Henkan's acoustic boundary finder inside `[overlap, preutterance]` so preceding vowel tails are never eaten.

   * Added VCV single-slice deduplication (skipping redundant choppy `sil -> C -> V -> sil` slices on WAVs that already yielded continuous VCV runs — removing `248` choppy slices on Yokune Ruko).

3. **Automatic Pure-CV → VCV Legato Chainer (`_append_cv_to_vcv_chains`)**:

   * Pure-CV UTAU banks (such as `松田っぽいよ.zip` with `0` VCV recordings) previously lacked `V -> V` and `V -> C` diphones, causing choppy syllable gaps and `overlap positive normalization` failures on consecutive `-` slurs.

   * **Fixed (`silica_exp_importers.py`)**: Automatically synthesizes equal-power crossfaded `V -> V` and `V -> C -> V` legato chains (`71` chains on Matsudappoiyo CV) whenever an UTAU bank has zero VCV recordings.

4. **Raw VOCALOID Henkan Boundary Refinement & Studio Loudness Calibration**:

   * Tightened raw VOCALOID diphone splice crossfade from `40 ms` → `22 ms` and added `_refine_reconstructed_boundaries_henkan()` (`-55 ms` backward acoustic snap on `C -> V`), turning mumbled plosives into crisp bursts on both VY1 and Hatsune Miku MVE.

   * Calibrated studio target loudness across all engines: core `silica_r2_builder.py` default `-18.5 dBFS`, UTAU `-22.0 dBFS`, and raw VOCALOID `-23.0 dBFS`, with analytical `pt_model` (`+12 st`: `-7.0 dB` gain + `-2.0 dB` high-mid softening) keeping headroom clean.

### 11.4 Synthesizer V Studio 2 (SV2 / Violet) `.dnni` Inspection

Direct inspection of `R3H v101.1.zip` (`nofs2dnni.py`) and decryption of `Tsurumaki Maki (JPN) Std SV2.zip` (`4053100f-3045-58db-9979-4971cf3f2070.dnni`, SV2 v3 container) confirmed that SV2 Standard banks are **pure neural tensor models** (`269` neural tensor properties: `prim0`, `prim1`, `prim4`, `modl1`, `cmpg1`, `_ltvfs1`) with **zero** `.nofs`/LLSM sample tables. Sample-based `.nofs` v10 banks remain native to Synthesizer V Studio R2 / Flat / RynthV; targeting SV2 requires neural AI model training (e.g., TrainSV/OpenSV + R3H or TrainSV2).

### 11.5 Final Phase-1 6-Bank × 4-Phrase Live VM Audit Scorecard (`24 / 24 OK`)

Verified end-to-end via RynthV's `r2-render-phrase` across all 6 real-world voicebanks and 4 stress phrases (`b43` bansakai bars 43–46 with `cl` stops, `b34` bars 34–37, `fric` `はひふへほひゃさしすせそ`, `slur` `あ-い-う-え-お-かたぱばだがらん`):

| Voicebank | Engine / Mode | Build Time | `b43` RMS / Peak | `b34` RMS / Peak | `fric` RMS / Peak | `slur` RMS / Peak | Clips | Status | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Kasane Teto Beta** | Core SVDBCreator (`D4`) | 27.4s | `-19.7 dB` / `0.434` | `-20.3 dB` / `0.420` | `-20.3 dB` / `0.407` | `-19.9 dB` / `0.438` | 0 | **4/4 OK** | 
| **Haruka Nana** | Exp. UTAU 1P VCV (`F4`, `hybrid`) | 40.5s | `-21.0 dB` / `0.502` | `-21.8 dB` / `0.486` | `-21.4 dB` / `0.476` | `-20.7 dB` / `0.476` | 0 | **4/4 OK** | 
| **Yokune Ruko Male** | Exp. UTAU 4P VCV (`Gs3–B4`, `hybrid`) | 102.7s | `-20.4 dB` / `0.588` | `-20.4 dB` / `0.607` | `-19.7 dB` / `0.581` | `-18.7 dB` / `0.734` | 0 | **4/4 OK** | 
| **Matsudappoiyo** | Exp. UTAU Pure CV (`Fs3`, `CV→VCV`) | 9.4s | `-19.1 dB` / `0.517` | `-18.9 dB` / `0.463` | `-19.6 dB` / `0.444` | `-17.9 dB` / `0.527` | 0 | **4/4 OK** | 
| **VY1** | Exp. Raw VOCALOID 3P (`A3/D4/G4`) | 21.2s | `-20.6 dB` / `0.555` | `-20.2 dB` / `0.485` | `-21.2 dB` / `0.472` | `-20.1 dB` / `0.537` | 0 | **4/4 OK** | 
| **Hatsune Miku MVE** | Exp. Raw VOCALOID 4P (`C4–B4`) | 33.6s | `-20.4 dB` / `0.558` | `-20.7 dB` / `0.514` | `-21.0 dB` / `0.488` | `-19.7 dB` / `0.512` | 0 | **4/4 OK** | 

### 11.6 Nearest-Neighbor Cross-Group Diphone Backfill (Eliminating Cross-Octave Register Jumps)

Listening to **Matsudappoiyo Light STD** (`D3 / F#3 / A3 / D4 / E4`) on *Kaerou* exposed why static `group_priority` ordering alone cannot prevent cross-octave timbre flips in multi-pitch banks with uneven per-pitch diphone coverage:

* When `group_priority` was ascending (`D3` first), high notes missing a diphone jumped down to `D3` (low chest voice pitched up).

* When `group_priority` was center-outward (`A3, D4` first), low notes (`D3`/`E3`) missing a diphone jumped up to `A3`/`D4` (high register pitched down).

* **Fixed (`silica_r2_builder.py`)**: Added **Nearest-Neighbor Cross-Group Diphone Backfill** right after Pass 1 pitch sorting. Within each register family (base pitches, and each Voice Color prefix separately), any pitch group missing diphones from the family union greedily borrows only the minimal needed units from its **nearest pitch neighbor** (smallest semitone distance `|log2(f0_nb / f0_self)|` — e.g., `D3` borrows from `F#3`, `E4` borrows from `D4`), giving every pitch group 100% identical diphone coverage so SynthV Studio Flat never falls back across an octave.

* **Verified live**: `VY1` (`462/462` across `A3/D4/G4`), `Hatsune Miku MVE` (`477/477` across `C4/E4/G4/B4`), and `Yokune Ruko Male` (`506/506` across `Gs3/Ds4/Fs4/B4`), all `0` clips.
### 11.7 Stop/Affricate Duration Tightening & Low-F0 Male Anti-Buzz Calibration
* **Over-long `k`/`t`/`p`/`ts`/`ch` stops on UTAU VCV (`--aligner hybrid`)**: In UTAU VCV `oto.ini`, `preutterance - overlap` for voiceless stops often spans `90–175 ms` (including silent closure). Tightened stop/affricate search caps in `_auto_label_utau_hybrid()` (`silica_exp_importers.py`: voiceless stops `<= 72 ms`, voiced stops `<= 68 ms`, affricates `<= 88 ms`) and clamped stop medians in `_build_scratch_ude()` (`silica_r2_builder.py`: `<= 62 ms` stops, `<= 78 ms` affricates, `delta <= +42 ms`). Verified live on Haruka Nana VCV: `k` median dropped **`90.0 ms` → `55.0 ms`**, `t` **`90.0 ms` → `55.0 ms`**, `p` **`95.0 ms` → `55.0 ms`**, `ts` **`105.0 ms` → `67.5 ms`**, `ch` **`100.0 ms` → `70.0 ms`** (matching official SVDBCreator `Teto = 56.5 ms`).
* **Low-register male LLSM vocoder buzz (`D3 / F#3`)**: Raised upper-band aperiodicity floor `_VOCAL_BAP_FLOOR` (`[0.020, 0.34, 0.70, 0.88, 0.96]` → `[0.025, 0.44, 0.76, 0.90, 0.97]`), floored the CheapTrick quefrency lifter cutoff at `175 Hz` (`max(med_f0, 175.0)`) to eliminate harmonic comb ripple on low male F0 (`D3 = 147 Hz`), added smooth F0-aware `rd` warmth (`+0.18` below `230 Hz`) in `silica_r2_builder.py`, and changed `pt_model` downward-shift `rd` delta from `-0.08` → `+0.04` in `r1_to_r2_std_converter.py`.
### 11.8 English & Mandarin VOCALOID Support + R2 STD Multilanguage Constraint
* **English VOCALOID (`english` / `arpabet`, verified on *Hatsune Miku V4 English* `.ddi`/`.ddb`)**:
  * Fixed `ends_with_sil` in `_prepare_raw_ddb_clip` so interior ART diphones chain smoothly into multi-phoneme VCV phrases with STA vowel cushions (`_join_two_clips` updated for English voiced Hann crossfades, `>= 6 ms` min crossfade, DC removal, seam RMS matching, and no splicing across voiceless stops).
  * Excluded R-colored centering diphthongs (`I@`, `e@`, `U@`, `O@`, `Q@`, `a@`) from `XSAMPA_TO_R2_EN` so pure `ih`/`eh`/`uh`/`ao`/`aa` vowels never glide into `"ear"/"air"`.
  * Added English `"hh"` to the breath softener (`-0.95 Np` + high-freq rolloff), leveled pure-consonant `.ddb` clusters (`s->t`, `k->s`, `f->s`, `hh->sil`) `-14 dB` below vowels, and enforced a `-5.20 Np` soft unvoiced ceiling (`-4.75 Np` asymptote) in `silica_r2_builder.py`.
* **Mandarin Chinese VOCALOID (`mandarin` / `xsampa`, verified live on *Hatsune Miku V4 Chinese* via RynthV Linux)**:
  * Implemented `XSAMPA_TO_R2_ZH` with exact `mandarin-xsampa-dict.txt` compound nucleus+coda splits (`aI -> [a, :\i]`, `a_n -> [a, :n]`, `AN -> [A, N]`, `iE_n -> [iE, :n]`, etc.), `j`/`w` onset glide synthesis, 57-phone Mandarin UDE (no `cl`), and `voc_fnyq = 24000.0` for `--store-llsm` (`use_enc_only = 0`) in `r1_to_r2_std_converter.py`.
  * **Verified live via RynthV Linux (`r2-render-phrase`)**: `miku_zh_hello.wav` (`-23.3 dBFS`, `pk 0.268`, `0` clips) and `miku_zh_song.wav` (`-23.2 dBFS`, `pk 0.274`, `0` clips) — clear Mandarin pronunciation (`你好世界 我是初音未来`).
* **Single-`.nofs` Multilanguage (English + Mandarin) Verdict**:
  * Verified from RynthV (`r2-render-phrase` / `rynthv-synth`) and `clf-data` that an R2 STD `.nofs` v10 archive is strictly single-language: it carries one `.language`, one `.phoneset`, and one fixed-width `ude_ensemble` (`41` Japanese, `47` English, `57` Mandarin) with strict phone-inventory validation (`bank/config language or phoneset differs`, `exact STD embedding phone order`). True multi-language Cross-Lingual Synthesis (XLS) in SynthV Studio is AI-only (`.dnni`); for R2 STD, each language requires its own native `.nofs` bank.
