# Calibrated DSP, Alignment & Anti-Artifact Constants

Every constant below was empirically tuned and verified against live **SynthV Studio Flat** and **RynthV** renders (Japanese, English, Mandarin). Do not alter these without A/B waveform + spectrogram listening tests.

## 1. Acoustic Envelope & Glottal Parameters (`silica_r2_builder.py` / `src/dsp.rs`)
- **5-Band Aperiodicity Floor (`bap5`)**: `[0.015, 0.22, 0.58, 0.82, 0.95]`
  - Derived from official GENBU / Miku R2 references; eliminates buzzy metallic vocoder coloration while keeping low-frequency voicing clean.
- **Glottal Tension (`rd`)**: Clamped to `[0.95, 1.28]` with gentle low-F0 warmth bias.
- **Unvoiced Soft Ceiling**: `-3.60 Np` (prevents harsh sibilance and fricative hiss spikes).
- **Aspiration Rolloff**: Smooth high-frequency rolloff applied to `h`, `hy`, and `hh` breaths.
- **Stop Consonant UDE Clamps**: Base stop durations clamped `<= 62 ms` so plosives (`p/t/k/b/d/g`) stay crisp without sluggish double-attacks.
- **Nearest-Neighbor Cross-Group Diphone Backfill**: Missing diphones in a pitch layer borrow strictly from the **closest neighboring pitch layer** (e.g., `C4 <- E4`), never across an octave jump.

## 2. VOCALOID Native `.ddi` + `.ddb` Importer (`addons/silica-importers/silica_exp_importers.py`)
- **Language Auto-Detection**: Uses exclusive marker sets per language (fixes `v4flower.ddi` misclassification where shared X-SAMPA symbols previously triggered English instead of Japanese).
- **V4 Exact Pitch Decoding**: Decodes Yamaha's `pitch1` cents relative to A4 (`midi = 69.0 + pitch1 / 100.0`), filtering out `FLT_MAX` sentinel values.
- **`STA`-Anchored Acoustic F0 Clustering**: Anchors pitch-layer clustering on stationary vowel (`STA`) units when `pitch1` metadata is absent or single-layer.
- **Anti-Doubling `V -> C -> V` Join**: Trims trailing `V -> C` overlap to `<= 24 ms` before chaining into VCV phrases, eliminating doubled consonants and stutter artifacts.
- **English Affricate & R-Colored Diphthong Synthesis**:
  - Real `tr -> V` (`t -> r` + `r -> V`) and `dr -> V` affricate chaining.
  - R-colored diphthongs (`I@`, `e@`, `U@`, `O@`, `Q@`) split `60% / 40%`.
  - Full `180 ms` diphthong onset for `cl -> ay/ey/oy/aw/ow`.

## 3. UTAU Importer (`addons/silica-importers/silica_exp_importers.py`)
- **Aligner Modes**: `--aligner hybrid | henkan | utar1`
- **Stop Caps**: Tight stop duration cap `<= 72 ms`.
- **CV → VCV Chainer**: Chains CV entries into smooth VCV phrases and automatically filters out non-voice extra folders.

## 4. Reference Live Audio Benchmarks
- **Rin V4X Warm (JP, `D4/Fs4/Gs4`)**: `-21.4 dBFS`, peak `0.400`, `0` clips, `max_dx = 0.112`.
- **Miku V4 English (`D4/Fs4`, 3-track *All I Want For Christmas*)**: `-18.3 / -20.6 / -20.4 dBFS`, `0` clips.
- **Miku V4 Mandarin (`Ds4/G4`, `--store-llsm`, `voc_fnyq = 24000.0`)**: `-23.5 / -23.0 dBFS`, peak `0.236 / 0.230`, `0` clips.
