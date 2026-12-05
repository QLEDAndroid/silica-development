# SynthV R2 Standard (`.nofs` v10 & `.sfpk`) Format Specification

## 1. Archive Overview
- **Format**: `.nofs` version `10` (Synthesizer V Studio R2 Standard voicebank).
- **Audio Analysis Base**: Native `44100 Hz`, `220`-sample hop (~`4.989 ms`/frame).
- **Encoding Modes**:
  - `use_enc_only = 1` (Default in Native Rust & Python): Compact `LCOD72` (98 B/frame `width=8`) + `Thumb32` (6-frame blocks, zero-mean DCT-II `k=1..32 * 0.25`). Works natively in SynthV Studio 1 / Flat.
  - `use_enc_only = 0` (`--store-llsm` in Python builder): Stores full 10-column LLSM frames with `voc_fnyq = 24000.0` + `dir_enc_fwd`/`dir_enc_bwd` (used for Mandarin on RynthV).
- **Verified Official Root Config (`` FEFF Table)**:
  - `concat_force_ct = 0`, `concat_reg_fade = 0.5`, `concat_reg_warp = 1.0`, `dur_offset_svwl = 0.25`
  - `voc_chanfreq = [2000.0, 4000.0, 8000.0]`, `voc_nchannel = 4.0`, `voc_order_spec = 64.0`, `voc_order_bap = 5.0`
  - `res_generator = "psdres.weights"`, `res_db_ceil = 9.0`, `res_db_floor = -24.0`

## 2. Language Phonesets & UDE Table Sizes
A single `.nofs` archive is strictly **single-language**:
| Language | Phoneset | UDE Phoneme Count | Special Notes |
| :--- | :--- | :---: | :--- |
| Japanese | `romaji` | `41` | Includes `cl` (40 ms glottal stop), `br` (100 ms breath), `sil`/`pau`. |
| English | `arpabet` | `47` | Includes `cl`, `q`, `br`; `dx`/`tr`/`dr` aliases; 180 ms diphthong onset for `ay/ey/oy/aw/ow`. |
| Mandarin | `xsampa` | `57` | No `cl` phoneme; `--store-llsm` (`voc_fnyq = 24000.0`) recommended on RynthV. |
| Cantonese | `xsampa` | `53` | Full Cantonese initials/finals inventory. |
| Spanish | `xsampa` | `144` | `145`-symbol engine table; `B`/`D` kept smoothly voiced, `C`/`x` unvoiced. |
| Korean | `xsampa` | `46` | Full Korean consonants/vowels inventory. |

## 3. Pitch Groups & Voice Colors (Expression Groups) — Verified Official FEFF Row Schema
Verified directly against official `yamine_renri.nofs` raw `` rows:
- **`group_mapdir`**: MUST emit **one separate 3-element row per group** (`[label, dir_name, ""]`), never packed into one flat array. Packing all groups into one row causes SynthV Studio to load only Group 0 and ignore all Voice Colors and extra pitch layers.
- **`pt_model`**: MUST emit **one separate 2-element row per group** (`[label, "pt_model_i"]`).
- **`pitch_map` & `pt_group`**: Base pitch layers only (separate 2-element `pitch_map` rows per base group; `pt_group` lists base pitch labels).
- **`default_group` & `group_priority`**: `default_group` is the middle base pitch layer; `group_priority` orders base pitch layers center-outward followed by Voice Color groups (selectable in SynthV Studio 1 under **Note Properties -> Expression Group**).

## 4. Pitch-Shift Timbre Model (`pt_model`)
- `+12 st` shift: `-7.0 dB` gain compensation, `-2.0 dB` high-mid softening above `1.2–4.0 kHz`, `+0.16` `rd` adjustment.
- `-12 st` shift: `+4.5 dB` low-octave support, `+0.04` `rd` adjustment.

## 5. Flat Manager `.sfpk` Package
A standard ZIP archive renamed to `<VoiceName>_v<Version>.sfpk` containing:
1. `config.json` — Voice metadata (`name`, `version`, `vendor`, `language`, `phoneset`, `id`, etc.).
2. `voice.nofs` — The validated `.nofs` v10 binary.
3. Optional `profile.png` and `background.png` artwork.

## 6. Out-of-Scope Formats
- **SV2 `.dnni` banks**: Pure neural network weights with zero `.nofs`/LLSM unit tables. Cannot be converted into R2 STD concatenative `.nofs` units.
