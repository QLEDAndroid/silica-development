# SynthV R2 Standard (`.nofs` v10 & `.sfpk`) Format Specification

## 1. Archive Overview
- **Format**: `.nofs` version `10` (Synthesizer V Studio R2 Standard voicebank).
- **Audio Analysis Base**: Native `44100 Hz`, `220`-sample hop (~`4.989 ms`/frame).
- **Encoding Modes**:
  - `use_enc_only = 1` (Default): Compact `lcod`-encoded representation. Works natively in SynthV Studio Flat for Japanese and English.
  - `use_enc_only = 0` (`--store-llsm`): Stores full 10-column LLSM frames with `voc_fnyq = 24000.0`. **Mandatory for Mandarin playback in RynthV** (prevents muffled/band-limited synthesis).

## 2. Language Phonesets & UDE Table Sizes
A single `.nofs` archive is strictly **single-language**:
| Language | Phoneset | UDE Phoneme Count | Special Notes |
| :--- | :--- | :---: | :--- |
| Japanese | `romaji` | `41` | Includes `cl` (geminate/glottal stop), `br` (breath), `sil`/`pau`. |
| English | `arpabet` | `47` | Includes `cl`, `q`, `br`; requires `dx`/`tr`/`dr` aliases for SynthV EN G2P; full `180 ms` diphthong onset for `cl -> ay/ey/oy/aw/ow`. |
| Mandarin | `xsampa` | `57` | **No `cl` phoneme**; requires `--store-llsm` (`voc_fnyq = 24000.0`) on RynthV. |

## 3. Pitch Groups, `pitch_map`, and `group_priority`
- **Group Naming**: Auto-detected from true group median F0 (e.g., `C4`, `D4`, `Ds4`, `E4`, `Fs4`, `Gs4`). Duplicate auto-detected pitch layers MUST be merged before serialization to avoid duplicate group keys.
- **`group_priority`**: Ordered **center-outward** from the voicebank's median pitch register so SynthV selects the closest natural timbre before stretching distant octaves.
- **`pitch_map`**: Must emit separate 2-element rows for sharp (`#`) and flat (`b`) enharmonic spellings across all active pitch groups.

## 4. Pitch-Shift Timbre Model (`pt_model`)
- `+12 st` shift: `-7.0 dB` gain compensation, `-1.5 dB` high-mid softening, `+0.16` `rd` adjustment.
- `-12 st` shift: `+0.04` `rd` adjustment.
- Prevents shrill/nasal upper-octave artifacts and overly dark lower-octave muddiness.

## 5. Flat Manager `.sfpk` Package
A standard ZIP archive renamed to `<VoiceName>_v<Version>.sfpk` containing:
1. `config.json` — Voice metadata (`name`, `version`, `language`, `phoneset`, `id`, etc.).
2. `voice.nofs` — The validated `.nofs` v10 binary.

## 6. Out-of-Scope Formats
- **SV2 `.dnni` banks**: Pure neural network weights with zero `.nofs`/LLSM unit tables. Cannot be converted into R2 STD concatenative `.nofs` units.
