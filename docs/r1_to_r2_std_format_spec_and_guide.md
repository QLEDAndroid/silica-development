# Synthesizer V R1 (`.s5l` / `.s5d`) to R2 Studio (`.nofs` STD) Format Specification & Converter Guide

## 1. Executive Overview & Primary Reference Sources

This specification documents the binary container, acoustic frame, phoneme segmentation, and neural model formats of **Synthesizer V R1 Standard (STD)** voicebanks (`.s5l`, `.s5d`, `settings.xml`) and **Synthesizer V Studio (R2) Standard (STD)** voicebanks (`voice.<version>.nofs`), and explains how `r1_to_r2_std_converter.py` performs the conversion and validation.

All binary structures and validation rules are derived directly from:

* **User Google Drive Reference Folder**: [example for R1 to R2 STD converter](https://www.google.com/search?q=https://drive.google.com/drive/folders/1x8uSYC8AAfWLCe6xZZf8vJOvFqUJR2mW)

  * **GENBU R1 STD Voicebank**: [R1 STD Voicebank](https://www.google.com/search?q=https://drive.google.com/drive/folders/1ZA2RaQNQdpxnc31fLHVMnR92v4noCPv9) containing [`settings.xml`](https://drive.google.com/file/d/1nUfkyf96fvQsjTClQO7FSD4q3xY1PDmc/view?usp=drivesdk) (171 B), [`master.s5l`](https://drive.google.com/file/d/15imTqdG-1urGbwbsybcnDnlgdjySz-98/view?usp=drivesdk) (246,215 B), [`master.s5d`](https://drive.google.com/file/d/1o5G0LMVq6mG2ERLzPi1YGfI4tcIqlt7o/view?usp=drivesdk) (119,526,667 B), [`profile.png`](https://drive.google.com/file/d/109MHjXKzRfjnjysCjndUqncrQAK90Zw8/view?usp=drivesdk), [`license.txt`](https://drive.google.com/file/d/1f6goJsdYA2M7sChF0vTIEqG0jypHUxc3/view?usp=drivesdk), and [`license-en.txt`](https://drive.google.com/file/d/18Y0GYxymYoBifR-t2t5tGjR7trZjHFmb/view?usp=drivesdk).

  * **GENBU R2 STD Voicebank**: [`R2 STD Voicebank`](https://drive.google.com/file/d/1UwjxZBncaSiaJjIPsyUs3OTgsPXfMuE3/view?usp=drivesdk) ([folder](https://www.google.com/search?q=https://drive.google.com/drive/folders/1gBC9DRdWosJmqIdVGoilSG2tBxiPkDXY)) containing [`voice.100.nofs`](https://drive.google.com/file/d/1UwjxZBncaSiaJjIPsyUs3OTgsPXfMuE3/view?usp=drivesdk) (488,812,707 B), [`profile.png`](https://drive.google.com/file/d/10elDNS9C8wEE5_EpEOWqGQJ-Nqn_JHSa/view?usp=drivesdk), [`background.png`](https://drive.google.com/file/d/1IDG55CD6zDXtO6GFWjHZhVds8rdVdg3U/view?usp=drivesdk), and [`license.txt`](https://drive.google.com/file/d/1nWrdyU7FvDo4O_oa30swfPUY2B0OFTEn/view?usp=drivesdk).

  * **Additional NOFS Sample**: [`info.122.nofs`](https://drive.google.com/file/d/1k9OVewasUQ8bEI29TfmGxqvLTWZvEjR1/view?usp=drivesdk) (2,356 B).

* **Attached Source Archives & Native Binaries**:

  * `SVDBCreator_Code_1.0.3.1.tar.gz` (`S5LPacker.cpp`, `S5DPacker.cpp`, `S5LImporter.cpp`, `UDEValidation.h`, `Types.h`)

  * `svflat143src.zip` (`src/NOFS/*.cpp`, `src/Singer/*.cpp`)

  * `cubeww/rynthv` (`src/synthesis/voice/nofs.rs`)

  * `Amoris-0.1.0.tlx` (`amoris_worker.exe`, `librettist_core` 1.11.2 R2 STD synthesis engine disassembly)

## 2. R1 Standard Voicebank Format (`.s5l` + `.s5d` + `settings.xml`)

### 2.1 `settings.xml`

Root XML element `<ElementaryS5Voice>` with attributes:

* `name`: Display name (e.g., `"ゲンブ GENBU"`)

* `version`: Version string (e.g., `"001"`)

* `gender`: `"male"` or `"female"`

* `language`: `"japanese"`, `"english"`, or `"mandarin"`

* `phoneset`: `"romaji"`, `"arpabet"`, or `"xsampa"`

### 2.2 `master.s5l` (Version 3)

1. **Header**:

   * `magic`: `"s5l "` (4 bytes, trailing space)

   * `version`: `u32` (`3`)

   * `header`: `u32[6]` (24 bytes)

   * `num_phonemes`: `u32` (number of recording entries, e.g., `195` in GENBU R1 [`master.s5l`](https://drive.google.com/file/d/15imTqdG-1urGbwbsybcnDnlgdjySz-98/view?usp=drivesdk))

   * `num_contexts`: `u32` (number of context classifier entries)

   * `language`: null-terminated UTF-8 string

   * `phoneset`: null-terminated UTF-8 string

   * `flags`: `u8[4]`:

     * `flags[0]`: `ybArrays` present (`1`) or absent (`0`)

     * `flags[1]`: `xgyfArrays` (12 floats per phoneme) + `Tu_S` voice UDE model present (`1`) or absent (`0`)

     * `flags[2]`: trailing `context_comparator` block present (`1`) or absent (`0`)

     * `flags[3]`: multi-pitch sub-library group table & mappings present (`1`) or absent (`0`)

2. **Optional Sub-Library Group Table** (`flags[3] == 1`):

   * `num_groups: u32`, `group_label: cstr`, followed by `num_groups` pairs of `(num_entries: u32, group_name: cstr)`.

3. **Secondary Header (`header2`)**: `i32[8]` (32 bytes).

4. **Recording Entries (`num_phonemes`)**:

   * `syl_count: u32`

   * For each syllable (`0 .. syl_count - 1`):

     * `phone_count: u32`

     * `phoneme_indices: u16[phone_count]` (0-based indices into the language phoneme table)

     * `timing_start: f32[phone_count]` (seconds)

     * `timing_end: f32[phone_count]` (seconds)

     * `prev_boundary: f32[phone_count]` (seconds)

     * `next_boundary: f32[phone_count]` (seconds)

     * `min_duration: f32[phone_count]` (seconds)

     * `enabled: u8[phone_count]` (`1` = enabled, `0` = disabled)

     * If `flags[0] == 1`: `phone_count` arrays of `(len: u32, f32[len])`

     * If `flags[1] == 1`: `phone_count` arrays of `(len: u32, f32[len])` (`len = 12`)

5. **Context Classifiers (`num_contexts`)**:

   * `sub_count: u32`, followed by `sub_count` records of `(phone_count: u32, phones: u16[phone_count], entry_refs: u16[phone_count], syl_refs: u16[phone_count], dxj_params: u16[phone_count])`.

6. **Optional Group Mappings (`flags[3] == 1`)**:

   * For each group (`0 .. num_groups - 1`), `num_phonemes` records of `(entry_idx: u32, syl_count: u32, syllables...)` (without `yb`/`xgyf` arrays).

7. **UDE Models & Comparator**:

   * `_T_` language UDE model: `byte_size: u32` followed by `f32[byte_size / 4]` (`[P, 16.0, 32.0, 20.0, 20.0, 3.0]` + `48 * (P + 76) + 3` floats; for Japanese `P = 41`, `22,500` bytes).

   * If `flags[1] == 1`: `Tu_S` voice UDE model (`byte_size: u32 = 340` followed by `85` floats with header `[12.0, 5.0]`).

   * If `flags[2] == 1`: `n_rules: u32` followed by `42 * n_rules` bytes.

### 2.3 `master.s5d` (Version 1)

1. **72-Byte Header**:

   * `0x00`: `"s5d "` (4 bytes), `0x04`: `version = u32(1)`, `0x20`: `num_entries: i32`, `0x24`: `flags: u8[4]`.

2. **Container Parameters (`0x48`)**:

   * `hop_size: f32`, `num_harmonics: i32`, `num_noise_bands: i32`, `noise_env_order: i32`, `noise_warp_const: f32`, `analysis_nyquist: f32`, `num_freqs: i32`, `freq_boundaries: f32[num_freqs - 1]`, `lip_radius: f32`.

3. **Optional Timbre Model (`flags[0] == 1`)** followed by **`entry_offsets: i32[num_entries]`** (relative to the start of `entry_offsets`).

4. **Per-Entry Frame Table**:

   * `num_frames: i32`, `frame_offsets: i32[num_frames]` (relative to `frame_offsets`), followed by `num_frames` LLSM frames (`flags1: u8, flags2: u8, f0: f32, rd: f32, nh: u16`, delta-coded `vtMagnitude[3*nh]`, `vsPhase[nh]`, `spec_flag: u8`, delta-coded `noisePsd[noise_env_order]`, `noiseDc[num_freqs]`, per-band sinusoidal `ampls`/`phases`, optional `trs` transition waveform, and optional `extraParam`).

## 3. R2 Standard Voicebank Format (`voice.<version>.nofs` v10)

### 3.1 NOFS v10 Container & Hashing (`0x1400731f0..0x140075200`)

* **16-Byte Preamble**: `magic = u32(0x0000F580)`, `version = u32(10)`, `file_size = u64`.

* **Path Encoding**: `/` is encoded as `0x82`, `.` is encoded as `0x81`.

* **Token Hash (`0x140073208` / `0x1400876b8` / `RVA 0x270100` / `embed/nofs_header.bin`)**: Standard 32-bit FNV-1a (`init = 0x811C9DC5`, `prime = 0x01000193`, signed `movsx` byte XOR **before** multiply: `h = ((h ^ sx_byte) * 0x01000193) & 0xFFFFFFFF`); if the penultimate state equals the sign-extended last byte (`h ^ sx_byte == 0`), re-hashes with `init = 0x250C8F7F`.

  * **Why Flat Manager vs. Editor Differ**: Flat Manager (`SVDBApi::listSVDB` / `NOFS::File::readOnlyNamedEntryData`) ignores `header.m_token` and linearly compares `entryName == name`, whereas the Synthesizer V Studio Editor (`NOFSGet` at `RVA 0x270100`) and `amoris_worker.exe` (`0x1400731f0` / `0x140087690`) look up entries by matching `header.m_token == nofs_hash_name(name)`.

  * **Instant In-Place Token Repair**: Running `pack-sfpk`, `validate-nofs`, or clicking **"Repack Existing .nofs -> .sfpk (Instant)"** in Silica GUI automatically calls `repair_nofs_tokens_in_place(nofs_path)` (and repairs any installed copy in `%AppData%\Dreamtonics\Synthesizer V Studio\databases\<Name>\voice.<ver>.nofs`) in `< 0.05` seconds without re-encoding `master.s5d`.

* **Chained 4096-Byte `FileHeader` Pages**: Head page at `0x10` has `type = 0x1000`; continuation pages have `type = 0x2000`. Up to `339` (`0x153`) 12-byte `(token: u32, offset: u64)` entries per page, `next_node_offset: u64` at `+0xFF4`, `tail_size = u32(0x1000)` at `+0xFFC`.

* **`PlainText` NamedEntry (`type = 0x0001`)**: `entry_size: u32`, `type = u16(0x0001)`, `name_len: u16`, `name: u8[name_len]`, `data_len: u32`, `data: u8[data_len]`, `tail_size: u32`.

* **`TableHeader` NamedEntry (`type = 0x0100`, `0x1400aa5d0`)**: `entry_size: u32`, `type = u16(0x0100)`, `name_len: u16`, `name: u8[name_len]`, `u32(0)`, `table_offset: u64`, `num_columns: u16`, column descriptors, `trailing_meta_len: u32`, `trailing_meta`, `tail_size: u32`.

* **Chained 4096-Byte `Table` Pages (`type = 0x0200`) & `TableItem` Blocks (`type = 0x0010`)**: Each `0x0200` page holds up to `509` (`0x1FD`) `u64` offsets pointing to `0x0010` blocks (`item_size: u32, type = u16(0x0010), payload, tail_size: u32`).

### 3.2 Consolidated Root Configuration (`"\x91"`), Literal Metadata & `svflat` Compatibility

* **Literal Top-Level Metadata Entries (Required by `SVDBApi.cpp` & `Hooks.cpp`)**:

  * Literal ASCII `".name"`, `".version"`, `".vendor"`, `".language"`, `".phoneset"`, `".groups"` (using literal `.` = `0x2E`, NOT `0x81`), plus the 256-byte `b"\x7f\x7f\x7f\x7f"` (`0xFF * 256`) signature entry.

* **`TableHeader` (`0x0100`) `dataSize` Field**:

  * `dataSize` at `offset + 8 + name_len` is `8 + len(col_desc_and_meta)` so `NOFS::NamedEntry` in `svflat/src/NOFS/NamedEntry.cpp` (`pos += 4 + dataSize; pos + 4 == size`) parses every table entry in `ReadWrite` mode without throwing `[NOFS::NamedEntry] Invalid entry size`.

* **8-Bit LCG Key Cipher (`0x1400d8220` / `voice-config.bin`)**:

  * `state_0 = 0xE0`; for each byte `b`, `out[k] = b ^ state_k`, `state_{k+1} = (state_k * 109 + 57) & 0xFF`. Applied only to keys in `0x0000FEFF` tables; string values are stored as plain UTF-8.

* **Consolidated `"\x91"` (`0x0000FEFF`, `0x14006a140`)**:

  * `magic = u32(0x0000FEFF)`, `num_rows = u32(N)` (one row per key), where each row is `(type_tag: u32, seq_idx: u32, key_len: u16, lcg_key: u8[key_len], val_count: u32, values...)`:

    * `type_tag = 0` (`Vec<String>`): `language`, `phoneset`, `.language`, `.phoneset`, `.name`, `.version`, `ac_ext=["lcod"]`, `voc_ext=["llsm"]`, `ac_dtw_window=["itakura"]`, `unitsynth` (`["", ""]` when `use_enc_only=1` else `["dir_enc_fwd", "dir_enc_bwd"]`), `unitsynth_embd` (`[group_dir, embd_0, embd_1, ...]`), `group_mapdir` (`[group_label, group_dir, pitch_str, ...]`), `pitch_map` (`[low_note, high_note]`), `ude_arch=["factorized"]`, `ude_ensemble` (5 names loaded from `b"\x8d\xc6+[i" + name`), `pt_model0` (`[group_dir, pt_model, ...]`), `res_generator=["res_gen_0"]`.

    * `type_tag = 1` (`Vec<f64>`): `ac_order=[72]`, `ac_floor=[-6]`, `ac_thop=[240, 48000]`, `ac_dtw_radius=[5]`, `voc_order_spec=[64]`, `voc_order_bap=[5]`, `voc_nspec=[1025]`, `voc_npsd=[256]`, `voc_fnyq` (`[22050]` when `use_enc_only=1` else `[24000]`), `voc_nchannel=[4]`, `voc_maxnhar_e=[5]`, `voc_lipradius=[1.5]`, `voc_maxnhar=[120]`, `voc_thop=[240, 48000]`, `voc_thop_output=[0.005]`, `voc_chanfreq=[3000, 6000, 10000]`, `res_db_ceil=[0]`, `res_db_floor=[-60]`, `voc_adjust_rd_below=[220]`, `voc_adjust_rd_above=[440]`, `voc_default_formant_scale=[1]`, `pf_eq_voiced=[]`, `pf_eq_unvoiced=[]`, `dur_offset_svwl=[0]`, `concat_reg_warp=[0]`.

    * `type_tag = 2` (`Vec<i32>`, 4-byte `int32`): `use_enc_only` (`1` for Japanese/romaji, `0` for Mandarin/xsampa), `ac_enc=[1]`, `ac_thumb=[1]`, `concat_force_ct=[0]`, `concat_reg_fade=[1]`.

* **`"\x92"` (`0x0000FDFD`)**: `magic = u32(0x0000FDFD), num_rules: u32 = 0`.

### 3.3 Per-Unit Tables & 2nd-Order LPC/AR Vector Compression (`0x1400c95b0`)

For each unit `<unit>` in `<group>/\x93`:

1. **Timeline (`"<group>\x82\xa1\x82<unit>\x81txt"`, `0x1400c47f0`)**: `u32(0x0000FCFC), count: u32, (endpoint: f64, flag: u8, label_len: u16, label: utf8)[count]`.

2. **Thumbnail (`"<group>\x82thumb\x82<unit>\x81thumb"`, `0x1400b0f33`)**: 2 columns (`(0x33, 0x00, dim=32)`, `(0x12, 0x01)`), `130` bytes per item (`f32[32] + i16`).

3. **`LCOD72` (`"<group>\x82\xa3\x82<unit>\x81lcod"`, `0x1400904a0`)**: 5 columns (`(0x22, 0x12, min, max)`, `(0x22, 0x00)`, `(0x22, 0x11, min, max)`, `(0x33, 0x22, dim=64)`, `(0x33, 0x02, dim=5)`).

4. **`LLSM` (`"<group>\x82\xa2\x82<unit>\x81llsm"`, `0x14008d1d0`, when `use_enc_only == 0`)**: 10 columns (`(0x20, 0x11)`, `(0x30, 0x22)`, `(0x20, 0x11)`, `(0x22, 0x11)`, `(0x22, 0x11)`, `(0x30, 0x12)`, `(0x33, 0x22, dim=256)`, `(0x33, 0x02, dim=4)`, `(0x00, 0x00)`, `(0x00, 0x00)`) + 4-byte `trailing_meta` (`f32 hop_size`).

## 4. CLI Usage Examples

```
# 1. Inspect an R1 STD voicebank (.s5l + .s5d + settings.xml)
python3 r1_to_r2_std_converter.py inspect-r1 \
  --s5l master.s5l \
  --s5d master.s5d \
  --settings settings.xml

# 2. Convert an R1 STD voicebank folder into an R2 STD .nofs archive
python3 r1_to_r2_std_converter.py convert \
  --input-dir "/path/to/R1 STD Voicebank" \
  --output "/path/to/output/voice.100.nofs" \
  --pitch A3

# 3. Convert with neural weights grafted from a donor R2 STD .nofs file
python3 r1_to_r2_std_converter.py convert \
  --s5l master.s5l \
  --s5d master.s5d \
  --settings settings.xml \
  --donor-nofs donor_voice.100.nofs \
  --output voice.100.nofs

# 4. Validate and inspect any R2 STD .nofs file
python3 r1_to_r2_std_converter.py validate-nofs voice.100.nofs --list-entries




```

## 5. Installing Converted Voicebanks in Flat Manager & SynthV Studio

1. **One-Click Install via `.sfpk` in Flat Manager (Recommended)**:

   * Leave **"Also generate .sfpk Installer Package"** checked in Silica GUI (or click **"Repack Existing .nofs -> .sfpk (Instant)"** to wrap an already-converted `voice.100.nofs` in under 1 second, or pass `--export-sfpk` / `pack-sfpk` on the CLI).

   * The `.sfpk` archive contains `voice.nofs`, optional `profile.png` / `background.png`, and a `config.json` matching `InstallApi::installOne` (`TinyJson`) in `svflat/src/Patch/Manager/InstallApi.cpp`:

     ```
     {
       "name": "Kasane Teto STD",
       "version": "100",
       "profile": true,
       "background": false,
       "model_types": [],
       "models": [],
       "phonesets": [],
       "translations": ""
     }
     
     
     
     ```

   * Open **Flat Manager** (`SynthV Studio Flat Manager`), click **Install**, and select the generated `<VoiceName>_v100.sfpk` file.

2. **Manual Folder Install**:

   * Copy `voice.100.nofs` (along with optional `profile.png` and `background.png`) into: `%AppData%\Dreamtonics\Synthesizer V Studio\databases\<VoiceFolderName>\voice.100.nofs`

   * Note: The `<version>` in `voice.<version>.nofs` (e.g., `100`) must match the internal `.version` entry inside the `.nofs` archive.

## 9. Acoustic Synthesis & Neural Stream Specifications (`libllsm2/coder.c` & `amoris_worker.exe`)

### 9.1 `LCOD72` Spectral Envelope & Band Aperiodicity (`llsm_coder_encode` / `llsm_coder_decode_layer1`)

In `amoris_worker.exe` (`decoder.rs` `0x140054250..0x140055a50`, ported from `libllsm2/coder.c`):

1. **Voiced Harmonic Spectrum (`spec_env`)**:

   * Decompress `vt_magnitude[0 .. 3*nhar - 1]` (sampled at `(k + 1) * f0 / 3.0` Hz) onto `faxis[0..1024]` (`fnyq = 22050.0` Hz when `use_enc_only = 1`, `24000.0` Hz when `use_enc_only = 0`), rolling off by `-1.0 dB` per bin above `nhar * f0` down to `-100.0 dB` (`stored_vt.rs` `0x1400bd27a`).

   * Multiply by the Liljencrants-Fant (LF) glottal model spectrum ratio `(lfmagnresp(f) / lfmagnf0(f0)) * (f0 / f)` (`ciglet` `lfmodel_from_rd` `0x140061750` & `lfmodel_spectrum` `0x1400624c0`) and the lip radiation filter `|H_lip(f)|` (`liprad = 1.5`), then square and scale by `44100.0 / 4.0 / f0` (`coder.c` line 117).

2. **Noise PSD & 5-Band Linear Aperiodicity (`bap[0..4]`)**:

   * Interpolate R1's 60-bin `sinh`-warped `noise_psd` (`warp_const = 15000.0`) onto `faxis[0..1024]`, convert to linear power `10^(noise_psd / 10.0)`, and add `spec_env` to form total `spec_psd`.

   * Compute 5-band linear aperiodicity `bap[b] = mean(1.0 - spec_env[k] / spec_psd[k])` in `[0.0, 1.0]` across each 204-bin band (`b = 0..4`; `1.0` when unvoiced).

3. **64-Coefficient Mel-DCT Cepstrum (`spec[0..63]` in Nepers)**:

   * Convert total `spec_psd` to log-amplitude Nepers `0.5 * ln(spec_psd)` (NOT dB, because `decoder.rs` `0x140054f12` reconstructs power via `exp(2.0 * full_psd)`), interpolate onto the 1024-point Mel axis (`50 Hz .. fnyq`), and project via 1024-point DCT-II + 64-point DCT-III (`coder.c` lines 124–128).

### 9.2 `pt_model0` (`0x1400a4d90` & `0x14008b610`) and `res_generator` (`0x1400a5d00`)

* **`pt_model0` (`1,288` floats = `5,152` bytes)**:

  * `[0.0, hop_size]` (`n_extra = 0`), followed by the base component (`r8b = 0` at `0x1400a4e92`, which skips the GMM header): `[1025.0, 256.0, 0.0, 0.0]`, `base_rd_delta = 0.0` (`1` float), `base_spec_delta = [0.0] * 1025`, and `base_psd_delta = [0.0] * 256`.

* **`res_generator` (`132,739` floats = `530,956` bytes)**:

  * `[256.0]`, followed by `3` normalization vectors of 256 floats (`mean = [0.0]*256`, `std_in = [1.0]*256`, `std_out = [0.0]*256`), Linear `(128, 256)`, and Linear `(768, 128)`.