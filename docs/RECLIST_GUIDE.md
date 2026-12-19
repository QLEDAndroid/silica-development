# Silica Creator — Custom Reclist & Guide Audio Developer Guide

Silica Creator ships with 9 built-in default reclists (Japanese, English, Mandarin, Cantonese, Spanish, Korean, French, German, and Portuguese). You can also load any custom reclist folder directly in **Recording Mode**.

## Folder Structure

Place all files for a custom reclist inside a single folder:

```text
my-custom-reclist/
├── reclist.txt          # Required: one take name per line (UTF-8)
├── comment.txt          # Optional: pronunciation/reading hints (also accepts oremo-comment.txt)
├── phonemes.tsv         # Optional: phoneme sequence per take for Auto .lab generation
└── guide_audio/         # Optional: reference pronunciation audio clips
    ├── meta.json        # Optional: native BPM for synced metronome (e.g. {"bpm": 110})
    ├── a_a_i_a_u_a.ogg  # Matches take name in reclist.txt (.ogg, .wav, or .mp3)
    └── ...
```

## 1. `reclist.txt` (Required)

Plain UTF-8 text file, **one take filename per line**.
- Blank lines and lines starting with `#` are ignored.
- Use clean, filesystem-safe, directly singable names (avoid `/ \ : * ? " < > |`).
- Each recorded take is saved as `<take_name>.wav` (44.1 kHz, 16-bit mono).

Example:
```text
a_a_i_a_u_a
ka_a_ki_i_ku
sa_e_se_o_so
```

## 2. `comment.txt` (Optional Reading Hints)

Tab-separated UTF-8 file mapping each take name to a readable prompt displayed under the main take name in Recording Mode. Both `comment.txt` and legacy `oremo-comment.txt` are loaded automatically.

Format:
```text
<take_name><TAB><reading_hint>
```

You may optionally include a `|` separator (`<reading> | <short_note>`) and Silica Creator will display the two parts on separate visual lines.

Example:
```text
baa_aabi_ibu_ube	爸 - 啊比 - 衣布 - 乌啤 | b = unaspirated p
ngaa_aangi_ingu_unge	牙 - 啊疑 - 衣吴 - 乌饿 | ng = start with "sing"
```

## 3. `phonemes.tsv` (Optional Auto `.lab` Alignment)

Tab-separated file with a header row. When present and **Auto `.lab`** is enabled, Silica Creator writes a starter `<take_name>.lab` file (HTK 100 ns units) right beside each saved `.wav` using the phoneme list in column 3.

Format:
```text
filename<TAB>readable_prompt<TAB>phoneme_sequence
```

Example:
```text
filename	readable_prompt	phonemes
a_a_i_a_u_a	a - a - i - a - u - a	sil a a i a u a sil
ka_a_ki_i_ku	ka - a - ki - i - ku	sil k a a k i i k u sil
```

## 4. `guide_audio/` (Optional Reference Pronunciation Clips)

When **Guide Pronounce** is selected (or when pressing `L` to listen), Silica Creator looks for `<take_name>.ogg`, `<take_name>.wav`, or `<take_name>.mp3` inside `guide_audio/`.

Optional `guide_audio/meta.json` locks the synced Metronome tempo when playing with **Guide Pronounce**:
```json
{
  "bpm": 110
}
```

## 5. Custom Guide BGM + `.txt` Cue Sheet

In **Guide BGM** mode, you can load any `.wav`, `.mp3`, or `.ogg` backing track. If a matching `<bgm_name>.txt` cue sheet sits beside the audio file, Silica Creator automatically follows its timing events:

- **Line 1:** Time unit (`sec`, `msec`, or `sample`).
- **Event rows:** `no, time, start_rec, stop_rec, save_and_next, repeat_to_line, cue_label`

Example (`D4-100bpm.txt`):
```text
sec
1,  0.0, 0, 0, 0, 0, Count-in
2,  4.2, 1, 0, 0, 0, Recording started
3,  4.8, 0, 0, 0, 0, Sing now
4,  8.5, 0, 0, 0, 0, Finish phrase
5,  9.6, 0, 1, 0, 0, Recording stopped
6, 12.0, 0, 0, 1, 1, Saved & next take
```
