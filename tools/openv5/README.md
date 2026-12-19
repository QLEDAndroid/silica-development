# OpenV5

A C++ library and command-line renderer that synthesizes singing with a VOCALOID2, VOCALOID3, VOCALOID4 or VOCALOID5 voicebank (`.ddi` + `.ddb`).

It reimplements the concatenative engine those generations share (DSE): unit selection and scheduling, the note pitch and dynamics planner, EpR spectral synthesis, the voice-quality controls (growl, breathiness, air, exciter) and VOCALOID5's attack and release effects. Japanese, English and Mandarin lyrics are read into the bank's phonemes.

Prerequisites: CMake 3.20+, a C++20 compiler (GCC or Clang) and a voicebank.

## Build

```sh
cmake -B build
cmake --build build
ctest --test-dir build
```

Pass `-DOPENV5_NATIVE=ON` to build with `-march=native` (not portable).

## Usage

```sh
build/openv5_render <voicebank> <score.json> <out.wav>
build/openv5_render <voicebank> --list
```

`<voicebank>` is the bank's `.ddi`, with its `.ddb` beside it, or the folder that holds the pair (for example `VOCALOID5/VoiceLib/BCNFCY43LB2LZCD4`, or a VOCALOID2 `Voice2/<name>` folder). Nothing else of the VOCALOID install is needed to sing. Two optional parts of it add features:

- `Explib/VQM.vdb`, the voice-quality library that `Breathiness`, `Air` and `Exciter` are made from. It is found by itself when the bank sits in a VOCALOID5 install (`<install>/VoiceLib/<id>/` beside `<install>/Explib/`); otherwise name it with `--vqm`. `Growl` comes from the bank itself.
- `AttackReleaseLib/<id>/dvqm.dat`, the attack and release effect libraries. The bank's own folder and its install's are searched; `--effects DIR` adds another `AttackReleaseLib` folder.

Options:

- `--list`: print the bank's generation, lyric language, phonemes and the effects of the libraries found.
- `--vqm FILE`, `--effects DIR`: see above.
- `--native-dir DIR` or `$OPENV5_NATIVE`: the directory holding `english-dictionary.tsv`, for English lyrics; by default the bundled `native/`. English is read as the VOCALOID6 and 7 editors' `G2PAManager_ENG.dll` reads it, without the dll: words from that dictionary (written from the dll by `tools/extract_english_dictionary.py`), other words by the dll's letter-to-sound rules.
- `--f0 FILE`: write the sung pitch as `{"frameMs":5,"pitches":[...]}` in MIDI note numbers, -1 where nothing is sung.
- `--positions FILE`: write each sung note's phonemes with their bounds in seconds (`bounds` as sung, `natural` without the score's `phonemeTicks`).
- `--phonemes FILE`: write the phonemes each note sings on this bank, `null` for a note that is not sung.
- `--no-audio`: do not render; `<out.wav>` is omitted.

Output is 44.1 kHz mono 32-bit float. Score tick 0 is 0.5 s into the file.

## score.json

```json
{
  "tempoBpm": 120,
  "notes": [
    {"startTick": 0, "durationTick": 480, "pitch": 67, "lyric": "ど"},
    {"startTick": 480, "durationTick": 480, "pitch": 69, "lyric": "れ", "velocity": 90,
     "attack": {"levels": ["Accent"], "speed": 40}},
    {"startTick": 960, "durationTick": 960, "pitch": 71, "phonemes": "m' i", "opening": 100}
  ],
  "controllers": [{"name": "Brightness", "events": [{"tick": 0, "value": 80}]}]
}
```

- `tempoBpm`, and optionally `tempoChanges`: a list of `{tick, bpm}` with increasing ticks above 0. A quarter note is 480 ticks.
- `notes`: monophonic and non-overlapping, each with `startTick` (≥ 0), `durationTick` (> 0) and `pitch` (MIDI note, 0-127).
- A note sings its `phonemes`, the bank's own symbols separated by spaces (`--list` prints them), or else its `lyric`:
  - read in the bank's language, which is told from its phoneme set: Japanese (kana or romaji), English (words) or Mandarin (pinyin). On a bank of another language, lyrics can only be the bank's phonemes;
  - `-` holds the vowel of the note before it, when the two touch;
  - `+` sings the next syllable of the word on the note before it (`fin`, `gers` for `fingers`, `+`);
  - `R`, `rest`, `sil`, `br` and the like are rests. A note whose lyric the bank cannot sing is skipped.
- `velocity` (0-127, default 64): higher shortens the consonants before the note, lower lengthens them.
- `opening` (0-127, default 127): lower shortens the transitions into and out of the vowel.
- `phonemeTicks`: the start of each of the note's phonemes in ticks from the note's start (negative for a consonant before the note), `null` where the engine decides. A phoneme placed before the one it follows starts with it. A phrase with any of these is scheduled from the phoneme bounds rather than by the engine's own note scheduling.
- `attack`, `release`: an effect of an attack and release library, `{levels, library, speed, topFactor}`. `levels` are the effect's names as `--list` prints them; `library` (the library folder's name) is only needed when two libraries have an effect of the same names; `speed` is 0-100 (default 50) and `topFactor`, the strength, 0-2 (default 1).
- `pitchCurves`: a list of `{ticks, cents}`, two arrays of equal length. `cents` is absolute pitch (MIDI note × 100, A4 = 6900), linear between the points. From its first tick to its last, a curve replaces the pitch the engine plans for the notes.
- `controllers`: a list of `{name, events: [{tick, value}, ...]}` with increasing ticks; a value holds until the next event, and the neutral value holds before the first.

| Controller | Range | Neutral | |
|---|---|---|---|
| `Dynamics` | 0-127 | 64 | DYN |
| `Brightness` | 0-127 | 64 | BRI |
| `Clearness` | 0-127 | 0 | CLE |
| `Gender` | 0-127 | 64 | GEN; higher is more masculine |
| `Growl` | 0-127 | 0 | GWL, on banks that have growl samples |
| `Breathiness` | 0-127 | 0 | BRE, needs `VQM.vdb` |
| `Air` | 0-127 | 0 | needs `VQM.vdb` |
| `Exciter` | -64-63 | 0 | needs `VQM.vdb` |
| `PitchBend` | -8192-8191 | 0 | PIT, added to the planned pitch and to pitch curves |
| `PitchBendSensitivity` | 0-24 | 2 | PBS, semitones at full bend |

## What is verified

The engine was ported from a C# implementation, and the port is compared with the C# it came from on real voicebanks: two VOCALOID2 (Luka), two VOCALOID3 (IA, IA ROCKS), two VOCALOID4 (Yuezheng Longya, Xin Hua) and seven VOCALOID5 banks, in Japanese, English and Mandarin.

| Part | Difference from the C# engine |
|---|---|
| Bank index, frames, EpR model, sample energy (13 banks) | none: identical bits |
| Pitch and dynamics planner (400 random phrases, with note expression and portamento) | none: identical bits |
| Unit scheduling, both schedulers (4,296 random phrases on 10 banks) | none: identical bits |
| Voice-quality synthesis (growl, exciter, breathiness, air) | under 2e-12 of the peak |
| Attack and release effects (all 78 effects of the standard library) | placement identical; mixed audio within 3e-8 of the peak |
| Whole renders through the command line (377 random scores over the 13 banks: controllers, pitch curves, velocity and opening, tempo changes, edited phoneme timing, effects) | under 5e-9 of the peak, most of them identical samples |

The differences that remain come from the FFT, which is not the C# one. The C# engine's scheduling, pitch planner and synthesis in turn follow references that were checked against the original `DSE.dll`.

`test_render` and `test_cli` sing through the library and the command line when `OPENV5_VOICE` points at a voicebank; the lyric checks run on a Japanese one.

## Not supported

- Vibrato. The engine's vibrato is not reproduced; draw it into a pitch curve.
- Note expression (bend depth and length, accent, decay, the portamento flags) and the portamento timing controller: every note is planned with the editor's defaults.
- Cross-synthesis (XSY), VOCALOID5 singing skills and styles, and `opening` as a curve over time.
- Lyrics for Korean and Spanish banks, which sing typed phonemes only.
- Banks with aliased articulation units, phoneme models in the dictionary or VOCALOID2 timbre frames, which are refused when opened. The VOCALOID6 and 7 `expa2` expression libraries are of the last kind.

Two things are approximations of the original engine: where a long held vowel restarts inside its recording is drawn from this renderer's own deterministic sequence, not the engine's table, and the sample of an attack or release effect is resynthesized more simply than the engine does it, so those effects come out close in shape, not exact.
