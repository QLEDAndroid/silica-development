#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "openv5/phonemizer.hpp"
#include "openv5/render.hpp"

using namespace openv5;

namespace {

constexpr const char* Usage =
    "usage: openv5_render <voicebank> <score.json> <out.wav> [options]\n"
    "       openv5_render <voicebank> <score.json> --no-audio [options]\n"
    "       openv5_render <voicebank> --list [options]\n"
    "\n"
    "Renders a VOCALOID2, 3, 4 or 5 voicebank singing a score to a 44.1 kHz mono 32-bit float WAV. <voicebank> is the\n"
    "bank's .ddi (with its .ddb beside it) or the folder holding them. Score tick 0 is 0.5 s into the file.\n"
    "\n"
    "A score is {tempoBpm, notes: [{startTick, durationTick, pitch, lyric | phonemes, ...}, ...], ...}; 480 ticks are a\n"
    "quarter note. A note sings its \"phonemes\" (the bank's own symbols, separated by spaces) or else its \"lyric\", read\n"
    "in the bank's language (Japanese kana or romaji, English words, Mandarin pinyin) or taken as the bank's phonemes.\n"
    "The lyric \"-\" holds the note before it and \"+\" sings the next syllable of the word before it.\n"
    "\n"
    "Per-note fields, all optional:\n"
    "  velocity             0..127 (default 64): higher shortens the consonants before the note\n"
    "  opening              0..127 (default 127): lower closes the mouth, shortening the vowel's transitions\n"
    "  phonemeTicks         start of each phoneme in ticks from the note's start, null where left to the engine\n"
    "  attack, release      {levels: [\"Accent\", ...], library, speed 0..100 (default 50), topFactor 0..2 (default 1)}:\n"
    "                       an effect of an AttackReleaseLib library, named as --list prints it\n"
    "\n"
    "Score-level fields, all optional:\n"
    "  tempoChanges         [{tick, bpm}, ...] with increasing ticks above 0\n"
    "  pitchCurves          [{ticks: [...], cents: [...]}, ...]: absolute pitch (MIDI note x 100), linear between the\n"
    "                       points, replacing the engine's own pitch from the first tick to the last\n"
    "  controllers          [{name, events: [{tick, value}, ...]}, ...], each value held until the next event. Names:\n"
    "                       Dynamics, Brightness, Gender (0..127, 64 neutral), Clearness, Growl, Breathiness, Air\n"
    "                       (0..127, 0 neutral), Exciter (-64..63), PitchBend (-8192..8191) and PitchBendSensitivity\n"
    "                       (semitones at full bend, 0..24, default 2)\n"
    "\n"
    "options:\n"
    "  --vqm FILE           the voice-quality library VQM.vdb, which Breathiness, Air and Exciter need (default: Explib/VQM.vdb\n"
    "                       of the VOCALOID install the bank sits in)\n"
    "  --effects DIR        an AttackReleaseLib folder; may be repeated (default: the bank's own and its install's)\n"
    "  --native-dir DIR     directory holding english-dictionary.tsv, for English lyrics (default: $OPENV5_NATIVE, else the\n"
    "                       bundled native/)\n"
    "  --f0 FILE            write the sung pitch as JSON {\"frameMs\":5,\"pitches\":[MIDI note, -1 where nothing is sung]}\n"
    "  --positions FILE     write each sung note's phoneme bounds in seconds as JSON\n"
    "  --phonemes FILE      write the phonemes of each note as JSON [{\"startTick\":N,\"phonemes\":\"...\"}, ...]; a note\n"
    "                       that is not sung has null\n"
    "  --no-audio           do not render; <out.wav> is omitted (--phonemes still works)\n"
    "  --list               print the bank's language, phonemes and the effects found, and exit\n";

struct Options {
    std::string bank, score, output, f0, positions, phonemes, native_dir;
    std::optional<std::filesystem::path> vqm;
    std::vector<std::string> effects;
    bool list = false, no_audio = false;
};

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

Options parse_arguments(int argc, char** argv) {
    Options options;
    const char* native = std::getenv("OPENV5_NATIVE");
    options.native_dir = native ? native : OPENV5_NATIVE_DIR;
    std::vector<std::string> positional;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw UsageError(arg + " needs a value.");
            return argv[++i];
        };
        if (arg == "--f0") options.f0 = value();
        else if (arg == "--positions") options.positions = value();
        else if (arg == "--phonemes") options.phonemes = value();
        else if (arg == "--no-audio") options.no_audio = true;
        else if (arg == "--native-dir") options.native_dir = value();
        else if (arg == "--vqm") options.vqm = utf8_path(value());
        else if (arg == "--effects") options.effects.push_back(value());
        else if (arg == "--list") options.list = true;
        else if (arg.starts_with("--")) throw UsageError("Unknown option " + arg + ".");
        else positional.push_back(arg);
    }
    size_t expected = options.list ? 1 : options.no_audio ? 2 : 3;
    if (positional.size() != expected)
        throw UsageError(options.list       ? "--list takes only the voicebank."
                         : options.no_audio ? "Expected <voicebank> <score.json> with --no-audio."
                                            : "Expected <voicebank> <score.json> <out.wav>.");
    if (options.no_audio && (!options.f0.empty() || !options.positions.empty())) throw UsageError("--f0 and --positions need the audio render.");
    options.bank = positional[0];
    if (!options.list) {
        options.score = positional[1];
        if (!options.no_audio) options.output = positional[2];
    }
    return options;
}

void write_text(const std::string& path, const std::string& text) {
    std::ofstream stream(utf8_path(path), std::ios::binary);
    if (!stream) throw InvalidDataError("Cannot write " + path + ".");
    stream << text;
}

void write_wav(const std::string& path, const std::vector<float>& samples, int rate) {
    std::ofstream out(utf8_path(path), std::ios::binary);
    if (!out) throw InvalidDataError("Cannot write " + path + ".");
    uint32_t bytes = static_cast<uint32_t>(samples.size() * 4);
    auto u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
    auto u16 = [&](uint16_t v) { out.write(reinterpret_cast<const char*>(&v), 2); };
    out.write("RIFF", 4);
    u32(36 + bytes);
    out.write("WAVEfmt ", 8);
    u32(16);
    u16(3);
    u16(1);
    u32(rate);
    u32(rate * 4);
    u16(4);
    u16(32);
    out.write("data", 4);
    u32(bytes);
    out.write(reinterpret_cast<const char*>(samples.data()), bytes);
    if (!out) throw InvalidDataError("Cannot write " + path + ".");
}

std::string number_text(double v) {
    char buffer[40];
    std::snprintf(buffer, sizeof buffer, "%.9g", v);
    return buffer;
}

std::string json_string(std::string_view text) {
    std::string result = "\"";
    for (char c : text) {
        if (c == '"' || c == '\\') result += '\\';
        result += c;
    }
    return result + "\"";
}

std::string join(const std::vector<std::string>& items, const char* separator) {
    std::string text;
    for (size_t i = 0; i < items.size(); i++) text += (i ? separator : "") + items[i];
    return text;
}

EffectLibraries effect_libraries(const Voicebank& bank, const Options& options) {
    EffectLibraries libraries;
    for (const auto& folder : options.effects) {
        if (!std::filesystem::is_directory(utf8_path(folder))) throw InvalidDataError(folder + " is not a folder.");
        libraries.add_folder(utf8_path(folder));
    }
    auto bank_folder = std::filesystem::absolute(bank.ddi_path).parent_path();
    libraries.add_folder(bank_folder / "AttackReleaseLib");
    libraries.add_folder(bank_folder.parent_path().parent_path() / "AttackReleaseLib");
    return libraries;
}

void print_bank(const Voicebank& bank, const EffectLibraries& libraries) {
    const char* language = !bank.language ? "none (phonemes only)" : *bank.language == 0 ? "Japanese" : *bank.language == 1 ? "English" : "Mandarin";
    std::printf("%s\n%s, lyric language: %s\n", utf8(bank.ddi_path.stem()).c_str(), bank.generation().c_str(), language);
    std::printf("voice-quality library: %s\n", bank.vqm_path ? utf8(*bank.vqm_path).c_str() : "none");
    std::printf("\nphonemes:\n ");
    for (const auto& phoneme : bank.ddi.phonemes) std::printf(" %s", phoneme.name.c_str());
    std::printf("\n");
    for (const auto& entry : libraries.entries()) {
        std::printf("\neffect library %s:\n", entry.id.c_str());
        for (bool attack : {true, false})
            for (const auto& effect : attack ? entry.library->attacks() : entry.library->releases())
                if (!effect.hidden()) std::printf("  %-7s %s\n", attack ? "attack" : "release", join(effect.level_names(), " / ").c_str());
    }
}

int run(const Options& options) {
    auto start = std::chrono::steady_clock::now();
    Voicebank bank(utf8_path(options.bank), options.vqm);
    EffectLibraries libraries = effect_libraries(bank, options);
    if (options.list) {
        print_bank(bank, libraries);
        return 0;
    }

    Score score = parse_score(read_text(utf8_path(options.score)));
    std::ranges::stable_sort(score.notes, {}, &ScoreNote::startTick);
    validate_score(score);

    auto phonemes = phonemize(bank, score, options.native_dir);
    for (size_t i = 0; i < score.notes.size(); i++) {
        const auto& note = score.notes[i];
        bool rest = trim(note.phonemes).empty() && (phonemizer::is_rest(note.lyric) || phonemizer::is_breath(note.lyric));
        if (!phonemes[i] && !rest)
            std::fprintf(stderr, "warning: note %zu ('%s') is not sung: %s.\n", i + 1, (trim(note.phonemes).empty() ? note.lyric : note.phonemes).c_str(),
                         trim(note.phonemes).empty() && phonemizer::is_held(note.lyric) ? "no sung note ends where it starts" : "the bank cannot sing it");
    }
    if (!options.phonemes.empty()) {
        std::string text = "[";
        for (size_t i = 0; i < score.notes.size(); i++)
            text += (i ? ",\n" : "") + std::string("{\"startTick\":") + std::to_string(score.notes[i].startTick) + ",\"phonemes\":" +
                    (phonemes[i] ? json_string(phonemes[i]->empty() ? "-" : join(*phonemes[i], " ")) : "null") + "}";
        write_text(options.phonemes, text + "]\n");
    }
    if (options.no_audio) return 0;

    auto loaded = std::chrono::steady_clock::now();
    auto rendered = render(bank, score, {options.native_dir, &libraries});
    auto done = std::chrono::steady_clock::now();
    write_wav(options.output, rendered.samples, SampleRate);

    if (!options.f0.empty()) {
        std::string text = "{\"frameMs\":5,\"pitches\":[";
        for (size_t i = 0; i < rendered.pitch.size(); i++) text += (i ? "," : "") + number_text(rendered.pitch[i]);
        write_text(options.f0, text + "]}\n");
    }
    if (!options.positions.empty()) {
        std::string text = "[";
        bool first = true;
        for (const auto& [index, timing] : rendered.timing) {
            std::vector<std::string> names, bounds, natural;
            for (const auto& phoneme : timing.phonemes) names.push_back(json_string(phoneme));
            for (double v : timing.bounds) bounds.push_back(number_text(v));
            for (double v : timing.natural) natural.push_back(number_text(v));
            text += (first ? "" : ",\n") + std::string("{\"note\":") + std::to_string(index) + ",\"phonemes\":[" + join(names, ",") + "],\"bounds\":[" +
                    join(bounds, ",") + "],\"natural\":[" + join(natural, ",") + "]}";
            first = false;
        }
        write_text(options.positions, text + "]\n");
    }

    double load_seconds = std::chrono::duration<double>(loaded - start).count();
    double render_seconds = std::chrono::duration<double>(done - loaded).count();
    double audio_seconds = static_cast<double>(rendered.samples.size()) / SampleRate;
    std::printf("%s: %.2f s of audio, loaded in %.2f s, rendered in %.2f s (%.1fx real time)\n", options.output.c_str(), audio_seconds, load_seconds,
                render_seconds, audio_seconds / render_seconds);
    return 0;
}

}

int main(int argc, char** argv) {
    try {
        Options options = parse_arguments(argc, argv);
        return run(options);
    } catch (const UsageError& e) {
        std::fprintf(stderr, "error: %s\n\n%s", e.what(), Usage);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
