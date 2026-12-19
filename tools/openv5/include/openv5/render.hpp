#pragma once

#include <map>
#include <optional>
#include <string>
#include <vector>

#include "openv5/score.hpp"
#include "openv5/voicebank.hpp"

namespace openv5 {

constexpr int SampleRate = 44100;
// Score tick 0 is this far into the render.
constexpr double LeadInSeconds = 0.5;
constexpr double PitchFrameSeconds = 0.005;

// bounds holds each phoneme's start and the last one's end, in seconds from the start of the render; natural is the
// same without the score's phonemeTicks.
struct NoteTiming {
    std::vector<std::string> phonemes;
    std::vector<double> bounds;
    std::vector<double> natural;
};

struct RenderResult {
    std::vector<float> samples;
    // MIDI note numbers per PitchFrameSeconds, negative where nothing is sung.
    std::vector<float> pitch;
    // By index into the score's notes; a note that is not sung has no entry.
    std::map<int, NoteTiming> timing;
};

struct RenderOptions {
    // Holds english-dictionary.tsv, for English lyrics.
    std::string native_directory;
    const EffectLibraries* effects = nullptr;
};

// The phonemes each note of the score sings on this bank: empty for a held note, none for a note that is not sung
// (a rest, a breath, or a lyric the bank cannot sing).
std::vector<std::optional<std::vector<std::string>>> phonemize(const Voicebank& bank, const Score& score, const std::string& native_directory);

RenderResult render(const Voicebank& bank, const Score& score, const RenderOptions& options);

}
