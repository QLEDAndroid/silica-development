// Sings through the library with a real voicebank, given by OPENV5_VOICE (a .ddi or its folder); the lyric tests
// run on a Japanese bank.
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

#include "check.hpp"
#include "openv5/render.hpp"

using namespace openv5;

namespace {

int sample_at(int tick) { return static_cast<int>((LeadInSeconds + tick / 960.0) * SampleRate); }

double rms(const std::vector<float>& x, int from, int to) {
    double sum = 0;
    for (int i = from; i < to; i++) sum += static_cast<double>(x[i]) * x[i];
    return std::sqrt(sum / (to - from));
}

// The shortest lag whose autocorrelation comes near the strongest, so a multiple of the period is not taken for it.
double fundamental(const std::vector<float>& x, int from) {
    constexpr int Window = 2048, Lags = 630;
    std::vector<double> correlation(Lags);
    double peak = 0;
    for (int lag = 44; lag < Lags; lag++) {
        for (int i = 0; i < Window; i++) correlation[lag] += x[from + i] * x[from + i + lag];
        peak = std::max(peak, correlation[lag]);
    }
    for (int lag = 45; lag < Lags - 1; lag++)
        if (correlation[lag] >= 0.85 * peak && correlation[lag] >= correlation[lag - 1] && correlation[lag] >= correlation[lag + 1])
            return static_cast<double>(SampleRate) / lag;
    return 0;
}

double hz(double midi) { return 440 * std::pow(2, (midi - 69) / 12); }

Score score_of(std::initializer_list<ScoreNote> notes) {
    Score score;
    score.notes = notes;
    return score;
}

ScoreNote note(int tick, int length, int key, const char* phonemes) {
    ScoreNote n;
    n.startTick = tick;
    n.durationTick = length;
    n.pitch = key;
    n.phonemes = phonemes;
    return n;
}

void sings(const Voicebank& bank, const std::string& vowel, const std::string& syllable) {
    RenderOptions options{OPENV5_NATIVE_DIR, nullptr};
    auto first = note(0, 960, 60, vowel.c_str()), second = note(960, 960, 64, syllable.c_str()), last = note(3840, 480, 62, vowel.c_str());
    auto result = render(bank, score_of({first, second, last}), options);
    bool finite = true;
    for (float v : result.samples) finite = finite && std::isfinite(v);
    CHECK(finite);
    CHECK(rms(result.samples, sample_at(200), sample_at(800)) > 0.005);
    CHECK(rms(result.samples, sample_at(2700), sample_at(3300)) < 0.001);
    CHECK(rms(result.samples, sample_at(3900), sample_at(4200)) > 0.005);
    CHECK(std::abs(fundamental(result.samples, sample_at(600)) / hz(60) - 1) < 0.03);
    CHECK(std::abs(fundamental(result.samples, sample_at(1600)) / hz(64) - 1) < 0.03);
    CHECK(result.timing.size() == 3 && result.timing.at(1).phonemes.size() == 2 && result.timing.at(1).bounds.size() == 3);
    CHECK(std::abs(result.timing.at(0).bounds[0] - (LeadInSeconds + 0.0)) < 0.02);
    CHECK(result.timing.at(1).bounds[0] < result.timing.at(1).bounds[1] && std::abs(result.timing.at(1).bounds[1] - (LeadInSeconds + 1.0)) < 0.02);
    int pitched = static_cast<int>((LeadInSeconds + 0.6) / PitchFrameSeconds);
    CHECK(std::abs(result.pitch[pitched] - 60) < 0.5 && result.pitch[static_cast<int>(3.6 / PitchFrameSeconds)] < 0);

    Score bent = score_of({note(0, 960, 60, vowel.c_str())});
    bent.pitchCurves.push_back({{240, 960}, {6700, 6700}});
    auto curved = render(bank, bent, options);
    CHECK(std::abs(fundamental(curved.samples, sample_at(600)) / hz(67) - 1) < 0.03);

    Score wheel = score_of({note(0, 960, 60, vowel.c_str())});
    wheel.controllers.push_back({"PitchBend", {{0, 8191}}});
    wheel.controllers.push_back({"PitchBendSensitivity", {{0, 12}}});
    auto wheeled = render(bank, wheel, options);
    CHECK(std::abs(fundamental(wheeled.samples, sample_at(600)) / hz(72) - 1) < 0.03);

    Score quiet = score_of({note(0, 960, 60, vowel.c_str())});
    quiet.controllers.push_back({"Dynamics", {{-960, 20}}});
    auto loud = render(bank, score_of({note(0, 960, 60, vowel.c_str())}), options);
    auto soft = render(bank, quiet, options);
    CHECK(rms(soft.samples, sample_at(300), sample_at(800)) < 0.7 * rms(loud.samples, sample_at(300), sample_at(800)));

    auto held = note(480, 480, 62, "");
    held.lyric = "-";
    auto holding = render(bank, score_of({note(0, 480, 60, vowel.c_str()), held}), options);
    CHECK(rms(holding.samples, sample_at(600), sample_at(900)) > 0.005);
    CHECK(holding.timing.size() == 1);
}

void japanese(const Voicebank& bank) {
    Score score;
    for (const char* lyric : {"さ", "く", "ら", "-", "R", "きゃ"}) {
        ScoreNote n;
        n.startTick = 480 * static_cast<int>(score.notes.size());
        n.durationTick = 480;
        n.pitch = 62;
        n.lyric = lyric;
        score.notes.push_back(n);
    }
    auto phonemes = phonemize(bank, score, OPENV5_NATIVE_DIR);
    using V = std::vector<std::string>;
    CHECK(phonemes[0] == V({"s", "a"}) && phonemes[1] == V({"k", "M"}) && phonemes[2] == V({"4", "a"}));
    CHECK(phonemes[3] && phonemes[3]->empty());
    CHECK(!phonemes[4]);
    CHECK(phonemes[5] == V({"k'", "a"}));
    auto result = render(bank, score, {OPENV5_NATIVE_DIR, nullptr});
    CHECK(rms(result.samples, sample_at(100), sample_at(1900)) > 0.005);
    CHECK(rms(result.samples, sample_at(2000), sample_at(2200)) < 0.01);
}

}

int main() {
    const char* voice = std::getenv("OPENV5_VOICE");
    if (!voice) {
        std::puts("OPENV5_VOICE unset; skipping");
        return 77;
    }
    Voicebank bank{utf8_path(voice)};
    std::string vowel, consonant;
    for (const auto& phoneme : bank.ddi.phonemes) {
        bool holdable = bank.ddi.find_stationary(phoneme.name) != nullptr;
        if (vowel.empty() && bank.ddi.in_group("Vowels", phoneme.name) && holdable) vowel = phoneme.name;
    }
    for (const auto& phoneme : bank.ddi.phonemes)
        if (consonant.empty() && bank.ddi.in_group("Nasals", phoneme.name) && bank.ddi.find_articulation(phoneme.name, vowel)) consonant = phoneme.name;
    CHECK(!vowel.empty() && !consonant.empty());
    sings(bank, vowel, consonant + " " + vowel);
    if (bank.language == 0) japanese(bank);
    if (g_failures) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    return 0;
}
