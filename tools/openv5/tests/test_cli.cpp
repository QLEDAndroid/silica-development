// Renders through the command line with a real voicebank, given by OPENV5_VOICE.
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "check.hpp"
#include "openv5/voicebank.hpp"

namespace fs = std::filesystem;

namespace {

fs::path scratch;

int run(const std::string& arguments, std::string& output) {
    fs::path log = scratch / "log.txt";
    int raw = std::system((std::string(OPENV5_RENDER_CLI) + " " + arguments + " > " + log.string() + " 2>&1").c_str());
    output = openv5::read_text(log);
    return WEXITSTATUS(raw);
}

std::vector<float> samples(const fs::path& wav) {
    std::string raw = openv5::read_text(wav);
    std::vector<float> values((raw.size() - 44) / 4);
    std::memcpy(values.data(), raw.data() + 44, values.size() * 4);
    return values;
}

double rms(const std::vector<float>& x, size_t from, size_t to) {
    double sum = 0;
    for (size_t i = from; i < to && i < x.size(); i++) sum += static_cast<double>(x[i]) * x[i];
    return std::sqrt(sum / (to - from));
}

}

int main() {
    const char* voice = std::getenv("OPENV5_VOICE");
    if (!voice) {
        std::puts("OPENV5_VOICE unset; skipping");
        return 77;
    }
    scratch = fs::temp_directory_path() / "openv5_test_cli";
    fs::create_directories(scratch);
    std::string quoted = "'" + std::string(voice) + "'";
    fs::path score = scratch / "score.json", wav = scratch / "out.wav", f0 = scratch / "f0.json", positions = scratch / "positions.json",
             phonemes = scratch / "phonemes.json";

    std::string output;
    CHECK(run(quoted + " --list", output) == 0);
    CHECK(output.find("phonemes:") != std::string::npos);

    std::string vowel;
    {
        openv5::Voicebank bank{openv5::utf8_path(voice)};
        for (const auto& phoneme : bank.ddi.phonemes)
            if (vowel.empty() && bank.ddi.in_group("Vowels", phoneme.name) && bank.ddi.find_stationary(phoneme.name)) vowel = phoneme.name;
    }
    auto sung = [&](int tick, int length, int key, const std::string& more = "") {
        return "{\"startTick\": " + std::to_string(tick) + ", \"durationTick\": " + std::to_string(length) + ", \"pitch\": " + std::to_string(key) +
               ", \"phonemes\": \"" + vowel + "\"" + more + "}";
    };
    std::ofstream(score) << "{\"tempoBpm\": 120, \"notes\": [" << sung(0, 480, 64) << "," << sung(480, 960, 67)
                         << R"(,{"startTick": 1440, "durationTick": 480, "pitch": 67, "lyric": "R"},)" << sung(2880, 480, 62) << "]}";
    CHECK_MSG(run(quoted + " " + score.string() + " " + wav.string() + " --f0 " + f0.string() + " --positions " + positions.string() + " --phonemes " +
                      phonemes.string(),
                  output) == 0,
              output);
    auto audio = samples(wav);
    bool finite = true;
    for (float v : audio) finite = finite && std::isfinite(v);
    CHECK(finite);
    // 0.5 s of lead-in, notes until 2.0 s, a rest, the last note from 3.5 s.
    CHECK(rms(audio, 44100 * 0.7, 44100 * 1.8) > 0.005);
    CHECK(rms(audio, 44100 * 2.6, 44100 * 3.2) < 0.002);
    CHECK(rms(audio, 44100 * 3.6, 44100 * 3.9) > 0.005);
    CHECK(openv5::read_text(f0).starts_with("{\"frameMs\":5,\"pitches\":["));
    CHECK(openv5::read_text(positions).starts_with("[{\"note\":0,\"phonemes\":[\"" + vowel + "\"],\"bounds\":["));
    CHECK(openv5::read_text(phonemes).find("{\"startTick\":1440,\"phonemes\":null}") != std::string::npos);

    CHECK(run(quoted + " " + score.string() + " --no-audio --phonemes " + phonemes.string(), output) == 0);
    CHECK(run(quoted + " " + score.string(), output) == 2);
    CHECK(run(quoted + " " + score.string() + " " + wav.string() + " --take 1", output) == 2);
    CHECK(run((scratch / "missing.ddi").string() + " --list", output) == 1);

    std::ofstream(score) << "{\"tempoBpm\": 120, \"notes\": [" << sung(0, 480, 64, R"(, "attack": {"levels": ["No such effect"]})") << "]}";
    CHECK(run(quoted + " " + score.string() + " " + wav.string(), output) == 1);
    CHECK(output.find("no attack effect") != std::string::npos);

    fs::remove_all(scratch);
    if (g_failures) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    return 0;
}
