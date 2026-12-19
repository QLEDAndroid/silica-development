#include <cmath>
#include <string>

#include "check.hpp"
#include "openv5/score.hpp"
#include "openv5/util.hpp"

using namespace openv5;

namespace {

bool invalid(const std::string& text) {
    try {
        validate_score(parse_score(text));
    } catch (const InvalidDataError&) {
        return true;
    }
    return false;
}

void parses() {
    Score score = parse_score(R"({"tempoBpm": 90, "tempoChanges": [{"tick": 960, "bpm": 180}], "notes": [
        {"startTick": 0, "durationTick": 480, "pitch": 60, "lyric": "ら", "velocity": 80, "opening": 100,
         "attack": {"levels": ["Accent", "Soft"], "speed": 30, "topFactor": 1.5}},
        {"startTick": 480, "durationTick": 480, "pitch": 62, "phonemes": "4 a", "phonemeTicks": [-40, null],
         "release": {"library": "LIB", "levels": ["Fall"]}}],
        "pitchCurves": [{"ticks": [0, 480], "cents": [6000, 6100]}],
        "controllers": [{"name": "Brightness", "events": [{"tick": 0, "value": 90}]}]})");
    validate_score(score);
    CHECK(score.tempoBpm == 90 && score.tempoChanges.size() == 1 && score.notes.size() == 2);
    CHECK(score.notes[0].velocity == 80 && score.notes[0].opening == 100);
    CHECK(score.notes[0].attack && score.notes[0].attack->levels.size() == 2 && score.notes[0].attack->speed == 30 && score.notes[0].attack->topFactor == 1.5);
    CHECK(score.notes[1].velocity == 64 && score.notes[1].opening == 127 && !score.notes[1].attack);
    CHECK(score.notes[1].release && score.notes[1].release->library == "LIB" && score.notes[1].release->speed == 50);
    CHECK(score.notes[1].phonemeTicks && score.notes[1].phonemeTicks->size() == 2 && (*score.notes[1].phonemeTicks)[0] == -40 && !(*score.notes[1].phonemeTicks)[1]);
    CHECK(score.pitchCurves.size() == 1 && score.pitchCurves[0].cents[1] == 6100);
    CHECK(score.controllers.size() == 1 && score.controllers[0].events[0].value == 90);
}

void validates() {
    auto with = [](const std::string& rest) { return R"({"tempoBpm": 120, "notes": [{"startTick": 0, "durationTick": 480, "pitch": 60, "lyric": "a")" + rest; };
    CHECK(!invalid(with("}]}")));
    CHECK(invalid(R"({"tempoBpm": 120, "notes": []})"));
    CHECK(invalid(R"({"tempoBpm": 0, "notes": [{"startTick": 0, "durationTick": 480, "pitch": 60}]})"));
    CHECK(invalid(with(R"(, "velocity": 128}]})")));
    CHECK(invalid(with(R"(, "opening": -1}]})")));
    CHECK(invalid(with(R"(, "attack": {"levels": []}}]})")));
    CHECK(invalid(with(R"(, "attack": {"levels": ["x"], "topFactor": 2.5}}]})")));
    CHECK(invalid(with(R"(}, {"startTick": 240, "durationTick": 480, "pitch": 60, "lyric": "a"}]})")));
    CHECK(invalid(with(R"(}], "controllers": [{"name": "S5Air", "events": [{"tick": 0, "value": 0}]}]})")));
    CHECK(invalid(with(R"(}], "controllers": [{"name": "Exciter", "events": [{"tick": 0, "value": 64}]}]})")));
    CHECK(invalid(with(R"(}], "controllers": [{"name": "Growl", "events": [{"tick": 10, "value": 1}, {"tick": 10, "value": 2}]}]})")));
    CHECK(invalid(with(R"(}], "pitchCurves": [{"ticks": [0, 10], "cents": [6000]}]})")));
    CHECK(invalid(with(R"(}], "tempoChanges": [{"tick": 0, "bpm": 100}]})")));
}

void tempo() {
    Score score;
    score.tempoBpm = 120;
    score.tempoChanges = {{960, 60}, {1920, 240}};
    TempoMap map(score);
    CHECK(map.seconds(0) == 0 && map.seconds(480) == 0.5 && map.seconds(960) == 1.0);
    CHECK(map.seconds(1440) == 2.0 && map.seconds(1920) == 3.0 && map.seconds(2880) == 3.5);
    CHECK(map.seconds(-480) == -0.5);
    for (double tick : {-300.0, 0.0, 100.5, 960.0, 1500.0, 1920.0, 5000.0}) CHECK(std::abs(map.ticks(map.seconds(tick)) - tick) < 1e-9);
}

}

int main() {
    parses();
    validates();
    tempo();
    if (g_failures) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    return 0;
}
