#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace openv5 {

// An attack or release effect of an AttackReleaseLib library: its level names as the editor shows them, speed 0..100
// and strength 0..2. An empty library means any library that has the effect.
struct ScoreEffect {
    std::string library;
    std::vector<std::string> levels;
    int speed = 50;
    double topFactor = 1;
};

struct ScoreNote {
    int64_t startTick = 0;
    int64_t durationTick = 0;
    int pitch = 0;
    std::string lyric;
    std::string phonemes;
    // Edited start of each phoneme in ticks from the note's start, null where unedited.
    std::optional<std::vector<std::optional<int>>> phonemeTicks;
    int velocity = 64;
    int opening = 127;
    std::optional<ScoreEffect> attack;
    std::optional<ScoreEffect> release;
};

struct ControllerEvent {
    int64_t tick;
    int value;
};

struct Controller {
    std::string name;
    std::vector<ControllerEvent> events;
};

// Absolute pitch in cents (MIDI note x 100), linear between its points; it replaces the engine's own pitch from its
// first tick to its last.
struct PitchCurve {
    std::vector<int64_t> ticks;
    std::vector<double> cents;
};

struct TempoChange {
    int64_t tick;
    double bpm;
};

struct Score {
    double tempoBpm = 120;
    std::vector<TempoChange> tempoChanges;
    std::vector<ScoreNote> notes;
    std::vector<PitchCurve> pitchCurves;
    std::vector<Controller> controllers;
};

struct ControllerRange {
    std::string_view name;
    int low, high, neutral;
};

const std::vector<ControllerRange>& controller_ranges();

Score parse_score(std::string_view json_text);
void validate_score(const Score& score);

// Seconds from tick 0 and back. tempoBpm holds from tick 0 and before it; each tempoChange holds from its tick.
class TempoMap {
public:
    explicit TempoMap(const Score& score);

    double seconds(double tick) const;
    double ticks(double seconds) const;

private:
    std::vector<double> ticks_;
    std::vector<double> starts_;
    std::vector<double> tick_seconds_;
};

}
