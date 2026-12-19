#include "openv5/score.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "openv5/json.hpp"
#include "openv5/util.hpp"

namespace openv5 {

namespace {

std::string lower(std::string_view s) {
    std::string result(s);
    for (char& c : result) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return result;
}

bool find_property(json::Value object, std::string_view name, json::Value& out) {
    if (object.kind() != json::Kind::Object) throw InvalidDataError("Score: expected a JSON object.");
    std::string wanted = lower(name);
    bool found = false;
    for (auto member : object.enumerate_object()) {
        if (lower(member.name) == wanted) {
            out = member.value;
            found = true;
        }
    }
    return found && out.kind() != json::Kind::Null;
}

json::Value required(json::Value object, std::string_view name) {
    json::Value value;
    if (!find_property(object, name, value)) throw InvalidDataError("Score: missing property '" + std::string(name) + "'.");
    return value;
}

json::Value array_of(json::Value value, std::string_view name) {
    if (value.kind() != json::Kind::Array) throw InvalidDataError("Score: '" + std::string(name) + "' must be an array.");
    return value;
}

ScoreEffect parse_effect(json::Value value) {
    ScoreEffect effect;
    json::Value v;
    if (find_property(value, "library", v)) effect.library = v.get_string();
    for (auto level : array_of(required(value, "levels"), "levels").enumerate_array()) effect.levels.emplace_back(level.get_string());
    if (find_property(value, "speed", v)) effect.speed = v.get_int32();
    if (find_property(value, "topFactor", v)) effect.topFactor = v.get_double();
    return effect;
}

ScoreNote parse_note(json::Value value) {
    ScoreNote note;
    json::Value v;
    note.startTick = required(value, "startTick").get_int64();
    note.durationTick = required(value, "durationTick").get_int64();
    note.pitch = required(value, "pitch").get_int32();
    if (find_property(value, "lyric", v)) note.lyric = v.get_string();
    if (find_property(value, "phonemes", v)) note.phonemes = v.get_string();
    if (find_property(value, "phonemeTicks", v)) {
        std::vector<std::optional<int>> ticks;
        for (auto item : array_of(v, "phonemeTicks").enumerate_array())
            ticks.push_back(item.kind() == json::Kind::Null ? std::nullopt : std::optional<int>(item.get_int32()));
        note.phonemeTicks = std::move(ticks);
    }
    if (find_property(value, "velocity", v)) note.velocity = v.get_int32();
    if (find_property(value, "opening", v)) note.opening = v.get_int32();
    if (find_property(value, "attack", v)) note.attack = parse_effect(v);
    if (find_property(value, "release", v)) note.release = parse_effect(v);
    return note;
}

}

const std::vector<ControllerRange>& controller_ranges() {
    static const std::vector<ControllerRange> ranges = {
        {"Dynamics", 0, 127, 64},     {"Brightness", 0, 127, 64}, {"Clearness", 0, 127, 0},      {"Gender", 0, 127, 64},
        {"Growl", 0, 127, 0},         {"Breathiness", 0, 127, 0}, {"Air", 0, 127, 0},            {"Exciter", -64, 63, 0},
        {"PitchBend", -8192, 8191, 0}, {"PitchBendSensitivity", 0, 24, 2},
    };
    return ranges;
}

Score parse_score(std::string_view json_text) {
    auto document = json::Document::parse(std::string(json_text));
    json::Value root = document->root();
    Score score;
    json::Value v;
    score.tempoBpm = required(root, "tempoBpm").get_double();
    if (find_property(root, "tempoChanges", v))
        for (auto item : array_of(v, "tempoChanges").enumerate_array())
            score.tempoChanges.push_back({required(item, "tick").get_int64(), required(item, "bpm").get_double()});
    for (auto note : array_of(required(root, "notes"), "notes").enumerate_array()) score.notes.push_back(parse_note(note));
    if (find_property(root, "pitchCurves", v)) {
        for (auto item : array_of(v, "pitchCurves").enumerate_array()) {
            PitchCurve curve;
            for (auto tick : array_of(required(item, "ticks"), "ticks").enumerate_array()) curve.ticks.push_back(tick.get_int64());
            for (auto cents : array_of(required(item, "cents"), "cents").enumerate_array()) curve.cents.push_back(cents.get_double());
            score.pitchCurves.push_back(std::move(curve));
        }
    }
    if (find_property(root, "controllers", v)) {
        for (auto item : array_of(v, "controllers").enumerate_array()) {
            Controller controller;
            controller.name = required(item, "name").get_string();
            for (auto event : array_of(required(item, "events"), "events").enumerate_array())
                controller.events.push_back({required(event, "tick").get_int64(), required(event, "value").get_int32()});
            score.controllers.push_back(std::move(controller));
        }
    }
    return score;
}

void validate_score(const Score& score) {
    constexpr int64_t MaxTick = std::numeric_limits<int>::max() / 2;
    auto fail = [](const std::string& message) { throw InvalidDataError("Invalid score: " + message); };
    if (!(score.tempoBpm > 0) || !std::isfinite(score.tempoBpm)) fail("tempoBpm must be positive.");
    for (size_t i = 0; i < score.tempoChanges.size(); i++) {
        const auto& change = score.tempoChanges[i];
        if (!(change.bpm > 0) || !std::isfinite(change.bpm)) fail("tempoChanges bpm must be positive.");
        if (change.tick <= (i > 0 ? score.tempoChanges[i - 1].tick : 0) || change.tick > MaxTick)
            fail("tempoChanges must use strictly increasing positive ticks.");
    }
    if (score.notes.empty()) fail("no notes to render.");
    for (size_t i = 0; i < score.notes.size(); i++) {
        const auto& note = score.notes[i];
        std::string where = "note " + std::to_string(i + 1) + " ('" + (note.lyric.empty() ? note.phonemes : note.lyric) + "') ";
        if (note.startTick < 0) fail(where + "starts before tick 0.");
        if (note.durationTick <= 0) fail(where + "has no duration.");
        if (note.startTick > MaxTick || note.durationTick > MaxTick) fail(where + "exceeds the tick range.");
        if (note.pitch < 0 || note.pitch > 127) fail(where + "pitch must be 0-127.");
        if (note.velocity < 0 || note.velocity > 127) fail(where + "velocity must be 0-127.");
        if (note.opening < 0 || note.opening > 127) fail(where + "opening must be 0-127.");
        for (const auto* effect : {&note.attack, &note.release}) {
            if (!*effect) continue;
            if ((*effect)->levels.empty()) fail(where + "names an effect without levels.");
            if ((*effect)->speed < 0 || (*effect)->speed > 100) fail(where + "effect speed must be 0-100.");
            if (!((*effect)->topFactor >= 0 && (*effect)->topFactor <= 2)) fail(where + "effect topFactor must be within 0..2.");
        }
        if (i > 0 && note.startTick < score.notes[i - 1].startTick + score.notes[i - 1].durationTick)
            fail(where + "overlaps the previous note; scores must be monophonic.");
    }
    for (const auto& curve : score.pitchCurves) {
        if (curve.ticks.empty() || curve.ticks.size() != curve.cents.size()) fail("a pitch curve needs ticks and cents of the same length.");
        if (!std::is_sorted(curve.ticks.begin(), curve.ticks.end())) fail("pitch curve ticks must be non-decreasing.");
        if (curve.ticks.front() < -MaxTick || curve.ticks.back() > MaxTick) fail("pitch curve ticks exceed the tick range.");
        for (double cents : curve.cents)
            if (!std::isfinite(cents)) fail("a pitch curve contains a non-finite value.");
    }
    for (const auto& controller : score.controllers) {
        const auto& ranges = controller_ranges();
        auto range = std::find_if(ranges.begin(), ranges.end(), [&](const ControllerRange& r) { return r.name == controller.name; });
        if (range == ranges.end()) fail("unknown controller '" + controller.name + "'.");
        if (controller.events.empty()) fail("controller " + controller.name + " has no events.");
        for (size_t i = 0; i < controller.events.size(); i++) {
            const auto& event = controller.events[i];
            if (event.tick < -MaxTick || event.tick > MaxTick || (i > 0 && event.tick <= controller.events[i - 1].tick))
                fail("controller " + controller.name + " events must use strictly increasing ticks.");
            if (event.value < range->low || event.value > range->high)
                fail("controller " + controller.name + " values must be within " + std::to_string(range->low) + ".." + std::to_string(range->high) + ".");
        }
    }
}

TempoMap::TempoMap(const Score& score) {
    ticks_.push_back(0);
    starts_.push_back(0);
    tick_seconds_.push_back(60.0 / (score.tempoBpm * 480));
    for (const auto& change : score.tempoChanges) {
        starts_.push_back(starts_.back() + (change.tick - ticks_.back()) * tick_seconds_.back());
        ticks_.push_back(static_cast<double>(change.tick));
        tick_seconds_.push_back(60.0 / (change.bpm * 480));
    }
}

double TempoMap::seconds(double tick) const {
    size_t i = ticks_.size() - 1;
    while (i > 0 && ticks_[i] > tick) i--;
    return starts_[i] + (tick - ticks_[i]) * tick_seconds_[i];
}

double TempoMap::ticks(double seconds) const {
    size_t i = starts_.size() - 1;
    while (i > 0 && starts_[i] > seconds) i--;
    return ticks_[i] + (seconds - starts_[i]) / tick_seconds_[i];
}

}
