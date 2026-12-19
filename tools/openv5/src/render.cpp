#include "openv5/render.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

#include "openv5/parallel.hpp"
#include "openv5/phonemizer.hpp"
#include "openv5/pitch_planner.hpp"
#include "openv5/schedule.hpp"
#include "openv5/synthesizer.hpp"

namespace openv5 {

namespace {

constexpr double FrameSeconds = Synthesizer::Hop / Synthesizer::SampleRate;
// Room before a phrase for its lead consonants and after it for the release.
constexpr double HeadSeconds = 0.4, TailSeconds = 0.5;
// DSE gives a note's lead consonants at most this long before the note.
constexpr double LeadWindowSeconds = 0.4;
// Notes further apart than this do not hear each other, so they are sung as separate phrases.
constexpr double PhraseGapSeconds = 1;

constexpr std::string_view SyllabicNasal = "N\\";

struct NasalAllophone {
    std::string_view nasal;
    std::vector<std::string_view> following;
};

const std::vector<NasalAllophone>& nasal_allophones() {
    static const std::vector<NasalAllophone> allophones = {
        {"m", {"m", "p", "b"}},
        {"m'", {"m'", "p'", "b'"}},
        {"n", {"n", "t", "d", "ts", "dz", "tS", "dZ", "4", "z", "Z", "t'", "d'", "4'"}},
        {"J", {"J"}},
        {"N", {"k", "g", "N"}},
        {"N'", {"k'", "g'", "N'"}},
    };
    return allophones;
}

// A note of the score that the bank sings; phonemes is empty for a held note.
struct SungNote {
    int id;
    int64_t tick, length;
    int key;
    std::vector<std::string> phonemes;
    bool from_lyric;
    const std::vector<std::optional<int>>* timing;
    int velocity, opening;
    std::optional<DvqmNoteEffect> attack, release;
};

struct PhraseRender {
    double origin;
    std::vector<float> samples;
    std::vector<double> pitch;
    std::map<int, NoteTiming> timing;
};

struct PlacedPhone {
    int owner;
    std::string phoneme;
    double natural;
    std::optional<double> edited;
    double velocity, opening;
};

int nearest_int(double v) { return static_cast<int>(std::nearbyint(v)); }

// The engine reads 0..127 controllers as round(v / 127 * 127.5) / 128.
double controller(double value) { return std::nearbyint(std::clamp(value, 0.0, 127.0) / 127 * 127.5) / 128; }

std::string join(const std::vector<std::string>& tokens, size_t from, size_t to) {
    std::string text;
    for (size_t i = from; i < to; i++) text += (i > from ? " " : "") + tokens[i];
    return text;
}

// "+" notes take the syllables of the word before them: a syllable ends one consonant before the next vowel, or two
// when more than one consonant lies between.
std::map<int, std::string> spread_words(const Voicebank& bank, const Score& score, const std::string& native_directory) {
    std::map<int, std::string> result;
    int word = -1;
    std::vector<int> group;
    auto finish_word = [&] {
        if (word >= 0 && group.size() > 1) {
            if (auto phones = phonemizer::read(bank.ddi, bank.language, trim(score.notes[word].lyric), native_directory)) {
                int start = 0, previous_vowel = -1;
                size_t slot = 0;
                for (int i = 0; i < static_cast<int>(phones->size()) && slot < group.size() - 1; i++) {
                    if (!bank.ddi.in_group("Vowels", (*phones)[i])) continue;
                    if (previous_vowel >= 0) {
                        int boundary = previous_vowel + (i - previous_vowel > 2 ? 2 : 1);
                        result[group[slot++]] = join(*phones, start, boundary);
                        start = boundary;
                    }
                    previous_vowel = i;
                }
                if (slot > 0) result[group[slot]] = join(*phones, start, phones->size());
            }
        }
        group.clear();
        word = -1;
    };
    int64_t end = -1;
    for (int i = 0; i < static_cast<int>(score.notes.size()); i++) {
        const auto& note = score.notes[i];
        if (note.startTick != end) finish_word();
        end = note.startTick + note.durationTick;
        auto lyric = trim(note.lyric);
        bool typed = !trim(note.phonemes).empty();
        if (!typed && phonemizer::is_continuation(lyric)) {
            result[i] = "";
            if (word >= 0) group.push_back(i);
            continue;
        }
        if (!typed && phonemizer::is_held(lyric)) continue;
        finish_word();
        if (!typed && !lyric.empty() && !phonemizer::is_rest(lyric) && !phonemizer::is_breath(lyric)) {
            word = i;
            group.push_back(i);
        }
    }
    finish_word();
    return result;
}

// ん takes the place of articulation of what follows, as VOCALOID's Japanese banks are recorded: N\ only before
// vowels, fricatives, glides and silence, or when the bank lacks the cluster.
std::string nasal(const DdiFile& ddi, std::string_view next) {
    for (const auto& [name, following] : nasal_allophones())
        if (std::find(following.begin(), following.end(), next) != following.end() && ddi.find_articulation(name, next)) return std::string(name);
    return std::string(SyllabicNasal);
}

// FUN_1801acbc0: the first vowel, else the first sonorant with a stationary unit, else anything stationary.
int nucleus_of(const DdiFile& ddi, const std::vector<std::string>& tokens) {
    auto first = [&](auto&& matches) {
        auto found = std::find_if(tokens.begin(), tokens.end(), matches);
        return found == tokens.end() ? -1 : static_cast<int>(found - tokens.begin());
    };
    int i = first([&](const std::string& t) { return ddi.in_group("Vowels", t) && ddi.find_stationary(t); });
    if (i < 0)
        i = first([&](const std::string& t) {
            return (ddi.in_group("Nasals", t) || ddi.in_group("Semivowels", t) || ddi.in_group("Liquids", t)) && ddi.find_stationary(t);
        });
    if (i < 0) i = first([&](const std::string& t) { return ddi.find_stationary(t) != nullptr; });
    return i < 0 ? static_cast<int>(tokens.size()) - 1 : i;
}

double half_seconds(const DdiFile& ddi, std::string_view a, std::string_view b, bool right, double cents) {
    const Unit* unit = ddi.find_articulation(a, b);
    if (!unit || unit->parts.empty()) return 0;
    std::vector<const Part*> parts;
    for (const auto& part : unit->parts) parts.push_back(&part);
    const Part* part = schedule::choose_part(parts, cents);
    if (part->segments.size() < 2) return 0;
    const Segment& segment = right ? part->segments.back() : part->segments.front();
    return (segment.end - segment.start) * FrameSeconds;
}

// Where each phoneme starts in what DSE scheduled: the first frame of each run of frames sounding it, matched in
// order; none when the runs do not line up with the phonemes, as when a vowel is held into the same vowel.
std::optional<std::vector<int>> onsets(const std::vector<FrameRequest>& requests, const std::vector<Phone>& phones) {
    std::vector<int> frames;
    std::string_view last;
    size_t matched = 0;
    for (size_t f = 0; f < requests.size(); f++) {
        std::string_view phoneme = requests[f].part ? std::string_view(requests[f].phoneme) : std::string_view();
        if (phoneme != last && !phoneme.empty() && phoneme != schedule::Silence) {
            if (matched >= phones.size() || phones[matched].phoneme != phoneme) return std::nullopt;
            frames.push_back(static_cast<int>(f));
            matched++;
        }
        last = phoneme;
    }
    if (matched != phones.size()) return std::nullopt;
    return frames;
}

const Controller* find_controller(const Score& score, std::string_view name) {
    for (const auto& controller : score.controllers)
        if (controller.name == name) return &controller;
    return nullptr;
}

// The phrase on DSE's frame grid. Phonemes are placed as VOCALOID's banks expect (ん takes the place of articulation
// of what follows, the nucleus starts on the note, consonants before it take the natural length of their two unit
// halves, a coda ends with the note), then DSE schedules the notes itself; where a phoneme's start was edited the
// phrase is scheduled from the phonemes instead. Pitch is DSE's planned pitch with the score's curves over it.
PhraseRender synthesize(const Voicebank& bank, const Score& score, const TempoMap& tempo, const std::vector<SungNote>& phrase) {
    const DdiFile& ddi = bank.ddi;
    auto seconds = [&](double tick) { return LeadInSeconds + tempo.seconds(tick); };
    int count = static_cast<int>(phrase.size());

    // A sung note's vowel lasts through the held notes after it.
    std::vector<int64_t> group_end(count);
    for (int j = count - 1; j >= 0; j--)
        group_end[j] = j + 1 < count && phrase[j + 1].phonemes.empty() ? group_end[j + 1] : phrase[j].tick + phrase[j].length;
    std::vector<int> sung;
    for (int j = 0; j < count; j++)
        if (!phrase[j].phonemes.empty()) sung.push_back(j);
    int sung_count = static_cast<int>(sung.size());
    auto touching = [&](int k, int step) {
        if (k + step < 0 || k + step >= sung_count) return -1;
        bool touches = step < 0 ? group_end[sung[k - 1]] == phrase[sung[k]].tick : group_end[sung[k]] == phrase[sung[k + 1]].tick;
        return touches ? sung[k + step] : -1;
    };

    std::vector<std::vector<std::string>> tokens;
    for (const auto& note : phrase) tokens.push_back(note.phonemes);
    if (bank.language == 0) {
        for (int k = 0; k < sung_count; k++) {
            int j = sung[k];
            if (!phrase[j].from_lyric) continue;
            int next = touching(k, 1);
            std::string after = next >= 0 ? phrase[next].phonemes[0] : std::string(schedule::Silence);
            for (size_t i = 0; i < tokens[j].size(); i++)
                if (tokens[j][i] == SyllabicNasal) tokens[j][i] = nasal(ddi, i + 1 < tokens[j].size() ? tokens[j][i + 1] : after);
        }
    }

    std::vector<PlacedPhone> phones;
    for (int k = 0; k < sung_count; k++) {
        int j = sung[k];
        const auto& note = phrase[j];
        const auto& t = tokens[j];
        int previous = touching(k, -1), next = touching(k, 1);
        std::string before = previous >= 0 ? tokens[previous].back() : std::string(schedule::Silence);
        std::string after = next >= 0 ? tokens[next][0] : std::string(schedule::Silence);
        double cents = (note.key - 69) * 100.0;
        double start = seconds(note.tick), end = seconds(group_end[j]);
        int nucleus = nucleus_of(ddi, t);
        int size = static_cast<int>(t.size());

        std::vector<double> lead(nucleus);
        double lead_sum = 0;
        for (int i = 0; i < nucleus; i++) {
            lead[i] = half_seconds(ddi, i == 0 ? before : t[i - 1], t[i], true, cents - 150) + half_seconds(ddi, t[i], t[i + 1], false, cents - 150);
            lead_sum += lead[i];
        }
        double available = j > 0 ? std::min(LeadWindowSeconds, (start - seconds(phrase[j - 1].tick)) / 2) : LeadWindowSeconds;
        double lead_scale = lead_sum > available ? available / lead_sum : 1;

        int tail = size - nucleus - 1;
        std::vector<double> coda(tail);
        double coda_sum = 0;
        for (int i = 0; i < tail; i++) {
            int c = nucleus + 1 + i;
            coda[i] = half_seconds(ddi, t[c - 1], t[c], true, cents) + half_seconds(ddi, t[c], c + 1 < size ? t[c + 1] : after, false, cents);
            coda_sum += coda[i];
        }
        double coda_scale = coda_sum > (end - start) / 2 ? (end - start) / 2 / coda_sum : 1;

        std::vector<double> starts(size);
        double at = start - lead_sum * lead_scale;
        for (int i = 0; i < nucleus; i++) {
            starts[i] = at;
            at += lead[i] * lead_scale;
        }
        starts[nucleus] = start;
        at = end - coda_sum * coda_scale;
        for (int i = 0; i < tail; i++) {
            starts[nucleus + 1 + i] = at;
            at += coda[i] * coda_scale;
        }
        for (int i = 0; i < size; i++) {
            std::optional<double> edited;
            if (note.timing && i < static_cast<int>(note.timing->size()) && (*note.timing)[i]) edited = seconds(note.tick + *(*note.timing)[i]);
            phones.push_back({j, t[i], starts[i], edited, controller(note.velocity), std::clamp(note.opening, 0, 127) / 127.0});
        }
    }
    int phone_count = static_cast<int>(phones.size());

    double earliest = std::numeric_limits<double>::infinity();
    for (const auto& phone : phones) earliest = std::min(earliest, phone.edited.value_or(phone.natural));
    double origin = std::min(seconds(phrase[0].tick) - HeadSeconds, earliest - 0.1);
    auto frame_of = [&](double time) { return nearest_int((time - origin) / FrameSeconds); };
    int frame_count = static_cast<int>(std::ceil((seconds(phrase.back().tick + phrase.back().length) + TailSeconds - origin) / FrameSeconds));

    // Each phoneme lasts until the next one starts, or until its note's end when the next starts later. A phoneme
    // edited to before the one it follows starts with it.
    auto spans = [&](std::vector<int> starts, bool edited) {
        for (int q = 1; q < phone_count; q++) starts[q] = std::max(starts[q], starts[q - 1]);
        std::vector<Phone> result(phone_count);
        for (int q = 0; q < phone_count; q++) {
            int owner_end = frame_of(seconds(group_end[phones[q].owner]));
            int stop = q + 1 < phone_count && starts[q + 1] <= owner_end ? starts[q + 1] : owner_end;
            result[q] = {phones[q].phoneme, starts[q], std::max(stop, starts[q] + 1), edited && phones[q].edited, phones[q].velocity, phones[q].opening};
        }
        return result;
    };

    auto planner_note = [&](const SungNote& note) {
        PitchPlanner::Note planned;
        planned.start = frame_of(seconds(note.tick));
        planned.end = planned.start + static_cast<int>(std::floor((seconds(note.tick + note.length) - seconds(note.tick)) / FrameSeconds));
        planned.pitch = static_cast<float>((note.key - 69) * 100);
        planned.velocity = note.velocity;
        planned.dynamics = 0.5f;
        return planned;
    };
    PitchPlanner planner(FrameSeconds);
    auto style = PitchPlanner::Style::for_note();
    for (const auto& note : phrase) {
        auto planned = planner_note(note);
        planner.plan(planned.start - PitchPlanner::CommitDelay, planned, style);
    }
    std::vector<double> pitch(frame_count);
    double held = std::numeric_limits<double>::quiet_NaN();
    for (int f = 0; f < frame_count; f++) {
        float planned = planner.get(f)[0];
        if (planned > PitchPlanner::Unset) held = planned;
        pitch[f] = held;
    }
    auto first_set = std::find_if(pitch.begin(), pitch.end(), [](double v) { return !std::isnan(v); });
    if (first_set != pitch.end()) std::fill(pitch.begin(), first_set, *first_set);
    for (const auto& curve : score.pitchCurves) {
        int points = static_cast<int>(curve.ticks.size());
        std::vector<double> times(points);
        for (int i = 0; i < points; i++) times[i] = seconds(curve.ticks[i]);
        for (int f = std::max(0, frame_of(times[0])); f < frame_count && origin + f * FrameSeconds <= times.back(); f++) {
            double time = origin + f * FrameSeconds;
            int after = static_cast<int>(std::find_if(times.begin(), times.end(), [&](double t) { return t >= time; }) - times.begin());
            int a = std::max(after - 1, 0);
            double from = curve.cents[a] / 100, to = curve.cents[after] / 100;
            double note = times[after] > times[a] ? from + (to - from) * (time - times[a]) / (times[after] - times[a]) : to;
            pitch[f] = (note - 69) * 100;
        }
    }

    auto lane = [&](std::string_view name) {
        const auto& ranges = controller_ranges();
        int neutral = std::find_if(ranges.begin(), ranges.end(), [&](const ControllerRange& r) { return r.name == name; })->neutral;
        std::vector<double> values(frame_count, neutral);
        if (const Controller* found = find_controller(score, name)) {
            const auto& events = found->events;
            int s = -1, event_count = static_cast<int>(events.size());
            for (int f = 0; f < frame_count; f++) {
                double tick = tempo.ticks(origin + f * FrameSeconds - LeadInSeconds);
                while (s + 1 < event_count && events[s + 1].tick <= tick) s++;
                if (s >= 0) values[f] = events[s].value;
            }
        }
        return values;
    };
    if (find_controller(score, "PitchBend")) {
        auto bend = lane("PitchBend"), sensitivity = lane("PitchBendSensitivity");
        for (int f = 0; f < frame_count; f++) pitch[f] += bend[f] / 8192 * sensitivity[f] * 100;
    }
    std::function<double(int)> pitch_at = [&](int f) { return pitch[std::clamp(f, 0, frame_count - 1)]; };

    std::vector<ScheduledNote> notes;
    for (int j = 0; j < count; j++) {
        auto plan = planner_note(phrase[j]);
        if (phrase[j].phonemes.empty()) {
            auto& last = notes.back();
            last.length = plan.end - last.start;
            last.plan.push_back(plan);
            last.release = phrase[j].release;
            continue;
        }
        notes.push_back({tokens[j], plan.start, plan.end - plan.start, {plan}, std::clamp(phrase[j].opening, 0, 127) / 127.0,
                         controller(phrase[j].velocity), phrase[j].attack, phrase[j].release});
    }

    std::vector<int> natural_starts(phone_count);
    for (int q = 0; q < phone_count; q++) natural_starts[q] = frame_of(phones[q].natural);
    auto computed = spans(natural_starts, false);
    PitchPlanner schedule_planner(FrameSeconds);
    auto scheduled = schedule::build_notes(ddi, bank.ddb, notes, frame_count, schedule_planner, pitch_at);
    auto natural = computed;
    if (scheduled)
        if (auto found = onsets(*scheduled, computed)) natural = spans(*found, false);
    bool edited = std::any_of(phones.begin(), phones.end(), [](const PlacedPhone& p) { return p.edited.has_value(); });
    auto final_spans = natural;
    std::vector<FrameRequest> requests;
    if (!edited && scheduled) {
        requests = std::move(*scheduled);
    } else {
        if (edited) {
            std::vector<int> starts(phone_count);
            for (int q = 0; q < phone_count; q++) starts[q] = phones[q].edited ? frame_of(*phones[q].edited) : natural[q].start;
            final_spans = spans(starts, true);
        }
        requests = schedule::build(ddi, bank.ddb, final_spans, frame_count, pitch_at, [&](int f) { return planner.get(f)[1]; });
        if (edited) {
            if (auto actual = onsets(requests, final_spans)) {
                std::vector<int> starts(phone_count);
                for (int q = 0; q < phone_count; q++) starts[q] = phones[q].edited ? final_spans[q].start : (*actual)[q];
                final_spans = spans(starts, true);
            }
        }
    }

    auto dynamics = lane("Dynamics"), brightness = lane("Brightness"), clearness = lane("Clearness"), gender = lane("Gender");
    auto growl = lane("Growl"), breathiness = lane("Breathiness"), air = lane("Air"), exciter = lane("Exciter");
    for (int f = 0; f < frame_count; f++) {
        auto& r = requests[f];
        r.pitch_cents = pitch[f];
        r.velocity = planner.get(f)[1];
        r.dynamics = controller(dynamics[f]);
        r.brightness = controller(brightness[f]);
        r.clearness = controller(clearness[f]);
        // GEN 127 is the most masculine, the engine's control the reverse: the editor sends 127 - GEN, but 64 as itself.
        r.gender = controller(gender[f] == 64 ? 64 : 127 - gender[f]);
        r.growl = controller(growl[f]);
        r.breathiness = controller(breathiness[f]);
        r.air = controller(air[f]);
        r.exciter = controller(exciter[f] + 64);
    }
    dvqm::apply(ddi, notes, requests);

    PhraseRender render;
    render.origin = origin;
    render.samples = Synthesizer(ddi, bank.ddb, &bank.vqm).render(requests);
    render.pitch.resize(frame_count);
    for (int f = 0; f < frame_count; f++)
        render.pitch[f] = requests[f].part && requests[f].position >= 0 ? requests[f].pitch_cents : std::numeric_limits<double>::quiet_NaN();

    auto at_frame = [&](int frame) { return origin + frame * FrameSeconds; };
    for (int q = 0; q < phone_count;) {
        int owner = phones[q].owner, last = q;
        while (last + 1 < phone_count && phones[last + 1].owner == owner) last++;
        NoteTiming& timing = render.timing[phrase[owner].id];
        for (int m = q; m <= last; m++) {
            timing.phonemes.push_back(phones[m].phoneme);
            timing.bounds.push_back(phones[m].edited ? *phones[m].edited : at_frame(final_spans[m].start));
            timing.natural.push_back(at_frame(natural[m].start));
        }
        timing.bounds.push_back(at_frame(final_spans[last].end));
        timing.natural.push_back(at_frame(natural[last].end));
        q = last + 1;
    }
    return render;
}

}

std::vector<std::optional<std::vector<std::string>>> phonemize(const Voicebank& bank, const Score& score, const std::string& native_directory) {
    auto spread = spread_words(bank, score, native_directory);
    std::vector<std::optional<std::vector<std::string>>> result(score.notes.size());
    int64_t sung_end = -1;
    for (int i = 0; i < static_cast<int>(score.notes.size()); i++) {
        const auto& note = score.notes[i];
        auto lyric = trim(note.lyric);
        bool typed = !trim(note.phonemes).empty() || lyric.empty();
        if (!typed && (phonemizer::is_rest(lyric) || phonemizer::is_breath(lyric))) continue;
        std::optional<std::vector<std::string>> phonemes;
        if (auto syllable = spread.find(i); syllable != spread.end()) {
            if (syllable->second.empty()) continue;
            phonemes = phonemizer::bank_phonemes(bank.ddi, syllable->second);
        } else if (typed) {
            phonemes = phonemizer::bank_phonemes(bank.ddi, note.phonemes);
        } else if (phonemizer::is_held(lyric)) {
            // A held note only holds a sung note it touches.
            if (sung_end == note.startTick) phonemes.emplace();
        } else {
            phonemes = phonemizer::read(bank.ddi, bank.language, lyric, native_directory);
        }
        if (!phonemes) continue;
        sung_end = note.startTick + note.durationTick;
        result[i] = std::move(phonemes);
    }
    return result;
}

RenderResult render(const Voicebank& bank, const Score& score, const RenderOptions& options) {
    TempoMap tempo(score);
    auto seconds = [&](double tick) { return LeadInSeconds + tempo.seconds(tick); };
    auto phonemes = phonemize(bank, score, options.native_directory);
    auto spread = spread_words(bank, score, options.native_directory);

    auto effect_of = [&](int index, const std::optional<ScoreEffect>& effect, bool attack) -> std::optional<DvqmNoteEffect> {
        if (!effect) return std::nullopt;
        const DvqmEffect* found = options.effects ? options.effects->find(*effect, attack) : nullptr;
        if (!found) {
            std::string name;
            for (const auto& level : effect->levels) name += (name.empty() ? "" : " ") + level;
            throw InvalidDataError("Note " + std::to_string(index + 1) + ": no " + (attack ? "attack" : "release") + " effect '" + name +
                                   "' in the effect libraries.");
        }
        return DvqmNoteEffect{found, effect->speed, effect->topFactor};
    };

    std::vector<std::vector<SungNote>> phrases;
    for (int i = 0; i < static_cast<int>(score.notes.size()); i++) {
        if (!phonemes[i]) continue;
        const auto& note = score.notes[i];
        bool from_lyric = trim(note.phonemes).empty() && !trim(note.lyric).empty() && !spread.contains(i);
        SungNote sung{i, note.startTick, note.durationTick, note.pitch, *phonemes[i], from_lyric,
                      note.phonemeTicks ? &*note.phonemeTicks : nullptr, note.velocity, note.opening,
                      effect_of(i, note.attack, true), effect_of(i, note.release, false)};
        if (!phrases.empty() && seconds(sung.tick) - seconds(phrases.back().back().tick + phrases.back().back().length) < PhraseGapSeconds)
            phrases.back().push_back(std::move(sung));
        else
            phrases.push_back({std::move(sung)});
    }

    RenderResult result;
    if (phrases.empty()) {
        double silence = seconds(score.notes.back().startTick + score.notes.back().durationTick) + TailSeconds;
        result.samples.resize(static_cast<size_t>(std::ceil(silence * SampleRate)));
        result.pitch.assign(static_cast<size_t>(std::ceil(silence / PitchFrameSeconds)), -1.0f);
        return result;
    }

    std::vector<PhraseRender> renders(phrases.size());
    parallel_for(static_cast<int>(phrases.size()), [&](int begin, int end) {
        for (int i = begin; i < end; i++) renders[i] = synthesize(bank, score, tempo, phrases[i]);
    });

    double end = 0;
    for (const auto& phrase : renders) end = std::max(end, phrase.origin + phrase.samples.size() / Synthesizer::SampleRate);
    result.samples.resize(static_cast<size_t>(std::ceil(end * SampleRate)));
    result.pitch.assign(static_cast<size_t>(std::ceil(end / PitchFrameSeconds)), -1.0f);
    int64_t sample_count = static_cast<int64_t>(result.samples.size()), pitch_count = static_cast<int64_t>(result.pitch.size());
    for (auto& phrase : renders) {
        int64_t offset = nearest_int(phrase.origin * SampleRate);
        for (int64_t i = std::max<int64_t>(0, -offset); i < static_cast<int64_t>(phrase.samples.size()) && offset + i < sample_count; i++)
            result.samples[offset + i] += phrase.samples[i];
        for (size_t f = 0; f < phrase.pitch.size(); f++) {
            if (std::isnan(phrase.pitch[f])) continue;
            double from = phrase.origin + f * FrameSeconds;
            for (int64_t k = std::max(0, nearest_int(from / PitchFrameSeconds)); k < nearest_int((from + FrameSeconds) / PitchFrameSeconds) && k < pitch_count; k++)
                result.pitch[k] = static_cast<float>(69 + phrase.pitch[f] / 100);
        }
        result.timing.merge(phrase.timing);
    }
    return result;
}

}
