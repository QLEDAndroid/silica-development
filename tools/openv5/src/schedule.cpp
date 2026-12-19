#include "schedule_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>

namespace openv5::schedule {

namespace detail {

std::vector<const Part*> articulated_parts(const Unit& unit) {
    std::vector<const Part*> parts;
    for (const Part& p : unit.parts)
        if (p.segments.size() >= 2) parts.push_back(&p);
    return parts;
}

bool plosive(const DdiFile& ddi, std::string_view p) {
    return ddi.in_group("UnvoicedAffricates", p) || ddi.in_group("VoicedAffricates", p) || ddi.in_group("UnvoicedPlosives", p)
        || ddi.in_group("VoicedPlosives", p);
}

// FUN_18016e830's test for replacing a stretched half with shaped noise.
bool stretched(const DdiFile& ddi, std::string_view phoneme, int natural, int allocated, bool right) {
    double ratio = natural == 0 ? 1 : static_cast<double>(allocated) / natural;
    return ratio >= 1.1 && allocated - natural > 2 && !plosive(ddi, phoneme) && (right || natural > 3 || ratio >= 2);
}

// The ease curve that traverses a stretched unvoiced fricative (sched._uf_curve).
double fricative_curve(double x, double natural, double allocated) {
    float c15 = F((natural - 1) * 0.5), c75 = c15 * 0.75f, c25 = c15 * 0.25f;
    float c24 = F((allocated - 1) * 0.5);
    float k = (c24 - c15) / (c24 - c25);
    float s1 = 1 - k, s2 = -s1 / (c24 - c15), s3 = -k / c75;
    double v = x;
    if (c24 < x) v = c24 - (x - c24);
    if (v <= 0) v = 0;
    if (c25 < v) {
        if (c15 < v) {
            v -= c15;
            v = c15 - k * c75 * 0.5 + v * s1 + s2 * 0.5 * v * v;
        } else {
            v = s3 * 0.5 * (v - c25) * (v - c25) + v;
        }
    }
    if (c24 < x) v = c15 - v + c15;
    return v;
}

// FUN_180173f70: mean square of the 2049-sample window starting at frame * 256.
double energy(const DdbFile& ddb, const Part& part, int frame) { return ddb.mean_square(part, frame * Synthesizer::Hop, 2049); }

void assign(std::vector<FrameRequest>& requests, int frame, const Part* part, double position, const std::string& phoneme, bool stationary,
            bool noise, int region_frames) {
    if (frame < 0 || frame >= static_cast<int>(requests.size())) return;
    FrameRequest& r = requests[frame];
    r.part = part;
    r.position = position;
    r.phoneme = phoneme;
    r.stationary = stationary;
    r.stretched_noise = noise;
    r.region_frames = region_frames;
}

void merge_short_runs(std::vector<Run>& runs) {
    for (bool changed = true; changed && runs.size() > 1;) {
        changed = false;
        for (size_t i = 0; i < runs.size(); i++) {
            if (runs[i].length >= MinStationary) continue;
            if (i == 0) {
                runs[1].length = runs[1].length + runs[0].length;
            } else if (i == runs.size() - 1) {
                runs[i - 1].length = runs[i - 1].length + runs[i].length;
            } else {
                int h = round_to_int(runs[i].length * 0.5);
                runs[i + 1].length = runs[i + 1].length + h;
                runs[i - 1].length = runs[i - 1].length + runs[i].length - h;
            }
            runs.erase(runs.begin() + static_cast<std::ptrdiff_t>(i));
            changed = true;
            break;
        }
    }
}

namespace {

constexpr double PitchTolerance = 75;
constexpr double DynamicsTolerance = 0.075;

// FUN_1801ac510: nearest value in an ascending list, ties to the lower.
size_t nearest(const std::vector<double>& values, double target) {
    if (values[0] >= target) return 0;
    if (target >= values.back()) return values.size() - 1;
    size_t i = 1;
    while (values[i] < target) i++;
    return values[i] - target >= target - values[i - 1] ? i - 1 : i;
}

std::vector<const Part*> window(std::span<const Part* const> parts, double (*key)(const Part&), double lo, double hi, double tolerance) {
    std::vector<const Part*> ordered(parts.begin(), parts.end());
    std::stable_sort(ordered.begin(), ordered.end(), [&](const Part* a, const Part* b) { return key(*a) < key(*b); });
    std::vector<double> values;
    for (const Part* p : ordered) values.push_back(key(*p));
    double from = values[nearest(values, lo)] - tolerance, to = values[nearest(values, hi)] + tolerance;
    std::vector<const Part*> result;
    for (const Part* p : ordered)
        if (key(*p) >= from && key(*p) <= to) result.push_back(p);
    return result;
}

bool contains(const std::vector<const Part*>& parts, const Part* part) { return std::find(parts.begin(), parts.end(), part) != parts.end(); }

}

std::vector<const Part*> prune(std::span<const Part* const> parts, double min_p, double max_p, double min_d, double max_d) {
    auto a = window(parts, [](const Part& p) -> double { return p.pitch; }, min_p, max_p, PitchTolerance);
    auto b = window(parts, [](const Part& p) -> double { return p.reference; }, min_d, max_d, DynamicsTolerance);
    std::vector<const Part*> both;
    for (const Part* p : a)
        if (contains(b, p)) both.push_back(p);
    if (!both.empty()) return both;
    for (const Part* p : b)
        if (!contains(a, p)) a.push_back(p);
    return a;
}

namespace {

constexpr int JunctionWindow = 8;

void junction(FrameRequest& r, const FrameRequest& partner, double w) {
    if (!r.part || std::abs(w) <= std::abs(r.junction_weight)) return;
    r.junction_part = partner.part;
    r.junction_stationary = partner.stationary;
    r.junction_position = partner.position;
    r.junction_weight = w;
}

}

void add_junctions(std::vector<FrameRequest>& requests) {
    int count = static_cast<int>(requests.size());
    for (int t0 = 1; t0 < count; t0++) {
        const FrameRequest& left = requests[t0 - 1];
        const FrameRequest& right = requests[t0];
        if (!left.part || !right.part || left.part == right.part) continue;
        for (int d = 0; d <= JunctionWindow; d++) {
            if (t0 - d - 1 >= 0 && d < JunctionWindow) junction(requests[t0 - d - 1], right, (1 - (d + 1.0) / JunctionWindow) * 0.5);
            if (t0 + d < count) junction(requests[t0 + d], left, -(1 - static_cast<double>(d) / JunctionWindow) * 0.5);
        }
    }
}

}

using namespace detail;

namespace {

constexpr int PruneWindow = 68;
constexpr double Pi = 3.14159265358979323846;

struct Range {
    int lo, hi;
};

int steady(const Segment& s) { return std::min(s.steady_end, s.end) - std::max(s.steady_start, s.start); }

// FUN_1801b2260 with v = 1: the steady (lo) and full (hi) length of a half, at least one frame.
Range range(const Segment& s) { return {std::max(1, std::min(steady(s), length(s))), std::max(1, length(s))}; }

Range scaled(Range r, double scale, bool opening) {
    if (scale == 1) return r;
    if (opening) {
        int v = round_to_int(nan_max(1, r.lo * scale));
        return {v, v};
    }
    return {round_to_int(nan_max(1, r.lo * scale)), round_to_int(nan_max(1, r.hi * scale))};
}

struct Boundary {
    const Unit* unit = nullptr;
    const Part* part = nullptr;
    std::string left, right;
    int left_length = 0, right_length = 0;
    // FUN_1801b2260's scale of each half: velocity (consonants, lo and hi) or opening (vowels, lo only).
    double left_scale = 1, right_scale = 1;
    bool left_opening = false, right_opening = false;

    const Segment& left_segment() const { return part->segments.front(); }
    const Segment& right_segment() const { return part->segments.back(); }
    Range left_range() const { return scaled(range(left_segment()), left_scale, left_opening); }
    Range right_range() const { return scaled(range(right_segment()), right_scale, right_opening); }
};

using Boundaries = std::vector<std::unique_ptr<Boundary>>;
using Sequence = std::vector<Phone>;

Boundary* outgoing_of(const Boundaries& boundaries, size_t j) { return j + 1 < boundaries.size() ? boundaries[j + 1].get() : nullptr; }

bool holdable(const DdiFile& ddi, std::string_view phoneme) {
    const Unit* unit = ddi.find_stationary(phoneme);
    return unit && std::any_of(unit->parts.begin(), unit->parts.end(), [](const Part& p) { return p.frame_count() >= MinStationary; });
}

// FUN_1801acbc0's anchor: a phoneme that can be held. A sonorant directly followed by a vowel is the onset of that
// vowel's syllable instead (the n of の).
bool is_anchor(const DdiFile& ddi, const Sequence& sequence, size_t j) {
    const Phone& phone = sequence[j];
    if (!holdable(ddi, phone.phoneme)) return false;
    if (ddi.in_group("Vowels", phone.phoneme)) return true;
    return !(j + 1 < sequence.size() && sequence[j + 1].start == phone.end && ddi.in_group("Vowels", sequence[j + 1].phoneme));
}

// DSE places a consonant from the units it selected: its span is their two halves' natural length, ending where the
// next phoneme starts. The preceding phoneme gives up or takes the difference (keeping at least half).
void fit_consonants(const DdiFile& ddi, Sequence& sequence, const Boundaries& boundaries) {
    for (int j = static_cast<int>(sequence.size()) - 2; j >= 1; j--) {
        const Phone& phone = sequence[j];
        if (phone.edited || phone.phoneme == Silence || is_anchor(ddi, sequence, j)) continue;
        const Boundary* incoming = boundaries[j].get();
        const Boundary* outgoing = boundaries[j + 1].get();
        if (!incoming || !outgoing) continue;
        int natural = incoming->right_range().hi + outgoing->left_range().hi;
        Phone& prev = sequence[j - 1];
        int start = std::max(phone.end - natural, prev.start + (prev.end - prev.start) / 2);
        if (start == phone.start || start >= phone.end) continue;
        prev.end = start;
        sequence[j].start = start;
    }
}

// Map entry +0xd (sched._flag_runs): runs of three or more frames on the same rounded position are held.
void mark_frozen(std::vector<FrameRequest>& requests, int start, const std::vector<double>& positions) {
    int count = static_cast<int>(positions.size());
    for (int i = 0; i < count;) {
        int j = i;
        while (j + 1 < count && round_to_int(positions[j + 1]) == round_to_int(positions[i])) j++;
        if (j - i + 1 > 2) {
            for (int q = i; q <= j; q++)
                if (start + q >= 0 && start + q < static_cast<int>(requests.size())) requests[start + q].frozen = true;
        }
        i = j + 1;
    }
}

// FUN_1801b2260's v (OPE) and p5 (velocity).
void apply_expression(const DdiFile& ddi, const Sequence& sequence, Boundaries& boundaries) {
    for (size_t j = 1; j + 1 < sequence.size(); j++) {
        const Phone& phone = sequence[j];
        Boundary* incoming = boundaries[j].get();
        Boundary* outgoing = boundaries[j + 1].get();
        if (phone.phoneme == Silence) continue;
        if (is_anchor(ddi, sequence, j)) {
            if (phone.opening >= 1) continue;
            const std::string& before = sequence[j - 1].phoneme;
            double c = ddi.in_group("Semivowels", before) || ddi.in_group("Nasals", before) || ddi.in_group("Liquids", before) ? 0.8031496
                : before == Silence                                                                                        ? 0.503937
                                                                                                                           : 0.6062992;
            double f = 1 - (1 - phone.opening * phone.opening) * c;
            if (incoming) {
                incoming->right_scale = f;
                incoming->right_opening = true;
            }
            if (outgoing) {
                outgoing->left_scale = f;
                outgoing->left_opening = true;
            }
        } else if (incoming && outgoing && phone.velocity != 0.5) {
            double p5 = clamp(phone.velocity, 0, 1);
            double g;
            if (p5 >= 0.5) {
                g = std::pow(2, 1 - 2 * p5);
            } else {
                int total = length(incoming->right_segment()) + length(outgoing->left_segment());
                double ff = 2.0 * total;
                double fc = ddi.in_group("Semivowels", phone.phoneme)   ? 25
                    : ddi.in_group("Liquids", phone.phoneme)            ? 18
                    : ddi.in_group("Nasals", phone.phoneme)             ? 30
                    : ddi.in_group("VoicedFricatives", phone.phoneme)   ? ff
                                                                        : 55;
                if (!(ff < fc)) fc = ff;
                g = std::pow(fc / std::max(1, total), (0.5 - p5) * 2);
            }
            incoming->right_scale = outgoing->left_scale = g;
        }
    }
}

// FUN_1801a02b0: one frame at a time, round-robin, until the halves add up.
void fix(std::vector<int>& cur, int total) {
    int diff = total;
    for (int c : cur) diff -= c;
    int step = (diff > 0) - (diff < 0);
    for (size_t i = 0; diff != 0; i = (i + 1) % cur.size()) {
        if (cur[i] + step < 0) continue;
        cur[i] += step;
        diff -= step;
    }
}

std::vector<int> distribute(int total, const std::vector<Range>& halves, bool anchor, int& stationary) {
    stationary = 0;
    int sum_lo = 0, sum_hi = 0;
    for (const Range& h : halves) {
        sum_lo += h.lo;
        sum_hi += h.hi;
    }
    std::vector<int> cur(halves.size());
    if (total < sum_lo) {
        double scale = static_cast<double>(total) / sum_lo;
        for (size_t i = 0; i < cur.size(); i++) cur[i] = round_to_int(halves[i].lo * scale);
        fix(cur, total);
        return cur;
    }
    if (total - sum_hi < 1) {
        for (size_t i = 0; i < cur.size(); i++) cur[i] = halves[i].lo;
        int extra = total - sum_lo;
        while (extra > 0) {
            int open = 0;
            for (size_t i = 0; i < cur.size(); i++)
                if (halves[i].hi > cur[i]) open++;
            if (open == 0) break;
            int share = std::max(1, extra / open);
            for (size_t i = 0; i < cur.size() && extra > 0; i++) {
                int d = std::min(std::min(halves[i].hi - cur[i], share), extra);
                cur[i] += d;
                extra -= d;
            }
        }
        return cur;
    }
    int flex = 0;
    for (const Range& h : halves) flex += h.hi - h.lo;
    int surplus = total - sum_hi + (anchor ? flex : 0);
    if (anchor && surplus >= MinStationary) {
        for (size_t i = 0; i < cur.size(); i++) cur[i] = halves[i].lo;
        stationary = surplus;
        return cur;
    }
    double sc = static_cast<double>(total) / sum_hi;
    for (size_t i = 0; i < cur.size(); i++) cur[i] = round_to_int(halves[i].hi * sc);
    fix(cur, total);
    return cur;
}

// FUN_1801b3d30: a consonant longer than its two halves' natural length is split by phoneme class.
void resplit(const DdiFile& ddi, const std::string& phoneme, Boundary& incoming, Boundary& outgoing) {
    int tot = incoming.right_length + outgoing.left_length;
    int nat_b = length(incoming.right_segment()), nat_a = length(outgoing.left_segment());
    if (nat_a + nat_b >= tot) return;
    if (ddi.in_group("UnvoicedFricatives", phoneme)) {
        outgoing.left_length = nat_a;
        incoming.right_length = tot - nat_a;
    } else if ((plosive(ddi, phoneme) && nat_a < nat_b) || ddi.in_group("Nasals", phoneme) || ddi.in_group("Liquids", phoneme)) {
        incoming.right_length = nat_b;
        outgoing.left_length = tot - nat_b;
    }
}

// FUN_18019d650 on the two halves of a phoneme span, then FUN_1801b3d30. Returns the stationary length per span.
std::vector<int> allocate(const DdiFile& ddi, const Sequence& sequence, Boundaries& boundaries) {
    std::vector<int> stationary(sequence.size());
    for (size_t j = 0; j < sequence.size(); j++) {
        const Phone& phone = sequence[j];
        int total = phone.end - phone.start;
        Boundary* incoming = boundaries[j].get();
        Boundary* outgoing = outgoing_of(boundaries, j);
        std::vector<Range> halves;
        if (incoming) halves.push_back(incoming->right_range());
        if (outgoing) halves.push_back(outgoing->left_range());
        if (halves.empty()) continue;
        if (phone.phoneme == Silence) {
            if (incoming) incoming->right_length = std::min(std::min(length(incoming->right_segment()), MinStationary), total);
            if (outgoing) outgoing->left_length = std::min(halves.back().hi, total - (incoming ? incoming->right_length : 0));
            continue;
        }
        int surplus;
        auto cur = distribute(total, halves, is_anchor(ddi, sequence, j), surplus);
        stationary[j] = surplus;
        int k = 0;
        if (incoming) incoming->right_length = cur[k++];
        if (outgoing) outgoing->left_length = cur[k];
        if (incoming && outgoing && surplus == 0) resplit(ddi, phone.phoneme, *incoming, *outgoing);
    }
    return stationary;
}

double penalty(double scale) { return (1 - std::pow(scale, 2.0 / 3)) * 0.8 + 0.2; }

// The allocation penalty of FUN_18019d650 for one phoneme span.
double span_cost(const DdiFile& ddi, const Sequence& sequence, int j, const Segment* incoming, const Segment* outgoing) {
    const Phone& phone = sequence[j];
    int total = phone.end - phone.start;
    if (phone.phoneme == Silence || total <= 0) return 0;
    int sum_lo = 0, sum_hi = 0;
    for (const Segment* s : {incoming, outgoing}) {
        if (!s) continue;
        Range r = range(*s);
        sum_lo += r.lo;
        sum_hi += r.hi;
    }
    double cost;
    if (total < sum_lo) {
        cost = penalty(static_cast<double>(total) / sum_lo);
    } else if (total <= sum_hi) {
        cost = 0;
    } else {
        bool anchor = is_anchor(ddi, sequence, j);
        int surplus = total - sum_lo;
        cost = anchor && surplus >= MinStationary ? static_cast<double>(surplus) / total * 0.2 : penalty(static_cast<double>(sum_hi) / total);
    }
    return cost * total;
}

double half_cost(const Part& part, int start, int length, const std::function<double(int)>& pitch, const std::function<double(int)>& dynamics) {
    if (length <= 0) return 0;
    double sum_p = 0, sum_d = 0;
    for (int f = start; f < start + length; f++) sum_p += pitch(f);
    for (int f = start; f < start + length; f++) sum_d += dynamics(f);
    double mp = sum_p / length, md = sum_d / length;
    double c = !part.has_pitch() ? 10000 : mp < part.pitch ? part.pitch - mp : (mp - part.pitch) * 0.85;
    return (c * 0.0025 + std::abs(md - part.reference) / 6) * length;
}

double pitch_step(const Part& a, const Part& b) {
    return (!a.has_pitch() || !b.has_pitch() ? 10000 : std::abs(a.pitch - b.pitch)) * 0.0025 / 6 + std::abs(a.reference - b.reference) / 36;
}

double min_of(const std::vector<double>& values) {
    double m = values[0];
    for (double v : values)
        if (v < m) m = v;
    return m;
}

double max_of(const std::vector<double>& values) {
    double m = values[0];
    for (double v : values)
        if (v > m) m = v;
    return m;
}

// FUN_18019e730 / FUN_1801ab350, minimised over the phrase.
void select(const DdiFile& ddi, const Sequence& sequence, Boundaries& boundaries, const std::function<double(int)>& pitch,
            const std::function<double(int)>& dynamics) {
    std::vector<int> indices;
    for (int i = 0; i < static_cast<int>(boundaries.size()); i++)
        if (boundaries[i]) indices.push_back(i);
    if (indices.empty()) return;
    std::vector<std::vector<const Part*>> candidates;
    std::vector<std::vector<double>> costs;
    for (int i : indices) {
        const Boundary& b = *boundaries[i];
        int from = sequence[i].start - b.left_length, to = sequence[i].start + b.right_length;
        int first = std::min(from, sequence[i].start - PruneWindow);
        auto parts = articulated_parts(*b.unit);
        std::vector<double> pitches, dyn;
        for (int f = first; f < to; f++) pitches.push_back(pitch(f));
        for (int f = first; f < to; f++) dyn.push_back(dynamics(f));
        auto pruned = prune(parts, min_of(pitches), max_of(pitches), min_of(dyn), max_of(dyn));
        bool left_alone = i - 1 < 0 || !boundaries[i - 1];
        bool right_alone = i + 1 >= static_cast<int>(boundaries.size()) || !boundaries[i + 1];
        std::vector<double> cost;
        for (const Part* p : pruned) {
            cost.push_back(half_cost(*p, from, b.left_length, pitch, dynamics) + half_cost(*p, sequence[i].start, b.right_length, pitch, dynamics)
                           + (left_alone ? span_cost(ddi, sequence, i - 1, nullptr, &p->segments[0]) : 0)
                           + (right_alone ? span_cost(ddi, sequence, i, &p->segments.back(), nullptr) : 0));
        }
        candidates.push_back(std::move(pruned));
        costs.push_back(std::move(cost));
    }
    size_t n = indices.size();
    std::vector<std::vector<double>> total(n);
    std::vector<std::vector<int>> back(n);
    total[0] = costs[0];
    back[0].assign(costs[0].size(), 0);
    for (size_t k = 1; k < n; k++) {
        total[k].assign(candidates[k].size(), 0);
        back[k].assign(candidates[k].size(), 0);
        bool adjacent = indices[k] == indices[k - 1] + 1;
        for (size_t c = 0; c < candidates[k].size(); c++) {
            double best = std::numeric_limits<double>::max();
            for (size_t p = 0; p < candidates[k - 1].size(); p++) {
                const Part& a = *candidates[k - 1][p];
                const Part& b = *candidates[k][c];
                double step = adjacent ? pitch_step(a, b) + span_cost(ddi, sequence, indices[k - 1], &a.segments.back(), &b.segments[0]) : 0;
                double v = total[k - 1][p] + step;
                if (v < best) {
                    best = v;
                    back[k][c] = static_cast<int>(p);
                }
            }
            total[k][c] = best + costs[k][c];
        }
    }
    int choice = static_cast<int>(std::min_element(total[n - 1].begin(), total[n - 1].end()) - total[n - 1].begin());
    for (int k = static_cast<int>(n) - 1; k >= 0; k--) {
        boundaries[indices[k]]->part = candidates[k][choice];
        choice = back[k][choice];
    }
}

// FUN_1801a0450, left half: the end of the segment of the unit's first phoneme.
std::vector<double> left_positions(const DdiFile& ddi, const Boundary& b, int n, int natural, int allocated, bool& curve) {
    curve = false;
    const Segment& seg = b.left_segment();
    int ss = std::max(seg.start, std::min(seg.steady_start, seg.steady_end));
    int se = std::min(seg.end, std::max(seg.steady_start, seg.steady_end));
    int s = se - ss, t = length(seg);
    if (t < s) {
        s = t;
        ss = seg.start;
        se = seg.end;
    }
    if (b.left_opening && b.left_scale < 1) {
        t = s = round_to_int(nan_max(1, s * b.left_scale));
        ss = se - t;
    }
    std::vector<double> pos(n);
    const std::string& ph = b.left;
    if (natural >= 1 && allocated > natural) {
        if (ddi.in_group("UnvoicedFricatives", ph)) {
            curve = true;
            int before = natural - t;
            for (int i = 0; i < n; i++) {
                double v = fricative_curve(i + allocated - n, natural, allocated);
                pos[i] = clamp(v - before + ss, ss, seg.end - 1.0);
            }
            return pos;
        }
        if (ddi.in_group("Nasals", ph) || ddi.in_group("Liquids", ph)) {
            int m = n - t;
            for (int i = 0; i < n; i++) pos[i] = i < m ? nan_min(ss, se - 1.0) : clamp(ss + (i - m), ss, se - 1.0);
            return pos;
        }
    }
    if (n < s) {
        int d = s - n;
        bool keep_start = ddi.in_group("UnvoicedPlosives", ph) || ddi.in_group("UnvoicedAffricates", ph) || ddi.in_group("Whisper", ph);
        double s0 = keep_start ? ss : d + ss, hi = keep_start ? se - d : se;
        for (int i = 0; i < n; i++) pos[i] = clamp(i + s0, std::floor(s0), hi - 1);
    } else if (t < n) {
        double step = t > 1 ? (t - 1.0) / (n - 1) : 0;
        for (int i = 0; i < n; i++) pos[i] = clamp(seg.start + i * step, seg.start, seg.end - 1.0);
    } else {
        for (int i = 0; i < n; i++) pos[i] = seg.end - n + i;
    }
    return pos;
}

// FUN_1801a0450, right half: the beginning of the segment of the unit's second phoneme.
std::vector<double> right_positions(const DdiFile& ddi, const DdbFile& ddb, const Boundary& b, int n, int natural, int allocated, bool& curve) {
    curve = false;
    const Segment& seg = b.right_segment();
    int ss = std::max(seg.start, std::min(seg.steady_start, seg.steady_end));
    int se = std::min(seg.end, std::max(seg.steady_start, seg.steady_end));
    int s = se - ss, t = length(seg);
    if (t < s) {
        s = t;
        ss = seg.start;
        se = seg.end;
    }
    int end = seg.end;
    if (b.right_opening && b.right_scale < 1) {
        t = s = round_to_int(nan_max(1, s * b.right_scale));
        end = se = ss + t;
    }
    std::vector<double> pos(n);
    const std::string& ph = b.right;
    auto clamped = [&](double v) { return clamp(v, ss, end - 1.0); };
    if (natural >= 1 && allocated > natural) {
        if (ddi.in_group("UnvoicedFricatives", ph) && t < n) {
            curve = true;
            for (int i = 0; i < n; i++) pos[i] = clamped(fricative_curve(i, natural, allocated) + seg.start);
            return pos;
        }
        if (plosive(ddi, ph)) {
            int burst = end - 1 - seg.start;
            double best = 1;
            for (int f = end - 1; f >= seg.start - std::min(t, length(b.left_segment())); f--) {
                double e = energy(ddb, *b.part, f);
                if (e < best) {
                    best = e;
                    burst = f - seg.start;
                }
            }
            for (int i = 0; i < n; i++) pos[i] = i < std::max(0, burst) ? clamped(ss + i) : i < burst - t + n ? -1 : clamped(ss + t - n + i);
            return pos;
        }
        if (ddi.in_group("Nasals", ph) || ddi.in_group("Liquids", ph)) {
            for (int i = 0; i < n; i++) pos[i] = i < t ? clamped(ss + i) : end - 1.0;
            return pos;
        }
        if (ddi.in_group("Semivowels", ph) || ddi.in_group("VoicedFricatives", ph)) {
            double best = 1;
            int idx = 0;
            for (int f = seg.start; f < end; f++) {
                double e = energy(ddb, *b.part, f);
                if (e < best) {
                    best = e;
                    idx = f - seg.start;
                }
            }
            if (n <= t) {
                for (int i = 0; i < n; i++) pos[i] = clamped(ss + i);
            } else {
                int stop = n - (t - idx - 1);
                for (int i = 0; i < n; i++) pos[i] = i < idx ? clamped(ss + i) : i < stop ? clamped(idx + ss) : clamped(ss + t - n + i);
            }
            return pos;
        }
    }
    if (n < s) {
        for (int i = 0; i < n; i++) pos[i] = clamp(ss + i, ss, se - (s - n) - 1.0);
    } else if (n == s) {
        for (int i = 0; i < n; i++) pos[i] = ss + i;
    } else if (t < n) {
        double step = t > 1 ? (t - 1.0) / (n - 1) : 0;
        for (int i = 0; i < n; i++) pos[i] = clamp(seg.start + i * step, seg.start, end - 1.0);
    } else {
        for (int i = 0; i < n; i++) pos[i] = clamp(ss + i, ss, ss + n - 1.0);
    }
    return pos;
}

// Stand-in for DSE's table of normal deviates (FUN_1801cd270 in table mode): deterministic per position.
class Gaussian {
public:
    explicit Gaussian(int seed) : state_(static_cast<uint32_t>(seed) * 2654435761u + 1) {}

    double next(double mean, double spread) {
        double radius = uniform();
        double angle = uniform();
        return mean + spread * std::sqrt(-2 * std::log(radius)) * std::cos(2 * Pi * angle);
    }

private:
    double uniform() {
        state_ = state_ * 1664525u + 1013904223u;
        return (state_ >> 8) / 16777216.0 + 1e-9;
    }

    uint32_t state_;
};

// FUN_1801a7f30.
void stationary(const DdiFile& ddi, std::vector<FrameRequest>& requests, const std::string& phoneme, int start, int length) {
    const Unit* unit = ddi.find_stationary(phoneme);
    if (!unit) return;
    const auto& parts = unit->parts;
    std::vector<Run> runs;
    for (int f = start; f < start + length; f++) {
        double p = f >= 0 && f < static_cast<int>(requests.size()) ? requests[f].pitch_cents : 0;
        size_t i = 0;
        while (i < parts.size() && parts[i].pitch <= p) i++;
        const Part* best = i == 0 ? &parts[0]
            : i == parts.size()   ? &parts.back()
            : p - parts[i - 1].pitch <= parts[i].pitch - p ? &parts[i - 1]
                                                           : &parts[i];
        if (!runs.empty() && runs.back().part == best) runs.back().length++;
        else runs.push_back({1, best});
    }
    merge_short_runs(runs);
    // The engine pushes each run as (its length, the next run's unit), so a run plays its successor's variant.
    for (size_t i = 0; i + 1 < runs.size(); i++) runs[i].part = runs[i + 1].part;
    Gaussian random(start);
    int t = start;
    bool first = true;
    for (const auto& [run_length, part] : runs) {
        int frames = part->frame_count();
        int rem = run_length, piece = 0;
        while (rem > 0) {
            int sm = round_to_int(random.next(0.25, 0.2) * frames);
            int em = round_to_int(random.next(0.15, 0.1) * frames);
            bool restart = !(piece == 0 && first);
            int offset, piece_length;
            if (frames < rem) {
                if (restart) {
                    offset = std::clamp(sm, 0, frames - 1);
                    int end = std::clamp(frames - em, offset + 1, frames);
                    if (end - offset <= MinStationary && MinStationary <= frames) offset = std::max(0, end - MinStationary - 1);
                    int left = rem - (end - offset);
                    if (left > 0 && left < MinStationary) end = std::min(frames, end + left);
                    piece_length = end - offset;
                } else {
                    offset = 0;
                    piece_length = rem - frames < MinStationary ? round_to_int(rem * 0.5) : frames;
                }
            } else {
                piece_length = rem;
                offset = restart ? std::clamp(std::min(sm, frames - rem), 0, frames - 1) : 0;
            }
            piece_length = std::max(1, std::min(piece_length, rem));
            for (int k = 0; k < piece_length; k++) assign(requests, t + k, part, std::min(offset + k, frames - 1), phoneme, true);
            t += piece_length;
            rem -= piece_length;
            piece++;
        }
        first = false;
    }
}

Sequence with_silence(std::span<const Phone> phones, int frame_count) {
    Sequence ordered(phones.begin(), phones.end());
    std::stable_sort(ordered.begin(), ordered.end(), [](const Phone& a, const Phone& b) { return a.start < b.start; });
    Sequence result;
    int cursor = 0;
    for (const Phone& phone : ordered) {
        if (phone.start > cursor) result.push_back({std::string(Silence), cursor, phone.start});
        result.push_back(phone);
        result.back().start = std::max(phone.start, cursor);
        result.back().end = std::max(phone.end, result.back().start);
        cursor = std::max(cursor, phone.end);
    }
    if (cursor < frame_count) result.push_back({std::string(Silence), cursor, frame_count});
    for (int i = static_cast<int>(result.size()) - 1; i > 0; i--) {
        if (result[i].phoneme == Silence && result[i - 1].phoneme == Silence) {
            result[i - 1].end = result[i].end;
            result.erase(result.begin() + i);
        }
    }
    return result;
}

}

std::vector<FrameRequest> build(const DdiFile& ddi, const DdbFile& ddb, std::span<const Phone> phones, int frame_count,
                                const std::function<double(int)>& pitch_cents, const std::function<double(int)>& dynamics) {
    std::vector<FrameRequest> requests(frame_count);
    for (int f = 0; f < frame_count; f++) requests[f].pitch_cents = pitch_cents(f);
    auto sequence = with_silence(phones, frame_count);
    int count = static_cast<int>(sequence.size());
    Boundaries boundaries(count);
    for (int i = 1; i < count; i++) {
        std::string a = sequence[i - 1].phoneme;
        const std::string& b = sequence[i].phoneme;
        if (a == Silence && b == Silence) continue;
        const Unit* unit = ddi.find_articulation(a, b);
        if (!unit) {
            // A pair the bank lacks starts from silence instead (iso.make_pbs).
            unit = ddi.find_articulation(Silence, b);
            if (!unit) continue;
            a = Silence;
        }
        auto parts = articulated_parts(*unit);
        if (parts.empty()) continue;
        boundaries[i] = std::make_unique<Boundary>(Boundary{.unit = unit, .part = parts[0], .left = a, .right = b});
    }
    auto target = [&](int i) {
        const Phone& a = sequence[i - 1];
        const Phone& b = sequence[i];
        return pitch_cents(std::clamp(b.start, 0, frame_count - 1)) - (ddi.stationary.contains(a.phoneme) || a.phoneme == Silence ? 0 : 150);
    };
    for (int i = 1; i < count; i++)
        if (boundaries[i]) boundaries[i]->part = choose_part(articulated_parts(*boundaries[i]->unit), target(i));
    auto stationary_lengths = allocate(ddi, sequence, boundaries);
    select(ddi, sequence, boundaries, pitch_cents, dynamics);
    apply_expression(ddi, sequence, boundaries);
    fit_consonants(ddi, sequence, boundaries);
    stationary_lengths = allocate(ddi, sequence, boundaries);

    for (int j = 0; j < count; j++) {
        const Phone& phone = sequence[j];
        const Boundary* incoming = boundaries[j].get();
        const Boundary* outgoing = outgoing_of(boundaries, j);
        int m = incoming ? incoming->right_length : 0, n = outgoing ? outgoing->left_length : 0;
        int natural = (incoming ? length(incoming->right_segment()) : 0) + (outgoing ? length(outgoing->left_segment()) : 0);
        int allocated = phone.end - phone.start - stationary_lengths[j];
        if (incoming && m > 0) {
            bool curve;
            auto positions = right_positions(ddi, ddb, *incoming, m, natural, allocated, curve);
            bool noise = stretched(ddi, phone.phoneme, length(incoming->right_segment()), m, true);
            for (int i = 0; i < m; i++)
                assign(requests, phone.start + i, incoming->part, positions[i], phone.phoneme, false, noise, incoming->left_length + incoming->right_length);
            if (curve) mark_frozen(requests, phone.start, positions);
        }
        if (outgoing && n > 0) {
            bool curve;
            auto positions = left_positions(ddi, *outgoing, n, natural, allocated, curve);
            bool noise = stretched(ddi, phone.phoneme, length(outgoing->left_segment()), n, false);
            for (int i = 0; i < n; i++)
                assign(requests, phone.end - n + i, outgoing->part, positions[i], phone.phoneme, false, noise, outgoing->left_length + outgoing->right_length);
            if (curve) mark_frozen(requests, phone.end - n, positions);
        }
        if (stationary_lengths[j] > 0) stationary(ddi, requests, phone.phoneme, phone.start + m, stationary_lengths[j]);
    }
    add_junctions(requests);
    return requests;
}

const Part* choose_part(std::span<const Part* const> parts, double target) {
    auto key = [&](const Part* p) {
        if (!p->has_pitch() || target <= NoPitch) return 0.0;
        double d = target - p->pitch;
        return d > 0 ? d * 0.85 : -d;
    };
    const Part* best = parts[0];
    double best_key = key(best);
    for (const Part* p : parts.subspan(1)) {
        double k = key(p);
        if (k < best_key) {
            best = p;
            best_key = k;
        }
    }
    return best;
}

}
