#include "schedule_internal.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <limits>
#include <utility>

namespace openv5::schedule {

using namespace detail;

namespace {

constexpr double Pi = 3.14159265358979323846;

struct Region {
    bool stationary = false;
    int start = 0, end = 0, left_length = 0, offset = 0;
    std::string left, right;
    const Part* part = nullptr;
    float left_scale = 1, right_scale = 1;
};

void flag_runs(const std::vector<double>& src, int off, int n, std::vector<bool>& frozen) {
    for (int i = 0; i < n;) {
        int j = i, r = round_to_int(src[off + i]);
        while (j + 1 < n && round_to_int(src[off + j + 1]) == r) j++;
        if (j - i + 1 > 2)
            for (int q = i; q <= j; q++) frozen[off + q] = true;
        i = j + 1;
    }
}

// FUN_1801a0450 with the unit's own segment lengths as the natural lengths (iso.source_frames).
std::pair<std::vector<double>, std::vector<bool>> warp(const DdiFile& ddi, const DdbFile& ddb, const Region& r, int len_a, int len_b) {
    if (len_a < 0 || len_b < 0) no_room();
    std::vector<double> src(len_a + len_b);
    std::vector<bool> frozen(len_a + len_b);
    const Part& part = *r.part;
    const Segment& sa = part.segments[0];
    const Segment& sb = part.segments[1];
    int a0 = sa.start, a1 = sa.end, a2 = sa.steady_start, a3 = sa.steady_end;
    int b0 = sb.start, b1 = sb.end, b2 = sb.steady_start, b3 = sb.steady_end;
    int ass = std::max(a0, std::min(a2, a3)), ase = std::min(a1, std::max(a2, a3));
    int bss = std::max(b0, std::min(b2, b3)), bse = std::min(b1, std::max(b2, b3));
    int s_a = ase - ass, t_a = a1 - a0, s_b = bse - bss, t_b = b1 - b0;
    int nat_a = t_a, nat_b = t_b;
    if (t_a < s_a) {
        s_a = t_a;
        ase = a1;
        ass = a0;
    }
    if (t_b < s_b) {
        bse = b1;
        bss = b0;
        s_b = t_b;
    }
    if (r.left_scale < 1) {
        t_a = round_to_int(nan_max(1.0, F(s_a * r.left_scale)));
        s_a = t_a;
        ass = ase - t_a;
    }
    if (r.right_scale < 1) {
        t_b = round_to_int(nan_max(1.0, F(s_b * r.right_scale)));
        b1 = ase + t_b;
        bse = b1;
        s_b = t_b;
    }
    auto in = [&](const std::string& ph, std::string_view group) { return ddi.in_group(group, ph); };
    const std::string& left = r.left;
    const std::string& right = r.right;

    int n = len_a;
    if (n >= 1) {
        bool stretched_a = nat_a >= 1 && len_a > nat_a;
        if (stretched_a && in(left, "UnvoicedFricatives")) {
            int exc = nat_a - t_a;
            for (int i = 0; i < n; i++) src[i] = clamp(F(fricative_curve(i + len_a - n, nat_a, len_a) - exc + ass), ass, a1 - 1.0);
            flag_runs(src, 0, n, frozen);
        } else if (stretched_a && (in(left, "Nasals") || in(left, "Liquids"))) {
            int m = n - t_a;
            for (int i = 0; i < n; i++) src[i] = i < m ? nan_min(ass, ase - 1.0) : clamp(ass + (i - m), ass, ase - 1.0);
        } else if (n < s_a) {
            int d = s_a - n;
            bool keep_start = in(left, "UnvoicedPlosives") || in(left, "UnvoicedAffricates") || in(left, "Whisper");
            double s0 = keep_start ? ass : d + ass, hi = keep_start ? ase - d : ase;
            for (int i = 0; i < n; i++) src[i] = clamp(i + s0, std::floor(s0), hi - 1.0);
        } else if (t_a < n) {
            double fct = t_a > 1 ? F(1.0 / F(F(n - 1) / F(t_a - 1))) : 0;
            for (int i = 0; i < n; i++) src[i] = clamp(F(i * fct + a0), a0, a1 - 1.0);
        } else {
            for (int i = 0; i < n; i++) src[i] = clamp(a1 - n + i, a1 - n, a1 - 1.0);
        }
    }

    n = len_b;
    int off = len_a;
    if (n < 1) return {std::move(src), std::move(frozen)};
    auto clamped = [&](double v) { return clamp(v, bss, b1 - 1.0); };
    if (nat_b >= 1 && len_b > nat_b) {
        if (in(right, "UnvoicedFricatives") && t_b < n) {
            for (int i = 0; i < n; i++) src[off + i] = clamped(F(fricative_curve(i, nat_b, len_b) + b0));
            flag_runs(src, off, n, frozen);
            return {std::move(src), std::move(frozen)};
        }
        if (plosive(ddi, right)) {
            int m = std::min(t_b, a1 - a0);
            int u14 = b1 - 1;
            double best = 1;
            for (int fr = b1 - 1; fr >= b0 - m; fr--) {
                double e = energy(ddb, part, fr);
                if (e < best) {
                    best = e;
                    u14 = fr - b0;
                }
            }
            int u = std::max(0, u14);
            if (u > std::min(n, t_b)) no_room();
            for (int i = 0; i < u; i++) src[off + i] = clamped(bss + i);
            for (int i = std::max(0, u14); i < u - t_b + n; i++) src[off + i] = NoPitch;
            for (int i = std::max(u - t_b + n, 0); i < n; i++) src[off + i] = clamped(bss + t_b - n + i);
            return {std::move(src), std::move(frozen)};
        }
        if (in(right, "Nasals") || in(right, "Liquids")) {
            for (int i = 0; i < n; i++) src[off + i] = i < t_b ? clamped(bss + i) : b1 - 1.0;
            return {std::move(src), std::move(frozen)};
        }
        if (in(right, "Semivowels") || in(right, "VoicedFricatives")) {
            double best = 1;
            int idx = 0;
            for (int fr = b0; fr < b1; fr++) {
                double e = energy(ddb, part, fr);
                if (e < best) {
                    best = e;
                    idx = fr - b0;
                }
            }
            int stop = n <= t_b ? n : n - (t_b - idx - 1);
            for (int i = 0; i < n; i++)
                src[off + i] = n <= t_b || i < idx ? clamped(bss + i) : i < stop ? clamped(idx + bss) : clamped(bss + t_b - n + i);
            return {std::move(src), std::move(frozen)};
        }
    }
    if (n < s_b) {
        int d = s_b - n;
        float fct = n > 1 ? F(F(n - 1) / F(s_b - 1 - d)) : 0;
        double step = fct != 0 ? F(1 / fct) : 0;
        for (int i = 0; i < n; i++) src[off + i] = clamp(F(i * step + bss), bss, bse - d - 1.0);
    } else if (n == s_b) {
        for (int i = 0; i < n; i++) src[off + i] = clamp(bss + i, bss, bss + s_b - 1.0);
    } else if (t_b < n) {
        double fct = t_b > 1 ? F(1.0 / F(F(n - 1) / F(t_b - 1))) : 0;
        for (int i = 0; i < n; i++) src[off + i] = clamp(F(i * fct + b0), b0, b1 - 1.0);
    } else {
        for (int i = 0; i < n; i++) src[off + i] = clamp(bss + i, bss, bss + n - 1.0);
    }
    return {std::move(src), std::move(frozen)};
}

void place(const DdiFile& ddi, const DdbFile& ddb, std::vector<FrameRequest>& requests, const Region& r) {
    int n = r.end - r.start;
    if (r.stationary) {
        for (int k = 0; k < n; k++) assign(requests, r.start + k, r.part, std::min(r.offset + k, r.part->frame_count() - 1), r.left, true);
        return;
    }
    int la = r.left_length, lb = n - la;
    auto [src, frozen] = warp(ddi, ddb, r, la, lb);
    int nat_a = length(r.part->segments[0]), nat_b = length(r.part->segments[1]);
    bool noise_a = stretched(ddi, r.left, nat_a, la, false), noise_b = stretched(ddi, r.right, nat_b, lb, true);
    for (int i = 0; i < n; i++) {
        bool left = i < la;
        assign(requests, r.start + i, r.part, src[i], left ? r.left : r.right, false, left ? noise_a : noise_b, n);
        int f = r.start + i;
        if (frozen[i] && f >= 0 && f < static_cast<int>(requests.size())) requests[f].frozen = true;
    }
}

// The phrase-builder block (PB): pairs, their units and the length of every half (2i left, 2i + 1 right).
struct Pb {
    int n;
    int lead = -1;
    bool f8 = false, f1b15 = false;
    std::array<std::string, 32> left, right;
    std::array<const Part*, 32> slot{};
    std::array<int, 64> cur, lo, hi, flex;
    std::array<float, 64> scale;

    explicit Pb(int n) : n(n) {
        if (n > 32) throw InvalidDataError("A note has too many phonemes.");
        cur.fill(-1);
        lo.fill(-1);
        hi.fill(-1);
        flex.fill(-1);
        scale.fill(1);
    }

    const std::string& half(int h) const { return h % 2 == 0 ? left[h / 2] : right[h / 2]; }
};

using Halves = std::array<int, 64>;

struct Chain {
    Pb main{0};
    int start = 0, length = 0, main_index = 0, lead_hi = 0, lead_pairs = 0;
    std::vector<Region> regions;
    std::string last_phoneme;
    std::optional<int> tail_end;
};

int seg(const Part& p, int idx) { return p.segments[idx].end - p.segments[idx].start; }
int steady_seg(const Part& p, int idx) { return p.segments[idx].steady_end - p.segments[idx].steady_start; }

void rescale(Pb& pb, int h, float g) {
    int lo = round_to_int(nan_max(1.0, F(pb.lo[h] * g))), hi = round_to_int(nan_max(1.0, F(pb.hi[h] * g)));
    pb.lo[h] = lo;
    pb.hi[h] = hi;
    pb.flex[h] = hi - lo;
}

// FUN_18019fa50: (1 - x^(2/3)) K, K = 1 / (1 - 0.7^(2/3)).
float fa50(double x) {
    static const float k = F(1.0 / F(1.0 - F(std::pow(static_cast<double>(0.7f), static_cast<double>(0.6666667f)))));
    float xf = F(x);
    float p = xf >= 0 ? F(std::pow(static_cast<double>(xf), static_cast<double>(0.6666667f))) : std::numeric_limits<float>::quiet_NaN();
    return F(F(1 - p) * k);
}

float f990(double p1, double p2, int a, int b) {
    int s = a + b;
    if (s == 0) return fa50(0);
    float t1 = fa50(p1);
    if (s < 1) return F(fa50(p2) + t1);
    return F(F(F(a / static_cast<double>(s)) * t1) + F(F(b / static_cast<double>(s)) * fa50(p2)));
}

int sum(const Pb& pb, const Halves& arr, int from, int to) {
    int t = 0;
    for (int h = std::max(0, from); h < std::min(to, 2 * pb.n); h++) t += arr[h];
    return t;
}

// FUN_1801a9db0: extra frames round-robin to the halves below their full length.
void a9db0(Pb& pb, int extra, int from, int to) {
    while (true) {
        int count = 0;
        for (int h = std::max(0, from); h < std::min(to, 2 * pb.n); h++)
            if (pb.hi[h] - pb.cur[h] > 0) count++;
        if (count == 0) return;
        double q = static_cast<double>(extra) / count;
        int share = q < 1 ? (q > 0 ? 1 : 0) : static_cast<int>(std::floor(static_cast<double>(F(q))));
        for (int h = std::max(0, from); h < std::min(to, 2 * pb.n); h++) {
            int d = std::min(pb.hi[h] - pb.cur[h], share);
            pb.cur[h] += d;
            extra -= d;
            if (extra == 0) return;
        }
        if (extra == 0) return;
    }
}

constexpr int Window = 68;
constexpr int DirectSlack = 20;
constexpr double Big = 3.4028235e38;
const float Dt = F(Synthesizer::Hop / static_cast<double>(Synthesizer::SampleRate));

bool wants_connect(const Chain& separate, int gap) {
    float sec = F(gap * Dt);
    if (0.4f <= sec || (0.3f <= sec && separate.lead_pairs - 1 < 3)) return false;
    return separate.lead_hi > gap;
}

class NoteScheduler {
public:
    NoteScheduler(const DdiFile& ddi, PitchPlanner& planner, const std::function<double(int)>& pitch_cents)
        : ddi_(ddi), planner_(planner), pitch_cents_(pitch_cents) {
        static const std::vector<std::string> none;
        auto group = ddi.groups.find("Silence");
        const auto& members = group == ddi.groups.end() ? none : group->second;
        auto sil = [](const std::string& m) {
            return m.size() >= 3 && std::tolower(static_cast<unsigned char>(m[0])) == 's' && std::tolower(static_cast<unsigned char>(m[1])) == 'i'
                && std::tolower(static_cast<unsigned char>(m[2])) == 'l';
        };
        auto found = std::find_if(members.begin(), members.end(), sil);
        silence_ = members.size() == 1      ? members[0]
            : found != members.end()        ? *found
            : !members.empty()              ? members[0]
                                            : std::string(Silence);
    }

    // iso.schedule_notes.
    std::optional<std::vector<Region>> schedule(std::span<const ScheduledNote> notes) {
        std::vector<Region> done;
        std::optional<Chain> chain;
        for (const ScheduledNote& note : notes) {
            plan(note);
            if (note.phonemes.empty()) continue;
            if (!chain) {
                chain = schedule_chain(note, nullptr, nullptr);
                if (!chain) return std::nullopt;
                continue;
            }
            int end = chain->start + chain->length;
            std::optional<Chain> next;
            if (note.start <= end + DirectSlack) next = schedule_chain(note, &*chain, nullptr);
            if (!next) {
                int before = draws_;
                auto separate = schedule_chain(note, nullptr, &*chain);
                if (!separate) return std::nullopt;
                int after_separate = draws_;
                if (note.start > end + DirectSlack && wants_connect(*separate, note.start - end)) {
                    draws_ = before;
                    next = schedule_chain(note, &*chain, nullptr);
                }
                if (!next) {
                    draws_ = after_separate;
                    if (separate->tail_end) chain->regions.back().end = *separate->tail_end;
                    done.insert(done.end(), chain->regions.begin(), chain->regions.end());
                    next = std::move(separate);
                }
            }
            chain = std::move(next);
        }
        if (chain) done.insert(done.end(), chain->regions.begin(), chain->regions.end());
        return done;
    }

private:
    double pitch(int f) { return planner_.get(f)[0] <= PitchPlanner::Unset ? PitchPlanner::Unset : pitch_cents_(f); }

    double dyn(int f) { return planner_.get(f)[1]; }

    bool in(const std::string& ph, std::string_view group) const { return ddi_.in_group(group, ph); }

    bool voiced(const std::string& ph) const {
        int i = ddi_.phoneme_index(ph);
        return i >= 0 && !ddi_.phonemes[i].unvoiced;
    }

    std::vector<const Part*> art_parts(const std::string& a, const std::string& b) const {
        const Unit* unit = ddi_.find_articulation(a, b);
        return unit ? articulated_parts(*unit) : std::vector<const Part*>{};
    }

    // FUN_1801b2260: steady (lo) and full (hi) length of every half; v shortens the anchor's halves, p5 rescales from idx on.
    void b2260(Pb& pb, double v, int idx, double p5) const {
        float f = F(std::pow(static_cast<double>(F(v)), 2));
        const std::string& l0 = pb.left[0];
        float c = in(l0, "UnvoicedFricatives") || in(l0, "VoicedFricatives")              ? 0.6062992f
            : in(l0, "Semivowels") || in(l0, "Nasals") || in(l0, "Liquids")             ? 0.8031496f
            : in(l0, "Silence")                                                          ? 0.503937f
                                                                                         : 0.6062992f;
        float factor = F(1 - F((1 - f) * c));
        auto [lo_h, hi_h] = pb.lead < 0 || !pb.f8 ? std::pair{-2, 0} : !pb.f1b15 ? std::pair{1, 3} : std::pair{-1, 1};
        for (int i = 0; i < pb.n; i++) {
            const Part& part = *pb.slot[i];
            for (int j = 0; j < 2; j++) {
                int h = 2 * i + j;
                int mn = std::max(1, std::min(steady_seg(part, j), seg(part, j)));
                int mx = std::max(1, seg(part, j));
                if (lo_h <= h && h < hi_h && factor != 1) {
                    mn = round_to_int(nan_max(1.0, F(mn * factor)));
                    mx = mn;
                    pb.scale[h] = factor;
                }
                pb.hi[h] = mx;
                pb.lo[h] = mn;
                pb.flex[h] = mx - mn;
            }
        }
        p5 = clamp(p5, 0, 1);
        if (idx < 0) return;
        if (p5 >= 0.5 || idx % 2 == 0) {
            float g = p5 >= 0.5 ? F(std::pow(2, 1 - 2 * p5)) : F(std::pow(55, (0.5 - p5) * 2));
            for (int h = idx; h < 2 * pb.n - 1; h++) rescale(pb, h, g);
            return;
        }
        int u = idx >> 1;
        if (pb.right[u] != pb.left[u + 1]) return;
        int tot = seg(*pb.slot[u], 1) + seg(*pb.slot[u + 1], 0);
        float ff = F(tot + static_cast<double>(tot));
        const std::string& ph = pb.right[u];
        float fc = in(ph, "Semivowels")         ? 25
            : in(ph, "Liquids")                 ? 18
            : in(ph, "Nasals")                  ? 30
            : !in(ph, "VoicedFricatives")       ? 55
                                                : ff;
        if (!(ff < fc)) fc = ff;
        float gg = F(std::pow(static_cast<double>(F(fc / static_cast<float>(std::max(1, tot)))), (0.5 - p5) * 2));
        rescale(pb, 2 * u + 1, gg);
        rescale(pb, 2 * u + 2, gg);
    }

    int sum_voiced(const Pb& pb, const Halves& arr, int from, int to) const {
        int t = 0;
        for (int h = std::max(0, from); h < std::min(to, 2 * pb.n); h++)
            if (voiced(pb.half(h))) t += arr[h];
        return t;
    }

    int ac620(const Pb& pb, int from, int to, int delta, bool any) const {
        for (int i = from; i < to; i++)
            if ((any || voiced(pb.half(i))) && delta + pb.cur[i] >= 0) return i;
        return -1;
    }

    // FUN_1801a02b0: the difference one frame at a time, round-robin, voiced halves first.
    void a02b0(Pb& pb, int total, int from, int to) const {
        int diff = total - sum(pb, pb.cur, from, to);
        if (diff == 0) return;
        int step = (diff > 0) - (diff < 0);
        int idx = from - 1;
        for (int k = 0; k < std::abs(diff); k++) {
            int ni = ac620(pb, idx + 1, to, step, false);
            if (ni < 0) ni = ac620(pb, from, idx + 1, step, false);
            if (ni < 0) ni = ac620(pb, idx + 1, to, step, true);
            if (ni < 0) ni = ac620(pb, from, idx + 1, step, true);
            if (ni >= 0) idx = ni;
            pb.cur[idx] += step;
        }
    }

    // FUN_18019d650: lengths of the halves [from, to) for `total` frames; returns (stationary frames, cost).
    std::pair<int, float> d650(Pb& pb, int total, int from, int to, bool p8, bool p9) const {
        int n = pb.n;
        auto in_range = [&](int h) { return from <= h && h < to; };
        int sum_lo = sum(pb, pb.lo, from, to);
        int i16 = -1, i20 = -1, i21 = -1, i22 = -1;
        if (pb.lead < 0 || !pb.f8) {
            i21 = -2;
        } else if (!pb.f1b15) {
            i16 = 2;
            i21 = 1;
            i22 = 1;
            i20 = 0;
        } else {
            i22 = 0;
            i16 = 0;
        }
        if (p9 && sum_lo <= total) {
            for (int h = 0; h < 2 * n; h++)
                if (in_range(h)) pb.cur[h] = pb.lo[h];
            a9db0(pb, total - sum_lo, from, to);
            if (total == 0) return {0, 0};
            return {0, F(F(F(total - sum(pb, pb.cur, from, to)) / F(total)) * 0.2f)};
        }
        if (total < sum_lo) {
            int vsum = sum_voiced(pb, pb.lo, from, to);
            float su = 1, sv = 1;
            if (sum_lo != 0) {
                int unv = sum_lo - vsum;
                su = F(F(total) / F(F(F(vsum) * 0.8f) + F(unv)));
                sv = F(su * 0.8f);
                if (su >= 1 && vsum > 0) {
                    su = 1;
                    sv = F(F(total - unv) / F(vsum));
                }
            }
            for (int h = 0; h < 2 * n; h++)
                if (in_range(h)) pb.cur[h] = round_to_int(F(pb.lo[h] * (voiced(pb.half(h)) ? sv : su)));
            a02b0(pb, total, from, to);
            int a = sum_voiced(pb, pb.cur, from, to);
            float cost = F(f990(sv, su, a, total - a) * 0.8f);
            return {0, F(F(cost / fa50(0)) + 0.2f)};
        }
        int sum_hi = sum(pb, pb.hi, from, to);
        int surplus = total - sum_hi;
        if (surplus < 1) {
            for (int h = 0; h < 2 * n; h++)
                if (in_range(h)) pb.cur[h] = pb.lo[h];
            a9db0(pb, total - sum_lo, from, to);
            return {0, 0};
        }
        if (in_range(i21)) surplus += pb.flex[2 * i20 + 1];
        if (in_range(i16)) surplus += pb.flex[2 * i22];
        if (MinStationary <= surplus && p8) {
            for (int i = 0; i < n; i++) {
                if (in_range(2 * i)) pb.cur[2 * i] = i == i22 ? pb.lo[2 * i] : pb.hi[2 * i];
                if (in_range(2 * i + 1)) pb.cur[2 * i + 1] = i == i20 ? pb.lo[2 * i + 1] : pb.hi[2 * i + 1];
            }
            return {surplus, F(F(F(surplus) / F(total)) * 0.2f)};
        }
        int vhi = sum_voiced(pb, pb.hi, from, to);
        if (vhi >= 1 && n >= 1) {
            float sc = F(F(vhi - sum_hi + total) / F(vhi));
            for (int h = 0; h < 2 * n; h++)
                if (in_range(h)) pb.cur[h] = voiced(pb.half(h)) ? round_to_int(F(pb.hi[h] * sc)) : pb.hi[h];
            a02b0(pb, total, from, to);
            return {0, F(F(F(fa50(F(1 / sc)) * 0.8f) / fa50(0)) + 0.2f)};
        }
        if (MinStationary <= total - sum_lo && p8) return {0, 10000};
        float scale = F(F(total) / F(sum_hi));
        int nsil = 0;
        for (int h = 0; h < 2 * n; h++)
            if (in_range(h) && pb.half(h) != silence_) nsil += pb.hi[h];
        if (nsil > 0) scale = F(F(nsil - sum_hi + total) / F(nsil));
        for (int h = 0; h < 2 * n; h++)
            if (in_range(h)) pb.cur[h] = pb.half(h) == silence_ || nsil < 1 ? pb.hi[h] : round_to_int(F(pb.hi[h] * scale));
        a02b0(pb, total, from, to);
        return {0, F(F(F(fa50(F(1 / scale)) * 0.8f) / fa50(0)) + 0.2f)};
    }

    // FUN_18019e730: selection cost of the halves [h0, h1) over frames [f0, f1): (unit cost, allocation cost).
    std::pair<double, double> e730(int f0, int f1, Pb& pb, const Pb* prev, const Pb* next, int h0, int h1, bool p8, bool p9) {
        if (!(f0 <= f1 && h0 <= h1 && h1 <= pb.n * 2)) return {Big, Big};
        if (h0 == h1) return {0, 0};
        b2260(pb, 1, -1, 0.5);
        auto [anchor, o1] = d650(pb, f1 - f0, h0, h1, p8, p9);
        int i5 = 0;
        if (p9) {
            i5 = f1 - f0 - sum(pb, pb.cur, h0, h1);
            if (i5 < 0) return {Big, Big};
        }
        i5 += f0;
        int i11 = pb.f1b15 ? 0 : 2;
        float c_pitch = 0, c_dyn = 0;
        for (int h = h0; h < h1; h++) {
            if (h == i11) i5 += anchor;
            const Part* part = pb.slot[h / 2];
            int ln = pb.cur[h];
            if (!part || ln < 0) return {Big, Big};
            float sp = 0, sd = 0;
            for (int i = 0; i < ln; i++) {
                double p = pitch(i5);
                if (p <= PitchPlanner::Unset) return {Big, Big};
                sp = F(sp + p);
                sd = F(sd + dyn(i5));
                i5++;
            }
            float mp = ln > 0 ? F(sp / ln) : 0, md = ln > 0 ? F(sd / ln) : 0;
            float c = part->has_pitch() ? F((mp < part->pitch ? F(part->pitch - mp) : F(F(mp - part->pitch) * 0.85f)) * ln) : 10000;
            c_pitch = F(c_pitch + c);
            c_dyn = F(c_dyn + F(std::abs(F(md - part->reference)) * ln));
        }
        if (h1 == i11) i5 += anchor;
        if (i5 != f1) return {Big, Big};
        int n_eff = f1 - anchor - f0;
        float a_pitch = n_eff > 0 ? F(c_pitch / n_eff) : 0, a_dyn = n_eff > 0 ? F(c_dyn / n_eff) : 0;
        int u0 = h0 / 2, u1 = (h1 + 1) / 2;
        float w_sum = 0, c_pdiff = 0, c_rdiff = 0, pen = 0;
        for (int u = u0; u < u1; u++) {
            if (u == 0) continue;
            const Part* sa = pb.slot[u - 1];
            const Part* sb = pb.slot[u];
            if (!sa || !sb) return {Big, Big};
            float dp = !sa->has_pitch() || !sb->has_pitch() ? 10000 : std::abs(F(sa->pitch - sb->pitch));
            float w = F(pb.cur[2 * u - 1] + pb.cur[2 * u]);
            w_sum = F(w_sum + w);
            c_pdiff = F(c_pdiff + F(w * dp));
            c_rdiff = F(c_rdiff + F(std::abs(F(sa->reference - sb->reference)) * w));
        }
        if (w_sum != 0) {
            c_pdiff = F(c_pdiff / w_sum);
            c_rdiff = F(c_rdiff / w_sum);
        }
        // Every pair is its own unit (segment pair 0), so no two neighbours are consecutive segments of one unit.
        for (int u = u0; u < u1; u++) {
            if (u - 1 < 0) {
                if (prev && prev->n - 2 + u >= 0 && prev->slot[prev->n - 2 + u]) pen += 10;
            } else {
                pen += 10;
            }
            if (u + 1 < pb.n) pen += 10;
            else if (next && u - pb.n + 2 < next->n) pen += 10;
        }
        float ca = F(a_dyn * 0.16666667f + a_pitch * 0.0025f + F(c_pdiff * 0.0025f) * 0.16666667f + F(c_rdiff * 0.16666667f) * 0.16666667f + pen);
        return {ca, o1};
    }

    // FUN_1801b3d30: a consonant shared by two pairs and longer than its natural halves is re-split by class.
    void b3d30(Pb& pb) const {
        int start = pb.lead >= 0 && pb.f8 ? (pb.f1b15 ? 0 : 1) : -1;
        for (int i = std::max(start, 1); i < pb.n; i++) {
            if (pb.right[i - 1] != pb.left[i]) continue;
            int tot = pb.cur[2 * i - 1] + pb.cur[2 * i];
            int nat_b = seg(*pb.slot[i - 1], 1), nat_a = seg(*pb.slot[i], 0);
            if (nat_a + nat_b >= tot) continue;
            const std::string& ph = pb.left[i];
            if (in(ph, "UnvoicedFricatives")) {
                pb.cur[2 * i] = nat_a;
                pb.cur[2 * i - 1] = tot - nat_a;
            } else if ((plosive(ddi_, ph) && nat_a < nat_b) || in(ph, "Nasals") || in(ph, "Liquids")) {
                pb.cur[2 * i - 1] = nat_b;
                pb.cur[2 * i] = tot - nat_b;
            }
        }
    }

    // FUN_1801acbc0: the first vowel (else sonorant, else any phoneme) with a stationary unit of at least 20 frames.
    int find_anchor(const std::vector<std::string>& phs) const {
        auto holdable = [&](const std::string& p) {
            const Unit* unit = ddi_.find_stationary(p);
            return unit && std::any_of(unit->parts.begin(), unit->parts.end(), [](const Part& x) { return x.frame_count() >= MinStationary; });
        };
        int count = static_cast<int>(phs.size());
        for (int i = 0; i < count; i++)
            if (in(phs[i], "Vowels") && holdable(phs[i])) return i;
        for (int i = 0; i < count; i++)
            if ((in(phs[i], "Nasals") || in(phs[i], "Semivowels") || in(phs[i], "Liquids")) && holdable(phs[i])) return i;
        for (int i = 0; i < count; i++)
            if (holdable(phs[i])) return i;
        return -1;
    }

    std::pair<Pb, Pb> make_pbs(const std::vector<std::string>& phs, int lead) const {
        int n = static_cast<int>(phs.size()) - lead + 1;
        Pb main(n);
        main.lead = lead;
        main.f8 = true;
        for (int i = 0; i < n; i++) {
            main.left[i] = lead > 0 || i > 0 ? phs[lead - 1 + i] : silence_;
            main.right[i] = i < n - 1 ? phs[lead + i] : silence_;
            if (main.left[i] != silence_ && art_parts(main.left[i], main.right[i]).empty()) main.left[i] = silence_;
        }
        Pb loc(lead + 1);
        for (int i = 0; i <= lead; i++) {
            loc.left[i] = i == 0 ? silence_ : phs[i - 1];
            loc.right[i] = phs[i];
            if (loc.left[i] != silence_ && art_parts(loc.left[i], loc.right[i]).empty()) loc.left[i] = silence_;
        }
        return {std::move(loc), std::move(main)};
    }

    // FUN_1801acda0: exhaustive minimum of the cost over the pruned candidates of units p7 onwards.
    std::optional<std::vector<const Part*>> select_units(Pb& loc, Pb& main, int ns, int dur, int w0, int p7, bool loc_p8, bool loc_p9) {
        int n5 = loc.n, n6 = main.n;
        double min_p = std::numeric_limits<double>::max(), max_p = std::numeric_limits<double>::lowest();
        double min_d = std::numeric_limits<double>::max(), max_d = std::numeric_limits<double>::lowest();
        for (int f = w0; f < ns + dur; f++) {
            double p = pitch(f), d = dyn(f);
            min_p = nan_min(min_p, p);
            max_p = nan_max(max_p, p);
            min_d = nan_min(min_d, d);
            max_d = nan_max(max_d, d);
        }
        std::vector<std::vector<const Part*>> candidates;
        for (int p = p7; p < n5 + n6 - 1; p++) {
            const Pb& pb = p < n5 - 1 ? loc : main;
            int idx = p < n5 - 1 ? p : p - n5 + 1;
            auto parts = art_parts(pb.left[idx], pb.right[idx]);
            if (parts.empty()) return std::nullopt;
            candidates.push_back(prune(parts, min_p, max_p, min_d, max_d));
        }
        double best = std::numeric_limits<double>::max();
        std::optional<std::vector<const Part*>> choice;
        std::vector<int> combo(candidates.size());
        int count = static_cast<int>(combo.size());
        while (true) {
            for (int q = 0; q < count; q++) {
                int p = q + p7;
                const Part* part = candidates[q][combo[q]];
                if (p < n5 - 1) {
                    loc.slot[p] = part;
                } else {
                    main.slot[p - n5 + 1] = part;
                    if (p == n5 - 1) loc.slot[n5 - 1] = part;
                }
            }
            auto [ca, cb] = e730(w0, ns, loc, nullptr, &main, 2 * p7, 2 * n5 - 1, loc_p8, loc_p9);
            int s1 = sum(loc, loc.cur, 2 * p7, 2 * n5 - 1);
            auto [da, db] = e730(ns, ns + dur, main, &loc, nullptr, 1, 2 * n6 - 1, true, false);
            int s2 = sum(main, main.cur, 1, 2 * n6 - 1);
            if (ca < Big && da < Big) {
                float fa = F(ca), fb = F(cb), fc = F(da), fd = F(db);
                if (s1 + s2 > 0) {
                    fa = F(fa * F(static_cast<double>(s1) / (s1 + s2)));
                    fc = F(F(static_cast<double>(s2) / (s1 + s2)) * fc);
                }
                int win = ns - w0, tot = dur + win;
                fb = F(fb * F(static_cast<double>(win) / tot));
                fd = F(F(static_cast<double>(dur) / tot) * fd);
                double cost = F(F(fd + fc) + fb) + static_cast<double>(fa);
                if (cost < best) {
                    best = cost;
                    choice.emplace();
                    for (int q = 0; q < count; q++) choice->push_back(candidates[q][combo[q]]);
                }
            }
            int k = count - 1;
            while (k >= 0 && ++combo[k] == static_cast<int>(candidates[k].size())) combo[k--] = 0;
            if (k < 0) break;
        }
        return choice;
    }

    // iso.schedule_chain. prev: the touching previous note, rebuilt after its first articulation together with this
    // note's lead consonants. after: a separate previous note, whose Sil tail is trimmed to leave room.
    std::optional<Chain> schedule_chain(const ScheduledNote& note, const Chain* prev, const Chain* after) {
        const auto& phs = note.phonemes;
        int ns = note.start, dur = note.length;
        int lead = find_anchor(phs);
        if (lead < 0) return std::nullopt;
        auto [loc, main] = make_pbs(phs, lead);
        int p7, w0;
        bool loc_p8, loc_p9;
        std::vector<Region> regions;
        int t_first = 0;
        if (!prev) {
            p7 = 0;
            w0 = ns - Window;
            loc_p8 = false;
            loc_p9 = true;
            if (after) w0 = std::max(w0, after->start + after->length);
        } else {
            const Pb& ppb = prev->main;
            int pn = ppb.n;
            std::vector<std::string> sequence{prev->last_phoneme};
            sequence.insert(sequence.end(), phs.begin(), phs.begin() + lead + 1);
            std::vector<std::pair<std::string, std::string>> pairs;
            for (int k = 0; k <= lead; k++) {
                const std::string& l = sequence[k];
                const std::string& r = sequence[k + 1];
                if (!art_parts(l, r).empty()) {
                    pairs.emplace_back(l, r);
                } else {
                    if (l != silence_) pairs.emplace_back(l, silence_);
                    pairs.emplace_back(silence_, r);
                }
            }
            main.left[0] = pairs.back().first;
            loc = Pb(pn - 1 + static_cast<int>(pairs.size()));
            loc.lead = ppb.lead;
            loc.f8 = ppb.f8;
            loc.f1b15 = ppb.f1b15;
            for (int i = 0; i < pn - 1; i++) {
                loc.left[i] = ppb.left[i];
                loc.right[i] = ppb.right[i];
                loc.slot[i] = ppb.slot[i];
                loc.cur[2 * i] = ppb.cur[2 * i];
                loc.cur[2 * i + 1] = ppb.cur[2 * i + 1];
            }
            for (size_t k = 0; k < pairs.size(); k++) {
                loc.left[pn - 1 + k] = pairs[k].first;
                loc.right[pn - 1 + k] = pairs[k].second;
            }
            p7 = ppb.f1b15 ? 0 : 1;
            const Segment& steady = ppb.slot[0]->segments[1];
            int offset = std::min(steady.steady_end - steady.steady_start, ppb.cur[1]);
            w0 = prev->start + offset <= ns ? prev->start + offset : prev->start;
            loc_p8 = true;
            loc_p9 = false;
            regions.insert(regions.end(), prev->regions.begin(), prev->regions.begin() + prev->main_index);
            t_first = prev->regions[prev->main_index].start;
        }
        auto combo = select_units(loc, main, ns, dur, w0, p7, loc_p8, loc_p9);
        if (!combo) return std::nullopt;
        int n5 = loc.n, n6 = main.n;
        for (int q = 0; q < static_cast<int>(combo->size()); q++) {
            int p = q + p7;
            if (p < n5 - 1) loc.slot[p] = (*combo)[q];
            else main.slot[p - n5 + 1] = (*combo)[q];
        }
        loc.slot[n5 - 1] = main.slot[0];
        Chain chain;
        chain.start = ns;
        chain.length = dur;
        chain.last_phoneme = phs.back();
        int stationary_loc = 0;
        if (!prev) {
            b2260(loc, note.opening, -1, 0.5);
            chain.lead_hi = sum(loc, loc.hi, 1, 2 * n5 - 1);
            chain.lead_pairs = n5;
            d650(loc, ns - w0, 0, 2 * n5 - 1, false, true);
            int mids = sum(loc, loc.cur, 1, 2 * n5 - 1);
            b2260(loc, note.opening, 1, note.velocity);
            d650(loc, mids, 1, 2 * n5 - 1, false, true);
            mids = sum(loc, loc.cur, 1, 2 * n5 - 1);
            t_first = ns - mids - loc.cur[0];
            if (after) {
                int prev_end = after->start + after->length;
                int trimmed = std::max(0, std::min(after->regions.back().end - prev_end, t_first - 2 - prev_end));
                chain.tail_end = prev_end + trimmed;
                int room = ns - mids - (prev_end + trimmed + 2);
                if (room < 0) {
                    loc.cur[0] = 0;
                    d650(loc, std::max(0, ns - (prev_end + trimmed + 2)), 1, 2 * n5 - 1, false, true);
                    mids = sum(loc, loc.cur, 1, 2 * n5 - 1);
                } else {
                    loc.cur[0] = std::min(loc.cur[0], room);
                }
                t_first = ns - mids - loc.cur[0];
            }
        } else {
            b2260(loc, note.opening, 1, note.velocity);
            stationary_loc = d650(loc, ns - prev->start, 1, 2 * n5 - 1, true, false).first;
        }
        b3d30(loc);
        b2260(main, note.opening, -1, 0.5);
        main.cur[2 * n6 - 1] = std::min(seg(*main.slot[n6 - 1], 1), MinStationary);
        int stationary = d650(main, dur, 1, 2 * n6 - 1, true, false).first;
        b3d30(main);
        main.cur[0] = loc.cur[2 * n5 - 2];

        int t = t_first;
        auto articulation = [&](const Pb& pb, int i, int la, int lb, const Part* part, float right_scale) {
            regions.push_back({.start = t, .end = t + la + lb, .left_length = la, .left = pb.left[i], .right = pb.right[i], .part = part,
                               .left_scale = pb.scale[2 * i], .right_scale = right_scale});
            t += la + lb;
        };
        auto hold = [&](const std::string& phoneme, int length) {
            auto pieces = stationary_regions(phoneme, t, length);
            regions.insert(regions.end(), pieces.begin(), pieces.end());
            if (!pieces.empty()) t = pieces.back().end;
        };
        for (int i = 0; i < n5; i++) {
            bool last = i == n5 - 1;
            if (last) chain.main_index = static_cast<int>(regions.size());
            articulation(loc, i, loc.cur[2 * i], last ? main.cur[1] : loc.cur[2 * i + 1], last ? main.slot[0] : loc.slot[i],
                         last ? main.scale[1] : loc.scale[2 * i + 1]);
            if (prev && i == 0 && stationary_loc > 0) hold(loc.right[0], stationary_loc);
        }
        if (stationary > 0) hold(phs[lead], stationary);
        for (int j = 1; j < n6; j++) articulation(main, j, main.cur[2 * j], main.cur[2 * j + 1], main.slot[j], main.scale[2 * j + 1]);
        chain.main = std::move(main);
        chain.regions = std::move(regions);
        return chain;
    }

    void plan(const ScheduledNote& note) {
        auto style = PitchPlanner::Style::for_note();
        for (const auto& n : note.plan) planner_.plan(n.start - PitchPlanner::CommitDelay, n, style);
    }

    // FUN_1801a7f30; each run is stored with the next run's variant.
    std::vector<Region> stationary_regions(const std::string& phoneme, int start, int length) {
        std::vector<Region> result;
        const Unit* unit = ddi_.find_stationary(phoneme);
        if (!unit || unit->parts.empty()) return result;
        std::vector<const Part*> parts;
        for (const Part& p : unit->parts) parts.push_back(&p);
        std::stable_sort(parts.begin(), parts.end(), [](const Part* a, const Part* b) { return a->pitch < b->pitch; });
        std::vector<Run> runs;
        int count = 0;
        const Part* previous = nullptr;
        for (int idx = 0; idx < length; idx++) {
            double p = pitch(start + idx);
            size_t i = 0;
            while (i < parts.size() && parts[i]->pitch <= p) i++;
            const Part* pick = i == 0 ? parts[0]
                : i == parts.size()   ? parts.back()
                : p - parts[i - 1]->pitch <= parts[i]->pitch - p ? parts[i - 1]
                                                                 : parts[i];
            bool last = idx == length - 1;
            if ((!previous || pick == previous) && !last) {
                count++;
            } else {
                if (last) count++;
                runs.push_back({count, pick});
                count = 1;
            }
            previous = pick;
        }
        merge_short_runs(runs);
        int t = start;
        bool first = true;
        for (const auto& [run_length, part] : runs) {
            int n = part->frame_count();
            int rem = run_length, piece = 0;
            while (rem > 0) {
                int sm = round_to_int(F(gauss(0.25, 0.2) * n));
                int em = round_to_int(F(gauss(0.15, 0.1) * n));
                bool restart = !(piece == 0 && first);
                int offset, piece_length;
                if (n < rem) {
                    if (restart) {
                        offset = sm;
                        int end = n - em;
                        if (end - offset <= MinStationary && MinStationary <= n) {
                            int d = offset - end + MinStationary;
                            offset = offset - round_to_int(d * 0.5) < 1 ? 0 : sm - round_to_int(d * 0.5);
                            end = std::min(n, end + (d - sm) + offset);
                        }
                        int e2 = offset - end + rem;
                        if (e2 < MinStationary) {
                            int new_offset = offset - round_to_int(e2 * 0.5) < 1 ? 0 : offset - round_to_int(e2 * 0.5);
                            end = std::min(n, e2 - (offset - new_offset) + end);
                            offset = new_offset;
                        }
                        piece_length = end - offset;
                    } else {
                        offset = 0;
                        piece_length = rem - n < MinStationary ? round_to_int(rem * 0.5) : n;
                    }
                } else {
                    piece_length = rem;
                    offset = restart ? std::min(sm, n - rem) : 0;
                }
                piece_length = std::clamp(piece_length, 1, rem);
                offset = std::clamp(offset, 0, n - 1);
                Region& region = result.emplace_back();
                region.stationary = true;
                region.start = t;
                region.end = t + piece_length;
                region.left = phoneme;
                region.part = part;
                region.offset = offset;
                t += piece_length;
                rem -= piece_length;
                piece++;
            }
            first = false;
        }
        return result;
    }

    // Stand-in for DSE's table of normal deviates (FUN_1801cd270 in table mode): the n-th draw of the phrase.
    double gauss(double mean, double spread) {
        uint32_t state = static_cast<uint32_t>(draws_++) * 2654435761u + 1;
        auto uniform = [&] {
            state = state * 1664525u + 1013904223u;
            return (state >> 8) / 16777216.0 + 1e-9;
        };
        double radius = uniform();
        double angle = uniform();
        return mean + spread * std::sqrt(-2 * std::log(radius)) * std::cos(2 * Pi * angle);
    }

    const DdiFile& ddi_;
    PitchPlanner& planner_;
    const std::function<double(int)>& pitch_cents_;
    std::string silence_;
    int draws_ = 0;
};

}

std::optional<std::vector<FrameRequest>> build_notes(const DdiFile& ddi, const DdbFile& ddb, std::span<const ScheduledNote> notes, int frame_count,
                                                     PitchPlanner& planner, const std::function<double(int)>& pitch_cents) {
    auto regions = NoteScheduler(ddi, planner, pitch_cents).schedule(notes);
    if (!regions) return std::nullopt;
    std::vector<FrameRequest> requests(frame_count);
    for (const Region& region : *regions) place(ddi, ddb, requests, region);
    add_junctions(requests);
    return requests;
}

}
