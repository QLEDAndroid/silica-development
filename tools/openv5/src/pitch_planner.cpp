#include "openv5/pitch_planner.hpp"

#include <algorithm>
#include <cmath>

namespace openv5 {

namespace {

float F(double x) { return static_cast<float>(x); }
int cint(double x) { return static_cast<int>(std::trunc(x)); }

constexpr double HalfPi = 1.5707963267948966;
constexpr double Pi = 3.14159265358979323846;

}

PitchPlanner::Style PitchPlanner::Style::for_note(int bend_depth, int bend_length, bool rise, bool fall, int decay, int accent) {
    auto clip = [](int v) { return std::clamp(v, 0, 100); };
    Style style;
    style.bend_depth = static_cast<int>(clip(bend_depth) * 0.6) * 5.0;
    style.legato_attack = static_cast<int>(clip(bend_length) * 0.32 + 8.0) * 0.005;
    style.hold = static_cast<int>(clip(bend_length) * 0.92 + 28.0) * 0.005;
    style.accent = clip(accent) * 0.005;
    style.decay = clip(decay) * 0.02 - 1.0;
    style.rise = rise;
    style.fall = fall;
    return style;
}

PitchPlanner::Controls& PitchPlanner::get(int frame) {
    auto [entry, added] = ctrl_.try_emplace(frame);
    if (added) {
        entry->second.fill(0);
        entry->second[0] = Unset;
        for (int i = 4; i < 10; i++) entry->second[i] = Unset;
    }
    return entry->second;
}

// The engine calls the planner with p5 = 0, so only those paths are ported.
void PitchPlanner::plan(int frame, const Note& input, const Style& s, double por) {
    Note& cur = notes_[toggle_];
    cur = input;
    Note* prev = has_prev_ ? &notes_[toggle_ ^ 1] : nullptr;

    int from = 0;
    if (prev) {
        from = std::min(input.start, prev->end + 1);
        from = std::max(from, input.start - cint(F(s.isolation) / dt_) - 1);
    }
    for (int f = from; f < input.end + 0x28; f++) get(f)[4] = input.pitch;

    double pf = por + por - 1.0;
    pf *= std::abs(pf);
    bool isolated = true;
    double T = cur.start * dt_;
    cur.t0 = cur.t_start = T;
    cur.release = cur.steady = cur.hold = cur.attack = 0;
    double dur = cur.end * dt_ - T;
    cur.dur = dur;
    cur.t_end = dur + T;
    if (prev) {
        double lim = std::max<double>(F(s.isolation), 0.3);
        isolated = lim < T - (prev->dur + prev->t_start);
    }
    float rel_mean_cur = F(F(s.release) * 0.8125);
    float rel_mean_prev = rel_mean_cur;

    auto tail_prev_fix = [&] {
        double rel = rel_mean_prev;
        double pdur = prev->dur;
        prev->release = rel;
        if (rel / pdur > 0.7) prev->release = pdur * 0.699999988079071;
        rel = prev->release;
        double att = prev->attack;
        if (pdur < att + rel) {
            att = pdur - rel;
            prev->attack = att;
        }
        double hold = prev->hold;
        if (hold > 0.0) {
            double g = F(s.hold);
            double x = pdur - att - rel;
            if (g < x) x = g;
            hold = x >= 0 ? x : 0;
            prev->hold = hold;
            if (F(s.min_hold) > hold) {
                prev->hold = hold = 0;
                prev->ofs_hold = prev->ofs_start;
            }
        } else if (hold == 0.0) {
            prev->ofs_hold = prev->ofs_start;
        }
        double st = std::max(pdur - att - rel - hold, 0.0);
        prev->steady = st;
        if (st == 0.0) prev->ofs_end = prev->ofs_hold;
    };

    if (!s.rise && !s.fall) {
        if (!isolated && prev) tail_prev_fix();
    } else if (!isolated && prev) {
        float interval = F(input.pitch - prev->pitch);
        double pdur = prev->dur;
        if (interval > 50 && s.rise) {
            if (dur / pdur > 1.6) {
                if (pf < 0.1 && pf > -0.1) pf = F(0.3);
                double x2 = dur * 0.5;
                double m0 = 0.25 < x2 ? 0.25 : x2;
                float cand;
                if (interval <= 500) {
                    cand = F(m0);
                } else {
                    double t = std::min((interval - 500.0) / 500.0, 1.0);
                    double c0 = 0.25 - t * 0.1;
                    cand = F(c0 >= x2 ? x2 : c0);
                }
                rel_mean_prev = std::max(cand, rel_mean_prev);
            } else {
                double d6 = std::min(pdur * 0.1, 0.08) * F(0.8);
                if (pf < 0.1 && pf > -0.1) pf = std::min(d6 * 2.5, 0.65);
            }
            if (dur < 0.4) pf *= dur / 0.4;
        }
        if (interval < -50 && s.fall && dur / pdur > 1.8) {
            if (pf < 0.1 && pf > -0.1) pf = -F(0.8);
            if (pdur < 0.4) pf *= pdur / 0.4;
            pf = std::max(-1.0, pf);
            double x2 = pdur * 0.2;
            float cand = F(0.25 < x2 ? 0.25 : x2);
            if (interval < -500) {
                double tt = std::min((interval + 500.0) / 500.0, 1.0);
                double c0 = 0.25 - tt * 0.1;
                cand = F(c0 >= x2 ? x2 : c0);
                double d = std::min((interval - 500.0) / 500.0, 1.0);
                pf *= 1.0 - d * 0.3;
            }
            rel_mean_prev = std::max(cand, rel_mean_prev);
        }
        tail_prev_fix();
    }

    cur.overshoot = F(F(s.bend_depth) * 0.25);
    cur.ofs_start = F(0.0f - F(s.bend_depth));
    cur.ofs_hold = 0;
    cur.ofs_end = 0;
    double att0 = isolated ? F(s.attack) : F(s.legato_attack);
    cur.attack = std::max(att0, 0.0);
    cur.release = std::max(static_cast<double>(rel_mean_cur), 0.0);
    if (cur.release / dur > 0.7) cur.release = dur * 0.7;
    if (dur < cur.release + cur.attack) cur.attack = std::max(dur - cur.release, 0.0);
    {
        double g = F(s.hold);
        double x = dur - cur.attack - cur.release;
        if (g < x) x = g;
        double hold = x >= 0 ? x : 0;
        cur.hold = hold;
        double att = cur.attack, relx = cur.release, d3 = hold;
        if (hold > 0 && F(s.min_hold) > hold) {
            cur.hold = d3 = 0;
            double sc = dur / (att + relx);
            att *= sc;
            relx *= sc;
            cur.attack = att;
            cur.release = relx;
            cur.ofs_hold = cur.ofs_start;
        } else if (hold == 0) {
            cur.ofs_hold = cur.ofs_start;
        }
        double st = std::max(dur - att - relx - d3, 0.0);
        cur.steady = st;
        if (st == 0) cur.ofs_end = cur.ofs_hold;
        if (d3 > 0 && d3 < 0.25) {
            cur.overshoot = d3 * 4.0 * cur.overshoot;
            cur.ofs_hold = (cur.ofs_hold - cur.ofs_start) * d3 * 4.0 + cur.ofs_start;
        }
        if (st > 0 && st < 0.15) cur.ofs_end = (cur.ofs_end - cur.ofs_hold) * st / 0.15 + cur.ofs_hold;
    }

    float pitch = input.pitch;
    if (isolated) {
        float start_lo = F(pitch - F(s.onset_low));
        double pre = start_lo;
        float start_hi = F(pitch - F(s.onset_high));
        double tt = std::max((cur.t_start - F(s.isolation)) / dt_ + 0.5, 0.0);
        int a = cint(tt), b = cur.start;
        for (int f = b; f < a; f++) get(f)[0] = start_lo;
        for (int f = a; f < b; f++) get(f)[0] = F(static_cast<double>(f - a) / (b - a) * (start_hi - pre) + pre);
        get(b)[0] = start_hi;
        int c = cint((cur.attack + cur.t_start) / dt_ + 0.5);
        for (int f = b; f < c; f++)
            get(f)[0] = F(static_cast<double>(f - b) / (c - b) * (static_cast<double>(pitch) + cur.ofs_start - start_hi) + start_hi);
        cur.overshoot *= 0.5;
    } else if (prev) {
        connect(frame, cur, *prev, pf, s, input);
    }
    body(cur, prev, input, s, isolated);
}

void PitchPlanner::connect(int frame, Note& cur, Note& prev, double pf, const Style& s, const Note& input) {
    float pitch = input.pitch;
    if (pf > 1e-08) {
        double d30 = cur.dur;
        double d32 = std::min((prev.release + 0.1) * (pf + pf), (d30 - cur.attack) * 0.7);
        cur.t_start += d32;
        double d34 = (d30 - d32) / d30;
        double d31 = d34 * cur.steady;
        cur.attack *= d34;
        double d35 = d34 * cur.hold;
        cur.hold = d35;
        cur.steady = d31;
        cur.release *= d34;
        cur.dur = d34 * d30;
        if (d35 > 0 && d35 < 0.15) {
            cur.overshoot = d35 / 0.15 * cur.overshoot;
            cur.ofs_hold = (cur.ofs_hold - cur.ofs_start) * d35 / 0.15 + cur.ofs_start;
        }
        if (d31 > 0 && d31 < 0.15) cur.ofs_end = (cur.ofs_end - cur.ofs_hold) * d31 / 0.15 + cur.ofs_hold;
        d31 = d32 + prev.dur;
        prev.dur = d31;
        prev.release = (0.9 - pf * 0.35) * d32 * pf + (1.0 - pf) * prev.release;
        double r = (d31 - prev.release) / (prev.hold + prev.attack + prev.steady);
        prev.attack *= r;
        prev.hold *= r;
        prev.steady *= r;
    }
    if (pf < -1e-08) {
        if (prev.t_start < prev.t0) {
            double d31 = prev.dur;
            double d32 = (prev.t_start + d31 - prev.t0) / d31;
            prev.attack *= d32;
            prev.hold *= d32;
            prev.steady *= d32;
            prev.release *= d32;
            prev.t_start = prev.t0;
            prev.dur = d32 * d31;
        }
        double d30 = std::min((-pf - pf) * (cur.attack + 0.1), prev.dur * 0.8);
        double cd = cur.dur;
        double k = (d30 + cd) / cd;
        cur.t_start -= d30;
        cur.attack *= k;
        cur.hold *= k;
        cur.steady *= k;
        cur.release *= k;
        cur.dur = k * cd;
        double pd = prev.dur;
        double q = (pd - d30) / pd;
        prev.attack *= q;
        double h = q * prev.hold;
        prev.hold = h;
        double st = q * prev.steady;
        prev.steady = st;
        prev.release *= q;
        prev.dur = q * pd;
        if (h > 0 && h < 0.15) {
            prev.overshoot = h / 0.15 * prev.overshoot;
            prev.ofs_hold = (prev.ofs_hold - prev.ofs_start) * h / 0.15 + prev.ofs_start;
        }
        if (st > 0 && st < 0.15) prev.ofs_end = (prev.ofs_end - prev.ofs_hold) * st / 0.15 + prev.ofs_hold;
    }
    {
        double d30 = prev.dur;
        double d31 = prev.t_start + d30;
        if (cur.t_start < d31) {
            d31 = (cur.t_start - d31 + d30) / d30;
            prev.attack *= d31;
            prev.hold *= d31;
            prev.steady *= d31;
            prev.release *= d31;
            prev.dur = d30 * d31;
        }
    }
    float ppitch = prev.pitch;
    if (prev.steady > 0) {
        double d30 = prev.steady;
        double d31 = 0;
        if (d30 > 0.03) d31 = std::max(d30 * 0.3, 0.03);
        double d34 = prev.t_start + prev.attack + prev.hold;
        int i14 = cint(d34 / dt_ + 0.5);
        int i20 = cint((d34 + d30) / dt_ + 0.5);
        double from, to;
        if (i14 < frame) {
            from = to = get(frame)[0];
            i14 = frame;
        } else {
            to = ppitch + prev.ofs_hold;
            from = get(i14)[0];
        }
        int i19 = std::min(cint(d31 / dt_ + 0.5) + i14, i20);
        for (int f = i14; f < i19; f++) get(f)[0] = F(static_cast<double>(f - i14) / (i19 - i14) * (to - from) + from);
        double end = ppitch + prev.ofs_end;
        for (int f = i19; f < i20; f++) get(f)[0] = F(static_cast<double>(f - i19) / (i20 - i19) * (end - to) + to);
        get(i20)[0] = F(end);
    }
    int a = cint((prev.dur + prev.t_start - prev.release) / dt_ + 0.5);
    int b = cint((cur.attack + cur.t_start) / dt_ + 0.5);
    double dip = F(s.transition_dip);
    float interval = std::abs(F(pitch - ppitch));
    if (interval < 300) dip *= interval / 300.0 * 0.85 + 0.15;
    double expo = F(s.transition_exponent);
    for (int f = a; f < b; f++) {
        double x = static_cast<double>(f - a) / (b - a);
        x = x + x - 1.0;
        double shape = x < 0 ? -std::pow(-x, expo) : std::pow(x, expo);
        double hold_w = std::min(cur.hold / 0.1, 1.0);
        double c = std::cos(x * HalfPi);
        float from = F(ppitch + prev.ofs_end);
        double d = -hold_w * dip;
        d = x >= 0 ? d * c * c : std::sqrt(std::abs(c)) * d;
        get(f)[0] = F(d + static_cast<double>(F(F(pitch + cur.ofs_start) - from)) * (shape + 1.0) * 0.5 + from);
    }
}

void PitchPlanner::body(Note& cur, Note* prev, const Note& input, const Style& s, bool isolated) {
    float pitch = input.pitch;
    get(cint((cur.attack + cur.t_start) / dt_ + 0.5))[0] = F(pitch + cur.ofs_start);
    if (cur.hold > 0) {
        double d30 = cur.attack + cur.t_start;
        int a = cint(d30 / dt_ + 0.5), b = cint((cur.hold + d30) / dt_ + 0.5);
        for (int f = a; f < b; f++) {
            double x = static_cast<double>(f - a) / (b - a);
            double c = std::cos((x + x - 1.0) * HalfPi);
            get(f)[0] = F(pitch + (cur.ofs_hold - cur.ofs_start) * x + cur.ofs_start + c * c * -cur.overshoot);
        }
        get(b)[0] = F(pitch + cur.ofs_hold);
    }
    if (cur.steady > 0) {
        double d30 = cur.steady;
        double d32 = cur.attack + cur.t_start + cur.hold;
        double from = pitch + cur.ofs_hold;
        double to = pitch + cur.ofs_end;
        int a = cint(d32 / dt_ + 0.5);
        int b = cint((d32 + d30) / dt_ + 0.5);
        if (d30 >= 0.3) {
            float step = 0.2f;
            int pieces = cint(d30 / 0.2);
            int prev_end = a;
            for (int k = 0; k < pieces; k++) {
                float target = pitch;
                double edge = step / dt_ + a;
                if (k == pieces - 1) {
                    step = F(cur.steady);
                    target = F(to);
                    edge = (cur.attack + cur.t_start + cur.hold + cur.steady) / dt_;
                }
                int e = cint(edge + 0.5);
                if (prev_end <= e) {
                    for (int f = prev_end; f <= e; f++)
                        get(f)[0] = e != prev_end ? F(static_cast<double>(f - prev_end) / (e - prev_end) * (target - from) + from) : F(from);
                }
                from = target;
                step = F(step + 0.2f);
                prev_end = e;
            }
        } else {
            for (int f = a; f < b; f++) get(f)[0] = F(static_cast<double>(f - a) / (b - a) * (to - from) + from);
            get(b)[0] = F(pitch + cur.ofs_end);
        }
    }
    {
        int a = cint((cur.attack + cur.t_start + cur.hold + cur.steady) / dt_);
        int b = cint((F(s.fall_time) + cur.t_end) / dt_);
        float f23 = get(a)[0];
        float drop = F(20.0);
        for (int f = a; f <= b; f++) get(f)[0] = b != a ? F(F(F(f - a) / F(b - a)) * F(F(f23 - drop) - f23) + f23) : f23;
    }
    if (cur.steady > 0.15) {
        double d30 = cur.steady;
        double d31 = std::max(d30 * 0.5, d30 - 0.05);
        int a = cint((cur.attack + cur.t_start + cur.hold + d31) / dt_ + 0.5);
        float f23 = get(a)[0];
        float f24 = F(f23 - F(s.fall_depth));
        int b = cint((cur.attack + cur.t_start + cur.hold + d31 + F(s.fall_time)) / dt_ + 0.5);
        for (int f = a; f < b; f++) get(f)[0] = F(F(F(f - a) / F(b - a)) * F(f24 - f23) + f23);
        get(b)[0] = f24;
        int c = cint((F(s.end_time) + cur.t_end) / dt_);
        for (int f = b; f <= c; f++) get(f)[0] = c != b ? F(F(F(f - b) / F(c - b)) * F(F(f24 - F(s.end_drop)) - f24) + f24) : f24;
    }
    dynamics(cur, prev, s, isolated);
    toggle_ ^= 1;
    has_prev_ = true;
}

void PitchPlanner::dynamics(Note& cur, Note* prev, const Style& s, bool isolated) {
    double d30 = cur.t_start;
    float f22 = cur.dynamics;
    double d31 = cur.t_end;
    double fade = F(s.fade);
    double d33 = d30 - 0.3;
    double accent = F(s.accent);
    double d36;
    if (!prev || isolated) {
        if (d33 <= 0) d33 = 0;
        d36 = std::min(d31 * 0.5 + d30 * 0.5, d30 + 0.1);
        int a = cint(d33 / dt_ + 0.5), b = cint(d36 / dt_ + 0.5);
        if (a < b) {
            int n = b - a;
            double len = n;
            for (int f = a; f < b; f++, n--) {
                double v = std::pow(std::sin(n / len * HalfPi), 2.0);
                get(f)[1] = F(std::max(f22 - v * (fade + fade), 0.0));
            }
        }
    } else {
        d33 = std::max(d33, prev->t_start * 0.8 + d30 * 0.2);
        double mid = prev->t_start * 0.5 + d30 * 0.5;
        double d32 = d30 - 0.1 < mid ? mid : d30 - 0.1;
        d36 = std::min(d31 * 0.5 + d30 * 0.5, d30 + 0.05);
        double depth = std::min((d36 - d33) * fade / 0.4, 0.3);
        int a = cint(d33 / dt_ + 0.5), m = cint(d32 / dt_ + 0.5), b = cint(d36 / dt_ + 0.5);
        float f23 = get(a)[1];
        if (a < b) {
            int k = b - a;
            double len = k;
            for (int f = a; f < b; f++, k--) {
                double x = f < m ? static_cast<double>(f - a) / (m - a) : static_cast<double>(k) / (b - m);
                double v = std::pow(std::sin(x * HalfPi), 2.0);
                get(f)[1] = F(std::max((f - a) * (static_cast<double>(f22) - f23) / len + f23 - v * depth, 0.0));
            }
        }
    }
    double d38 = d31 * 0.8 + d30 * 0.2;
    double e = std::min(d38, d36 + 1.2);
    int ie = cint(e / dt_ + 0.5);
    double d32b = e - d36 < 1.2 ? (e - d36) / 1.2 * accent : accent;
    int i36 = cint(d36 / dt_ + 0.5);
    double s_a = std::pow(std::sin(1.0367255756846319), 2.0);
    for (int f = i36; f < ie; f++) {
        double v = std::pow(std::sin(static_cast<double>(f - i36) / (ie - i36) * 1.0367255756846319), 2.0);
        double y = f22 - v * d32b * (1.0 / s_a);
        get(f)[1] = F(y > 0 ? y : 0);
    }
    int last = cur.end + cint(0.3 / dt_ + 0.5);
    double inv = 1.0 / (1.0 - s_a);
    for (int f = ie; f < last; f++) {
        double v = std::pow(std::sin((static_cast<double>(f - ie) / (last - ie) * 0.17 + 0.33) * Pi), 2.0);
        double y = f22 - v * accent * 0.25 * inv + s_a * (inv * accent * 0.25 - 1.0 / s_a * d32b);
        get(f)[1] = F(y > 0 ? y : 0);
    }
    double decay = (cur.velocity - 64.0) * 0.015625;
    decay *= cur.velocity <= 64 ? 0.6 : 0.2;
    decay = std::clamp(decay + F(s.decay), -1.0, 1.0);
    double d29 = d30;
    if (decay < 0 && prev) d29 = d30 - std::min(prev->dur * 0.5, 0.05);
    if (d30 + 0.11 < d31) d31 = d30 + 0.11;
    int i14 = cint(d29 / dt_ + 0.5), i19 = cint(d31 / dt_ + 0.5), i20 = cint((d31 * 0.35 + d29 * 0.65) / dt_ + 0.5);
    for (int f = i14; f < i19; f++) {
        float y = get(f)[1];
        float ang = f < i20 ? F(F(F(f - i14) / F(i20 - i14)) * 3.1415927f * 0.5f)
                            : F(F(F(f - i20) / F(i19 - i20)) * 3.1415927f * 0.5f + 1.5707964f);
        y = F(y + F(std::sin(static_cast<double>(ang))) * F(decay * 0.3));
        get(f)[1] = std::clamp(y, 0.0f, 1.0f);
    }
}

}
