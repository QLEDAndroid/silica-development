#include "openv5/epr.hpp"

#include <algorithm>
#include <cmath>

namespace openv5 {

namespace {

// The resonance shape is DSE's 149x1601 table (.rdata 0x1805ef130), which equals
// exp(-2.432e-7 df^2) / (1 + (2 df / bw)^2) to 1.3e-5.
double resonance(const Resonance& r, double f) {
    if (r.amp_db <= NoPitch) return 0;
    double bw = std::clamp(r.bandwidth, 20.0, 1500.0);
    double df = std::min(std::abs(f - r.freq), 7995.0);
    double x = 2 * df / bw;
    return std::exp(-2.432e-7 * df * df) / (1 + x * x) * 32768.0 * std::exp(static_cast<float>(r.amp_db) * 0.1151292546497);
}

std::vector<Resonance> morph_resonances(const std::vector<Resonance>& a, const std::vector<Resonance>& b, double w) {
    std::vector<Resonance> result;
    size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; i++) {
        double fa = std::log2(a[i].freq / 440.0), fb = std::log2(b[i].freq / 440.0);
        result.push_back({440.0 * std::pow(2, fa + (fb - fa) * w), a[i].amp_db + (b[i].amp_db - a[i].amp_db) * w,
                          a[i].bandwidth + (b[i].bandwidth - a[i].bandwidth) * w});
    }
    for (size_t i = n; i < a.size(); i++) result.push_back({a[i].freq, (-100 - a[i].amp_db) * w + a[i].amp_db, a[i].bandwidth});
    for (size_t i = n; i < b.size(); i++) result.push_back({b[i].freq, (b[i].amp_db + 100) * w - 100, b[i].bandwidth});
    return result;
}

}

double Epr::f0_hz() const { return f0_cents <= NoPitch ? 0 : 440.0 * std::pow(2, f0_cents / 1200.0); }

Epr Epr::from(const Frame& frame) {
    Epr epr;
    epr.f0_cents = frame.f0_cents;
    epr.res0 = frame.res0;
    epr.has_excitation = frame.has_excitation;
    epr.gain = frame.gain;
    epr.depth = frame.depth;
    epr.slope = frame.slope;
    epr.res1 = frame.res1;
    epr.residual_x = frame.residual_x;
    epr.residual_y = frame.residual_y;
    return epr;
}

double Epr::db(double f) const {
    double excitation = has_excitation ? (std::exp(f * slope) - 1) * depth + gain : 0;
    double residual = residual_x.empty() ? 0 : interpolate(residual_x, residual_y, f / Nyquist);
    double db = excitation + residual;
    double lin = 0;
    if (!res0.empty()) {
        int count = static_cast<int>(res0.size());
        int nearest = 0;
        for (int i = 1; i < count; i++)
            if (std::abs(f - res0[i].freq) < std::abs(f - res0[nearest].freq)) nearest = i;
        for (int i = std::max(0, nearest - 2); i < std::min(count, nearest + 2); i++) lin += resonance(res0[i], f);
    }
    for (const auto& r : res1) lin += resonance(r, f);
    return lin <= 0 ? NoPitch : db + 20 * std::log10(lin / 32768.0);
}

double Epr::interpolate(const std::vector<double>& x, const std::vector<double>& y, double v) {
    if (v <= x.front()) return y.front();
    if (v >= x.back()) return y.back();
    int lo = 0, hi = static_cast<int>(x.size()) - 1;
    while (lo <= hi) {
        int i = lo + ((hi - lo) >> 1);
        if (x[i] == v) return y[i];
        if (x[i] < v) lo = i + 1;
        else hi = i - 1;
    }
    double t = (v - x[lo - 1]) / (x[lo] - x[lo - 1]);
    return y[lo - 1] + (y[lo] - y[lo - 1]) * t;
}

Epr Epr::morph(const Epr& a, const Epr& b, double w) {
    Epr o = a;
    if (a.f0_cents > NoPitch && b.f0_cents > NoPitch) {
        o.f0_cents = a.f0_cents + (b.f0_cents - a.f0_cents) * w;
    } else if (a.f0_cents <= NoPitch) {
        o.f0_cents = b.f0_cents;
    }
    o.res0 = morph_resonances(a.res0, b.res0, w);
    o.res1 = morph_resonances(a.res1, b.res1, w);
    if (a.has_excitation && b.has_excitation) {
        o.gain = a.gain + (b.gain - a.gain) * w;
        o.depth = a.depth + (b.depth - a.depth) * w;
        o.slope = a.slope + (b.slope - a.slope) * w;
    } else if (b.has_excitation) {
        o.has_excitation = true;
        o.gain = b.gain;
        o.depth = b.depth;
        o.slope = b.slope;
    }
    if (!a.residual_x.empty() && !b.residual_x.empty()) {
        std::vector<double> x = a.residual_x;
        x.insert(x.end(), b.residual_x.begin(), b.residual_x.end());
        std::sort(x.begin(), x.end());
        x.erase(std::unique(x.begin(), x.end()), x.end());
        o.residual_y.resize(x.size());
        for (size_t i = 0; i < x.size(); i++)
            o.residual_y[i] = interpolate(a.residual_x, a.residual_y, x[i]) * (1 - w) + interpolate(b.residual_x, b.residual_y, x[i]) * w;
        o.residual_x = std::move(x);
    } else if (!b.residual_x.empty()) {
        o.residual_x = b.residual_x;
        o.residual_y = b.residual_y;
    }
    return o;
}

}
