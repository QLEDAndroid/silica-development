#pragma once

#include <vector>

#include "openv5/ddb.hpp"

namespace openv5 {

// The EpR (excitation plus resonances) voice model of a frame: DSE5 CSMSFrame fields +0x260..+0x288.
struct Epr {
    static constexpr double Nyquist = 22050;

    double f0_cents = NoPitch;
    std::vector<Resonance> res0;
    bool has_excitation = false;
    double gain = 0, depth = 0, slope = 0;
    std::vector<Resonance> res1;
    std::vector<double> residual_x;
    std::vector<double> residual_y;

    double f0_hz() const;

    static Epr from(const Frame& frame);

    // Amplitude (dB) of the model at frequency f: FUN_18012da40 with the 4-resonance window of list 0.
    double db(double f) const;

    // Piecewise-linear y at v, held flat outside x.
    static double interpolate(const std::vector<double>& x, const std::vector<double>& y, double v);

    // FUN_1801307b0 restricted to f0 and the EpR fields (mask 0xe00000): a + w (b - a).
    static Epr morph(const Epr& a, const Epr& b, double w);
};

}
