#pragma once

#include <cmath>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "openv5/schedule.hpp"

namespace openv5::schedule::detail {

[[noreturn]] inline void no_room() { throw InvalidDataError("A note leaves no room for its phonemes."); }

constexpr int MinStationary = 20;

struct Run {
    int length;
    const Part* part;
};

inline float F(double v) { return static_cast<float>(v); }

inline int round_to_int(double v) { return v >= 0 ? static_cast<int>(std::floor(v + 0.5)) : static_cast<int>(std::ceil(v - 0.5)); }

inline int length(const Segment& s) { return s.end - s.start; }

inline double clamp(double v, double lo, double hi) { return v < lo ? lo : v > hi ? hi : v; }

// .NET Math.Min and Math.Max: NaN wins, -0 is below +0.
inline double nan_min(double a, double b) {
    if (a != b) return std::isnan(a) ? a : a < b ? a : b;
    return std::signbit(a) ? a : b;
}

inline double nan_max(double a, double b) {
    if (a != b) return std::isnan(a) ? a : b < a ? a : b;
    return std::signbit(b) ? a : b;
}

std::vector<const Part*> articulated_parts(const Unit& unit);
bool plosive(const DdiFile& ddi, std::string_view phoneme);
bool stretched(const DdiFile& ddi, std::string_view phoneme, int natural, int allocated, bool right);
double fricative_curve(double x, double natural, double allocated);
double energy(const DdbFile& ddb, const Part& part, int frame);
void assign(std::vector<FrameRequest>& requests, int frame, const Part* part, double position, const std::string& phoneme, bool stationary,
            bool noise = false, int region_frames = 0);
void merge_short_runs(std::vector<Run>& runs);
std::vector<const Part*> prune(std::span<const Part* const> parts, double min_p, double max_p, double min_d, double max_d);
void add_junctions(std::vector<FrameRequest>& requests);

}
