#pragma once

#include <complex>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "openv5/ddb.hpp"
#include "openv5/ddi.hpp"

namespace openv5 {

// One voice-quality sample: frames (k at time k·dt) and its PCM, padded by mirror images (FUN_18015da20).
struct VqmItem {
    static constexpr int Pad = 0x8000;

    VqmItem(float pitch, std::vector<Frame> frames, const std::vector<int16_t>& samples);

    float pitch;
    std::vector<Frame> frames;
    std::vector<double> times;
    double start;
    double end;
    // Buffer index = 44100 · head position; the sample proper starts at Pad.
    std::vector<float> pcm;
};

// A list entry of the engine's VQM objects: type 1 growl, 2 tense (Exciter), 3 breathiness.
struct VqmUnit {
    int type = 0;
    std::vector<VqmItem> items;
    bool random_bounds = true;
    bool notches = false;
};

// The voice-quality samples available to a bank: its own GROWL unit and the TENSE / BRWSP samples of VQM.vdb.
struct VqmLibrary {
    std::optional<VqmUnit> growl;
    std::optional<VqmUnit> tense;
    std::optional<VqmUnit> breath;

    static VqmLibrary load(const DdiFile& ddi, const DdbFile& ddb, const std::optional<std::filesystem::path>& vdb_path);
};

class VqmObject;

// Voice-quality effects on voiced frames (FUN_180171430): growl and Exciter play recorded samples re-pitched to the
// voice, breathiness pulse-gated breath noise.
class Vqm {
public:
    Vqm(const VqmLibrary& library, std::function<int()> rand);
    ~Vqm();

    // freq/amp/phase: the target harmonics (Hz, dB, full phase); acc: pulse phase in cycles; run: voiced frames so far
    // in this run (1 = first). Multiplies main by the gains and returns the VQM spectrum.
    std::optional<std::vector<std::complex<double>>> process(std::vector<std::complex<double>>& main, const std::vector<double>& freq,
                                                             const std::vector<double>& amp, const std::vector<double>& phase, double acc,
                                                             int run, double growl, double exciter, double breathiness, double air);

private:
    std::function<int()> rand_;
    std::vector<std::unique_ptr<VqmObject>> objects_;
};

}
