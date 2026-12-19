#pragma once

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

#include "openv5/ddi.hpp"
#include "openv5/mapped_file.hpp"

namespace openv5 {

struct Resonance {
    double freq, amp_db, bandwidth;
};

// One FRM2 frame: the fields DSE's synthesis reads (DSE5::CSMSFrame::read, FUN_1801363a0). An array the frame does
// not carry is empty.
struct Frame {
    static constexpr float EmptySlot = 10000.0f;

    double time = 0;
    float f0_cents = NoPitch;
    std::vector<float> freq;
    std::vector<float> amp;
    std::vector<float> phase;
    int env37_points = 0;
    std::vector<Resonance> res0;
    bool has_excitation = false;
    double gain = 0, depth = 0, slope = 0;
    std::vector<Resonance> res1;
    std::vector<double> residual_x;
    std::vector<double> residual_y;
    // ENV7: the harmonic amplitude polyline (dB over f / 22050) of VQM sample frames.
    std::vector<double> env7_x;
    std::vector<double> env7_y;
    // The int16 array (bit 6), where VQM.vdb keeps a sample's PCM.
    std::vector<int16_t> samples;

    double f0_hz() const { return f0_cents <= NoPitch ? 0 : 440.0 * std::pow(2, f0_cents / 1200.0); }
    bool voiced() const { return f0_cents > NoPitch && env37_points >= 3 && !amp.empty(); }

    // One FRM2 chunk starting at its tag.
    static Frame parse(std::span<const uint8_t> data);
};

// The sample data of a DSE voicebank (.ddb), or any file of FRM2 frames.
class DdbFile {
public:
    explicit DdbFile(const std::filesystem::path& path) : file_(path) {}

    int64_t length() const { return file_.size(); }

    // PCM samples [start, start + dst.size()) of a part as floats, zero outside the recording.
    void read_pcm(const Part& part, int start, std::span<float> dst) const;
    // Mean of (sample / 32768)^2 over [start, start + count), zero outside the recording.
    double mean_square(const Part& part, int start, int count) const;
    Frame read_frame(int64_t offset) const;

private:
    MappedFile file_;
};

}
