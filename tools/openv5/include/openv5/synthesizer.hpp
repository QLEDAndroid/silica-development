#pragma once

#include <complex>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "openv5/ddb.hpp"
#include "openv5/ddi.hpp"
#include "openv5/epr.hpp"
#include "openv5/fft.hpp"

namespace openv5 {

struct DvqmFrame;
struct VqmLibrary;
class Vqm;

// What the engine renders for one 256-sample frame.
struct FrameRequest {
    const Part* part = nullptr;
    // Fractional frame position inside the part; negative means silence.
    double position = -1;
    bool stationary = false;
    // The unit half is stretched well past its recording (FUN_18016e830): unvoiced frames become shaped noise.
    bool stretched_noise = false;
    // A held position in a stretched fricative (map entry +0xd): rendered unvoiced (FUN_18016fcb0).
    bool frozen = false;
    // Frames of the articulation region (both halves) this frame belongs to.
    int region_frames = 0;
    // The phoneme sounding in this half of the unit.
    std::string phoneme;
    double pitch_cents = NoPitch;
    double dynamics = 0.5;
    double velocity = 0.5;
    double brightness = 0.5;
    double clearness = 0;
    double gender = 0.5;
    // Voice-quality lanes, 0..1 as the engine reads them; the Exciter is neutral at 0.5.
    double growl = 0;
    double exciter = 0.5;
    double breathiness = 0;
    double air = 0;
    // Neighbouring unit frame the EpR set is pulled toward near a unit boundary (FUN_1801ca5d0).
    const Part* junction_part = nullptr;
    bool junction_stationary = false;
    double junction_position = 0;
    double junction_weight = 0;
    // The note's attack and release effects in this frame.
    std::shared_ptr<DvqmFrame> dvqm;
};

// MSVC's rand(), which DSE draws its noise and jitter from.
class MsvcRand {
public:
    explicit MsvcRand(uint32_t seed) : state_(seed) {}
    int next() {
        state_ = state_ * 214013u + 2531011u;
        return static_cast<int>((state_ >> 16) & 0x7fff);
    }

private:
    uint32_t state_;
};

// DSE's per-frame synthesis: target frame construction (FUN_18016a250, FUN_18016fcb0, FUN_18016ce20) and spectral
// overlap-add (FUN_180141f50).
class Synthesizer {
public:
    static constexpr int Hop = 256;
    static constexpr double SampleRate = 44100;

    Synthesizer(const DdiFile& ddi, const DdbFile& ddb, const VqmLibrary* vqm_library = nullptr);
    ~Synthesizer();

    // Renders the frames; frame k is centred on output sample 256 k.
    std::vector<float> render(std::span<const FrameRequest> requests);

private:
    using Spectrum = std::vector<std::complex<double>>;

    double build_spectrum(const FrameRequest& request, bool segment_end, Spectrum& spectrum);
    Epr epr_at(const Part& part, double position, const Frame*& source, int& k);
    Epr blend_pitch_variant(const FrameRequest& request, const Part& part, int k, const Epr& epr, double target);
    const std::vector<double>& loudness(const Part& part);
    Epr hold_articulation(const FrameRequest& request, const Epr& own, const Part& part, double position);
    double transposition_ratio(const FrameRequest& request, const Part& part, double target_f0, double source_f0) const;
    std::optional<Epr> junction_epr(const FrameRequest& request, double target_f0, double target_cents);
    double gender(const FrameRequest& request, const Part& part, double target);
    void leave_voiced();
    void reset_gender();
    std::vector<double> phases(const std::vector<double>& freq, const std::vector<double>& amp);
    std::vector<double> minimum_phase(const std::vector<double>& freq, const std::vector<double>& amp, int m);
    void unvoiced(const FrameRequest& request, const Spectrum& xs, Spectrum& spectrum);
    void shaped_noise(Spectrum& spectrum);
    const Frame& frame(const Part& part, int k);
    Spectrum source_spectrum(const Part& part, int k);
    Spectrum analyse(std::span<const float> pcm);
    std::vector<double> inverse(Spectrum& spectrum);

    const DdiFile& ddi_;
    const DdbFile& ddb_;
    RealFourierTransform source_fft_;
    RealFourierTransform output_fft_;
    std::unordered_map<int, RealFourierTransform> phase_ffts_;
    std::unordered_map<int64_t, Frame> frames_;
    std::unordered_map<const Part*, std::vector<double>> loudness_;
    double blend_smoothing_ = 0;
    std::vector<double> source_buffer_;
    std::vector<float> pcm_;
    MsvcRand rand_{0x17};
    std::unique_ptr<Vqm> vqm_;
    std::optional<Spectrum> vqm_spectrum_;
    int voiced_run_ = 0;
    bool jitter_table_filled_ = false;
    double accumulator_ = 0;
    double time_ = 0;
    double previous_f0_ = 0;
    std::optional<Epr> articulation_tail_;
    std::optional<Epr> last_held_;
    bool previous_stationary_ = false;
    const Part* previous_part_ = nullptr;
    double previous_position_ = 0;
    std::vector<double> fade_in_;
    int fade_in_count_ = 0;
    std::optional<std::vector<double>> fade_out_;
    int fade_out_count_ = 0;
    int fade_out_window_ = 0;
    const Part* fade_out_part_ = nullptr;
    float gender_part_pitch_ = NoPitch;
    double gender_previous_ = -1, gender_start_ = -1, gender_delta_ = 0;
    int gender_count_ = 0;
    bool segment_ended_ = false;
};

}
