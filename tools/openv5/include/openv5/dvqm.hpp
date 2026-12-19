#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "openv5/ddi.hpp"
#include "openv5/mapped_file.hpp"

namespace openv5 {

struct FrameRequest;
struct ScheduledNote;
class DvqmEffect;

// A note's attack or release effect as VSM's Dvqm stores it: speed 0..100, top factor 0..2.
struct DvqmNoteEffect {
    const DvqmEffect* effect = nullptr;
    int speed = 50;
    double top_factor = 1;
};

enum class DvqmCategory { Pitch, Dynamic, Tone, Ornamentation };

class DvqmLibrary;

struct DvqmBaselinePoint {
    float time, hz;
};

// The pulse-synchronous sinusoidal frames of a wbhsm track (CSMSGenericTrack > CSMSRegion > FRM2): per glottal
// pulse its time, f0 and the magnitude and phase of every harmonic.
class DvqmTrack {
public:
    static constexpr double Silent = -100;

    std::vector<double> time;
    std::vector<double> f0_cents;
    std::vector<double> energy_db;
    std::vector<std::vector<double>> freq, amp, phase;
    std::vector<double> baseline_time, baseline_cents;

    DvqmTrack(std::span<const uint8_t> data, std::span<const DvqmBaselinePoint> baseline);

    struct Position {
        int a, b;
        double w;
    };

    static double sine_energy_db(const std::vector<double>& freq, const std::vector<double>& db);
    Position at(double t) const;
    int nearest(double t) const;
    double f0_at(double t) const;
    const std::vector<double>& envelope(int j) const;
    bool aperiodic(int j, int m) const;
    double baseline_at(double t) const;
    double shape_at(int j, double f) const;

private:
    mutable std::mutex mutex_;
    mutable std::vector<std::optional<std::vector<double>>> envelopes_;
};

// One recorded sample: its DCFG parameters (DRS::CDBDVQMConfig::labels_ order), its wbhsm track and, for vibrato
// effects, the DBLN baseline the vibrato oscillates around.
class DvqmSample {
public:
    static constexpr int BTime = 0, Onset = 1, Sustain = 2, ETime = 3, F0 = 4, Speed = 6;
    static constexpr int ShapeF0 = 7, ShapeReg = 12, ShapeExc = 17, ShapeTimbre = 22;
    static constexpr int IgnoreDurationCtrl = 37, ForceFade = 38, DelayFadeOut = 39, AdvanceFadeIn = 40, FadeMode = 41, FadeHpf = 42,
                         GainDb = 44, ShrunkF0Correction = 45, Mute = 46;

    std::string name;
    std::vector<float> config;

    DvqmSample(std::string name, std::vector<float> config, int64_t track_offset, int track_size, std::vector<DvqmBaselinePoint> baseline);

    const DvqmTrack& track(const DvqmLibrary& library) const;

private:
    int64_t track_offset_;
    int track_size_;
    std::vector<DvqmBaselinePoint> baseline_;
    mutable std::mutex mutex_;
    mutable std::unique_ptr<DvqmTrack> track_;
};

class DvqmEffect {
public:
    DvqmEffect(const DvqmLibrary& library, bool attack, int id, std::vector<std::string> level_names, std::vector<std::string> keywords,
               std::vector<float> config, std::vector<std::unique_ptr<DvqmSample>> samples, std::vector<std::vector<std::string>> phoneme_map);

    const DvqmLibrary& library() const { return *library_; }
    bool is_attack() const { return attack_; }
    int id() const { return id_; }
    const std::vector<std::string>& level_names() const { return level_names_; }
    const std::vector<std::string>& keywords() const { return keywords_; }
    const std::vector<float>& config() const { return config_; }
    const std::vector<std::unique_ptr<DvqmSample>>& samples() const { return samples_; }
    const std::vector<std::vector<std::string>>& phoneme_map() const { return phoneme_map_; }

    // AttackReleaseEffectManager: the title joins the level names with spaces, keyword 0 is the icon file,
    // keyword 1 the category; effects without a known category are not offered.
    std::string name() const;
    std::string icon() const;
    std::optional<DvqmCategory> category() const;
    bool hidden() const { return !category(); }
    // DRS::Server::getProperty: vibrato when the keywords mention it, speed control unless ignoreDurationCtrl is set.
    bool has_vibrato() const;
    bool can_speed_control() const;
    std::vector<std::string> sample_names() const;
    const DvqmSample* sample_for(std::string_view phoneme) const;

private:
    const DvqmLibrary* library_;
    bool attack_;
    int id_;
    std::vector<std::string> level_names_;
    std::vector<std::string> keywords_;
    std::vector<float> config_;
    std::vector<std::unique_ptr<DvqmSample>> samples_;
    std::vector<std::vector<std::string>> phoneme_map_;
};

// dvqm.dat (DRS::CDBDVQM): a chunk tree DVQM > DPLA "attack"/"release" > DLAB levels > DSAM samples.
// Only the headers are read on open; a sample's wbhsm track is read when an effect is rendered.
class DvqmLibrary {
public:
    explicit DvqmLibrary(const std::filesystem::path& path);
    DvqmLibrary(const DvqmLibrary&) = delete;
    DvqmLibrary& operator=(const DvqmLibrary&) = delete;

    const std::filesystem::path& path() const { return path_; }
    // The compID a VPR note's dvqm refers to: the name of the folder holding dvqm.dat.
    std::string comp_id() const;
    const std::vector<DvqmEffect>& attacks() const { return attacks_; }
    const std::vector<DvqmEffect>& releases() const { return releases_; }
    const DvqmEffect* find(bool attack, std::span<const std::string> level_names) const;
    std::span<const uint8_t> read(int64_t offset, int count) const { return file_.bytes(offset, count); }

private:
    struct Node;
    class Reader;

    std::vector<DvqmEffect> table(const Node* placement, bool attack) const;

    std::filesystem::path path_;
    MappedFile file_;
    std::vector<DvqmEffect> attacks_;
    std::vector<DvqmEffect> releases_;
};

// One effect sample on one note (CDaisyCore2::CDVQM with its CWBHSM).
struct DvqmVoice {
    int index = 0;
    bool attack = false;
    const DvqmTrack* track = nullptr;
    const std::vector<float>* config = nullptr;
    int start = 0, end = 0, note_start = 0, note_end = 0;
    double reg_top = 0, reg_lh = 0, reg_rh = 0, sustain_key = 0;
};

// The voice's state in a frame: tau sample time, the exc / timbre / reg shape values, and for the frames around the
// region where only the voice is faded (renderDVQM) the fade position.
struct DvqmVoiceFrame {
    std::shared_ptr<const DvqmVoice> voice;
    double tau, exc, timbre, reg;
    bool sounding;
    double fade;
};

// What the effects do to one frame: the DVQM pitch offset already added to pitch_cents, a level change of the voice's
// harmonics (dB over a 100 Hz grid) and the effect samples sounding in it.
struct DvqmFrame {
    static constexpr int GridCount = 111;
    static constexpr double GridStep = 100;

    std::array<double, GridCount> db{};
    double cents = 0;
    std::vector<DvqmVoiceFrame> voices;

    void apply(std::vector<double>& freq, std::vector<double>& amp) const;
};

// DSE's DVQM. CDaisyCore2::setDVQMPitch places an effect sample on the note, _wbhsm_setconfig maps the region onto
// sample time and DRS::computeSampleF0 / getDVQMSynthPitchHz bend the pitch by the sample's f0 contour, weighted by
// the f0 control shape. renderDVQM and _wbhsm_getAudioChunk then resynthesise the sample (PSSM) at that pitch, its
// timbre and level pulled toward the voice by the timbre and reg shapes and its gain matched to the voice
// (_wbhsm_compute_gain_and_f0), and CDaisyCore2::WriteOutputBuffer cross-fades it with the voice by the exc shape.
namespace dvqm {

void apply(const DdiFile& ddi, std::span<const ScheduledNote> notes, std::span<FrameRequest> requests);

// The effect samples, resynthesised and cross-faded into the rendered voice (frame k centred on sample 256 k).
void mix(std::span<const FrameRequest> requests, std::vector<float>& output);

}

}
