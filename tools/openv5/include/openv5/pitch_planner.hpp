#pragma once

#include <array>
#include <unordered_map>

namespace openv5 {

// DSE's note pitch and dynamics planner (FUN_1801c7a80). Writes control 0 (pitch, cents re A4) and control 1
// (dynamics 0..1) per frame. Template parameters are drawn through a disabled random source, i.e. their means.
class PitchPlanner {
public:
    static constexpr float Unset = -3.4028235e38f;
    // The host delays every event by 500 ms and the engine adds 0x4600 ms: notes reach the planner this many frames early.
    static constexpr int CommitDelay = 3173;

    struct Note {
        int start = 0, end = 0;
        float pitch = 0;
        float dynamics = 0;
        int velocity = 0;
        // The planner's own state.
        double t0 = 0, t_start = 0, t_end = 0, dur = 0, attack = 0, hold = 0, steady = 0, release = 0;
        double ofs_start = 0, ofs_hold = 0, ofs_end = 0, overshoot = 0;
    };

    // The planner style block (FUN_180122bc0 defaults, then the note's NRPN values as the engine maps them).
    struct Style {
        double bend_depth = 60, attack = 0.1, legato_attack = 0.04, hold = 0.14, min_hold = 0.05, release = 0.12;
        double onset_low = 150, onset_high = 50, isolation = 0.4;
        double transition_dip = 60, transition_exponent = 0.7, fall_depth = 60, end_drop = 50;
        double fall_time = 0.2, end_time = 0.5, fade = 0.15, accent = 0.25, decay = 0;
        bool rise = false, fall = false;

        // Bend depth/length, accent and decay as the host encodes them (VSM FUN_180057530). The defaults are a new
        // note's expression in the editor.
        static Style for_note(int bend_depth = 0, int bend_length = 0, bool rise = false, bool fall = false, int decay = 50, int accent = 50);
    };

    using Controls = std::array<float, 11>;

    explicit PitchPlanner(double frame_seconds) : dt_(frame_seconds) {}

    Controls& get(int frame);

    // Plans one note; notes must come in order. frame = engine frame at which the note is committed (see CommitDelay);
    // por = portamento controller 0..1 (0.5 neutral).
    void plan(int frame, const Note& input, const Style& style, double por = 0.5);

private:
    void connect(int frame, Note& cur, Note& prev, double pf, const Style& s, const Note& input);
    void body(Note& cur, Note* prev, const Note& input, const Style& s, bool isolated);
    void dynamics(Note& cur, Note* prev, const Style& s, bool isolated);

    double dt_;
    std::unordered_map<int, Controls> ctrl_;
    Note notes_[2];
    int toggle_ = 0;
    bool has_prev_ = false;
};

}
