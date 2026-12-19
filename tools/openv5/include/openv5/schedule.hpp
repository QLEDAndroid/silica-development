#pragma once

#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "openv5/ddb.hpp"
#include "openv5/ddi.hpp"
#include "openv5/dvqm.hpp"
#include "openv5/pitch_planner.hpp"
#include "openv5/synthesizer.hpp"

namespace openv5 {

// A phoneme sounding over engine frames [start, end). An edited phoneme keeps its start. velocity is DSE's 0..1 note
// velocity (0.5 neutral) for a consonant, opening its 0..1 OPE (1 neutral) for a held vowel.
struct Phone {
    std::string phoneme;
    int start = 0, end = 0;
    bool edited = false;
    double velocity = 0.5;
    double opening = 1;
};

// A note as DSE schedules it: its phonemes, start frame, length in frames and the planner notes it is made of.
// opening (OPE, 1 neutral) and velocity (0.5 neutral) are FUN_1801b2260's v and p5.
struct ScheduledNote {
    std::vector<std::string> phonemes;
    int start = 0, length = 0;
    std::vector<PitchPlanner::Note> plan;
    double opening = 1;
    double velocity = 0.5;
    std::optional<DvqmNoteEffect> attack;
    std::optional<DvqmNoteEffect> release;
};

// Places database units on the frame grid as DSE does: half lengths (FUN_1801b2260), length allocation
// (FUN_18019d650), shared-consonant split (FUN_1801b3d30), unit selection cost (FUN_18019e730, FUN_1801ab350),
// articulation time warp (FUN_1801a0450), stationary runs (FUN_1801a7f30) and junction ramps (FUN_1801ca5d0).
namespace schedule {

constexpr std::string_view Silence = "Sil";

// From phoneme boundaries the caller fixed: the allocation runs per phoneme span instead of per note chain.
std::vector<FrameRequest> build(const DdiFile& ddi, const DdbFile& ddb, std::span<const Phone> phones, int frame_count,
                                const std::function<double(int)>& pitch_cents, const std::function<double(int)>& dynamics);

// DSE's own note scheduling (FUN_1801a2dd0): each note is planned, then scheduled after the previous one. Empty
// when a note has no phoneme that can be held.
std::optional<std::vector<FrameRequest>> build_notes(const DdiFile& ddi, const DdbFile& ddb, std::span<const ScheduledNote> notes,
                                                     int frame_count, PitchPlanner& planner, const std::function<double(int)>& pitch_cents);

// FUN_180172e30: nearest recorded pitch, variants below the target preferred by 15 %.
const Part* choose_part(std::span<const Part* const> parts, double target);

}

}
