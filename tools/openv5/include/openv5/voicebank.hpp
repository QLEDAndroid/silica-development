#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "openv5/ddb.hpp"
#include "openv5/ddi.hpp"
#include "openv5/dvqm.hpp"
#include "openv5/score.hpp"
#include "openv5/vqm.hpp"

namespace openv5 {

// A VOCALOID2-5 voicebank: <name>.ddi with <name>.ddb beside it, and the voice-quality library (Explib/VQM.vdb)
// that breathiness, air and the exciter are made from.
class Voicebank {
public:
    // path is the .ddi or the folder holding it. Without vqm, the VQM.vdb of the VOCALOID install around the bank is
    // used when there is one.
    explicit Voicebank(const std::filesystem::path& path, const std::optional<std::filesystem::path>& vqm = std::nullopt);

    const std::filesystem::path ddi_path;
    const DdiFile ddi;
    const DdbFile ddb;
    const std::optional<std::filesystem::path> vqm_path;
    const VqmLibrary vqm;
    // 0 Japanese, 1 English, 4 Mandarin; none when lyrics can only be given as the bank's phonemes.
    const std::optional<int> language;

    // "VOCALOID2", "VOCALOID3", "VOCALOID4" or, for a bank without a .vvd that tells, "VOCALOID3-5".
    std::string generation() const;
};

// The attack and release libraries of AttackReleaseLib folders (<id>/dvqm.dat).
class EffectLibraries {
public:
    struct Entry {
        std::string id;
        std::unique_ptr<DvqmLibrary> library;
    };

    void add_folder(const std::filesystem::path& attack_release_lib);
    const std::vector<Entry>& entries() const { return entries_; }
    const DvqmEffect* find(const ScoreEffect& effect, bool attack) const;

private:
    std::vector<Entry> entries_;
};

}
