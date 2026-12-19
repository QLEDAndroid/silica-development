#include "openv5/voicebank.hpp"

#include <algorithm>
#include <fstream>

#include "openv5/phonemizer.hpp"

namespace openv5 {

namespace fs = std::filesystem;

namespace {

fs::path find_ddi(const fs::path& path) {
    if (!fs::is_directory(path)) return path;
    std::vector<fs::path> found;
    for (const auto& entry : fs::directory_iterator(path))
        if (entry.path().extension() == ".ddi") found.push_back(entry.path());
    if (found.empty()) throw InvalidDataError(utf8(path) + " holds no .ddi.");
    if (found.size() > 1) throw InvalidDataError(utf8(path) + " holds several .ddi files; name one of them.");
    return found[0];
}

fs::path ddb_beside(fs::path ddi) {
    ddi.replace_extension(".ddb");
    if (!fs::exists(ddi)) throw InvalidDataError("No " + utf8(ddi.filename()) + " beside the .ddi.");
    return ddi;
}

// VOCALOID5 keeps banks in <install>/VoiceLib/<id>/ and the library in <install>/Explib/VQM.vdb.
std::optional<fs::path> find_vqm(const fs::path& ddi, const std::optional<fs::path>& given) {
    if (given) {
        if (!fs::exists(*given)) throw InvalidDataError("Cannot read " + utf8(*given) + ".");
        return given;
    }
    fs::path candidate = fs::absolute(ddi).parent_path().parent_path().parent_path() / "Explib" / "VQM.vdb";
    return fs::exists(candidate) ? std::optional(candidate) : std::nullopt;
}

}

Voicebank::Voicebank(const fs::path& path, const std::optional<fs::path>& vqm)
    : ddi_path(find_ddi(path)),
      ddi(ddi_path),
      ddb(ddb_beside(ddi_path)),
      vqm_path(find_vqm(ddi_path, vqm)),
      vqm(VqmLibrary::load(ddi, ddb, vqm_path)),
      language(phonemizer::language_of(ddi)) {}

// VOCALOID2-4 banks have a <name>.vvd beside the .ddi: text with its bytes XORed with 0x1A, holding "FORMAT" =
// "4.0.0.0" in a VOCALOID4 bank. The .ddi's own version is 3 for every VOCALOID3, 4 and 5 bank.
std::string Voicebank::generation() const {
    if (ddi.version < 3) return "VOCALOID2";
    fs::path vvd = ddi_path;
    vvd.replace_extension(".vvd");
    std::ifstream stream(vvd, std::ios::binary);
    std::string text{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    for (char& c : text) c = static_cast<char>(c ^ 0x1A);
    size_t key = text.find("\"FORMAT\"");
    size_t quote = key == std::string::npos ? key : text.find('"', key + 8);
    if (quote != std::string::npos && quote + 2 < text.size() && text[quote + 2] == '.' && (text[quote + 1] == '3' || text[quote + 1] == '4'))
        return std::string("VOCALOID") + text[quote + 1];
    return "VOCALOID3-5";
}

void EffectLibraries::add_folder(const fs::path& attack_release_lib) {
    if (!fs::is_directory(attack_release_lib)) return;
    std::vector<fs::path> folders;
    for (const auto& entry : fs::directory_iterator(attack_release_lib))
        if (fs::exists(entry.path() / "dvqm.dat")) folders.push_back(entry.path());
    std::sort(folders.begin(), folders.end());
    for (const auto& folder : folders) {
        std::string id = utf8(folder.filename());
        if (std::none_of(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.id == id; }))
            entries_.push_back({id, std::make_unique<DvqmLibrary>(folder / "dvqm.dat")});
    }
}

const DvqmEffect* EffectLibraries::find(const ScoreEffect& effect, bool attack) const {
    for (const auto& entry : entries_) {
        if (!effect.library.empty() && entry.id != effect.library) continue;
        const DvqmEffect* found = entry.library->find(attack, effect.levels);
        if (found && !found->hidden()) return found;
    }
    return nullptr;
}

}
