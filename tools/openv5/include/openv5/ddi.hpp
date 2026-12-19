#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "openv5/util.hpp"

namespace openv5 {

constexpr float NoPitch = -3.4028235e38f;

struct Segment {
    int start, end, steady_start, steady_end;
};

struct Unit;

// One recording of a unit. Pointers to parts identify them; they stay valid for the life of the DdiFile.
struct Part {
    float pitch = 0;
    float pitch2 = 0;
    // +0x16c, 0.6 in every known bank: the level the dynamics cost compares against.
    float reference = 0;
    std::vector<int64_t> frames;
    int sample_count = 0;
    int64_t pcm_offset = 0;
    std::vector<Segment> segments;
    const Unit* unit = nullptr;

    bool has_pitch() const { return pitch > NoPitch; }
    int frame_count() const { return static_cast<int>(frames.size()); }
};

struct Unit {
    std::vector<std::string> key;
    // Ascending pitch.
    std::vector<Part> parts;
};

struct BankPhoneme {
    std::string name;
    bool unvoiced = false;
};

// The index of a DSE voicebank (VOCALOID2-5 .ddi). Grammar from DSE.dll's chunk readers.
class DdiFile {
public:
    explicit DdiFile(const std::filesystem::path& path);
    explicit DdiFile(std::vector<uint8_t> data);
    DdiFile(const DdiFile&) = delete;
    DdiFile& operator=(const DdiFile&) = delete;

    // 2 for VOCALOID2 banks, the root chunk's version field (3 so far) for VOCALOID3-5.
    int version = 2;
    std::vector<BankPhoneme> phonemes;
    StringMap<std::vector<std::string>> groups;
    StringMap<Unit> stationary;
    // Keyed by the unit's phonemes joined with spaces.
    StringMap<Unit> articulation;
    // Voice-quality samples in the bank ('vqm' > 'GROWL'); their part pitch is in Hz.
    StringMap<Unit> vqm;

    int phoneme_index(std::string_view name) const;
    bool has_phoneme(std::string_view name) const { return phoneme_index(name) >= 0; }
    bool in_group(std::string_view group, std::string_view phoneme) const;
    const Unit* find_stationary(std::string_view phoneme) const;
    const Unit* find_articulation(std::string_view left, std::string_view right) const;

private:
    struct Chunk;
    struct PartFields {
        float pitch, pitch2, reference;
    };

    void build(Chunk& root);
    void walk_articulation(Chunk& chunk, const std::vector<std::string>& key);
    static void add_unit(StringMap<Unit>& map, std::string name, Chunk& chunk, std::vector<std::string> key);

    Chunk read_chunk(bool is_root = false);
    void read_array(Chunk& chunk, bool is_root);
    bool read_hook(Chunk& chunk, bool is_root, PartFields& fields);
    Part read_part_post(std::string_view tag, const PartFields& fields);
    void read_phonetic_dictionary();
    void skip_envelope_body();
    void skip_vibrato_section();

    void need(size_t count) const;
    void skip(size_t count);
    uint32_t u32();
    int32_t i32();
    uint16_t u16();
    uint64_t u64();
    float f32();
    std::string tag();
    std::string lstr();
    std::string cstr(size_t length);

    std::vector<uint8_t> data_;
    size_t pos_ = 0;
};

}
