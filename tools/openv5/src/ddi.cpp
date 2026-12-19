#include "openv5/ddi.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <optional>

namespace openv5 {

namespace {

constexpr std::string_view ArrayTags[] = {
    "DBSe", "DBS ", "ARR ", "ARR2", "ARR3", "ARR4", "TDB ", "TMM ", "TMF ", "DBV ",
    "STA ", "STAu", "STAp", "ART ", "ARTu", "ARTp",
    "NAT ", "NATu", "NATp", "NRL ", "NRLu", "NRLp", "NTN ", "NTNu", "NTNp",
    "VIB ", "VIBu", "VIBp", "VQM ", "VQMu", "VQMp", "VQMs",
};
constexpr std::string_view PartTags[] = {"STAp", "ARTp", "NATp", "NRLp", "NTNp", "VIBp", "VQMp"};
constexpr std::string_view RootTags[] = {"DBSe", "DBS ", "ARR ", "ARR2", "ARR3", "ARR4"};

template <size_t N>
bool contains(const std::string_view (&tags)[N], std::string_view tag) {
    return std::find(std::begin(tags), std::end(tags), tag) != std::end(tags);
}

std::string hex(size_t value) {
    char text[32];
    std::snprintf(text, sizeof text, "0x%zx", value);
    return text;
}

std::vector<uint8_t> read_bytes(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw InvalidDataError("Cannot read " + utf8(path) + ".");
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

}

struct DdiFile::Chunk {
    std::string tag;
    std::string name;
    std::optional<Part> part;
    std::vector<Chunk> children;
};

DdiFile::DdiFile(const std::filesystem::path& path) : DdiFile(read_bytes(path)) {}

DdiFile::DdiFile(std::vector<uint8_t> data) : data_(std::move(data)) {
    Chunk root = read_chunk(true);
    if (pos_ != data_.size()) throw InvalidDataError("DDI parse stopped at " + hex(pos_) + " of " + hex(data_.size()) + ".");
    build(root);
    data_ = {};
}

int DdiFile::phoneme_index(std::string_view name) const {
    for (size_t i = 0; i < phonemes.size(); i++)
        if (phonemes[i].name == name) return static_cast<int>(i);
    return -1;
}

bool DdiFile::in_group(std::string_view group, std::string_view phoneme) const {
    auto found = groups.find(group);
    return found != groups.end() && std::find(found->second.begin(), found->second.end(), phoneme) != found->second.end();
}

const Unit* DdiFile::find_stationary(std::string_view phoneme) const {
    auto found = stationary.find(phoneme);
    return found == stationary.end() ? nullptr : &found->second;
}

const Unit* DdiFile::find_articulation(std::string_view left, std::string_view right) const {
    std::string key;
    key.reserve(left.size() + right.size() + 1);
    key.append(left).append(" ").append(right);
    auto found = articulation.find(key);
    return found == articulation.end() ? nullptr : &found->second;
}

void DdiFile::add_unit(StringMap<Unit>& map, std::string name, Chunk& chunk, std::vector<std::string> key) {
    Unit& unit = map[std::move(name)];
    unit.key = std::move(key);
    unit.parts.clear();
    for (auto& child : chunk.children)
        if (child.part) unit.parts.push_back(std::move(*child.part));
    std::stable_sort(unit.parts.begin(), unit.parts.end(), [](const Part& a, const Part& b) { return a.pitch < b.pitch; });
    for (auto& part : unit.parts) part.unit = &unit;
}

void DdiFile::build(Chunk& root) {
    auto voice = std::find_if(root.children.begin(), root.children.end(), [](const Chunk& c) { return c.tag == "DBV "; });
    if (voice == root.children.end()) throw InvalidDataError("DDI has no DBV voice chunk.");
    for (auto& group : voice->children) {
        if (group.name == "stationary") {
            for (auto& sta : group.children)
                for (auto& unit : sta.children) add_unit(stationary, unit.name, unit, {unit.name});
        } else if (group.name == "articulation") {
            for (auto& art : group.children) walk_articulation(art, {art.name});
        } else if (group.tag == "VQM ") {
            for (auto& unit : group.children)
                if (unit.tag == "VQMu") add_unit(vqm, unit.name, unit, {unit.name});
        }
    }
}

void DdiFile::walk_articulation(Chunk& chunk, const std::vector<std::string>& key) {
    for (auto& child : chunk.children) {
        auto child_key = key;
        child_key.push_back(child.name);
        if (child.tag == "ART ") {
            walk_articulation(child, child_key);
        } else if (child.tag == "ARTu") {
            std::string joined;
            for (size_t i = 0; i < child_key.size(); i++) joined += (i ? " " : "") + child_key[i];
            add_unit(articulation, std::move(joined), child, std::move(child_key));
        }
    }
}

DdiFile::Chunk DdiFile::read_chunk(bool is_root) {
    u64();
    Chunk chunk;
    chunk.tag = tag();
    if (is_root && !contains(RootTags, chunk.tag)) throw InvalidDataError("Not a VOCALOID .ddi.");
    u32();
    if (chunk.tag == "EMPT" || chunk.tag == "ENV " || chunk.tag == "VIs ") {
        if (chunk.tag == "ENV ") skip_envelope_body();
        else if (chunk.tag == "VIs ") skip_vibrato_section();
        chunk.name = lstr();
    } else if (contains(ArrayTags, chunk.tag)) {
        read_array(chunk, is_root);
    } else {
        throw InvalidDataError("Unknown DDI chunk '" + chunk.tag + "' at " + hex(pos_ - 16) + ".");
    }
    return chunk;
}

void DdiFile::read_array(Chunk& chunk, bool is_root) {
    uint32_t named = u32();
    uint32_t stubs = u32();
    PartFields fields{};
    bool is_part = read_hook(chunk, is_root, fields);
    uint32_t count = u32();
    for (uint32_t i = 0; i < count; i++) {
        if (named == 0 && stubs != 0) {
            u64();
            Chunk stub;
            stub.tag = tag();
            u32();
            stub.name = lstr();
            chunk.children.push_back(std::move(stub));
        } else {
            chunk.children.push_back(read_chunk());
        }
    }
    if (is_part) chunk.part = read_part_post(chunk.tag, fields);
    if (!is_root) chunk.name = lstr();
}

bool DdiFile::read_hook(Chunk& chunk, bool is_root, PartFields& fields) {
    const std::string& tag = chunk.tag;
    if (is_root && contains(RootTags, tag)) {
        version = tag == "DBSe" || tag == "DBS " ? static_cast<int>(u32()) : 2;
        read_phonetic_dictionary();
        if (tag == "DBSe" || tag == "ARR2" || tag == "ARR3" || tag == "ARR4") skip(0x104);
    } else if (tag == "TMM ") {
        u32();
    } else if (tag == "TMF ") {
        throw InvalidDataError("VOCALOID2 timbre frames are not supported.");
    } else if (tag == "STAu") {
        skip(12);
    } else if (tag == "ARTu") {
        u32();
        skip(4);
        if (i32() != 0) throw InvalidDataError("Aliased articulation units are not supported.");
        skip(8);
    } else if (tag == "NATu" || tag == "NRLu" || tag == "NTNu" || tag == "VIBu" || tag == "VQMu" || tag == "ART ") {
        u32();
    } else if (contains(PartTags, tag)) {
        skip(8 + 2);
        fields.pitch = f32();
        fields.pitch2 = f32();
        skip(4);
        fields.reference = f32();
        skip(4);
        if (tag == "STAp") {
            skip(4);
        } else if (tag == "NTNp") {
            skip(12);
        } else if (tag == "VIBp") {
            uint32_t flags = u32();
            for (uint32_t bit : {1u, 2u, 4u, 8u})
                if (flags & bit) skip(4);
            read_chunk();
        }
        return true;
    }
    return false;
}

Part DdiFile::read_part_post(std::string_view tag, const PartFields& fields) {
    bool v2_articulation = tag == "ARTp" && version < 3;
    int boundary = 0;
    if (v2_articulation) boundary = static_cast<int>(u32());
    else if (tag != "ARTp") u32();
    Part part;
    part.pitch = fields.pitch;
    part.pitch2 = fields.pitch2;
    part.reference = fields.reference;
    uint32_t frame_count = u32();
    need(8ull * frame_count);
    part.frames.resize(frame_count);
    for (auto& frame : part.frames) frame = static_cast<int64_t>(u64());
    u32();
    u16();
    part.sample_count = static_cast<int>(u32());
    if (v2_articulation) {
        // CDBVArticulationTargetPhUPart::PostRead @ 0005495a, version < 3: one phoneme boundary and the inclusive
        // steady ends of both halves; the pointer is 0x800 bytes into the SND data, like STAp's.
        part.pcm_offset = static_cast<int64_t>(u64()) - 0x800;
        int steady_start0 = static_cast<int>(u32()), steady_end0 = static_cast<int>(u32());
        int steady_end1 = static_cast<int>(u32()), steady_start1 = static_cast<int>(u32());
        part.segments = {{0, boundary, steady_start0, steady_end0 + 1},
                         {boundary, static_cast<int>(frame_count), steady_start1, steady_end1 + 1}};
    } else if (tag == "ARTp") {
        part.pcm_offset = static_cast<int64_t>(u64());
        u64();
        uint32_t count = u32();
        need(16ull * count);
        part.segments.resize(count);
        for (auto& segment : part.segments) {
            segment.start = static_cast<int>(u32());
            segment.end = static_cast<int>(u32());
            segment.steady_start = static_cast<int>(u32());
            segment.steady_end = static_cast<int>(u32());
        }
    } else {
        int64_t snd = static_cast<int64_t>(u64());
        skip(16);
        part.pcm_offset = tag == "VQMp" ? snd + 18 : snd - 0x800;
    }
    return part;
}

void DdiFile::read_phonetic_dictionary() {
    size_t start = pos_;
    if (tag() != "PHDC") throw InvalidDataError("DDI has no PHDC phoneme dictionary.");
    size_t size = u32();
    uint32_t flags = u32();
    uint32_t count = u32();
    need(0x1full * count);
    phonemes.resize(count);
    for (auto& phoneme : phonemes) {
        phoneme.name = cstr(0x12);
        skip(4);
        uint32_t a = u32();
        if (a != 0 || u32() != 0) throw InvalidDataError("PHDC phoneme models are not supported.");
        need(1);
        phoneme.unvoiced = data_[pos_++] != 0;
    }
    if (flags & 3) throw InvalidDataError("PHDC extensions are not supported.");
    if (flags & 4) {
        size_t group_start = pos_;
        if (tag() != "PHG2") throw InvalidDataError("PHDC without PHG2 groups.");
        size_t group_size = u32();
        uint32_t group_count = u32();
        for (uint32_t g = 0; g < group_count; g++) {
            std::string name = lstr();
            uint32_t member_count = u32();
            need(8ull * member_count);
            std::vector<std::string> members(member_count);
            for (auto& member : members) {
                i32();
                member = lstr();
            }
            if (u32() & 1) throw InvalidDataError("PHG2 group envelopes are not supported.");
            groups[name] = std::move(members);
        }
        pos_ = group_start + group_size;
    }
    pos_ = start + size;
    need(0);
}

void DdiFile::skip_envelope_body() {
    u32();
    uint32_t bytes = u32();
    skip(12ull + bytes);
}

void DdiFile::skip_vibrato_section() {
    uint32_t flags = u32();
    constexpr int sizes[] = {4, 1, 8, 8, 4, 4, 4, 4, 4, 4, 4, 4, 4};
    for (int bit = 0; bit < 13; bit++)
        if (flags & (1u << bit)) skip(sizes[bit]);
    if (flags & 0x2000) read_chunk();
}

void DdiFile::need(size_t count) const {
    if (pos_ > data_.size() || count > data_.size() - pos_) throw InvalidDataError("DDI ends inside a chunk at " + hex(pos_) + ".");
}

void DdiFile::skip(size_t count) {
    need(count);
    pos_ += count;
}

uint32_t DdiFile::u32() {
    need(4);
    uint32_t v;
    std::memcpy(&v, &data_[pos_], 4);
    pos_ += 4;
    return v;
}

int32_t DdiFile::i32() { return static_cast<int32_t>(u32()); }

uint16_t DdiFile::u16() {
    need(2);
    uint16_t v;
    std::memcpy(&v, &data_[pos_], 2);
    pos_ += 2;
    return v;
}

uint64_t DdiFile::u64() {
    need(8);
    uint64_t v;
    std::memcpy(&v, &data_[pos_], 8);
    pos_ += 8;
    return v;
}

float DdiFile::f32() {
    need(4);
    float v;
    std::memcpy(&v, &data_[pos_], 4);
    pos_ += 4;
    return v;
}

std::string DdiFile::tag() {
    need(4);
    std::string v(reinterpret_cast<const char*>(&data_[pos_]), 4);
    pos_ += 4;
    return v;
}

std::string DdiFile::lstr() {
    size_t n = u32();
    need(n);
    std::string v(reinterpret_cast<const char*>(data_.data() + pos_), n);
    pos_ += n;
    return v;
}

std::string DdiFile::cstr(size_t length) {
    need(length);
    const char* start = reinterpret_cast<const char*>(data_.data() + pos_);
    std::string v(start, strnlen(start, length));
    pos_ += length;
    return v;
}

}
