#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>

namespace openv5 {

// A file mapped read-only; voicebank .ddb files run to several gigabytes.
class MappedFile {
public:
    explicit MappedFile(const std::filesystem::path& path);
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    int64_t size() const { return size_; }
    std::span<const uint8_t> bytes(int64_t offset, int64_t count) const;

private:
    const uint8_t* data_ = nullptr;
    int64_t size_ = 0;
#ifdef _WIN32
    void* file_ = nullptr;
    void* mapping_ = nullptr;
#endif
};

}
