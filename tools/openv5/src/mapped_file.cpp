#include "openv5/mapped_file.hpp"

#include "openv5/util.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace openv5 {

#ifdef _WIN32

MappedFile::MappedFile(const std::filesystem::path& path) {
    file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file_ == INVALID_HANDLE_VALUE) throw InvalidDataError("Cannot read " + utf8(path) + ".");
    LARGE_INTEGER size;
    GetFileSizeEx(file_, &size);
    size_ = size.QuadPart;
    if (size_ == 0) return;
    mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
    data_ = mapping_ ? static_cast<const uint8_t*>(MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0)) : nullptr;
    if (!data_) {
        if (mapping_) CloseHandle(mapping_);
        CloseHandle(file_);
        throw InvalidDataError("Cannot map " + utf8(path) + ".");
    }
}

MappedFile::~MappedFile() {
    if (data_) UnmapViewOfFile(data_);
    if (mapping_) CloseHandle(mapping_);
    CloseHandle(file_);
}

#else

MappedFile::MappedFile(const std::filesystem::path& path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw InvalidDataError("Cannot read " + utf8(path) + ".");
    struct stat info;
    fstat(fd, &info);
    size_ = info.st_size;
    void* map = size_ > 0 ? mmap(nullptr, static_cast<size_t>(size_), PROT_READ, MAP_PRIVATE, fd, 0) : nullptr;
    close(fd);
    if (map == MAP_FAILED) throw InvalidDataError("Cannot map " + utf8(path) + ".");
    data_ = static_cast<const uint8_t*>(map);
}

MappedFile::~MappedFile() {
    if (data_) munmap(const_cast<uint8_t*>(data_), static_cast<size_t>(size_));
}

#endif

std::span<const uint8_t> MappedFile::bytes(int64_t offset, int64_t count) const {
    if (offset < 0 || count < 0 || offset > size_ || count > size_ - offset) throw InvalidDataError("Read past the end of the file.");
    return {data_ + offset, static_cast<size_t>(count)};
}

}
