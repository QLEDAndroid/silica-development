#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "openv5/util.hpp"

namespace openv5::g2p {

std::vector<std::string> assign(std::string_view lyric, std::optional<std::string_view> hint, int language,
                                const std::vector<bool>& extend, const std::string& native_directory);

std::optional<std::vector<std::string>> syllables(std::string_view lyric, int language, const std::string& native_directory);

// Japanese read more loosely than VOCALOID reads it; see japanese_syllables in g2p.cpp.
std::optional<std::string> loose_japanese(std::string_view lyric);

bool recognizes(std::string_view lyric, int language, const std::string& native_directory);

}
