#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace openv5::english {

// G2PAManager_ENG.dll's reading of an English lyric: the first dictionary pronunciation that fits the lyric's
// hyphens, else one string from its conversion, which falls back on letter-to-sound and then "u:". The dictionary
// is english-dictionary.tsv in directory.
std::optional<std::vector<std::string>> syllables(std::string_view lyric, const std::string& directory);

// Whether the dictionary reads every word of the lyric, which is what makes a lyric English rather than another language.
bool known(std::string_view lyric, const std::string& directory);

}
