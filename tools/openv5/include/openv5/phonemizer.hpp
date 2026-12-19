#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "openv5/ddi.hpp"

namespace openv5::phonemizer {

// "-": the note holds the vowel of the note before it.
bool is_held(std::string_view lyric);
// "+": the note sings the next syllable of the word on the note before it.
bool is_continuation(std::string_view lyric);
bool is_rest(std::string_view lyric);
bool is_breath(std::string_view lyric);

// The language whose lyrics the bank's phoneme set sings: 0 Japanese, 1 English, 4 Mandarin, or none of them.
std::optional<int> language_of(const DdiFile& ddi);

// The phonemes of a lyric read in a language, without rests; empty when it cannot be read.
std::vector<std::string> reading(int language, std::string_view lyric, const std::string& native_directory);

// Space-separated text when every token is a phoneme of the bank.
std::optional<std::vector<std::string>> bank_phonemes(const DdiFile& ddi, std::string_view text);

// A lyric as the bank's phonemes: several words that are all the bank's phonemes are those phonemes, otherwise its
// reading in the bank's language when the bank has all of them, else the lyric itself when it is one of the bank's
// phonemes.
std::optional<std::vector<std::string>> read(const DdiFile& ddi, std::optional<int> language, std::string_view lyric,
                                             const std::string& native_directory);

}
