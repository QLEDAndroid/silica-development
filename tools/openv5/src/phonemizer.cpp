#include "openv5/phonemizer.hpp"

#include <algorithm>

#include "openv5/g2p.hpp"
#include "openv5/schedule.hpp"

namespace openv5::phonemizer {

namespace {

bool equals_ignore_case(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++) {
        unsigned char x = a[i], y = b[i];
        if (x < 0x80 ? std::tolower(x) != std::tolower(y) : x != y) return false;
    }
    return true;
}

size_t kana_prefix(std::string_view s) {
    size_t i = 0;
    while (i + 2 < s.size() && static_cast<unsigned char>(s[i]) == 0xE3) {
        unsigned char b1 = s[i + 1];
        bool in_range = (b1 >= 0x81 && b1 <= 0x83) && (static_cast<unsigned char>(s[i + 2]) & 0xC0) == 0x80;
        if (!in_range) break;
        i += 3;
    }
    return i;
}

size_t pitch_suffix_start(std::string_view word) {
    for (size_t start = 0; start < word.size(); start++) {
        size_t s = start;
        if (word[s] == '_') s++;
        if (s >= word.size() || word[s] < 'A' || word[s] > 'G') continue;
        s++;
        if (s < word.size() && (word[s] == '#' || word[s] == 'b')) s++;
        if (s + 1 == word.size() && word[s] >= '0' && word[s] <= '9') return start;
    }
    return std::string_view::npos;
}

// The last word of a lyric without what UTAU-style lyrics append to it: romaji after kana, a pitch suffix, arrows.
std::optional<std::string> clean_lyric(int language, std::string_view lyric) {
    auto parts = split(lyric, ' ', false);
    if (parts.empty()) return std::nullopt;
    std::string word(parts.back());
    size_t kana = language == 0 ? kana_prefix(word) : 0;
    if (kana > 0) {
        word.resize(kana);
    } else {
        size_t start = pitch_suffix_start(word);
        if (start != std::string_view::npos) word.resize(start);
        while (word.ends_with("\xE2\x86\x91") || word.ends_with("\xE2\x86\x93")) word.resize(word.size() - 3);
    }
    if (word.empty() || is_rest(word) || is_breath(word)) return std::nullopt;
    return word;
}

}

bool is_held(std::string_view lyric) { return trim(lyric) == "-" || trim(lyric) == "ー"; }

bool is_continuation(std::string_view lyric) { return trim(lyric) == "+" || trim(lyric) == "＋"; }

bool is_rest(std::string_view lyric) {
    for (std::string_view rest : {"r", "rest", "sil", "pau", "sp", "ap", "cl", "っ", "ッ"})
        if (equals_ignore_case(trim(lyric), rest)) return true;
    return false;
}

bool is_breath(std::string_view lyric) { return equals_ignore_case(trim(lyric), "br") || trim(lyric) == "息"; }

// Japanese is told by its syllabic nasal, u and flap, English by its ae, open o and schwa, Mandarin by its apical vowels.
std::optional<int> language_of(const DdiFile& ddi) {
    auto has = [&](std::initializer_list<std::string_view> symbols) {
        return std::all_of(symbols.begin(), symbols.end(), [&](std::string_view s) { return ddi.has_phoneme(s); });
    };
    if (has({"N\\", "M", "4"})) return 0;
    if (has({"{", "Q", "@"})) return 1;
    if (has({"i\\", "i`"})) return 4;
    return std::nullopt;
}

std::vector<std::string> reading(int language, std::string_view lyric, const std::string& native_directory) {
    auto cleaned = clean_lyric(language, lyric);
    if (!cleaned) return {};
    std::optional<std::vector<std::string>> syllables;
    try {
        syllables = g2p::syllables(*cleaned, language, native_directory);
    } catch (const InvalidDataError&) {
    }
    if (!syllables) return {};
    std::vector<std::string> tokens;
    for (const auto& syllable : *syllables)
        for (auto token : split(syllable, ' ', false))
            if (token != "-" && token != schedule::Silence) tokens.emplace_back(token);
    return tokens;
}

std::optional<std::vector<std::string>> bank_phonemes(const DdiFile& ddi, std::string_view text) {
    auto tokens = split(text, ' ', false);
    if (tokens.empty()) return std::nullopt;
    for (auto token : tokens)
        if (token == schedule::Silence || !ddi.has_phoneme(token)) return std::nullopt;
    return std::vector<std::string>(tokens.begin(), tokens.end());
}

std::optional<std::vector<std::string>> read(const DdiFile& ddi, std::optional<int> language, std::string_view lyric,
                                             const std::string& native_directory) {
    if (lyric.find(' ') != std::string_view::npos)
        if (auto typed = bank_phonemes(ddi, lyric)) return typed;
    if (language) {
        auto tokens = reading(*language, lyric, native_directory);
        if (!tokens.empty() && std::all_of(tokens.begin(), tokens.end(), [&](const std::string& t) { return ddi.has_phoneme(t); })) return tokens;
    }
    return bank_phonemes(ddi, lyric);
}

}
