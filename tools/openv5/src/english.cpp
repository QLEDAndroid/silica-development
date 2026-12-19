#include "openv5/english.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>

#include "openv5/util.hpp"

namespace openv5::english {

namespace {

// G2PAManager_ENG.dll's letter-to-sound rules. Letters gives, for each letter of the spelling, the index of the
// phoneme it becomes (for a rewrite, of the letter).
struct Rule {
    std::string_view spelling, phonemes;
    std::vector<int> letters;
};

const Rule PrefixRewrites[] = {
    {"HOUR", "OUR", {0, 0, 1, 2}}, {"HEIR", "AIR", {0, 0, 1, 2}}, {"GN", "N", {0, 0}}, {"KN", "N", {0, 0}},
    {"WR", "R", {0, 0}}, {"MN", "N", {0, 0}}, {"PT", "T", {0, 0}}, {"PS", "S", {0, 0}},
    {"RH", "R", {0, 0}}, {"PH", "F", {0, 0}}, {"BH", "B", {0, 0}}, {"PN", "N", {0, 0}},
    {"PF", "F", {0, 0}}, {"KJ", "J", {0, 0}}, {"WHOLE", "HOLE", {0, 0, 1, 2, 3}}, {"CE", "SE", {0, 1}},
    {"CI", "SI", {0, 1}}, {"CY", "SY", {0, 1}}, {"QU", "KW", {0, 1}},
};

const Rule SuffixRewrites[] = {
    {"MB", "M", {0, 0}}, {"MN", "M", {0, 0}}, {"GN", "N", {0, 0}}, {"CE", "SE", {0, 1}},
    {"CI", "SI", {0, 1}}, {"CY", "SY", {0, 1}},
};

const Rule WholeRules[] = {
    {"OCKE", "Q k e", {0, 1, 1, 2}}, {"SION", "Z V n", {0, 0, 1, 2}}, {"SURE", "Z @r", {0, 0, 1, 1}}, {"AIR", "e@", {0, 0, 0}},
    {"DGE", "dZ", {0, 0, 0}}, {"EEK", "i: k", {0, 0, 1}}, {"ING", "I N", {0, 1, 1}}, {"OLD", "@U l d", {0, 1, 2}},
    {"ORE", "O@", {0, 0, 0}}, {"TCH", "tS", {0, 0, 0}}, {"WAR", "w O@", {0, 1, 1}}, {"AR", "Q@", {0, 0}},
    {"AU", "O:", {0, 0}}, {"AW", "O:", {0, 0}}, {"AY", "eI", {0, 0}}, {"CE", "s", {0, 0}},
    {"CH", "tS", {0, 0}}, {"CI", "S", {0, 0}}, {"CK", "k", {0, 0}}, {"CY", "s i:", {0, 1}},
    {"EE", "i:", {0, 0}}, {"ER", "@r", {0, 0}}, {"GE", "dZ", {0, 0}}, {"OE", "@U", {0, 0}},
    {"OI", "OI", {0, 0}}, {"OO", "U", {0, 0}}, {"OR", "O@", {0, 0}}, {"OU", "aU", {0, 0}},
    {"OW", "aU", {0, 0}}, {"OY", "OI", {0, 0}}, {"SH", "S", {0, 0}}, {"SK", "s k", {0, 1}},
    {"TE", "t", {0, 0}}, {"TH", "T", {0, 0}}, {"UE", "u:", {0, 0}}, {"VE", "v", {0, 0}},
    {"WA", "w Q", {0, 1}}, {"A", "{", {0}}, {"E", "e", {0}}, {"F", "f", {0}},
    {"H", "h", {0}}, {"I", "I", {0}}, {"J", "dZ", {0}}, {"M", "m", {0}},
    {"N", "n", {0}}, {"O", "@U", {0}}, {"R", "r", {0}}, {"S", "s", {0}},
    {"T", "th", {0}}, {"U", "V", {0}}, {"U", "u:", {0}}, {"V", "v", {0}},
    {"V", "v", {0}}, {"W", "w", {0}}, {"X", "ks", {0}}, {"Y", "i:", {0}},
    {"Z", "z", {0}}, {"Q", "k", {0}},
};

const Rule PrefixRules[] = {
    {"QUAR", "kh w O@", {0, 1, 2, 2}}, {"OCKE", "Q k e", {0, 1, 1, 2}}, {"SION", "Z V n", {0, 0, 1, 2}}, {"SURE", "Z @r", {0, 0, 1, 1}},
    {"QUA", "kh w Q", {0, 1, 2}}, {"AIR", "e@", {0, 0, 0}}, {"DGE", "dZ", {0, 0, 0}}, {"EEK", "i: k", {0, 0, 1}},
    {"ING", "I N", {0, 1, 1}}, {"OLD", "@U l d", {0, 1, 2}}, {"ORE", "O@", {0, 0, 0}}, {"TCH", "tS", {0, 0, 0}},
    {"WAR", "w O@", {0, 1, 1}}, {"QU", "kh w", {0, 1}}, {"DE", "dh I", {0, 1}}, {"IN", "I n", {0, 1}},
    {"AR", "Q@", {0, 0}}, {"AU", "O:", {0, 0}}, {"AW", "O:", {0, 0}}, {"AY", "eI", {0, 0}},
    {"CE", "s", {0, 0}}, {"CH", "tS", {0, 0}}, {"CI", "S", {0, 0}}, {"CK", "k", {0, 0}},
    {"CY", "s i:", {0, 1}}, {"EE", "i:", {0, 0}}, {"ER", "@r", {0, 0}}, {"GE", "dZ", {0, 0}},
    {"OE", "@U", {0, 0}}, {"OI", "OI", {0, 0}}, {"OO", "U", {0, 0}}, {"OR", "O@", {0, 0}},
    {"OU", "aU", {0, 0}}, {"OW", "aU", {0, 0}}, {"OY", "OI", {0, 0}}, {"SH", "S", {0, 0}},
    {"SK", "s k", {0, 1}}, {"TE", "t", {0, 0}}, {"TH", "T", {0, 0}}, {"UE", "u:", {0, 0}},
    {"VE", "v", {0, 0}}, {"WA", "w Q", {0, 1}}, {"B", "bh", {0}}, {"C", "kh", {0}},
    {"D", "dh", {0}}, {"G", "gh", {0}}, {"K", "kh", {0}}, {"L", "l0", {0}},
    {"P", "ph", {0}}, {"Y", "j", {0}}, {"A", "{", {0}}, {"E", "e", {0}},
    {"F", "f", {0}}, {"H", "h", {0}}, {"I", "I", {0}}, {"J", "dZ", {0}},
    {"M", "m", {0}}, {"N", "n", {0}}, {"O", "@U", {0}}, {"R", "r", {0}},
    {"S", "s", {0}}, {"T", "th", {0}}, {"U", "V", {0}}, {"U", "u:", {0}},
    {"V", "v", {0}}, {"V", "v", {0}}, {"W", "w", {0}}, {"X", "ks", {0}},
    {"Y", "i:", {0}}, {"Z", "z", {0}}, {"Q", "k", {0}},
};

const std::pair<std::string_view, std::string_view> Allophones[] = {
    {"p", "ph"}, {"t", "th"}, {"k", "kh"}, {"b", "bh"}, {"d", "dh"}, {"g", "gh"}, {"l", "l0"}, {"ks", "khs"},
};

const std::pair<std::string_view, std::string_view> Splits[] = {{"ks", "k s"}, {"khs", "kh s"}};

StringSet set_of(std::string_view text) {
    StringSet result;
    for (std::string_view item : split(text, ' ', false)) result.emplace(item);
    return result;
}

const StringSet RuleVowels = set_of("I e { Q V U i: u: O: @r eI aI OI @U aU I@ e@ U@ O@ Q@");
const StringSet SyllableVowels = set_of("@ V e I i: { O: Q U u: @r eI aI OI @U aU I@ e@ U@ O@ Q@ Asp");

struct Entry {
    std::string spelling, pronunciation;
};

std::string key(std::string_view word) {
    std::string result;
    for (char c : word) {
        if (c != '-') result += c >= 'a' && c <= 'z' ? char(c - 32) : c;
    }
    return result;
}

std::string join(const std::vector<std::string>& items) {
    std::string result;
    for (const std::string& item : items) result += (result.empty() ? "" : " ") + item;
    return result;
}

class Dictionary {
public:
    static const Dictionary& load(const std::string& directory) {
        static std::mutex lock;
        static std::map<std::string, std::unique_ptr<Dictionary>> loaded;
        std::string path = utf8(std::filesystem::absolute(utf8_path(directory) / "english-dictionary.tsv").lexically_normal());
        std::lock_guard guard(lock);
        auto& dictionary = loaded[path];
        if (!dictionary) dictionary.reset(new Dictionary(path));
        return *dictionary;
    }

    const std::vector<Entry>* find(std::string_view word) const {
        auto it = entries_.find(key(word));
        return it == entries_.end() ? nullptr : &it->second;
    }

private:
    explicit Dictionary(const std::string& path) {
        std::string text = read_text(utf8_path(path));
        for (std::string_view line : split(text, '\n', false)) {
            size_t tab = line.find('\t');
            if (tab == std::string_view::npos) continue;
            std::string spelling(line.substr(0, tab));
            entries_[key(spelling)].push_back({spelling, std::string(trim(line.substr(tab + 1)))});
        }
        if (entries_.empty()) throw InvalidDataError(path + " holds no English dictionary.");
    }

    StringMap<std::vector<Entry>> entries_;
};

// The dll's letter-to-sound result for a word, spelled with hyphens between its syllables.
std::optional<Entry> letter_to_sound(std::string_view word) {
    if (!std::all_of(word.begin(), word.end(), [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '-'; })) return std::nullopt;
    std::string plain;
    for (char c : word) {
        if (c != '-') plain += c;
    }
    if (plain.empty()) return std::nullopt;
    std::string letters = key(plain), rewritten = letters;
    std::vector<int> position(letters.size());
    std::iota(position.begin(), position.end(), 0);
    for (const Rule& rule : PrefixRewrites) {
        if (!rewritten.starts_with(rule.spelling)) continue;
        rewritten.replace(0, rule.spelling.size(), rule.phonemes);
        for (size_t i = 0; i < letters.size(); i++) position[i] = i < rule.spelling.size() ? rule.letters[i] : position[i - 1] + 1;
        break;
    }
    for (const Rule& rule : SuffixRewrites) {
        if (!rewritten.ends_with(rule.spelling)) continue;
        size_t length = rule.spelling.size(), start = 0;
        rewritten.replace(rewritten.size() - length, length, rule.phonemes);
        for (size_t i = 0; i < letters.size(); i++) {
            if (i < letters.size() - length) start = i + 1;
            else position[i] = rule.letters[i - start] + position[start];
        }
        break;
    }

    std::vector<int> token(rewritten.size(), -1);
    std::string phonemes;
    for (size_t consumed = 0; consumed < rewritten.size();) {
        std::string_view rest = std::string_view(rewritten).substr(consumed);
        const Rule* rule = std::find_if(std::begin(WholeRules), std::end(WholeRules), [&](const Rule& r) { return r.spelling == rest; });
        if (rule == std::end(WholeRules)) rule = std::find_if(std::begin(PrefixRules), std::end(PrefixRules), [&](const Rule& r) { return rest.starts_with(r.spelling); });
        if (rule == std::end(PrefixRules)) break;
        phonemes += ' ';
        phonemes += rule->phonemes;
        int step = 0;
        for (size_t j = consumed; j < token.size(); j++) {
            if (j < consumed + rule->spelling.size()) step = rule->letters[j - consumed] + 1;
            token[j] += step;
        }
        consumed += rule->spelling.size();
    }
    std::vector<std::string> tokens;
    for (std::string_view t : split(phonemes, ' ', false)) tokens.emplace_back(t);
    if (token.size() != size_t(position.back()) + 1) return std::nullopt;
    for (int& p : position) p = token[p];

    size_t n = tokens.size();
    std::vector<bool> vowel(n), ends(n);
    for (size_t k = 0; k < n; k++) vowel[k] = RuleVowels.contains(tokens[k]);
    for (size_t k = 0; k < n; k++) {
        if (vowel[k]) ends[k] = k + 1 < n && (vowel[k + 1] || (k + 2 < n && vowel[k + 2]));
        else ends[k] = k != 0 && vowel[k - 1] && k + 1 < n && !vowel[k + 1] && std::find(vowel.begin() + k + 2, vowel.end(), true) != vowel.end();
    }
    for (size_t k = 0, start = 0; k < n; k++) {
        if (!ends[k] && k + 1 != n) continue;
        for (size_t i = start; i <= k; i++) {
            for (auto [plain_form, aspirated] : Allophones) {
                if (tokens[i] == aspirated) {
                    tokens[i] = plain_form;
                    break;
                }
            }
        }
        for (auto [plain_form, aspirated] : Allophones) {
            if (tokens[start] == plain_form) {
                tokens[start] = aspirated;
                break;
            }
        }
        start = k + 1;
    }
    for (std::string& t : tokens) {
        for (auto [from, to] : Splits) {
            if (t == from) {
                t = to;
                break;
            }
        }
    }

    std::vector<std::string> parts;
    long end = long(plain.size()) - 1;
    for (long i = long(n) - 1; i >= 0; i--) {
        if (!ends[i] || end < 0) continue;
        for (long j = end; j >= 0; j--) {
            if (position[j] == i) {
                parts.insert(parts.begin(), plain.substr(j + 1, end - j));
                end = j;
                break;
            }
        }
    }
    if (end >= 0) parts.insert(parts.begin(), plain.substr(0, end + 1));
    Entry result;
    std::vector<std::string> sung;
    for (size_t p = 0, c = 0; p < parts.size(); p++, c++) {
        result.spelling += (p ? "-" : "") + parts[p];
        for (; c < n; c++) {
            sung.push_back(tokens[c]);
            if (ends[c]) break;
        }
    }
    result.pronunciation = join(sung);
    return result;
}

// Spreads a pronunciation over the lyric's syllables ("-" for an empty hyphen part), as the dll does.
std::optional<std::vector<std::string>> distribute(const std::vector<std::string>& slots, std::string_view pronunciation) {
    std::vector<std::string_view> tokens = split(pronunciation, ' ', true);
    size_t n = tokens.size();
    std::vector<bool> vowel(n);
    for (size_t t = 0; t < n; t++) vowel[t] = SyllableVowels.contains(tokens[t]);
    std::vector<std::string> result(slots.size());
    size_t t = 0;
    for (size_t s = 0; s < slots.size(); s++) {
        if (slots[s] == "-") {
            result[s] = "-";
            for (; s + 1 == slots.size() && t < n; t++) {
                if (vowel[t]) return std::nullopt;
                result[s] += ' ';
                result[s] += tokens[t];
            }
            continue;
        }
        if (t >= n) return std::nullopt;
        for (bool end = false; !end && t < n; t++) {
            if (!result[s].empty()) result[s] += ' ';
            result[s] += tokens[t];
            if (s + 1 < slots.size() && slots[s + 1] == "-" && vowel[t]) end = true;
            else if (vowel[t]) end = (t + 1 < n && vowel[t + 1]) || (t + 2 < n && !vowel[t + 1] && vowel[t + 2]);
            else end = t != 0 && t + 1 < n && vowel[t - 1] && !vowel[t + 1] && std::find(vowel.begin() + t + 2, vowel.end(), true) != vowel.end();
            if (end) vowel[t] = false;
        }
    }
    return result;
}

// A pronunciation whose spelling is hyphenated by syllable, laid over the lyric's own hyphens.
std::optional<std::vector<std::string>> fit(std::string_view word, std::string_view spelling, std::string_view pronunciation) {
    size_t lead = word.find_first_not_of('-');
    std::vector<std::string_view> parts = split(word.substr(lead), '-', true);
    size_t named = std::count_if(parts.begin(), parts.end(), [](std::string_view part) { return !part.empty(); });
    std::vector<std::string_view> entry = split(spelling, '-', true);
    std::vector<std::string> slots;
    if (named == 1 && entry.size() != 1) {
        size_t at = 0;
        for (size_t i = 0; i < entry.size(); i++) {
            slots.emplace_back(word.substr(at, entry[i].size()));
            at += entry[i].size();
            if (i + 1 < entry.size()) slots.back() += '-';
        }
        slots.insert(slots.end(), parts.size() - 1, "-");
    } else {
        if (named != entry.size()) return std::nullopt;
        for (std::string_view part : split(word, '-', true)) slots.emplace_back(part.empty() ? "-" : part);
    }
    return distribute(slots, pronunciation);
}

std::optional<std::vector<std::string>> dictionary_fit(const Dictionary& dictionary, std::string_view word) {
    if (const auto* entries = dictionary.find(word)) {
        for (const Entry& entry : *entries) {
            if (auto slots = fit(word, entry.spelling, entry.pronunciation)) return slots;
        }
    }
    return std::nullopt;
}

std::vector<std::string_view> words_of(std::string_view lyric) {
    std::vector<std::string_view> words;
    for (size_t start = 0; start < lyric.size();) {
        size_t end = lyric.find_first_of(" \t\r\n", start);
        if (end == std::string_view::npos) end = lyric.size();
        if (end > start) words.push_back(lyric.substr(start, end - start));
        start = end + 1;
    }
    return words;
}

bool hyphens_only(std::string_view word) { return word.find_first_not_of('-') == std::string_view::npos; }

}

std::optional<std::vector<std::string>> syllables(std::string_view lyric, const std::string& directory) {
    std::vector<std::string_view> words = words_of(lyric);
    if (words.empty()) return std::nullopt;
    const Dictionary& dictionary = Dictionary::load(directory);
    if (words.size() == 1 && words[0][0] != '-') {
        if (auto slots = dictionary_fit(dictionary, words[0])) return slots;
    }
    std::vector<std::string> sung;
    for (std::string_view word : words) {
        if (hyphens_only(word)) {
            sung.push_back("-");
            continue;
        }
        auto slots = dictionary_fit(dictionary, word);
        if (!slots) {
            if (auto spelled = letter_to_sound(word)) slots = fit(word, spelled->spelling, spelled->pronunciation);
        }
        if (!slots) slots = std::vector<std::string>(split(word, '-', true).size(), "u:");
        sung.insert(sung.end(), slots->begin(), slots->end());
    }
    return std::vector<std::string>{join(sung)};
}

bool known(std::string_view lyric, const std::string& directory) {
    std::vector<std::string_view> words = words_of(lyric);
    const Dictionary& dictionary = Dictionary::load(directory);
    return !words.empty() && std::all_of(words.begin(), words.end(), [&](std::string_view word) { return hyphens_only(word) || dictionary_fit(dictionary, word); });
}

}
