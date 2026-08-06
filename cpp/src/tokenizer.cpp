#include "tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <limits>
#include <stdexcept>

using json = nlohmann::json;

namespace {

std::string utf8(uint32_t codepoint) {
    std::string output;
    if (codepoint <= 0x7f) output.push_back(static_cast<char>(codepoint));
    else if (codepoint <= 0x7ff) {
        output.push_back(char(0xc0 | codepoint >> 6)); output.push_back(char(0x80 | (codepoint & 63)));
    } else if (codepoint <= 0xffff) {
        output.push_back(char(0xe0 | codepoint >> 12)); output.push_back(char(0x80 | ((codepoint >> 6) & 63))); output.push_back(char(0x80 | (codepoint & 63)));
    } else {
        output.push_back(char(0xf0 | codepoint >> 18)); output.push_back(char(0x80 | ((codepoint >> 12) & 63)));
        output.push_back(char(0x80 | ((codepoint >> 6) & 63))); output.push_back(char(0x80 | (codepoint & 63)));
    }
    return output;
}

size_t codepoint_size(unsigned char lead) {
    if (lead < 0x80) return 1;
    if ((lead & 0xe0) == 0xc0) return 2;
    if ((lead & 0xf0) == 0xe0) return 3;
    return 4;
}

bool ascii_letter(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
bool digit(unsigned char c) { return c >= '0' && c <= '9'; }
bool whitespace(unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v'; }
bool letter_or_mark(unsigned char c) { return c >= 0x80 || ascii_letter(c); }

std::string pair_key(const std::string & a, const std::string & b) {
    return a + '\0' + b;
}

}

Tokenizer::Tokenizer(const std::filesystem::path & tokenizer_json) {
    std::ifstream stream(tokenizer_json);
    if (!stream) throw std::runtime_error("missing tokenizer.json");
    const json root = json::parse(stream);
    uint32_t maximum_id = 0;
    for (auto it = root.at("model").at("vocab").begin(); it != root.at("model").at("vocab").end(); ++it) {
        const uint32_t id = it.value();
        vocabulary_.emplace(it.key(), id);
        maximum_id = std::max(maximum_id, id);
    }
    id_to_token_.resize(maximum_id + 1);
    for (const auto & [token, id] : vocabulary_) id_to_token_[id] = token;
    uint32_t rank = 0;
    for (const auto & merge : root.at("model").at("merges")) {
        std::string a, b;
        if (merge.is_array()) { a = merge.at(0); b = merge.at(1); }
        else {
            const std::string value = merge;
            const size_t separator = value.find(' ');
            a = value.substr(0, separator); b = value.substr(separator + 1);
        }
        merge_rank_.emplace(pair_key(a, b), rank++);
    }
    for (const auto & added : root.value("added_tokens", json::array())) {
        const std::string content = added.at("content");
        const uint32_t id = added.at("id");
        special_.emplace(content, id);
        if (id >= id_to_token_.size()) id_to_token_.resize(id + 1);
        id_to_token_[id] = content;
    }
    for (const auto & [token, id] : special_) special_order_.push_back(token);
    std::sort(special_order_.begin(), special_order_.end(), [](const auto & a, const auto & b) { return a.size() > b.size(); });

    std::vector<uint32_t> bytes;
    for (uint32_t i = 0x21; i <= 0x7e; ++i) bytes.push_back(i);
    for (uint32_t i = 0xa1; i <= 0xac; ++i) bytes.push_back(i);
    for (uint32_t i = 0xae; i <= 0xff; ++i) bytes.push_back(i);
    std::vector<uint32_t> characters = bytes;
    uint32_t extra = 0;
    for (uint32_t byte = 0; byte < 256; ++byte) {
        if (std::find(bytes.begin(), bytes.end(), byte) == bytes.end()) { bytes.push_back(byte); characters.push_back(256 + extra++); }
    }
    byte_to_unicode_.resize(256);
    for (size_t i = 0; i < bytes.size(); ++i) {
        byte_to_unicode_[bytes[i]] = utf8(characters[i]);
        unicode_to_byte_.emplace(byte_to_unicode_[bytes[i]], static_cast<uint8_t>(bytes[i]));
    }
}

std::vector<std::string> Tokenizer::split(const std::string & text) const {
    std::vector<std::string> pieces;
    size_t i = 0;
    while (i < text.size()) {
        const size_t start = i;
        if (text[i] == '\'' && i + 1 < text.size()) {
            const std::string lower = [&] { std::string x = text.substr(i + 1, std::min<size_t>(2, text.size() - i - 1)); for (char & c : x) c = char(std::tolower((unsigned char)c)); return x; }();
            size_t length = (lower.starts_with("re") || lower.starts_with("ve") || lower.starts_with("ll")) ? 2 : 1;
            const char c = lower[0];
            if (c == 's' || c == 't' || c == 'm' || c == 'd' || (length == 2 && (lower.starts_with("re") || lower.starts_with("ve") || lower.starts_with("ll")))) {
                i += 1 + length; pieces.push_back(text.substr(start, i - start)); continue;
            }
        }
        size_t prefix = 0;
        if (i + 1 < text.size() && text[i] != '\r' && text[i] != '\n' && !letter_or_mark((unsigned char)text[i]) && !digit((unsigned char)text[i])) prefix = 1;
        size_t letters = i + prefix;
        if (letters < text.size() && letter_or_mark((unsigned char)text[letters])) {
            i = letters;
            while (i < text.size() && letter_or_mark((unsigned char)text[i])) i += codepoint_size((unsigned char)text[i]);
            pieces.push_back(text.substr(start, i - start)); continue;
        }
        if (digit((unsigned char)text[i])) { pieces.push_back(text.substr(i, 1)); ++i; continue; }
        size_t punctuation = i + (text[i] == ' ' ? 1 : 0);
        if (punctuation < text.size() && !whitespace((unsigned char)text[punctuation]) && !letter_or_mark((unsigned char)text[punctuation]) && !digit((unsigned char)text[punctuation])) {
            i = punctuation;
            while (i < text.size() && !whitespace((unsigned char)text[i]) && !letter_or_mark((unsigned char)text[i]) && !digit((unsigned char)text[i])) i += codepoint_size((unsigned char)text[i]);
            while (i < text.size() && (text[i] == '\r' || text[i] == '\n')) ++i;
            pieces.push_back(text.substr(start, i - start)); continue;
        }
        if (whitespace((unsigned char)text[i])) {
            size_t end = i;
            bool newline = false;
            while (end < text.size() && whitespace((unsigned char)text[end])) { newline |= text[end] == '\r' || text[end] == '\n'; ++end; }
            i = end;
            pieces.push_back(text.substr(start, i - start));
            (void) newline;
            continue;
        }
        i += codepoint_size((unsigned char)text[i]);
        pieces.push_back(text.substr(start, i - start));
    }
    return pieces;
}

std::vector<uint32_t> Tokenizer::bpe(const std::vector<std::string> & input) {
    std::string cache_key;
    for (const auto & symbol : input) cache_key += symbol;
    if (const auto found = cache_.find(cache_key); found != cache_.end()) return found->second;
    auto symbols = input;
    while (symbols.size() > 1) {
        size_t best = symbols.size();
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        for (size_t i = 0; i + 1 < symbols.size(); ++i) {
            const auto found = merge_rank_.find(pair_key(symbols[i], symbols[i + 1]));
            if (found != merge_rank_.end() && found->second < best_rank) { best = i; best_rank = found->second; }
        }
        if (best == symbols.size()) break;
        symbols[best] += symbols[best + 1];
        symbols.erase(symbols.begin() + best + 1);
    }
    std::vector<uint32_t> result;
    for (const auto & symbol : symbols) {
        const auto found = vocabulary_.find(symbol);
        if (found == vocabulary_.end()) throw std::runtime_error("BPE symbol is not in vocabulary");
        result.push_back(found->second);
    }
    if (cache_.size() < 50000) cache_.emplace(std::move(cache_key), result);
    return result;
}

std::vector<uint32_t> Tokenizer::encode_ordinary(const std::string & text) {
    std::vector<uint32_t> result;
    for (const auto & piece : split(text)) {
        std::vector<std::string> symbols;
        for (unsigned char byte : piece) symbols.push_back(byte_to_unicode_[byte]);
        auto encoded = bpe(symbols);
        result.insert(result.end(), encoded.begin(), encoded.end());
    }
    return result;
}

std::vector<uint32_t> Tokenizer::encode(const std::string & text) {
    std::vector<uint32_t> result;
    size_t offset = 0;
    while (offset < text.size()) {
        size_t next = text.size();
        const std::string * matched = nullptr;
        for (const auto & special : special_order_) {
            const size_t found = text.find(special, offset);
            if (found < next) { next = found; matched = &special; }
        }
        if (next > offset) {
            auto ordinary = encode_ordinary(text.substr(offset, next - offset));
            result.insert(result.end(), ordinary.begin(), ordinary.end());
        }
        if (!matched) break;
        result.push_back(special_.at(*matched));
        offset = next + matched->size();
    }
    return result;
}

std::string Tokenizer::decode(const std::vector<uint32_t> & tokens) const {
    std::string output;
    for (uint32_t id : tokens) {
        if (id >= id_to_token_.size()) continue;
        const std::string & token = id_to_token_[id];
        const auto special = special_.find(token);
        if (special != special_.end() && special->second == id) { output += token; continue; }
        for (size_t i = 0; i < token.size();) {
            const size_t length = codepoint_size((unsigned char)token[i]);
            const auto found = unicode_to_byte_.find(token.substr(i, length));
            if (found != unicode_to_byte_.end()) output.push_back(static_cast<char>(found->second));
            i += length;
        }
    }
    return output;
}
