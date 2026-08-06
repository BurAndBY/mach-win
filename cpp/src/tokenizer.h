#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

class Tokenizer {
public:
    explicit Tokenizer(const std::filesystem::path & tokenizer_json);
    std::vector<uint32_t> encode(const std::string & text);
    std::string decode(const std::vector<uint32_t> & tokens) const;
    std::string decode(uint32_t token) const { return decode(std::vector<uint32_t>{token}); }

private:
    std::vector<uint32_t> encode_ordinary(const std::string & text);
    std::vector<uint32_t> bpe(const std::vector<std::string> & symbols);
    std::vector<std::string> split(const std::string & text) const;

    std::unordered_map<std::string, uint32_t> vocabulary_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, uint32_t> merge_rank_;
    std::unordered_map<std::string, uint32_t> special_;
    std::vector<std::string> special_order_;
    std::vector<std::string> byte_to_unicode_;
    std::unordered_map<std::string, uint8_t> unicode_to_byte_;
    std::unordered_map<std::string, std::vector<uint32_t>> cache_;
};
