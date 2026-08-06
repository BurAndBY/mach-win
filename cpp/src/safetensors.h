#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

struct TensorInfo {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t offset = 0;
    uint64_t size = 0;
    bool sidecar = false;
};

class SafetensorsFile {
public:
    explicit SafetensorsFile(std::filesystem::path path);

    const std::filesystem::path & path() const { return path_; }
    const std::unordered_map<std::string, TensorInfo> & tensors() const { return tensors_; }
    const std::unordered_map<std::string, std::string> & metadata() const { return metadata_; }
    const TensorInfo & tensor(const std::string & name) const;
    std::vector<uint8_t> read_raw(const std::string & name) const;
    std::vector<float> read_f32(const std::string & name) const;

private:
    std::vector<uint8_t> read_range(uint64_t offset, uint64_t size) const;

    std::filesystem::path path_;
    uint64_t file_size_ = 0;
    uint64_t data_start_ = 0;
    std::unordered_map<std::string, TensorInfo> tensors_;
    std::unordered_map<std::string, std::string> metadata_;
};
