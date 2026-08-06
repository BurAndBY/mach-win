#include "safetensors.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>

using json = nlohmann::json;

namespace {

uint64_t checked_add(uint64_t a, uint64_t b) {
    if (b > std::numeric_limits<uint64_t>::max() - a) throw std::runtime_error("safetensors offset overflow");
    return a + b;
}

float f16_to_f32(uint16_t value) {
    const uint32_t sign = uint32_t(value & 0x8000) << 16;
    uint32_t exponent = (value >> 10) & 0x1f;
    uint32_t mantissa = value & 0x3ff;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) bits = sign;
        else {
            int shift = 0;
            while ((mantissa & 0x400) == 0) { mantissa <<= 1; ++shift; }
            mantissa &= 0x3ff;
            bits = sign | uint32_t(113 - shift) << 23 | mantissa << 13;
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000u | mantissa << 13;
    } else {
        bits = sign | (exponent + 112) << 23 | mantissa << 13;
    }
    return std::bit_cast<float>(bits);
}

}

SafetensorsFile::SafetensorsFile(std::filesystem::path path) : path_(std::move(path)) {
    file_size_ = std::filesystem::file_size(path_);
    if (file_size_ < 10) throw std::runtime_error("safetensors file is too small: " + path_.string());

    const auto length_bytes = read_range(0, sizeof(uint64_t));
    uint64_t header_size = 0;
    for (unsigned i = 0; i < 8; ++i) header_size |= uint64_t(length_bytes[i]) << (i * 8);
    if (header_size == 0 || header_size > 100ull * 1024 * 1024 || checked_add(8, header_size) > file_size_) {
        throw std::runtime_error("invalid safetensors header size: " + path_.string());
    }
    data_start_ = 8 + header_size;

    const auto header_bytes = read_range(8, header_size);
    const auto header = json::parse(header_bytes.begin(), header_bytes.end());
    if (!header.is_object()) throw std::runtime_error("safetensors header is not an object");

    if (const auto meta = header.find("__metadata__"); meta != header.end()) {
        for (auto it = meta->begin(); it != meta->end(); ++it) metadata_.emplace(it.key(), it.value().get<std::string>());
    }

    for (auto it = header.begin(); it != header.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        const auto offsets = it.value().at("data_offsets").get<std::vector<uint64_t>>();
        if (offsets.size() != 2 || offsets[1] < offsets[0] || checked_add(data_start_, offsets[1]) > file_size_) {
            throw std::runtime_error("invalid tensor offsets for " + it.key());
        }
        tensors_.emplace(it.key(), TensorInfo{
            it.value().at("dtype").get<std::string>(),
            it.value().at("shape").get<std::vector<uint64_t>>(),
            checked_add(data_start_, offsets[0]), offsets[1] - offsets[0], false,
        });
    }

    const auto zsc_meta = metadata_.find("zsc");
    if (zsc_meta != metadata_.end()) {
        const auto zsc = json::parse(zsc_meta->second);
        if (zsc.at("algo") != "zstd" || !tensors_.contains("__zsc__")) {
            throw std::runtime_error("unsupported or incomplete safetensors sidecar");
        }
        for (const auto & entry : zsc.at("entries")) {
            tensors_.insert_or_assign(entry.at(0).get<std::string>(), TensorInfo{
                entry.at(1).get<std::string>(), entry.at(2).get<std::vector<uint64_t>>(),
                entry.at(3).get<uint64_t>(), entry.at(4).get<uint64_t>(), true,
            });
        }
    }
}

const TensorInfo & SafetensorsFile::tensor(const std::string & name) const {
    const auto found = tensors_.find(name);
    if (found == tensors_.end()) throw std::runtime_error("tensor not found: " + name);
    return found->second;
}

std::vector<uint8_t> SafetensorsFile::read_raw(const std::string & name) const {
    const auto & info = tensor(name);
    if (info.sidecar) throw std::runtime_error("tensor is in the zstd sidecar: " + name);
    return read_range(info.offset, info.size);
}

std::vector<float> SafetensorsFile::read_f32(const std::string & name) const {
    const auto & info = tensor(name);
    const auto raw = read_raw(name);
    if (info.dtype == "F32") {
        if (raw.size() % 4) throw std::runtime_error("unaligned F32 tensor: " + name);
        std::vector<float> result(raw.size() / 4);
        std::memcpy(result.data(), raw.data(), raw.size());
        return result;
    }
    if (info.dtype != "F16" && info.dtype != "BF16") throw std::runtime_error("tensor is not a supported float type: " + name);
    if (raw.size() % 2) throw std::runtime_error("unaligned 16-bit tensor: " + name);
    std::vector<float> result(raw.size() / 2);
    for (size_t i = 0; i < result.size(); ++i) {
        const uint16_t value = uint16_t(raw[i * 2]) | uint16_t(raw[i * 2 + 1]) << 8;
        result[i] = info.dtype == "F16" ? f16_to_f32(value) : std::bit_cast<float>(uint32_t(value) << 16);
    }
    return result;
}

std::vector<uint8_t> SafetensorsFile::read_range(uint64_t offset, uint64_t size) const {
    if (checked_add(offset, size) > file_size_ || size > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("read outside safetensors file");
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    std::ifstream input(path_, std::ios::binary);
    if (!input.seekg(static_cast<std::streamoff>(offset)) || !input.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(size))) {
        throw std::runtime_error("failed to read safetensors file: " + path_.string());
    }
    return bytes;
}
