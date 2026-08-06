#include "codec.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>

uint16_t f32_to_f16_bits(float value) {
    const uint32_t u = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (u >> 16) & 0x8000;
    const uint32_t a = u & 0x7fffffff;
    if (a >= 0x47800000) return static_cast<uint16_t>(sign | (a > 0x7f800000 ? 0x7e00 : 0x7c00));
    if (a < 0x38800000) {
        const uint32_t shift = 126 - (a >> 23);
        if (shift > 24) return static_cast<uint16_t>(sign);
        const uint32_t mantissa = (a & 0x7fffff) | 0x800000;
        const uint32_t quotient = mantissa >> shift;
        const uint32_t remainder = mantissa & ((uint32_t(1) << shift) - 1);
        const uint32_t middle = uint32_t(1) << (shift - 1);
        return static_cast<uint16_t>(sign | quotient + (remainder > middle || (remainder == middle && (quotient & 1))));
    }
    uint32_t half = sign | ((((a >> 23) - 112) << 10) & 0x7c00) | ((a >> 13) & 0x3ff);
    const uint32_t remainder = a & 0x1fff;
    if (remainder > 0x1000 || (remainder == 0x1000 && (half & 1))) ++half;
    return static_cast<uint16_t>(half);
}

float f16_round(float value) {
    const uint16_t half = f32_to_f16_bits(value);
    const uint32_t sign = uint32_t(half & 0x8000) << 16;
    const uint32_t exponent = (half >> 10) & 0x1f;
    const uint32_t mantissa = half & 0x3ff;
    if (exponent == 0) return std::ldexp(static_cast<float>(mantissa), -24) * (sign ? -1.0f : 1.0f);
    if (exponent == 31) return mantissa ? std::numeric_limits<float>::quiet_NaN() : (sign ? -INFINITY : INFINITY);
    return std::ldexp(static_cast<float>(mantissa + 1024), static_cast<int>(exponent) - 25) * (sign ? -1.0f : 1.0f);
}

Int4Codebook build_int4_codebook(const std::vector<float> & table, uint32_t width, int max_abs) {
    if (width == 0 || width > 8 || table.size() % width) throw std::runtime_error("invalid int4 codebook geometry");
    std::vector<float> unique = table;
    std::sort(unique.begin(), unique.end());
    unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
    if (unique.empty() || unique.size() > 16) throw std::runtime_error("codebook is not a <=16-level lattice");
    float step = std::numeric_limits<float>::infinity();
    for (float value : unique) if (value != 0) step = std::min(step, std::abs(value));
    if (!std::isfinite(step)) throw std::runtime_error("codebook lattice is all zero");

    Int4Codebook result;
    result.step = step;
    result.levels.reserve(unique.size());
    std::unordered_map<uint32_t, uint32_t> index;
    for (uint32_t i = 0; i < unique.size(); ++i) {
        const int level = static_cast<int>(std::round(unique[i] / step));
        result.levels.push_back(level);
        result.lattice_error = std::max(result.lattice_error, std::abs(unique[i] / step - level));
        index.emplace(std::bit_cast<uint32_t>(unique[i]), i);
        if (std::abs(level) > max_abs) throw std::runtime_error("codebook lattice exceeds int4 range");
    }
    if (!(result.lattice_error < 1e-5f)) throw std::runtime_error("codebook is not an integer lattice");

    result.packed.resize(table.size() / width);
    for (size_t row = 0; row < result.packed.size(); ++row) {
        uint32_t packed = 0;
        for (uint32_t column = 0; column < width; ++column) {
            packed |= index.at(std::bit_cast<uint32_t>(table[row * width + column])) << (4 * column);
        }
        result.packed[row] = packed;
    }
    return result;
}

std::vector<uint32_t> build_plane_codebook(const Int4Codebook & codebook) {
    std::vector<uint32_t> planes(codebook.packed.size());
    for (size_t row = 0; row < planes.size(); ++row) {
        uint32_t output = 0;
        for (unsigned column = 0; column < 8; ++column) {
            const int level = codebook.levels[(codebook.packed[row] >> (4 * column)) & 15];
            const unsigned magnitude = std::abs(level);
            if (level < 0) output |= 1u << column;
            if (magnitude & 1) output |= 1u << (8 + column);
            if (magnitude & 2) output |= 1u << (16 + column);
            if (magnitude & 4) output |= 1u << (24 + column);
        }
        planes[row] = output;
    }
    return planes;
}
