#pragma once

#include <cstdint>
#include <vector>

uint16_t f32_to_f16_bits(float value);
float f16_round(float value);

struct Int4Codebook {
    std::vector<uint32_t> packed;
    std::vector<int32_t> levels;
    float step = 0;
    float lattice_error = 0;
};

Int4Codebook build_int4_codebook(const std::vector<float> & table, uint32_t width = 8, int max_abs = 5);
std::vector<uint32_t> build_plane_codebook(const Int4Codebook & codebook);
