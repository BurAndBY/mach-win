#pragma once

#include "codec.h"
#include "gpu_resources.h"
#include "safetensors.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <string>
#include <vector>

struct NeMatrix {
    uint32_t rows = 0;
    uint32_t columns = 0;
    GpuBuffer trellis;
    GpuBuffer su;
    GpuBuffer sv;
    GpuBuffer wscale;
    GpuBuffer xhat;
    GpuBuffer output;
    GpuBuffer metadata;
    GpuBuffer fwht_input_metadata;
    GpuBuffer fwht_output_metadata;
};

struct ExpertProjection {
    uint32_t rows = 0;
    uint32_t columns = 0;
    uint32_t slots = 0;
    GpuBuffer trellis;
    GpuBuffer su;
    GpuBuffer sv;
    GpuBuffer wscale;
    GpuBuffer gamma;
    GpuBuffer metadata;
    GpuBuffer fwht_output_metadata;
    GpuBuffer fwht_input_metadata;
};

struct EmbeddingChunk {
    uint32_t start = 0;
    uint32_t end = 0;
    std::vector<uint8_t> codes;
    std::vector<float> lookup;
};

struct HeadChunk {
    uint32_t start = 0;
    uint32_t rows = 0;
    GpuBuffer packed;
    GpuBuffer scales;
    GpuBuffer output;
    GpuBuffer metadata;
};

struct MachLayer {
    bool linear_attention = false;
    GpuBuffer input_norm;
    GpuBuffer post_norm;
    GpuBuffer router;
    GpuBuffer shared_gate;
    std::vector<NeMatrix> spine;
    std::vector<GpuBuffer> extras;
    std::vector<GpuBuffer> state;
    GpuBuffer shared_group_trellis;
    GpuBuffer main_group_trellis;
    ExpertProjection expert_gate_up;
    ExpertProjection expert_down;
};

struct MachScratch {
    GpuBuffer x, h1, h2, conv_y, gdn_ab, normed;
    GpuBuffer qn, kn, attention_output, cosine, sine;
    GpuBuffer xslot16, gate_up, down, router_logits, route_indices, scales, moe, shared_scale, final_hidden;
    GpuBuffer ones, logits, partial_max, max_value, compact_count, top_indices, top_values;
    GpuBuffer sample_staging;
};

class MachModel {
public:
    MachModel(GpuResources & gpu, std::filesystem::path root);

    void load_globals();
    void load_layers(uint32_t max_context);
    void load_experts();
    void load_head_and_embedding();
    std::vector<float> embedding(uint32_t token) const;
    void allocate_scratch(uint32_t max_context);
    uint32_t hidden_size() const { return hidden_size_; }
    uint32_t vocab_size() const { return vocab_size_; }

private:
    friend class MachInference;
    GpuBuffer upload_f32(const std::vector<float> & values);
    GpuBuffer upload_u16(const std::vector<uint16_t> & values);
    GpuBuffer upload_u32(const std::vector<uint32_t> & values);
    GpuBuffer upload_uniform(const std::vector<uint32_t> & values);
    NeMatrix load_ne_matrix(const SafetensorsFile & shard, const nlohmann::json & dimensions, const std::string & name);

    GpuResources & gpu_;
    std::filesystem::path root_;
    uint32_t hidden_size_ = 0;
    uint32_t vocab_size_ = 0;
    GpuBuffer norm_;
    GpuBuffer expert_codebook_f16_;
    GpuBuffer expert_codebook_int4_;
    GpuBuffer expert_codebook_planes_;
    GpuBuffer ne_codebook_;
    std::vector<MachLayer> layers_;
    std::vector<EmbeddingChunk> embedding_chunks_;
    uint32_t embedding_group_ = 0;
    std::vector<HeadChunk> head_;
    MachScratch scratch_;
    GpuBuffer wave_512x2048_;
    GpuBuffer wave_2048x512_;
};
