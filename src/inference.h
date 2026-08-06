#pragma once

#include "gpu_resources.h"
#include "model.h"

#include <cstdint>
#include <random>
#include <vector>

class MachInference {
public:
    MachInference(GpuResources & gpu, ShaderLibrary & shaders, MachModel & model);
    ~MachInference();
    void reset();
    uint32_t step(uint32_t token, uint32_t position, float temperature = 0.7f, float top_p = 0.9f);

private:
    struct Operation {
        const GpuPipeline * pipeline;
        WGPUBindGroup group;
        uint32_t x, y;
    };
    GpuBuffer uniform(std::initializer_list<uint32_t> values);
    void run(WGPUCommandEncoder encoder, const std::string & shader, std::initializer_list<BufferBinding> bindings, uint32_t x, uint32_t y = 1);
    void fwht_output(WGPUCommandEncoder encoder, NeMatrix & matrix);
    void canonical_single(WGPUCommandEncoder encoder, NeMatrix & matrix, GpuBuffer & source);
    void canonical_group(WGPUCommandEncoder encoder, MachLayer & layer, std::span<NeMatrix *> matrices, GpuBuffer & trellis, GpuBuffer & source, const std::string & shader);
    void encode_layer(WGPUCommandEncoder encoder, MachLayer & layer, uint32_t layer_index);
    uint32_t sample(float temperature, float top_p);

    GpuResources & gpu_;
    ShaderLibrary & shaders_;
    MachModel & model_;
    std::vector<Operation> operations_;
    bool recording_ = false;
    GpuBuffer router_uniform_, shared_gate_uniform_, ab_uniform_, attention_uniform_, attention_gate_uniform_;
    GpuBuffer sample_reduce_uniform_, sample_final_uniform_, sample_compact_uniform_;
    std::mt19937 random_{0x4d414348};
};
