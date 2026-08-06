#include "inference.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace {

std::span<const uint8_t> byte_span(const void * data, size_t size) {
    return {static_cast<const uint8_t *>(data), size};
}

}

MachInference::MachInference(GpuResources & gpu, ShaderLibrary & shaders, MachModel & model)
    : gpu_(gpu), shaders_(shaders), model_(model) {
    router_uniform_ = uniform({256, 2048, 1, 0});
    shared_gate_uniform_ = uniform({1, 2048, 1, 0});
    ab_uniform_ = uniform({64, 2048, 1, 0});
    attention_uniform_ = uniform({0, 0, 0, 0});
    attention_gate_uniform_ = uniform({0, 0, 0, 0});
    sample_reduce_uniform_ = uniform({model_.vocab_size_, 0, 0, 0});
    sample_final_uniform_ = uniform({(model_.vocab_size_ + 1023) / 1024, 0, 0, 0});
    sample_compact_uniform_ = uniform({model_.vocab_size_, std::bit_cast<uint32_t>(8.4f), 0, 0});
}

MachInference::~MachInference() {
    for (const auto & operation : operations_) wgpuBindGroupRelease(operation.group);
}

void MachInference::reset() {
    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(gpu_.device(), nullptr);
    for (auto & layer : model_.layers_) for (auto & state : layer.state) wgpuCommandEncoderClearBuffer(encoder, state.handle(), 0, WGPU_WHOLE_SIZE);
    WGPUCommandBuffer command = wgpuCommandEncoderFinish(encoder, nullptr);
    wgpuQueueSubmit(gpu_.queue(), 1, &command);
    gpu_.wait();
    wgpuCommandBufferRelease(command);
    wgpuCommandEncoderRelease(encoder);
}

GpuBuffer MachInference::uniform(std::initializer_list<uint32_t> values) {
    std::vector<uint32_t> data(values);
    data.resize(std::max<size_t>(4, data.size()));
    return gpu_.upload(byte_span(data.data(), data.size() * 4), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
}

void MachInference::run(WGPUCommandEncoder encoder, const std::string & shader, std::initializer_list<BufferBinding> bindings, uint32_t x, uint32_t y) {
    const auto & pipeline = shaders_.get_key(shader);
    if (!recording_) throw std::runtime_error("inference operation added outside graph recording");
    WGPUBindGroup group = gpu_.bind(pipeline, std::span<const BufferBinding>(bindings.begin(), bindings.size()));
    operations_.push_back({&pipeline, group, x, y});
    (void) encoder;
}

void MachInference::fwht_output(WGPUCommandEncoder encoder, NeMatrix & matrix) {
    if (matrix.rows == 512) {
        run(encoder, "fwht_512_plain", {{&matrix.output}, {&matrix.sv}, {&matrix.fwht_output_metadata}, {&matrix.wscale}}, 1);
    } else {
        run(encoder, matrix.rows == 8192 ? "fwht_row_8192_plain" : "fwht_row_2048_plain", {{&matrix.output}}, matrix.rows / 64);
        const std::string key = matrix.rows == 8192 ? "fwht_col_8192_post" : matrix.rows == 4096 ? "fwht_col_4096_post" : "fwht_col_2048_post";
        run(encoder, key, {{&matrix.output}, {&matrix.sv}, {&matrix.wscale}}, matrix.rows == 8192 ? 128 : 64);
    }
}

void MachInference::canonical_single(WGPUCommandEncoder encoder, NeMatrix & matrix, GpuBuffer & source) {
    if (matrix.columns == 512) {
        run(encoder, "fwht_512_bcast", {{&matrix.xhat}, {&matrix.su}, {&matrix.fwht_input_metadata}, {&model_.scratch_.ones}, {&source}}, 1);
    } else {
        run(encoder, "fwht_row_2048_pre_bcast", {{&matrix.xhat}, {&matrix.su}, {&source}}, matrix.columns / 64);
        run(encoder, matrix.columns == 4096 ? "fwht_col_4096_plain" : "fwht_col_2048_routed", {{&matrix.xhat}, {&model_.scratch_.ones}}, 64);
    }
    const std::string gemv = matrix.rows == 2048 && matrix.columns == 512 ? "canon_2048x512" : "canon_2048x4096";
    run(encoder, gemv, {{&matrix.trellis}, {&model_.ne_codebook_}, {&matrix.xhat}, {&matrix.output}, {&matrix.metadata}}, matrix.rows / 16);
    fwht_output(encoder, matrix);
}

void MachInference::canonical_group(WGPUCommandEncoder encoder, MachLayer &, std::span<NeMatrix *> matrices, GpuBuffer & trellis, GpuBuffer & source, const std::string & shader) {
    const std::string count = std::to_string(matrices.size());
    std::vector<BufferBinding> row;
    for (auto * matrix : matrices) row.push_back({&matrix->xhat});
    for (auto * matrix : matrices) row.push_back({&matrix->su});
    row.push_back({&source});
    const auto & row_pipeline = shaders_.get_key("fwht_row_multi_2048_" + count);
    WGPUBindGroup row_group = gpu_.bind(row_pipeline, row);
    operations_.push_back({&row_pipeline, row_group, 2048 / 64, static_cast<uint32_t>(matrices.size())});
    std::vector<BufferBinding> column;
    for (auto * matrix : matrices) column.push_back({&matrix->xhat});
    column.push_back({&model_.scratch_.ones});
    const auto & column_pipeline = shaders_.get_key("fwht_col_multi_2048_" + count);
    WGPUBindGroup column_group = gpu_.bind(column_pipeline, column);
    operations_.push_back({&column_pipeline, column_group, 64, static_cast<uint32_t>(matrices.size())});
    std::vector<BufferBinding> gemv{{&trellis}, {&model_.ne_codebook_}};
    for (auto * matrix : matrices) gemv.push_back({&matrix->xhat});
    for (auto * matrix : matrices) gemv.push_back({&matrix->output});
    const auto & pipeline = shaders_.get_key(shader);
    WGPUBindGroup group = gpu_.bind(pipeline, gemv);
    uint32_t ranges = 0;
    for (auto * matrix : matrices) ranges += matrix->rows / 16;
    operations_.push_back({&pipeline, group, ranges, 1});
    for (auto * matrix : matrices) fwht_output(encoder, *matrix);
}

void MachInference::encode_layer(WGPUCommandEncoder encoder, MachLayer & layer, uint32_t layer_index) {
    auto & s = model_.scratch_;
    if (layer_index == 0) run(encoder, "rmsnorm_h2048", {{&s.x}, {&layer.input_norm}, {&s.h1}}, 1);
    if (layer.linear_attention) {
        NeMatrix * grouped[] = {&layer.spine[3], &layer.spine[4]};
        canonical_group(encoder, layer, grouped, layer.main_group_trellis, s.h1, "canon_gdn_qkvz");
        run(encoder, "dense_f32v4_shared", {{&layer.extras[3]}, {&s.h1}, {&s.gdn_ab}, {&ab_uniform_}}, 64, 1);
        run(encoder, "conv_step_8192_k4", {{&layer.spine[3].output}, {&layer.extras[0]}, {&layer.state[0]}, {&s.conv_y}}, 32);
        run(encoder, "gdn_recurrence", {{&s.conv_y}, {&s.gdn_ab}, {&layer.extras[1]}, {&layer.state[1]}, {&s.normed}, {&layer.extras[2]}, {&layer.spine[4].output}, {&layer.extras[4]}}, 32);
        canonical_single(encoder, layer.spine[5], s.normed);
        run(encoder, "add_rms_h2048", {{&s.x}, {&layer.spine[5].output}, {&layer.post_norm}, {&s.h2}}, 1);
    } else {
        NeMatrix * grouped[] = {&layer.spine[3], &layer.spine[4], &layer.spine[5]};
        canonical_group(encoder, layer, grouped, layer.main_group_trellis, s.h1, "canon_attn_qkv");
        run(encoder, "q_norm_rope_h16", {{&layer.spine[3].output}, {&layer.extras[0]}, {&s.cosine}, {&s.sine}, {&s.qn}}, 16);
        run(encoder, "k_norm_rope_h2", {{&layer.spine[4].output}, {&layer.extras[1]}, {&s.cosine}, {&s.sine}, {&s.kn}}, 2);
        run(encoder, "append_kv_512", {{&s.kn}, {&layer.spine[5].output}, {&layer.state[0]}, {&layer.state[1]}, {&attention_uniform_}}, 2);
        run(encoder, "attention_decode_ctx32768", {{&s.qn}, {&layer.state[0]}, {&layer.state[1]}, {&layer.state[2]}, {&s.attention_output}, {&attention_uniform_}}, 16);
        run(encoder, "attention_gate_mul", {{&s.attention_output}, {&layer.spine[3].output}, {&attention_gate_uniform_}}, 16);
        canonical_single(encoder, layer.spine[6], s.attention_output);
        run(encoder, "add_rms_h2048", {{&s.x}, {&layer.spine[6].output}, {&layer.post_norm}, {&s.h2}}, 1);
    }
    run(encoder, "dense_f32v4_shared", {{&layer.router}, {&s.h2}, {&s.router_logits}, {&router_uniform_}}, 256);
    run(encoder, "router_top8", {{&s.router_logits}, {&s.route_indices}, {&s.scales}}, 1);
    NeMatrix * shared[] = {&layer.spine[0], &layer.spine[1]};
    canonical_group(encoder, layer, shared, layer.shared_group_trellis, s.h2, "canon_shared_gu");
    run(encoder, "silu_mul", {{&layer.spine[0].output}, {&layer.spine[1].output}}, 2);
    canonical_single(encoder, layer.spine[2], layer.spine[0].output);
    run(encoder, "dense_f32v4_shared", {{&layer.shared_gate}, {&s.h2}, {&s.shared_scale}, {&shared_gate_uniform_}}, 1);
    run(encoder, "sigmoid_scale_assign_h2048", {{&s.moe}, {&layer.spine[2].output}, {&s.shared_scale}}, 8);

    auto & gu = layer.expert_gate_up;
    auto & down = layer.expert_down;
    run(encoder, "fwht_row_2048_routed_pre_bcast_pair", {{&s.xslot16}, {&gu.su}, {&s.h2}, {&s.route_indices}}, 32, 16);
    run(encoder, "fwht_col_2048_routed", {{&s.xslot16}, {&s.ones}}, 64, 16);
    run(encoder, "expert_gate_up", {{&gu.trellis}, {&model_.expert_codebook_planes_}, {&s.xslot16}, {&s.gate_up}, {&gu.metadata}, {&s.route_indices}, {&gu.gamma}, {&model_.wave_512x2048_}}, 32, 16);
    run(encoder, "fwht_512_routed_out_pair", {{&s.gate_up}, {&gu.sv}, {&gu.fwht_output_metadata}, {&gu.wscale}, {&s.route_indices}}, 16);
    run(encoder, "silu_mul_pair_4096", {{&s.gate_up}}, 16);
    run(encoder, "fwht_512_routed_in", {{&s.gate_up}, {&down.su}, {&down.fwht_input_metadata}, {&s.ones}, {&s.route_indices}}, 8);
    run(encoder, "expert_down", {{&down.trellis}, {&model_.expert_codebook_planes_}, {&s.gate_up}, {&s.down}, {&down.metadata}, {&s.route_indices}, {&down.gamma}, {&model_.wave_2048x512_}}, 128, 8);
    run(encoder, "fwht_row_2048_routed", {{&s.down}}, 32, 8);
    run(encoder, "fwht_col_2048_routed_post_scale", {{&s.down}, {&down.sv}, {&down.wscale}, {&s.route_indices}}, 64, 8);
    if (layer_index + 1 == model_.layers_.size()) {
        run(encoder, "moe_reduce", {{&s.moe}, {&s.down}, {&s.scales}}, 8);
        run(encoder, "add", {{&s.x}, {&s.moe}}, 8);
    } else {
        run(encoder, "add_rms_moe_h2048_k8", {{&s.x}, {&s.moe}, {&s.down}, {&s.scales}, {&model_.layers_[layer_index + 1].input_norm}, {&s.h1}}, 1);
    }
}

uint32_t MachInference::step(uint32_t token, uint32_t position, float temperature, float top_p) {
    auto embedding = model_.embedding(token);
    wgpuQueueWriteBuffer(gpu_.queue(), model_.scratch_.x.handle(), 0, embedding.data(), embedding.size() * 4);
    std::vector<float> cosine(64), sine(64);
    for (uint32_t i = 0; i < 32; ++i) {
        const float angle = position / std::pow(10000000.0f, (2.0f * i) / 64.0f);
        cosine[i] = cosine[i + 32] = std::cos(angle);
        sine[i] = sine[i + 32] = std::sin(angle);
    }
    wgpuQueueWriteBuffer(gpu_.queue(), model_.scratch_.cosine.handle(), 0, cosine.data(), cosine.size() * 4);
    wgpuQueueWriteBuffer(gpu_.queue(), model_.scratch_.sine.handle(), 0, sine.data(), sine.size() * 4);
    const uint32_t length[4]{position + 1, 0, 0, 0};
    wgpuQueueWriteBuffer(gpu_.queue(), attention_uniform_.handle(), 0, length, sizeof(length));
    const float threshold = 12.0f * std::max(temperature, 0.0f);
    wgpuQueueWriteBuffer(gpu_.queue(), sample_compact_uniform_.handle(), 4, &threshold, sizeof(threshold));
    if (operations_.empty()) {
        recording_ = true;
        for (uint32_t i = 0; i < model_.layers_.size(); ++i) encode_layer(nullptr, model_.layers_[i], i);
        run(nullptr, "rmsnorm_h2048", {{&model_.scratch_.x}, {&model_.norm_}, {&model_.scratch_.final_hidden}}, 1);
        for (auto & head : model_.head_) run(nullptr, "head_int5", {{&head.packed}, {&head.scales}, {&model_.scratch_.final_hidden}, {&model_.scratch_.logits}, {&head.metadata}}, head.rows);
        run(nullptr, "sample_max_reduce", {{&model_.scratch_.logits}, {&model_.scratch_.partial_max}, {&sample_reduce_uniform_}}, (model_.vocab_size_ + 1023) / 1024);
        run(nullptr, "sample_max_final", {{&model_.scratch_.partial_max}, {&model_.scratch_.max_value}, {&sample_final_uniform_}}, 1);
        run(nullptr, "sample_compact_4096", {{&model_.scratch_.logits}, {&model_.scratch_.max_value}, {&model_.scratch_.compact_count}, {&model_.scratch_.top_indices}, {&model_.scratch_.top_values}, {&sample_compact_uniform_}}, (model_.vocab_size_ + 255) / 256);
        recording_ = false;
    }
    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(gpu_.device(), nullptr);
    wgpuCommandEncoderClearBuffer(encoder, model_.scratch_.compact_count.handle(), 0, WGPU_WHOLE_SIZE);
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, nullptr);
    WGPUComputePipeline active_pipeline = nullptr;
    for (const auto & operation : operations_) {
        if (operation.pipeline->handle() != active_pipeline) {
            active_pipeline = operation.pipeline->handle();
            wgpuComputePassEncoderSetPipeline(pass, active_pipeline);
        }
        wgpuComputePassEncoderSetBindGroup(pass, 0, operation.group, 0, nullptr);
        wgpuComputePassEncoderDispatchWorkgroups(pass, operation.x, operation.y, 1);
    }
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);
    wgpuCommandEncoderCopyBufferToBuffer(encoder, model_.scratch_.compact_count.handle(), 0, model_.scratch_.sample_staging.handle(), 0, 4);
    wgpuCommandEncoderCopyBufferToBuffer(encoder, model_.scratch_.top_indices.handle(), 0, model_.scratch_.sample_staging.handle(), 4, 4096 * 4);
    wgpuCommandEncoderCopyBufferToBuffer(encoder, model_.scratch_.top_values.handle(), 0, model_.scratch_.sample_staging.handle(), 4 + 4096 * 4, 4096 * 4);
    WGPUCommandBuffer command = wgpuCommandEncoderFinish(encoder, nullptr);
    wgpuQueueSubmit(gpu_.queue(), 1, &command);
    wgpuCommandBufferRelease(command);
    wgpuCommandEncoderRelease(encoder);
    return sample(temperature, top_p);
}

uint32_t MachInference::sample(float temperature, float top_p) {
    const auto packed = gpu_.map_read(model_.scratch_.sample_staging, 4 + 4096 * 8);
    uint32_t count;
    std::memcpy(&count, packed.data(), 4);
    count = std::min<uint32_t>(count, 4096);
    if (!count) throw std::runtime_error("GPU sampler returned no candidates");
    std::vector<uint32_t> indices(count);
    std::vector<float> logits(count);
    std::memcpy(indices.data(), packed.data() + 4, uint64_t(count) * 4);
    std::memcpy(logits.data(), packed.data() + 4 + 4096 * 4, uint64_t(count) * 4);
    const auto max_it = std::max_element(logits.begin(), logits.end());
    if (temperature <= 0) return indices[std::distance(logits.begin(), max_it)];
    const float maximum = *max_it;
    std::vector<float> weights(count);
    for (uint32_t i = 0; i < count; ++i) weights[i] = std::exp((logits[i] - maximum) / temperature);
    std::vector<uint32_t> order(count);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return weights[a] > weights[b]; });
    const float total = std::accumulate(weights.begin(), weights.end(), 0.0f);
    float cumulative = 0;
    size_t keep = 0;
    do { cumulative += weights[order[keep++]]; } while (keep < order.size() && cumulative < top_p * total);
    std::vector<double> selected(keep);
    for (size_t i = 0; i < keep; ++i) selected[i] = weights[order[i]];
    std::discrete_distribution<size_t> distribution(selected.begin(), selected.end());
    return indices[order[distribution(random_)]];
}
