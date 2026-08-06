#include "model.h"

#include "safetensors.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>

using json = nlohmann::json;

namespace {

std::span<const uint8_t> bytes(const void * data, size_t size) {
    return {static_cast<const uint8_t *>(data), size};
}

}

MachModel::MachModel(GpuResources & gpu, std::filesystem::path root) : gpu_(gpu), root_(std::move(root)) {}

GpuBuffer MachModel::upload_f32(const std::vector<float> & values) { return gpu_.upload(bytes(values.data(), values.size() * sizeof(float))); }
GpuBuffer MachModel::upload_u16(const std::vector<uint16_t> & values) { return gpu_.upload(bytes(values.data(), values.size() * sizeof(uint16_t))); }
GpuBuffer MachModel::upload_u32(const std::vector<uint32_t> & values) { return gpu_.upload(bytes(values.data(), values.size() * sizeof(uint32_t))); }
GpuBuffer MachModel::upload_uniform(const std::vector<uint32_t> & values) {
    std::vector<uint32_t> padded = values;
    padded.resize(std::max<size_t>(4, padded.size()));
    return gpu_.upload(bytes(padded.data(), padded.size() * sizeof(uint32_t)), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
}

NeMatrix MachModel::load_ne_matrix(const SafetensorsFile & shard, const json & dimensions, const std::string & name) {
    const auto dims = dimensions.at(name).get<std::vector<uint32_t>>();
    if (dims.size() < 2 || dims[0] % 16 || dims[1] % 16) throw std::runtime_error("invalid NE dimensions for " + name);
    NeMatrix matrix;
    matrix.rows = dims[0];
    matrix.columns = dims[1];
    matrix.trellis = gpu_.upload(shard.read_raw(name + "|trellis"));

    const auto signs = [&](const std::string & suffix) {
        const auto raw = shard.read_raw(name + suffix);
        std::vector<float> result(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) result[i] = static_cast<float>(static_cast<int8_t>(raw[i]));
        return result;
    };
    matrix.su = upload_f32(signs("|SU"));
    matrix.sv = upload_f32(signs("|SV"));
    matrix.wscale = upload_f32(shard.read_f32(name + "|Wscale"));
    matrix.xhat = gpu_.allocate(uint64_t(matrix.columns) * 4);
    matrix.output = gpu_.allocate(uint64_t(matrix.rows) * 4);
    matrix.metadata = upload_uniform({matrix.rows / 16, matrix.columns / 16, 1, 0});
    matrix.fwht_input_metadata = upload_uniform({1, 1, matrix.columns, 0, 1, 1, 1, 0});
    matrix.fwht_output_metadata = upload_uniform({1, 1, matrix.rows, 0, 1, 2, 1, 0});
    return matrix;
}

void MachModel::load_globals() {
    std::ifstream config_stream(root_ / "config.json");
    if (!config_stream) throw std::runtime_error("missing config.json under " + root_.string());
    const json config = json::parse(config_stream).at("text_config");
    hidden_size_ = config.at("hidden_size");
    vocab_size_ = config.at("vocab_size");
    if (hidden_size_ != 2048 || vocab_size_ != 248320 || config.at("num_hidden_layers") != 40) {
        throw std::runtime_error("cached model does not match the exported Mach-1 shader graph");
    }

    const SafetensorsFile extras(root_ / "extras.safetensors");
    auto norm = extras.read_f32("model.language_model.norm.weight");
    if (norm.size() != hidden_size_) throw std::runtime_error("invalid final norm shape");
    norm_ = upload_f32(norm);

    const SafetensorsFile expert_book(root_ / "packed" / "experts" / "codebook.safetensors");
    const auto expert_table = expert_book.read_f32("tlut");
    const auto int4 = build_int4_codebook(expert_table);
    if (int4.levels.size() != 10 || int4.packed.size() != 32768) throw std::runtime_error("invalid expert codebook lattice");
    std::vector<uint16_t> rounded(expert_table.size());
    for (size_t i = 0; i < rounded.size(); ++i) rounded[i] = f32_to_f16_bits(expert_table[i]);
    expert_codebook_f16_ = upload_u16(rounded);
    expert_codebook_int4_ = upload_u32(int4.packed);
    expert_codebook_planes_ = upload_u32(build_plane_codebook(int4));

    const SafetensorsFile ne_book(root_ / "packed" / "ne" / "tlut.safetensors");
    auto ne_table = ne_book.read_f32("tlut");
    for (float & value : ne_table) value = f16_round(value);
    ne_codebook_ = upload_f32(ne_table);

    std::cerr << "Loaded globals: hidden=" << hidden_size_ << ", vocab=" << vocab_size_
              << ", expert lattice=" << int4.levels.size() << " levels, step=" << int4.step << std::endl;
}

void MachModel::load_layers(uint32_t max_context) {
    if (!hidden_size_) throw std::runtime_error("load_globals must run before load_layers");
    std::ifstream config_stream(root_ / "config.json");
    const json config = json::parse(config_stream).at("text_config");
    const auto layer_types = config.at("layer_types").get<std::vector<std::string>>();
    const uint32_t value_heads = config.at("linear_num_value_heads");
    const uint32_t value_dim = config.at("linear_value_head_dim");
    const uint32_t key_dim = config.at("linear_key_head_dim");
    const uint32_t conv_kernel = config.at("linear_conv_kernel_dim");
    const uint32_t attention_heads = config.at("num_attention_heads");
    const uint32_t kv_heads = config.at("num_key_value_heads");
    const uint32_t head_dim = config.at("head_dim");
    const uint32_t conv_dim = 2 * uint32_t(config.at("linear_num_key_heads")) * key_dim + value_heads * value_dim;
    const SafetensorsFile extras(root_ / "extras.safetensors");
    const auto extra = [&](const std::string & suffix) {
        return upload_f32(extras.read_f32("model.language_model." + suffix));
    };

    layers_.clear();
    layers_.reserve(layer_types.size());
    for (uint32_t layer_index = 0; layer_index < layer_types.size(); ++layer_index) {
        MachLayer layer;
        layer.linear_attention = layer_types[layer_index] == "linear_attention";
        const std::string prefix = "layers." + std::to_string(layer_index) + ".";
        layer.input_norm = extra(prefix + "input_layernorm.weight");
        layer.post_norm = extra(prefix + "post_attention_layernorm.weight");
        layer.router = extra(prefix + "mlp.gate.weight");
        layer.shared_gate = extra(prefix + "mlp.shared_expert_gate.weight");

        const SafetensorsFile shard(root_ / "packed" / "ne" / ("L" + (layer_index < 10 ? std::string("0") : std::string()) + std::to_string(layer_index) + ".safetensors"));
        const json dimensions = json::parse(shard.metadata().at("dims"));
        const std::string full = "model.language_model." + prefix;
        for (const std::string suffix : {
            "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"
        }) layer.spine.push_back(load_ne_matrix(shard, dimensions, full + suffix));

        if (layer.linear_attention) {
            for (const std::string suffix : {"linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.out_proj.weight"}) {
                layer.spine.push_back(load_ne_matrix(shard, dimensions, full + suffix));
            }
            layer.extras.push_back(extra(prefix + "linear_attn.conv1d.weight"));
            layer.extras.push_back(extra(prefix + "linear_attn.A_log"));
            layer.extras.push_back(extra(prefix + "linear_attn.dt_bias"));
            auto weight_a = extras.read_f32("model.language_model." + prefix + "linear_attn.in_proj_a.weight");
            auto weight_b = extras.read_f32("model.language_model." + prefix + "linear_attn.in_proj_b.weight");
            weight_a.insert(weight_a.end(), weight_b.begin(), weight_b.end());
            layer.extras.push_back(upload_f32(weight_a));
            layer.extras.push_back(extra(prefix + "linear_attn.norm.weight"));
            layer.state.push_back(gpu_.allocate(uint64_t(conv_dim) * (conv_kernel - 1) * 4));
            layer.state.push_back(gpu_.allocate(uint64_t(value_heads) * value_dim * key_dim * 4));
            const GpuBuffer * shared_parts[] = {&layer.spine[0].trellis, &layer.spine[1].trellis};
            layer.shared_group_trellis = gpu_.concatenate(shared_parts);
            const GpuBuffer * main_parts[] = {&layer.spine[3].trellis, &layer.spine[4].trellis};
            layer.main_group_trellis = gpu_.concatenate(main_parts);
            layer.spine[0].trellis = {};
            layer.spine[1].trellis = {};
            layer.spine[3].trellis = {};
            layer.spine[4].trellis = {};
        } else {
            for (const std::string suffix : {"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight"}) {
                layer.spine.push_back(load_ne_matrix(shard, dimensions, full + suffix));
            }
            layer.extras.push_back(extra(prefix + "self_attn.q_norm.weight"));
            layer.extras.push_back(extra(prefix + "self_attn.k_norm.weight"));
            layer.state.push_back(gpu_.allocate(uint64_t(max_context) * kv_heads * head_dim * 4));
            layer.state.push_back(gpu_.allocate(uint64_t(max_context) * kv_heads * head_dim * 4));
            layer.state.push_back(gpu_.allocate(uint64_t(attention_heads) * max_context * 4));
            const GpuBuffer * shared_parts[] = {&layer.spine[0].trellis, &layer.spine[1].trellis};
            layer.shared_group_trellis = gpu_.concatenate(shared_parts);
            const GpuBuffer * main_parts[] = {&layer.spine[3].trellis, &layer.spine[4].trellis, &layer.spine[5].trellis};
            layer.main_group_trellis = gpu_.concatenate(main_parts);
            layer.spine[0].trellis = {};
            layer.spine[1].trellis = {};
            layer.spine[3].trellis = {};
            layer.spine[4].trellis = {};
            layer.spine[5].trellis = {};
        }
        layers_.push_back(std::move(layer));
        std::cerr << "\rLoaded spine layer " << (layer_index + 1) << "/" << layer_types.size() << std::flush;
    }
    std::cerr << "\nLoaded " << layers_.size() << " native spine layers" << std::endl;
}

void MachModel::allocate_scratch(uint32_t max_context) {
    const auto storage = [&](uint64_t elements) { return gpu_.allocate(elements * 4); };
    scratch_.x = storage(2048);
    scratch_.h1 = storage(2048);
    scratch_.h2 = storage(2048);
    scratch_.conv_y = storage(8192);
    scratch_.gdn_ab = storage(64);
    scratch_.normed = storage(4096);
    scratch_.qn = storage(16 * 256);
    scratch_.kn = storage(2 * 256);
    scratch_.attention_output = storage(16 * 256);
    scratch_.cosine = storage(64);
    scratch_.sine = storage(64);
    scratch_.xslot16 = storage(16 * 2048);
    scratch_.gate_up = storage(16 * 512);
    scratch_.down = storage(8 * 2048);
    scratch_.router_logits = storage(256);
    scratch_.route_indices = storage(8);
    scratch_.scales = storage(8);
    scratch_.moe = storage(2048);
    scratch_.shared_scale = storage(4);
    scratch_.final_hidden = storage(2048);
    scratch_.ones = upload_f32(std::vector<float>{1.0f});
    scratch_.logits = storage(vocab_size_);
    scratch_.partial_max = storage((vocab_size_ + 1023) / 1024);
    scratch_.max_value = storage(1);
    scratch_.compact_count = storage(1);
    scratch_.top_indices = storage(4096);
    scratch_.top_values = storage(4096);
    scratch_.sample_staging = gpu_.allocate(4 + 4096 * 8, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);

    const auto wave_map = [](uint32_t rows, uint32_t columns) {
        std::vector<uint32_t> indices(rows * columns);
        std::vector<std::pair<int, int>> starts;
        for (uint32_t i = 0; i < rows; ++i) starts.emplace_back(rows - i - 1, columns - 1);
        for (uint32_t i = 0; i < columns; ++i) starts.emplace_back(0, columns - i - 1);
        for (uint32_t wave = 0; wave < starts.size(); ++wave) {
            auto [row, column] = starts[wave];
            while (row >= 0 && row < int(rows) && column >= 0 && column < int(columns)) {
                indices[row * columns + column] = wave;
                ++row;
                --column;
            }
        }
        return indices;
    };
    wave_512x2048_ = upload_u32(wave_map(512 / 16, 2048 / 16));
    wave_2048x512_ = upload_u32(wave_map(2048 / 16, 512 / 16));
}

void MachModel::load_experts() {
    if (layers_.size() != 40) throw std::runtime_error("load_layers must run before load_experts");
    constexpr uint32_t expert_count = 256;
    constexpr uint64_t trellis_bytes_per_expert = 24ull * 2 * 4096;
    struct CpuProjection {
        uint32_t rows;
        uint32_t columns;
        std::vector<uint8_t> trellis;
        std::vector<float> su;
        std::vector<float> sv;
        std::vector<float> gamma;
        std::vector<float> wscale;
    };

    for (uint32_t layer_index = 0; layer_index < layers_.size(); ++layer_index) {
        const std::string layer_name = "L" + (layer_index < 10 ? std::string("0") : std::string()) + std::to_string(layer_index) + ".safetensors";
        const SafetensorsFile shard(root_ / "packed" / "experts" / layer_name);
        const auto read_projection = [&](const std::string & projection, uint32_t rows, uint32_t columns) {
            CpuProjection output{rows, columns};
            output.trellis.resize(expert_count * trellis_bytes_per_expert);
            output.su.resize(uint64_t(expert_count) * columns);
            output.sv.resize(uint64_t(expert_count) * rows);
            output.gamma.resize(uint64_t(expert_count) * (rows / 16 + columns / 16));
            output.wscale.assign(uint64_t(expert_count) * 64, 1.0f);
            for (uint32_t start = 0; start < expert_count; start += 32) {
                const std::string stem = "e" + std::to_string(start) + "." + projection;
                const auto trellis = shard.read_raw(stem + ".trellis");
                if (trellis.size() != 32 * trellis_bytes_per_expert) throw std::runtime_error("invalid expert trellis size in " + layer_name);
                std::copy(trellis.begin(), trellis.end(), output.trellis.begin() + uint64_t(start) * trellis_bytes_per_expert);
                const auto su = shard.read_f32(stem + ".su");
                const auto sv = shard.read_f32(stem + ".sv");
                const auto gamma = shard.read_f32(stem + ".wave_gamma");
                std::copy(su.begin(), su.end(), output.su.begin() + uint64_t(start) * columns);
                std::copy(sv.begin(), sv.end(), output.sv.begin() + uint64_t(start) * rows);
                std::copy(gamma.begin(), gamma.end(), output.gamma.begin() + uint64_t(start) * (rows / 16 + columns / 16));
            }
            return output;
        };
        const auto upload_projection = [&](CpuProjection && source, uint32_t slots) {
            ExpertProjection output;
            output.rows = source.rows;
            output.columns = source.columns;
            output.slots = slots;
            output.trellis = gpu_.upload(source.trellis);
            output.su = upload_f32(source.su);
            output.sv = upload_f32(source.sv);
            output.wscale = upload_f32(source.wscale);
            output.gamma = upload_f32(source.gamma);
            output.metadata = upload_uniform({source.rows / 16, source.columns / 16, slots, 0});
            output.fwht_output_metadata = upload_uniform({slots, 1, source.rows, 0, 1, 2, slots, 0});
            output.fwht_input_metadata = upload_uniform({slots, 1, source.columns, 0, 1, 1, slots, 0});
            return output;
        };

        auto gate = read_projection("gate", 512, 2048);
        auto up = read_projection("up", 512, 2048);
        CpuProjection merged{512, 2048};
        const auto concatenate = [](auto & target, auto & first, auto & second) {
            target.reserve(first.size() + second.size());
            target.insert(target.end(), std::make_move_iterator(first.begin()), std::make_move_iterator(first.end()));
            target.insert(target.end(), std::make_move_iterator(second.begin()), std::make_move_iterator(second.end()));
        };
        concatenate(merged.trellis, gate.trellis, up.trellis);
        concatenate(merged.su, gate.su, up.su);
        concatenate(merged.sv, gate.sv, up.sv);
        concatenate(merged.gamma, gate.gamma, up.gamma);
        concatenate(merged.wscale, gate.wscale, up.wscale);
        layers_[layer_index].expert_gate_up = upload_projection(std::move(merged), 16);
        layers_[layer_index].expert_down = upload_projection(read_projection("down", 2048, 512), 8);
        gpu_.wait();
        std::cerr << "\rLoaded expert layer " << (layer_index + 1) << "/" << layers_.size() << std::flush;
    }
    std::cerr << "\nLoaded " << layers_.size() << " native expert layers" << std::endl;
}

void MachModel::load_head_and_embedding() {
    const SafetensorsFile embedding_file(root_ / "packed" / "ne" / "embed_packed.safetensors");
    embedding_chunks_.clear();
    for (const auto & [name, info] : embedding_file.tensors()) {
        if (!name.ends_with(".codes")) continue;
        const size_t first = name.find(':');
        const size_t second = name.find(':', first + 1);
        const size_t suffix = name.find('.', second + 1);
        if (first == std::string::npos || second == std::string::npos || suffix == std::string::npos) throw std::runtime_error("invalid embedding chunk name");
        EmbeddingChunk chunk;
        chunk.start = std::stoul(name.substr(first + 1, second - first - 1));
        chunk.end = std::stoul(name.substr(second + 1, suffix - second - 1));
        chunk.codes = embedding_file.read_raw(name);
        const std::string stem = name.substr(0, suffix);
        chunk.lookup = embedding_file.read_f32(stem + ".lut");
        const uint32_t rows = chunk.end - chunk.start;
        if (rows == 0 || chunk.codes.size() != uint64_t(rows) * hidden_size_ / 2 || chunk.lookup.size() % (uint64_t(rows) * 16)) {
            throw std::runtime_error("invalid LUT4 embedding geometry");
        }
        const uint32_t groups = static_cast<uint32_t>(chunk.lookup.size() / (uint64_t(rows) * 16));
        const uint32_t group = hidden_size_ / groups;
        if (embedding_group_ && embedding_group_ != group) throw std::runtime_error("inconsistent embedding groups");
        embedding_group_ = group;
        embedding_chunks_.push_back(std::move(chunk));
    }
    std::sort(embedding_chunks_.begin(), embedding_chunks_.end(), [](const auto & a, const auto & b) { return a.start < b.start; });
    if (embedding_chunks_.size() != 8 || embedding_chunks_.back().end != vocab_size_) throw std::runtime_error("incomplete embedding chunks");

    head_.clear();
    uint32_t row_offset = 0;
    for (uint32_t index = 0; index < 8; ++index) {
        const SafetensorsFile shard(root_ / "packed" / "head" / ("head_c" + std::to_string(index) + "of8.safetensors"));
        std::string packed_name;
        for (const auto & [name, info] : shard.tensors()) if (name.ends_with("|qp")) packed_name = name;
        if (packed_name.empty()) throw std::runtime_error("head chunk has no packed tensor");
        const std::string stem = packed_name.substr(0, packed_name.size() - 3);
        const auto & shape = shard.tensor(packed_name).shape;
        if (shape.size() != 2 || shape[1] != 1280) throw std::runtime_error("invalid int5 head geometry");
        HeadChunk chunk;
        chunk.start = row_offset;
        chunk.rows = static_cast<uint32_t>(shape[0]);
        chunk.packed = gpu_.upload(shard.read_raw(packed_name));
        chunk.scales = upload_f32(shard.read_f32(stem + "|gscale"));
        chunk.output = gpu_.allocate(uint64_t(chunk.rows) * 4);
        chunk.metadata = upload_uniform({chunk.rows, hidden_size_, row_offset, 0});
        row_offset += chunk.rows;
        head_.push_back(std::move(chunk));
        gpu_.wait();
    }
    if (row_offset != vocab_size_) throw std::runtime_error("head rows do not match vocabulary");
    std::cerr << "Loaded LUT4 embedding (group " << embedding_group_ << ") and " << head_.size() << " int5 head chunks" << std::endl;
}

std::vector<float> MachModel::embedding(uint32_t token) const {
    if (token >= vocab_size_) throw std::runtime_error("token outside vocabulary");
    const auto found = std::find_if(embedding_chunks_.begin(), embedding_chunks_.end(), [token](const auto & chunk) {
        return token >= chunk.start && token < chunk.end;
    });
    if (found == embedding_chunks_.end()) throw std::runtime_error("embedding chunk not found");
    const uint32_t row = token - found->start;
    const uint32_t groups = hidden_size_ / embedding_group_;
    std::vector<float> output(hidden_size_);
    const uint64_t code_base = uint64_t(row) * hidden_size_ / 2;
    const uint64_t lookup_base = uint64_t(row) * groups * 16;
    for (uint32_t column = 0; column < hidden_size_; ++column) {
        const uint8_t packed = found->codes[code_base + column / 2];
        const uint8_t code = column & 1 ? packed >> 4 : packed & 15;
        output[column] = found->lookup[lookup_base + uint64_t(column / embedding_group_) * 16 + code];
    }
    return output;
}
