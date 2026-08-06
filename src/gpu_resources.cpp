#include "gpu_resources.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

using json = nlohmann::json;

namespace {

std::string read_text(const std::filesystem::path & path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("failed to open " + path.string());
    std::ostringstream stream;
    stream << input.rdbuf();
    return stream.str();
}

}

GpuBuffer::~GpuBuffer() {
    if (handle_) wgpuBufferRelease(handle_);
}

GpuBuffer::GpuBuffer(GpuBuffer && other) noexcept : handle_(other.handle_), size_(other.size_) {
    other.handle_ = nullptr;
    other.size_ = 0;
}

GpuBuffer & GpuBuffer::operator=(GpuBuffer && other) noexcept {
    if (this != &other) {
        if (handle_) wgpuBufferRelease(handle_);
        handle_ = other.handle_;
        size_ = other.size_;
        other.handle_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

GpuPipeline::~GpuPipeline() {
    if (handle_) wgpuComputePipelineRelease(handle_);
}

GpuPipeline::GpuPipeline(GpuPipeline && other) noexcept : handle_(other.handle_) {
    other.handle_ = nullptr;
}

GpuPipeline & GpuPipeline::operator=(GpuPipeline && other) noexcept {
    if (this != &other) {
        if (handle_) wgpuComputePipelineRelease(handle_);
        handle_ = other.handle_;
        other.handle_ = nullptr;
    }
    return *this;
}

GpuBuffer GpuResources::upload(std::span<const uint8_t> bytes, WGPUBufferUsage usage) {
    const uint64_t padded = std::max<uint64_t>(16, (bytes.size() + 3) & ~uint64_t(3));
    auto buffer = allocate(padded, usage | WGPUBufferUsage_CopyDst);
    if (!bytes.empty()) wgpuQueueWriteBuffer(context_.queue(), buffer.handle(), 0, bytes.data(), bytes.size());
    return buffer;
}

GpuBuffer GpuResources::allocate(uint64_t size, WGPUBufferUsage usage) {
    WGPUBufferDescriptor descriptor{};
    descriptor.size = std::max<uint64_t>(16, size);
    descriptor.usage = usage;
    WGPUBuffer buffer = wgpuDeviceCreateBuffer(context_.device(), &descriptor);
    if (!buffer) throw std::runtime_error("failed to allocate WebGPU buffer");
    return GpuBuffer(buffer, descriptor.size);
}

GpuBuffer GpuResources::concatenate(std::span<const GpuBuffer * const> buffers) {
    uint64_t total = 0;
    for (const auto * buffer : buffers) {
        if (!buffer || !buffer->handle()) throw std::runtime_error("cannot concatenate null GPU buffer");
        total += buffer->size();
    }
    auto output = allocate(total);
    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(context_.device(), nullptr);
    uint64_t offset = 0;
    for (const auto * buffer : buffers) {
        wgpuCommandEncoderCopyBufferToBuffer(encoder, buffer->handle(), 0, output.handle(), offset, buffer->size());
        offset += buffer->size();
    }
    WGPUCommandBuffer command = wgpuCommandEncoderFinish(encoder, nullptr);
    wgpuQueueSubmit(context_.queue(), 1, &command);
    context_.wait();
    wgpuCommandBufferRelease(command);
    wgpuCommandEncoderRelease(encoder);
    return output;
}

std::vector<uint8_t> GpuResources::readback(const GpuBuffer & buffer, uint64_t offset, uint64_t size) {
    if (size == WGPU_WHOLE_SIZE) size = buffer.size() - offset;
    if (offset > buffer.size() || size > buffer.size() - offset) throw std::runtime_error("GPU readback outside buffer");
    auto staging = allocate(size, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(context_.device(), nullptr);
    wgpuCommandEncoderCopyBufferToBuffer(encoder, buffer.handle(), offset, staging.handle(), 0, size);
    WGPUCommandBuffer command = wgpuCommandEncoderFinish(encoder, nullptr);
    wgpuQueueSubmit(context_.queue(), 1, &command);
    bool mapped = false;
    WGPUBufferMapCallbackInfo callback{};
    callback.mode = WGPUCallbackMode_AllowSpontaneous;
    callback.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void * userdata1, void *) {
        *static_cast<bool *>(userdata1) = status == WGPUMapAsyncStatus_Success;
    };
    callback.userdata1 = &mapped;
    wgpuBufferMapAsync(staging.handle(), WGPUMapMode_Read, 0, size, callback);
    context_.wait();
    if (!mapped) throw std::runtime_error("failed to map GPU readback");
    std::vector<uint8_t> result(static_cast<size_t>(size));
    std::memcpy(result.data(), wgpuBufferGetConstMappedRange(staging.handle(), 0, size), result.size());
    wgpuBufferUnmap(staging.handle());
    wgpuCommandBufferRelease(command);
    wgpuCommandEncoderRelease(encoder);
    return result;
}

std::vector<uint8_t> GpuResources::map_read(GpuBuffer & buffer, uint64_t size) {
    if (size == WGPU_WHOLE_SIZE) size = buffer.size();
    bool mapped = false;
    WGPUBufferMapCallbackInfo callback{};
    callback.mode = WGPUCallbackMode_AllowSpontaneous;
    callback.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void * userdata1, void *) {
        *static_cast<bool *>(userdata1) = status == WGPUMapAsyncStatus_Success;
    };
    callback.userdata1 = &mapped;
    wgpuBufferMapAsync(buffer.handle(), WGPUMapMode_Read, 0, size, callback);
    context_.wait();
    if (!mapped) throw std::runtime_error("failed to map GPU buffer");
    std::vector<uint8_t> result(static_cast<size_t>(size));
    std::memcpy(result.data(), wgpuBufferGetConstMappedRange(buffer.handle(), 0, size), result.size());
    wgpuBufferUnmap(buffer.handle());
    return result;
}

GpuPipeline GpuResources::compile(std::string_view code, std::string_view label) {
    WGPUShaderSourceWGSL wgsl{};
    wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
    wgsl.code = {code.data(), code.size()};
    WGPUShaderModuleDescriptor module_descriptor{};
    module_descriptor.nextInChain = &wgsl.chain;
    module_descriptor.label = {label.data(), label.size()};
    WGPUShaderModule module = wgpuDeviceCreateShaderModule(context_.device(), &module_descriptor);
    WGPUComputePipelineDescriptor descriptor{};
    descriptor.compute.module = module;
    descriptor.compute.entryPoint = {"main", WGPU_STRLEN};
    WGPUComputePipeline pipeline = wgpuDeviceCreateComputePipeline(context_.device(), &descriptor);
    wgpuShaderModuleRelease(module);
    if (!pipeline) throw std::runtime_error("failed to compile WGSL pipeline " + std::string(label));
    return GpuPipeline(pipeline);
}

WGPUBindGroup GpuResources::bind(const GpuPipeline & pipeline, std::span<const BufferBinding> buffers) {
    std::vector<WGPUBindGroupEntry> entries(buffers.size());
    for (size_t i = 0; i < buffers.size(); ++i) {
        if (!buffers[i].buffer) throw std::runtime_error("null GPU buffer binding");
        entries[i].binding = static_cast<uint32_t>(i);
        entries[i].buffer = buffers[i].buffer->handle();
        entries[i].offset = buffers[i].offset;
        entries[i].size = buffers[i].size;
    }
    WGPUBindGroupLayout layout = wgpuComputePipelineGetBindGroupLayout(pipeline.handle(), 0);
    WGPUBindGroupDescriptor descriptor{};
    descriptor.layout = layout;
    descriptor.entryCount = entries.size();
    descriptor.entries = entries.data();
    WGPUBindGroup group = wgpuDeviceCreateBindGroup(context_.device(), &descriptor);
    wgpuBindGroupLayoutRelease(layout);
    if (!group) throw std::runtime_error("failed to create WebGPU bind group");
    return group;
}

void GpuResources::dispatch(WGPUCommandEncoder encoder, const GpuPipeline & pipeline, WGPUBindGroup group, uint32_t x, uint32_t y, uint32_t z) {
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, nullptr);
    wgpuComputePassEncoderSetPipeline(pass, pipeline.handle());
    wgpuComputePassEncoderSetBindGroup(pass, 0, group, 0, nullptr);
    wgpuComputePassEncoderDispatchWorkgroups(pass, x, y, z);
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);
}

ShaderLibrary::ShaderLibrary(GpuResources & gpu, const std::filesystem::path & directory) {
    const json manifest = json::parse(read_text(directory / "manifest.json"));
    for (const auto & item : manifest.at("shaders")) {
        const std::string file = item.at("file");
        const std::string hash = item.at("sha256");
        pipelines_.emplace(hash, gpu.compile(read_text(directory / file), file));
    }
    for (auto it = manifest.at("catalog").begin(); it != manifest.at("catalog").end(); ++it) catalog_.emplace(it.key(), it.value().get<std::string>());
}

const GpuPipeline & ShaderLibrary::get_key(const std::string & key) const {
    const auto found = catalog_.find(key);
    if (found == catalog_.end()) throw std::runtime_error("Mach shader key not found: " + key);
    return get(found->second);
}

const GpuPipeline & ShaderLibrary::get(const std::string & sha256) const {
    const auto found = pipelines_.find(sha256);
    if (found == pipelines_.end()) throw std::runtime_error("Mach shader not found: " + sha256);
    return found->second;
}
