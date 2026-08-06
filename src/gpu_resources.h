#pragma once

#include "webgpu_context.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

class GpuBuffer {
public:
    GpuBuffer() = default;
    GpuBuffer(WGPUBuffer handle, uint64_t size) : handle_(handle), size_(size) {}
    ~GpuBuffer();
    GpuBuffer(GpuBuffer && other) noexcept;
    GpuBuffer & operator=(GpuBuffer && other) noexcept;
    GpuBuffer(const GpuBuffer &) = delete;
    GpuBuffer & operator=(const GpuBuffer &) = delete;

    WGPUBuffer handle() const { return handle_; }
    uint64_t size() const { return size_; }

private:
    WGPUBuffer handle_ = nullptr;
    uint64_t size_ = 0;
};

class GpuPipeline {
public:
    GpuPipeline() = default;
    explicit GpuPipeline(WGPUComputePipeline handle) : handle_(handle) {}
    ~GpuPipeline();
    GpuPipeline(GpuPipeline && other) noexcept;
    GpuPipeline & operator=(GpuPipeline && other) noexcept;
    GpuPipeline(const GpuPipeline &) = delete;
    GpuPipeline & operator=(const GpuPipeline &) = delete;

    WGPUComputePipeline handle() const { return handle_; }

private:
    WGPUComputePipeline handle_ = nullptr;
};

struct BufferBinding {
    const GpuBuffer * buffer;
    uint64_t offset = 0;
    uint64_t size = WGPU_WHOLE_SIZE;
};

class GpuResources {
public:
    explicit GpuResources(WebGpuContext & context) : context_(context) {}

    GpuBuffer upload(std::span<const uint8_t> bytes, WGPUBufferUsage usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc);
    GpuBuffer allocate(uint64_t size, WGPUBufferUsage usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc);
    GpuBuffer concatenate(std::span<const GpuBuffer * const> buffers);
    std::vector<uint8_t> readback(const GpuBuffer & buffer, uint64_t offset = 0, uint64_t size = WGPU_WHOLE_SIZE);
    std::vector<uint8_t> map_read(GpuBuffer & buffer, uint64_t size = WGPU_WHOLE_SIZE);
    GpuPipeline compile(std::string_view code, std::string_view label = {});
    WGPUBindGroup bind(const GpuPipeline & pipeline, std::span<const BufferBinding> buffers);
    void dispatch(WGPUCommandEncoder encoder, const GpuPipeline & pipeline, WGPUBindGroup group, uint32_t x, uint32_t y = 1, uint32_t z = 1);
    WGPUDevice device() const { return context_.device(); }
    WGPUQueue queue() const { return context_.queue(); }
    void wait() const {
        wgpuQueueSubmit(context_.queue(), 0, nullptr);
        context_.wait();
    }

private:
    WebGpuContext & context_;
};

class ShaderLibrary {
public:
    ShaderLibrary(GpuResources & gpu, const std::filesystem::path & directory);
    const GpuPipeline & get(const std::string & sha256) const;
    const GpuPipeline & get_key(const std::string & key) const;
    size_t size() const { return pipelines_.size(); }

private:
    std::unordered_map<std::string, GpuPipeline> pipelines_;
    std::unordered_map<std::string, std::string> catalog_;
};
