#pragma once

#include <webgpu/webgpu.h>
#ifndef MACH1_USE_DAWN
#include <webgpu/wgpu.h>
#endif

#include <string>

enum class GpuBackend {
    default_backend,
    d3d12,
    vulkan,
};

class WebGpuContext {
public:
    explicit WebGpuContext(GpuBackend backend);
    ~WebGpuContext();

    WebGpuContext(const WebGpuContext &) = delete;
    WebGpuContext & operator=(const WebGpuContext &) = delete;

    WGPUDevice device() const { return device_; }
    WGPUQueue queue() const { return queue_; }
    const std::string & adapter_name() const { return adapter_name_; }
    bool supports_subgroups() const { return supports_subgroups_; }
    void wait();

private:
    WGPUInstance instance_ = nullptr;
    WGPUAdapter adapter_ = nullptr;
    WGPUDevice device_ = nullptr;
    WGPUQueue queue_ = nullptr;
    std::string adapter_name_;
    bool supports_subgroups_ = false;
};
