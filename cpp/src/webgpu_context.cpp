#include "webgpu_context.h"

#ifdef MACH1_USE_DAWN
#include <dawn/native/DawnNative.h>
#endif

#include <stdexcept>
#include <cstdio>

namespace {

WGPUBackendType backend_type(GpuBackend backend) {
    switch (backend) {
        case GpuBackend::d3d12: return WGPUBackendType_D3D12;
        case GpuBackend::vulkan: return WGPUBackendType_Vulkan;
        default: return WGPUBackendType_Undefined;
    }
}

std::string from_view(WGPUStringView view) {
    return view.data ? std::string(view.data, view.length) : std::string();
}

}

WebGpuContext::WebGpuContext(GpuBackend backend) {
    WGPUInstanceDescriptor instance_desc{};
    instance_desc.nextInChain = nullptr;
    instance_ = wgpuCreateInstance(&instance_desc);
    if (!instance_) throw std::runtime_error("failed to create WebGPU instance");

    WGPURequestAdapterOptions adapter_options{};
    adapter_options.nextInChain = nullptr;
    adapter_options.backendType = backend_type(backend);
    adapter_options.powerPreference = WGPUPowerPreference_HighPerformance;

    WGPURequestAdapterCallbackInfo adapter_callback{};
    adapter_callback.mode = WGPUCallbackMode_AllowSpontaneous;
    adapter_callback.callback = [](WGPURequestAdapterStatus status, WGPUAdapter adapter, WGPUStringView message, void * userdata1, void *) {
        auto * target = static_cast<WGPUAdapter *>(userdata1);
        if (status == WGPURequestAdapterStatus_Success) *target = adapter;
    };
    adapter_callback.userdata1 = &adapter_;
    wgpuInstanceRequestAdapter(instance_, &adapter_options, adapter_callback);
    if (!adapter_) throw std::runtime_error("failed to find requested WebGPU adapter");

    WGPUAdapterInfo info{};
    if (wgpuAdapterGetInfo(adapter_, &info) == WGPUStatus_Success) {
        adapter_name_ = from_view(info.device);
        if (adapter_name_.empty()) adapter_name_ = from_view(info.description);
        wgpuAdapterInfoFreeMembers(info);
    }

    WGPULimits required_limits = WGPU_LIMITS_INIT;
    WGPULimits supported_limits = WGPU_LIMITS_INIT;
    if (wgpuAdapterGetLimits(adapter_, &supported_limits) != WGPUStatus_Success) {
        throw std::runtime_error("failed to query WebGPU adapter limits");
    }
    required_limits.maxBufferSize = supported_limits.maxBufferSize;
    required_limits.maxStorageBufferBindingSize = supported_limits.maxStorageBufferBindingSize;
    required_limits.maxComputeWorkgroupStorageSize = supported_limits.maxComputeWorkgroupStorageSize;

    WGPUDeviceDescriptor device_desc = WGPU_DEVICE_DESCRIPTOR_INIT;
    device_desc.label = {"mach1-device", WGPU_STRLEN};
    device_desc.requiredLimits = &required_limits;
    WGPUFeatureName required_features[1];
    supports_subgroups_ = wgpuAdapterHasFeature(adapter_, WGPUFeatureName_Subgroups);
    if (supports_subgroups_) {
        required_features[0] = WGPUFeatureName_Subgroups;
        device_desc.requiredFeatureCount = 1;
        device_desc.requiredFeatures = required_features;
    }
    device_desc.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
    device_desc.deviceLostCallbackInfo.callback = [](WGPUDevice const *, WGPUDeviceLostReason reason, WGPUStringView message, void *, void *) {
        if (reason != WGPUDeviceLostReason_Destroyed && message.data) {
            fprintf(stderr, "WebGPU device lost: %.*s\n", static_cast<int>(message.length), message.data);
        }
    };
    device_desc.uncapturedErrorCallbackInfo.callback = [](WGPUDevice const *, WGPUErrorType, WGPUStringView message, void *, void *) {
        if (message.data) fprintf(stderr, "WebGPU error: %.*s\n", static_cast<int>(message.length), message.data);
    };
    device_desc.uncapturedErrorCallbackInfo.userdata1 = nullptr;
    WGPURequestDeviceCallbackInfo device_callback{};
    device_callback.mode = WGPUCallbackMode_AllowSpontaneous;
    device_callback.callback = [](WGPURequestDeviceStatus status, WGPUDevice device, WGPUStringView, void * userdata1, void *) {
        auto * target = static_cast<WGPUDevice *>(userdata1);
        if (status == WGPURequestDeviceStatus_Success) *target = device;
    };
    device_callback.userdata1 = &device_;
    wgpuAdapterRequestDevice(adapter_, &device_desc, device_callback);
    if (!device_) throw std::runtime_error("failed to create WebGPU device");
    queue_ = wgpuDeviceGetQueue(device_);
}

WebGpuContext::~WebGpuContext() {
    if (queue_) wgpuQueueRelease(queue_);
    if (device_) wgpuDeviceRelease(device_);
    if (adapter_) wgpuAdapterRelease(adapter_);
    if (instance_) wgpuInstanceRelease(instance_);
}

void WebGpuContext::wait() {
#ifdef MACH1_USE_DAWN
    // Tick completes submitted work and dispatches map callbacks in native Dawn.
    while (dawn::native::DeviceTick(device_)) {}
    dawn::native::InstanceProcessEvents(instance_);
#else
    wgpuDevicePoll(device_, true, nullptr);
#endif
}
