#include "webgpu_context.h"

#include <array>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

constexpr std::string_view shader = R"(
@group(0) @binding(0) var<storage, read_write> values: array<u32>;

@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    values[id.x] = values[id.x] * 2u + 1u;
}
)";

GpuBackend parse_backend(int argc, char ** argv) {
    if (argc < 2) return GpuBackend::default_backend;
    const std::string_view value(argv[1]);
    if (value == "d3d12") return GpuBackend::d3d12;
    if (value == "vulkan") return GpuBackend::vulkan;
    throw std::runtime_error("backend must be d3d12 or vulkan");
}

}

int main(int argc, char ** argv) try {
    WebGpuContext gpu(parse_backend(argc, argv));
    std::cerr << "Adapter: " << gpu.adapter_name() << '\n';

    std::array<uint32_t, 4> input{1, 2, 3, 4};
    WGPUBufferDescriptor storage_desc{};
    storage_desc.size = sizeof(input);
    storage_desc.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc;
    WGPUBuffer storage = wgpuDeviceCreateBuffer(gpu.device(), &storage_desc);
    wgpuQueueWriteBuffer(gpu.queue(), storage, 0, input.data(), sizeof(input));

    WGPUShaderSourceWGSL wgsl{};
    wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
    wgsl.code = {shader.data(), shader.size()};
    WGPUShaderModuleDescriptor shader_desc{};
    shader_desc.nextInChain = &wgsl.chain;
    WGPUShaderModule module = wgpuDeviceCreateShaderModule(gpu.device(), &shader_desc);

    WGPUComputePipelineDescriptor pipeline_desc{};
    pipeline_desc.compute.module = module;
    pipeline_desc.compute.entryPoint = {"main", WGPU_STRLEN};
    WGPUComputePipeline pipeline = wgpuDeviceCreateComputePipeline(gpu.device(), &pipeline_desc);
    WGPUBindGroupLayout layout = wgpuComputePipelineGetBindGroupLayout(pipeline, 0);
    WGPUBindGroupEntry entry{};
    entry.binding = 0;
    entry.buffer = storage;
    entry.size = sizeof(input);
    WGPUBindGroupDescriptor bind_desc{};
    bind_desc.layout = layout;
    bind_desc.entryCount = 1;
    bind_desc.entries = &entry;
    WGPUBindGroup bind_group = wgpuDeviceCreateBindGroup(gpu.device(), &bind_desc);

    WGPUBufferDescriptor read_desc{};
    read_desc.size = sizeof(input);
    read_desc.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
    WGPUBuffer readback = wgpuDeviceCreateBuffer(gpu.device(), &read_desc);
    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(gpu.device(), nullptr);
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(encoder, nullptr);
    wgpuComputePassEncoderSetPipeline(pass, pipeline);
    wgpuComputePassEncoderSetBindGroup(pass, 0, bind_group, 0, nullptr);
    wgpuComputePassEncoderDispatchWorkgroups(pass, 1, 1, 1);
    wgpuComputePassEncoderEnd(pass);
    wgpuCommandEncoderCopyBufferToBuffer(encoder, storage, 0, readback, 0, sizeof(input));
    WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
    wgpuQueueSubmit(gpu.queue(), 1, &commands);

    struct MapResult { bool done = false; bool success = false; } mapped;
    WGPUBufferMapCallbackInfo map_callback{};
    map_callback.mode = WGPUCallbackMode_AllowSpontaneous;
    map_callback.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void * userdata1, void *) {
        auto & result = *static_cast<MapResult *>(userdata1);
        result.success = status == WGPUMapAsyncStatus_Success;
        result.done = true;
    };
    map_callback.userdata1 = &mapped;
    wgpuBufferMapAsync(readback, WGPUMapMode_Read, 0, sizeof(input), map_callback);
    gpu.wait();
    if (!mapped.success) throw std::runtime_error("failed to map GPU readback buffer");
    std::array<uint32_t, 4> output{};
    std::memcpy(output.data(), wgpuBufferGetConstMappedRange(readback, 0, sizeof(output)), sizeof(output));
    wgpuBufferUnmap(readback);
    const std::array<uint32_t, 4> expected{3, 5, 7, 9};
    if (output != expected) throw std::runtime_error("WGSL output did not match expected values");
    std::cerr << "WGSL dispatch passed: 3 5 7 9\n";

    wgpuCommandBufferRelease(commands);
    wgpuComputePassEncoderRelease(pass);
    wgpuCommandEncoderRelease(encoder);
    wgpuBufferRelease(readback);
    wgpuBindGroupRelease(bind_group);
    wgpuBindGroupLayoutRelease(layout);
    wgpuComputePipelineRelease(pipeline);
    wgpuShaderModuleRelease(module);
    wgpuBufferRelease(storage);
    return 0;
} catch (const std::exception & error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
}
