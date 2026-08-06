#include "webgpu_context.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

using json = nlohmann::json;

namespace {

GpuBackend parse_backend(const std::string & value) {
    if (value == "d3d12") return GpuBackend::d3d12;
    if (value == "vulkan") return GpuBackend::vulkan;
    throw std::runtime_error("backend must be d3d12 or vulkan");
}

std::string read_text(const std::filesystem::path & path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("failed to open " + path.string());
    std::ostringstream stream;
    stream << input.rdbuf();
    return stream.str();
}

struct ScopeResult {
    bool done = false;
    WGPUErrorType type = WGPUErrorType_NoError;
    std::string message;
};

ScopeResult pop_scope(WebGpuContext & gpu) {
    ScopeResult result;
    WGPUPopErrorScopeCallbackInfo callback{};
    callback.mode = WGPUCallbackMode_AllowSpontaneous;
    callback.callback = [](WGPUPopErrorScopeStatus status, WGPUErrorType type, WGPUStringView message, void * userdata1, void *) {
        auto & target = *static_cast<ScopeResult *>(userdata1);
        target.type = status == WGPUPopErrorScopeStatus_Success ? type : WGPUErrorType_Internal;
        if (message.data) target.message.assign(message.data, message.length);
        target.done = true;
    };
    callback.userdata1 = &result;
    wgpuDevicePopErrorScope(gpu.device(), callback);
    gpu.wait();
    if (!result.done) throw std::runtime_error("WebGPU error scope callback did not run");
    return result;
}

}

int main(int argc, char ** argv) try {
    if (argc < 3) throw std::runtime_error("usage: mach1-compile-shaders BACKEND SHADER_DIR");
    WebGpuContext gpu(parse_backend(argv[1]));
    const std::filesystem::path root(argv[2]);
    const json manifest = json::parse(read_text(root / "manifest.json"));
    size_t compiled = 0;
    for (const auto & item : manifest.at("shaders")) {
        const std::string file = item.at("file");
        const std::string code = read_text(root / file);
        wgpuDevicePushErrorScope(gpu.device(), WGPUErrorFilter_Validation);
        WGPUShaderSourceWGSL wgsl{};
        wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
        wgsl.code = {code.data(), code.size()};
        WGPUShaderModuleDescriptor module_desc{};
        module_desc.nextInChain = &wgsl.chain;
        module_desc.label = {file.data(), file.size()};
        WGPUShaderModule module = wgpuDeviceCreateShaderModule(gpu.device(), &module_desc);
        WGPUComputePipelineDescriptor pipeline_desc{};
        pipeline_desc.compute.module = module;
        pipeline_desc.compute.entryPoint = {"main", WGPU_STRLEN};
        WGPUComputePipeline pipeline = wgpuDeviceCreateComputePipeline(gpu.device(), &pipeline_desc);
        const ScopeResult error = pop_scope(gpu);
        if (pipeline) wgpuComputePipelineRelease(pipeline);
        if (module) wgpuShaderModuleRelease(module);
        if (error.type != WGPUErrorType_NoError) throw std::runtime_error(file + ": " + error.message);
        ++compiled;
    }
    std::cout << "Adapter: " << gpu.adapter_name() << '\n';
    std::cout << "Compiled " << compiled << " Mach-1 WGSL pipelines\n";
    return 0;
} catch (const std::exception & error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
}
