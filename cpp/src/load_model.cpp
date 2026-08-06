#include "gpu_resources.h"
#include "inference.h"
#include "model.h"
#include "webgpu_context.h"

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

int main(int argc, char ** argv) try {
    if (argc < 3) throw std::runtime_error("usage: mach1-load-model BACKEND MODEL_DIR [SHADER_DIR]");
    const std::string backend = argv[1];
    WebGpuContext context(backend == "vulkan" ? GpuBackend::vulkan : backend == "d3d12" ? GpuBackend::d3d12 : throw std::runtime_error("backend must be d3d12 or vulkan"));
    GpuResources gpu(context);
    std::unique_ptr<ShaderLibrary> shaders;
    if (argc >= 4) {
        shaders = std::make_unique<ShaderLibrary>(gpu, argv[3]);
        std::cerr << "Compiled " << shaders->size() << " model shaders" << std::endl;
    }
    MachModel model(gpu, argv[2]);
    model.load_globals();
    model.load_layers(32768);
    model.load_experts();
    model.load_head_and_embedding();
    model.allocate_scratch(32768);
    if (shaders) {
        MachInference inference(gpu, *shaders, model);
        const uint32_t next = inference.step(198, 0, 0.0f, 1.0f);
        std::cerr << "newline -> token " << next << std::endl;
    }
    std::cerr << "Adapter: " << context.adapter_name() << std::endl;
    return 0;
} catch (const std::exception & error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
}
