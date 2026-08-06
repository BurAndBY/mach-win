#include "gpu_resources.h"
#include "inference.h"
#include "model.h"
#include "runtime_options.h"
#include "tokenizer.h"
#include "webgpu_context.h"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#include <windows.h>
#endif

namespace {
void configure_utf8_console() {
#ifdef _WIN32
    // Tokenizer output is UTF-8. Windows consoles otherwise commonly decode
    // the three-byte UTF-8 sequence for punctuation as an ANSI code page.
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
}
}

int main(int argc, char ** argv) try {
    configure_utf8_console();
    const RuntimeOptions options = parse_runtime_options(argc, argv, false);
    if (options.help) {
        std::cout << "usage: mach1-chat [--backend d3d12|vulkan] [--model-dir PATH] [--shader-dir PATH]\n"
                     "                  [--context-length 2..32768] [--max-tokens N]\n";
        return 0;
    }
    WebGpuContext context(options.backend == "vulkan" ? GpuBackend::vulkan : GpuBackend::d3d12);
    GpuResources gpu(context);
    ShaderLibrary shaders(gpu, options.shader_dir);
    MachModel model(gpu, options.model_dir);
    model.load_globals();
    model.load_layers(32768);
    model.load_experts();
    model.load_head_and_embedding();
    model.allocate_scratch(32768);
    Tokenizer tokenizer(options.model_dir / "tokenizer.json");
    MachInference inference(gpu, shaders, model);
    std::cerr << "Ready on " << context.adapter_name() << std::endl;

    const std::string system = "You are Mach-1 Small, running privately on the user's local GPU. Follow the user's requested format and level of detail.";
    std::string user;
    while (std::cout << "\nyou> " && std::getline(std::cin, user)) {
        if (user == "/quit" || user == "/exit") break;
        if (user.empty()) continue;
        inference.reset();
        const std::string prompt = "<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n" + user
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        const auto prompt_ids = tokenizer.encode(prompt);
        uint32_t next = 0;
        const auto prefill_started = std::chrono::steady_clock::now();
        for (uint32_t position = 0; position < prompt_ids.size(); ++position) next = inference.step(prompt_ids[position], position, 0.7f, 0.9f);
        const double prefill_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - prefill_started).count();
        std::cout << "mach> " << std::flush;
        const auto decode_started = std::chrono::steady_clock::now();
        uint32_t generated = 0;
        for (; generated < options.max_tokens && prompt_ids.size() + generated + 1 < options.context_length; ++generated) {
            if (next == 248044 || next == 248046) break;
            std::cout << tokenizer.decode(next) << std::flush;
            if (generated + 1 >= options.max_tokens || prompt_ids.size() + generated + 2 >= options.context_length) {
                ++generated;
                break;
            }
            next = inference.step(next, static_cast<uint32_t>(prompt_ids.size() + generated), 0.7f, 0.9f);
        }
        const double decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - decode_started).count();
        std::cout << "\n[" << generated << " tokens, " << generated / decode_seconds << " tok/s; prefill "
                  << prompt_ids.size() / prefill_seconds << " tok/s]\n";
    }
    return 0;
} catch (const std::exception & error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
}
