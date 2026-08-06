#pragma once

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>

struct RuntimeOptions {
    std::string backend = "d3d12";
    std::filesystem::path model_dir;
    std::filesystem::path shader_dir;
    uint32_t context_length = 32768;
    uint32_t max_tokens = 2048;
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    bool help = false;
};

inline RuntimeOptions parse_runtime_options(int argc, char ** argv, bool api) {
    const auto exe = std::filesystem::absolute(argv[0]);
    const auto root = exe.parent_path().parent_path().parent_path();
    RuntimeOptions options;
    options.model_dir = root / "hf-cache" / "mach1-local";
    options.shader_dir = root / "cpp" / "shaders";

    const auto take = [&](int & index, const std::string & argument, const std::string & name) {
        const std::string prefix = name + "=";
        if (argument.starts_with(prefix)) return argument.substr(prefix.size());
        if (argument == name && index + 1 < argc) return std::string(argv[++index]);
        return std::string();
    };
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--help" || argument == "-h") { options.help = true; continue; }
        std::string value;
        if (!(value = take(i, argument, "--backend")).empty()) options.backend = value;
        else if (!(value = take(i, argument, "--model-dir")).empty()) options.model_dir = value;
        else if (!(value = take(i, argument, "--shader-dir")).empty()) options.shader_dir = value;
        else if (!(value = take(i, argument, "--context-length")).empty()) options.context_length = std::stoul(value);
        else if (!(value = take(i, argument, "--max-tokens")).empty()) options.max_tokens = std::stoul(value);
        else if (api && !(value = take(i, argument, "--host")).empty()) options.host = value;
        else if (api && !(value = take(i, argument, "--port")).empty()) options.port = static_cast<uint16_t>(std::stoul(value));
        else throw std::runtime_error("unknown or incomplete argument: " + argument);
    }
    if (options.backend != "d3d12" && options.backend != "vulkan") throw std::runtime_error("backend must be d3d12 or vulkan");
    if (options.context_length < 2 || options.context_length > 32768) throw std::runtime_error("context-length must be between 2 and 32768");
    if (options.max_tokens < 1 || options.max_tokens >= options.context_length) throw std::runtime_error("max-tokens must be positive and smaller than context-length");
    if (api && options.port == 0) throw std::runtime_error("port must be between 1 and 65535");
    return options;
}
