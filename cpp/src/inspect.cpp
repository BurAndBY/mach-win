#include "safetensors.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>

int main(int argc, char ** argv) try {
    if (argc < 2) throw std::runtime_error("usage: mach1-inspect FILE.safetensors [TENSOR]");
    const SafetensorsFile file(argv[1]);
    size_t sidecar_count = 0;
    for (const auto & [name, info] : file.tensors()) sidecar_count += info.sidecar;
    std::cout << file.path().string() << '\n';
    std::cout << "tensors: " << file.tensors().size() << " (sidecar: " << sidecar_count << ")\n";
    std::cout << "metadata entries: " << file.metadata().size() << '\n';
    if (argc >= 3 && std::string_view(argv[2]) == "--list") {
        std::vector<std::string> names;
        names.reserve(file.tensors().size());
        for (const auto & [name, info] : file.tensors()) if (name != "__zsc__") names.push_back(name);
        std::sort(names.begin(), names.end());
        for (const auto & name : names) {
            const auto & info = file.tensor(name);
            std::cout << name << " " << info.dtype << " [";
            for (size_t i = 0; i < info.shape.size(); ++i) std::cout << (i ? "," : "") << info.shape[i];
            std::cout << "]\n";
        }
        return 0;
    }
    if (argc >= 3) {
        const auto & info = file.tensor(argv[2]);
        std::cout << argv[2] << ": " << info.dtype << " [";
        for (size_t i = 0; i < info.shape.size(); ++i) std::cout << (i ? ", " : "") << info.shape[i];
        std::cout << "] " << info.size << " bytes" << (info.sidecar ? " (zstd sidecar)" : "") << '\n';
        if (!info.sidecar) {
            const auto bytes = file.read_raw(argv[2]);
            uint64_t checksum = 14695981039346656037ull;
            for (const uint8_t byte : bytes) checksum = (checksum ^ byte) * 1099511628211ull;
            std::cout << "fnv1a64: " << std::hex << checksum << std::dec << '\n';
        }
    }
    return 0;
} catch (const std::exception & error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
}
