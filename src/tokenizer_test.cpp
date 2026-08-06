#include "tokenizer.h"

#include <iostream>
#include <stdexcept>

int main(int argc, char ** argv) try {
    if (argc < 3) throw std::runtime_error("usage: mach1-tokenize TOKENIZER_JSON TEXT");
    Tokenizer tokenizer(argv[1]);
    const auto ids = tokenizer.encode(argv[2]);
    for (uint32_t id : ids) std::cout << id << ' ';
    std::cout << '\n' << tokenizer.decode(ids) << '\n';
    return 0;
} catch (const std::exception & error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
}
