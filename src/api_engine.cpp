#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "gpu_resources.h"
#include "inference.h"
#include "model.h"
#include "runtime_options.h"
#include "tokenizer.h"
#include "webgpu_context.h"

#include <nlohmann/json.hpp>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

#include <algorithm>
#include <chrono>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

using json = nlohmann::json;

namespace {

constexpr const char * model_id = "mach-1-small";
constexpr const char * default_system = "You are Mach-1 Small, running privately on the user's local GPU. Follow the user's requested format and level of detail.";

struct Generation {
    std::string text;
    uint32_t prompt_tokens = 0;
    uint32_t completion_tokens = 0;
    std::string finish_reason = "stop";
};

std::string take_complete_utf8(std::string & pending, bool flush = false) {
    size_t complete = 0;
    for (size_t i = 0; i < pending.size();) {
        const unsigned char lead = static_cast<unsigned char>(pending[i]);
        const size_t length = lead < 0x80 ? 1 : (lead & 0xe0) == 0xc0 ? 2 : (lead & 0xf0) == 0xe0 ? 3 : (lead & 0xf8) == 0xf0 ? 4 : 1;
        if (i + length > pending.size() && !flush) break;
        i += std::min(length, pending.size() - i);
        complete = i;
    }
    std::string result = pending.substr(0, complete);
    pending.erase(0, complete);
    return result;
}

std::string identifier(const char * prefix) {
    static std::mt19937_64 random(std::random_device{}());
    std::ostringstream stream;
    stream << prefix << '-' << std::hex << std::setfill('0') << std::setw(16) << random() << std::setw(16) << random();
    return stream.str();
}

std::string prompt_from_messages(json messages) {
    std::string prompt;
    for (const auto & message : messages) {
        std::string role = message.value("role", "");
        if (role == "developer") role = "system";
        if (role != "system" && role != "user" && role != "assistant" && role != "tool") continue;
        std::string content;
        if (message.contains("content") && message["content"].is_string()) content = message["content"].get<std::string>();
        if (role == "assistant" && content.empty() && message.contains("tool_calls")) content = message["tool_calls"].dump();
        if (role == "tool") {
            content = "Tool result (" + message.value("name", message.value("tool_call_id", "unknown")) + "): " + content;
            role = "user";
        }
        prompt += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
    }
    return prompt + "<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

json with_tool_instruction(const json & body) {
    json messages = body.at("messages");
    if (!body.contains("tools") || !body["tools"].is_array() || body["tools"].empty() || body.value("tool_choice", json()) == "none") return messages;
    json functions = json::array();
    for (const auto & tool : body["tools"]) if (tool.value("type", "") == "function" && tool.contains("function")) functions.push_back(tool["function"]);
    if (functions.empty()) return messages;
    std::string forced;
    if (body.contains("tool_choice") && body["tool_choice"].is_object()) forced = body["tool_choice"].value("function", json::object()).value("name", "");
    const bool required = body.value("tool_choice", json()) == "required" || !forced.empty();
    std::string instruction = "You have these functions:\n" + functions.dump() + "\n";
    instruction += required ? "Call " + (forced.empty() ? std::string("the best function") : "the function " + forced) + " for the user's request. "
                            : "Call a function only when useful; otherwise answer normally. ";
    instruction += "When calling a function, reply with only one JSON object shaped as {\"name\":\"function_name\",\"arguments\":{...}}.";
    messages.insert(messages.begin(), json{{"role", "system"}, {"content", instruction}});
    return messages;
}

json parse_tool_call(const std::string & text, const json & tools) {
    auto begin = text.find('{');
    auto end = text.rfind('}');
    if (begin == std::string::npos || end <= begin) return nullptr;
    json parsed;
    try { parsed = json::parse(text.substr(begin, end - begin + 1)); } catch (...) { return nullptr; }
    if (!parsed.contains("name") || !parsed["name"].is_string() || !parsed.contains("arguments") || !parsed["arguments"].is_object()) return nullptr;
    const std::string name = parsed["name"];
    bool allowed = false;
    for (const auto & tool : tools) if (tool.value("type", "") == "function" && tool.value("function", json::object()).value("name", "") == name) allowed = true;
    if (!allowed) return nullptr;
    return {{"id", identifier("call")}, {"type", "function"}, {"function", {{"name", name}, {"arguments", parsed["arguments"].dump()}}}};
}

#ifdef _WIN32
void send_all(SOCKET socket, const std::string & data) {
    size_t offset = 0;
    while (offset < data.size()) {
        const int sent = send(socket, data.data() + offset, static_cast<int>(std::min<size_t>(data.size() - offset, INT_MAX)), 0);
        if (sent <= 0) throw std::runtime_error("client disconnected");
        offset += sent;
    }
}

std::string status_text(int status) { return status == 200 ? "OK" : status == 204 ? "No Content" : status == 400 ? "Bad Request" : "Not Found"; }

void send_json(SOCKET socket, int status, const json & value) {
    const std::string body = value.dump();
    std::ostringstream headers;
    headers << "HTTP/1.1 " << status << ' ' << status_text(status) << "\r\nContent-Type: application/json; charset=utf-8\r\n"
            << "Access-Control-Allow-Origin: *\r\nContent-Length: " << body.size() << "\r\nConnection: close\r\n\r\n";
    send_all(socket, headers.str() + body);
}

struct HttpRequest { std::string method, path, body; };

HttpRequest receive_request(SOCKET socket) {
    std::string raw;
    char buffer[8192];
    size_t header_end = std::string::npos;
    while ((header_end = raw.find("\r\n\r\n")) == std::string::npos) {
        const int count = recv(socket, buffer, sizeof(buffer), 0);
        if (count <= 0) throw std::runtime_error("incomplete HTTP request");
        raw.append(buffer, count);
        if (raw.size() > 1024 * 1024) throw std::runtime_error("request too large");
    }
    std::istringstream headers(raw.substr(0, header_end));
    HttpRequest request;
    std::string version;
    headers >> request.method >> request.path >> version;
    size_t content_length = 0;
    std::string line;
    std::getline(headers, line);
    while (std::getline(headers, line)) {
        std::transform(line.begin(), line.end(), line.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        if (line.starts_with("content-length:")) content_length = std::stoull(line.substr(15));
    }
    request.body = raw.substr(header_end + 4);
    while (request.body.size() < content_length) {
        const int count = recv(socket, buffer, sizeof(buffer), 0);
        if (count <= 0) throw std::runtime_error("incomplete HTTP body");
        request.body.append(buffer, count);
    }
    request.body.resize(content_length);
    return request;
}
#endif

}

int main(int argc, char ** argv) try {
#ifndef _WIN32
    throw std::runtime_error("the native HTTP server currently requires Windows");
#else
    const RuntimeOptions options = parse_runtime_options(argc, argv, true);
    if (options.help) {
        std::cout << "usage: mach1-api-engine [--host ADDRESS] [--port N] [--backend d3d12|vulkan]\n"
                     "                        [--model-dir PATH] [--shader-dir PATH]\n"
                     "                        [--context-length 2..32768] [--max-tokens N]\n";
        return 0;
    }
    WebGpuContext context(options.backend == "vulkan" ? GpuBackend::vulkan : GpuBackend::d3d12);
    GpuResources gpu(context);
    ShaderLibrary shaders(gpu, options.shader_dir);
    MachModel model(gpu, options.model_dir);
    model.load_globals(); model.load_layers(32768); model.load_experts(); model.load_head_and_embedding(); model.allocate_scratch(32768);
    Tokenizer tokenizer(options.model_dir / "tokenizer.json");
    MachInference inference(gpu, shaders, model);

    const auto generate = [&](const std::string & prompt, uint32_t requested, float temperature, float top_p,
                              const std::function<void(const std::string &)> & on_token) {
        const auto prompt_ids = tokenizer.encode(prompt);
        if (prompt_ids.empty() || prompt_ids.size() + 1 >= options.context_length) throw std::runtime_error("prompt exceeds context-length");
        const uint32_t limit = std::min<uint32_t>({requested, options.max_tokens, options.context_length - static_cast<uint32_t>(prompt_ids.size()) - 1});
        inference.reset();
        uint32_t next = 0;
        for (uint32_t position = 0; position < prompt_ids.size(); ++position) next = inference.step(prompt_ids[position], position, temperature, top_p);
        Generation result; result.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
        std::string pending;
        for (; result.completion_tokens < limit; ++result.completion_tokens) {
            if (next == 248044 || next == 248046) break;
            pending += tokenizer.decode(next);
            const std::string piece = take_complete_utf8(pending);
            if (!piece.empty()) { result.text += piece; on_token(piece); }
            if (result.completion_tokens + 1 >= limit) {
                ++result.completion_tokens;
                break;
            }
            next = inference.step(next, static_cast<uint32_t>(prompt_ids.size()) + result.completion_tokens, temperature, top_p);
        }
        const std::string tail = take_complete_utf8(pending, true);
        if (!tail.empty()) { result.text += tail; on_token(tail); }
        if (result.completion_tokens == limit) result.finish_reason = "length";
        return result;
    };

    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) throw std::runtime_error("WSAStartup failed");
    SOCKET server = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (server == INVALID_SOCKET) throw std::runtime_error("socket failed");
    sockaddr_in address{}; address.sin_family = AF_INET; address.sin_port = htons(options.port);
    if (inet_pton(AF_INET, options.host.c_str(), &address.sin_addr) != 1) throw std::runtime_error("host must be an IPv4 address");
    if (bind(server, reinterpret_cast<sockaddr *>(&address), sizeof(address)) == SOCKET_ERROR || listen(server, 8) == SOCKET_ERROR) throw std::runtime_error("failed to listen");
    std::cerr << "OpenAI API: http://" << options.host << ':' << options.port << "/v1 (" << context.adapter_name()
              << ", context " << options.context_length << ", max output " << options.max_tokens << ")\n";

    for (;;) {
        SOCKET client = accept(server, nullptr, nullptr);
        if (client == INVALID_SOCKET) continue;
        try {
            const HttpRequest request = receive_request(client);
            if (request.method == "OPTIONS") {
                send_all(client, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: authorization, content-type\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            } else if (request.method == "GET" && request.path == "/v1/models") {
                send_json(client, 200, {{"object", "list"}, {"data", json::array({{{"id", model_id}, {"object", "model"}, {"created", 0}, {"owned_by", "syzygy-research"}}})}});
            } else if (request.method == "POST" && request.path == "/v1/chat/completions") {
                const json body = json::parse(request.body);
                if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) throw std::runtime_error("messages must be a non-empty array");
                json messages = with_tool_instruction(body);
                bool has_system = false;
                for (const auto & message : messages) if (message.value("role", "") == "system" || message.value("role", "") == "developer") has_system = true;
                if (!has_system) messages.insert(messages.begin(), json{{"role", "system"}, {"content", default_system}});
                const bool stream = body.value("stream", false);
                const bool has_tools = body.contains("tools") && body["tools"].is_array() && !body["tools"].empty();
                const uint32_t requested = body.value("max_completion_tokens", body.value("max_tokens", options.max_tokens));
                const float temperature = body.value("temperature", 0.7f), top_p = body.value("top_p", 0.9f);
                const std::string id = identifier("chatcmpl");
                const auto created = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
                if (stream) {
                    send_all(client, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
                    const auto event = [&](const json & value) { send_all(client, "data: " + value.dump() + "\n\n"); };
                    event({{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model_id}, {"choices", json::array({{{"index", 0}, {"delta", {{"role", "assistant"}}}, {"finish_reason", nullptr}}})}});
                    Generation result = generate(prompt_from_messages(messages), requested, temperature, top_p, [&](const std::string & piece) {
                        if (!has_tools) event({{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model_id}, {"choices", json::array({{{"index", 0}, {"delta", {{"content", piece}}}, {"finish_reason", nullptr}}})}});
                    });
                    json tool_call = has_tools ? parse_tool_call(result.text, body["tools"]) : json(nullptr);
                    if (!tool_call.is_null()) {
                        json indexed = tool_call; indexed["index"] = 0;
                        event({{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model_id}, {"choices", json::array({{{"index", 0}, {"delta", {{"tool_calls", json::array({indexed})}}}, {"finish_reason", nullptr}}})}});
                        result.finish_reason = "tool_calls";
                    } else if (has_tools && !result.text.empty()) event({{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model_id}, {"choices", json::array({{{"index", 0}, {"delta", {{"content", result.text}}}, {"finish_reason", nullptr}}})}});
                    if (body.value("stream_options", json::object()).value("include_usage", false)) event({{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model_id}, {"choices", json::array()}, {"usage", {{"prompt_tokens", result.prompt_tokens}, {"completion_tokens", result.completion_tokens}, {"total_tokens", result.prompt_tokens + result.completion_tokens}}}});
                    event({{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", model_id}, {"choices", json::array({{{"index", 0}, {"delta", json::object()}, {"finish_reason", result.finish_reason}}})}});
                    send_all(client, "data: [DONE]\n\n");
                } else {
                    Generation result = generate(prompt_from_messages(messages), requested, temperature, top_p, [](const std::string &) {});
                    json tool_call = has_tools ? parse_tool_call(result.text, body["tools"]) : json(nullptr);
                    json message = tool_call.is_null() ? json{{"role", "assistant"}, {"content", result.text}}
                                                       : json{{"role", "assistant"}, {"content", nullptr}, {"tool_calls", json::array({tool_call})}};
                    if (!tool_call.is_null()) result.finish_reason = "tool_calls";
                    send_json(client, 200, {{"id", id}, {"object", "chat.completion"}, {"created", created}, {"model", model_id},
                        {"choices", json::array({{{"index", 0}, {"message", message}, {"finish_reason", result.finish_reason}}})},
                        {"usage", {{"prompt_tokens", result.prompt_tokens}, {"completion_tokens", result.completion_tokens}, {"total_tokens", result.prompt_tokens + result.completion_tokens}}}});
                }
            } else send_json(client, 404, {{"error", {{"message", "Not found"}, {"type", "invalid_request_error"}}}});
        } catch (const std::exception & error) {
            try { send_json(client, 400, {{"error", {{"message", error.what()}, {"type", "invalid_request_error"}}}}); } catch (...) {}
        }
        closesocket(client);
    }
#endif
} catch (const std::exception & error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
}
