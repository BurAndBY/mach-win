# Mach-1 Native Dawn Runtime

> [!IMPORTANT]
> **This repository is archived and no longer maintained.**
>
> Syzygy Research now maintains an official `llama.cpp` fork with native Mach-1 model support. Please use [**SyzygyResearch/llama.cpp-mach**](https://github.com/SyzygyResearch/llama.cpp-mach) instead.

A standalone C++ / Dawn WebGPU runtime for **Mach-1 Small**.

Runs directly on D3D12 or Vulkan from a local `hf-cache\mach1-local` snapshot with no Node.js dependency at runtime.

## Architecture

```mermaid
flowchart LR
  A["Local Snapshot<br/>hf-cache\mach1-local"] --> B["C++ Loader &amp; Tokenizer<br/>src/"]
  B --> C["48 Frozen WGSL Pipelines<br/>shaders/ (32k KV cache)"]
  C --> D["Standalone Dawn<br/>D3D12 / Vulkan"]
  D --> E["mach1-chat.exe<br/>Interactive CLI"]
  D --> F["mach1-api-engine.exe<br/>OpenAI HTTP + SSE"]
```

## Building

Use a **Visual Studio 2022 x64** developer shell. The tested Dawn SDK is installed at `cpp/vendor/dawn` (built from the `webgpu@0.4.0` revision):

```powershell
cmake -S . -B cpp/build-dawn -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build-dawn --target mach1-chat mach1-api-engine -j 8
```

The build automatically copies Dawn and `d3dcompiler_47.dll` beside the executables.

## Running

### Local Chat

```powershell
# Default: D3D12, hf-cache\mach1-local, shaders, 32768 context, 2048 max tokens
.\cpp\build-dawn\mach1-chat.exe

# Custom backend and limits
.\cpp\build-dawn\mach1-chat.exe `
  --backend vulkan `
  --context-length 8192 `
  --max-tokens 1024 `
  --model-dir hf-cache\mach1-local `
  --shader-dir shaders
```

### OpenAI-Compatible API

```powershell
.\cpp\build-dawn\mach1-api-engine.exe --port 8080

# With explicit runtime options
.\cpp\build-dawn\mach1-api-engine.exe `
  --context-length 32768 `
  --max-tokens 2048 `
  --host 127.0.0.1 `
  --port 8080
```

- **Endpoint:** `http://127.0.0.1:8080/v1` (no API key required)
- **Oh My Pi:** Configured in `%USERPROFILE%\.omp\agent\models.yml` as `my-custom-api/mach-1-small` (default role in `%USERPROFILE%\.omp\agent\config.yml`)

## Verification

```powershell
# Compile all 48 frozen WGSL pipelines
.\cpp\build-dawn\mach1-compile-shaders.exe d3d12 shaders

# Deterministic parity check (expected: newline -> token 2)
.\cpp\build-dawn\mach1-load-model.exe d3d12 hf-cache\mach1-local shaders
```

## Repository Layout

| Path | Contents |
| --- | --- |
| `src/` | C++ model loader, tokenizer, inference graph, chat client, and API server |
| `shaders/` | Frozen WGSL kernels and semantic manifest |
| `cpp/vendor/dawn/` | Local Dawn SDK installation (gitignored) |
| `cpp/build-dawn/` | Local release build output (gitignored) |

## Notes

- **KV Cache:** The physical KV cache is allocated for the compiled `32768`-context attention shader; `--context-length` sets the logical limit per session/request.
- **VRAM:** Only one full model process should be resident on a 12 GB GPU.
