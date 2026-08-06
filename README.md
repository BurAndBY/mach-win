# Mach-1 Native Dawn Runtime

This branch contains the C++/Dawn runtime for Mach-1 Small. Node.js is not
required at runtime. The model is loaded directly from the local
`hf-cache\mach1-local` snapshot and runs through standalone Dawn on D3D12 or
Vulkan.

## Build

Use a Visual Studio 2022 x64 developer shell. The tested Dawn SDK is installed
at `cpp/vendor/dawn` and was built from the revision used by `webgpu@0.4.0`.

```powershell
cmake -S cpp -B cpp/build-dawn -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build-dawn --target mach1-chat mach1-api-engine -j 8
```

The build copies Dawn and `d3dcompiler_47.dll` beside the executables.

## Local Chat

From the repository root, the normal command needs no paths or model flags:

```powershell
.\cpp\build-dawn\mach1-chat.exe
```

Defaults are D3D12, `hf-cache\mach1-local`, `cpp\shaders`, a 32768-token
logical context, and 2048 maximum output tokens. Every value is configurable:

```powershell
.\cpp\build-dawn\mach1-chat.exe `
  --backend vulkan `
  --context-length 8192 `
  --max-tokens 1024 `
  --model-dir hf-cache\mach1-local `
  --shader-dir cpp\shaders
```

The physical KV cache is allocated for the compiled 32768-context attention
shader; `--context-length` sets the logical limit for a session/request.

## OpenAI API

`mach1-api-engine.exe` is a native HTTP server. It implements
`GET /v1/models` and `POST /v1/chat/completions`, including SSE streaming and
OpenAI function `tool_calls`.

```powershell
.\cpp\build-dawn\mach1-api-engine.exe --port 8080
```

Oh My Pi can use it as an OpenAI-compatible provider at:

```text
http://127.0.0.1:8080/v1
```

No API key is required. The Oh My Pi profile is configured in
`%USERPROFILE%\.omp\agent\models.yml` with model
`my-custom-api/mach-1-small`; its default role is set in
`%USERPROFILE%\.omp\agent\config.yml`.

The server also accepts the same runtime options as chat:

```powershell
.\cpp\build-dawn\mach1-api-engine.exe `
  --context-length 32768 `
  --max-tokens 2048 `
  --host 127.0.0.1 `
  --port 8080
```

## Verification

Compile all frozen WGSL pipelines:

```powershell
.\cpp\build-dawn\mach1-compile-shaders.exe d3d12 cpp\shaders
```

Run the deterministic parity check. The expected result is `newline -> token 2`:

```powershell
.\cpp\build-dawn\mach1-load-model.exe d3d12 hf-cache\mach1-local cpp\shaders
```

The current 32768-context shader set contains 48 validated pipelines.

## Repository Layout

- `cpp/src`: C++ model loader, tokenizer, inference graph, chat client, and API server.
- `cpp/shaders`: frozen WGSL kernels and semantic manifest.
- `cpp/vendor/dawn`: ignored local Dawn SDK installation.
- `cpp/build-dawn`: ignored local release build.

Only one full model process should be resident on a 12 GB GPU.
