# Mach-1 C++ runtime

This is a complete C++ inference host for the cached Mach-1 additive model. It removes Node.js from model loading, tokenization, inference, sampling, and terminal chat while preserving the original WGSL kernels through the native WebGPU C API.

The runtime supports D3D12 and Vulkan through either standalone Dawn or `wgpu-native`. Dawn is the recommended backend: it uses the same GPU compiler revision as the fast Node implementation while keeping model loading, tokenization, graph submission, sampling, and chat in C++. It loads the existing `hf-cache/mach1-local` snapshot directly; it does not convert the model to GGUF or duplicate the 7.56 GB cache.

## Build on Windows

### Fast standalone Dawn build

The tested Dawn revision is `c5d549e250b9225744929ae860b369cb4304a767`, matching `webgpu@0.4.0`. Place its installed SDK at `cpp/vendor/dawn`, with `include/`, `lib/webgpu_dawn.lib`, and `bin/webgpu_dawn.dll`, then configure:

```powershell
Import-Module 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\Microsoft.VisualStudio.DevShell.dll'
Enter-VsDevShell -VsInstallPath 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools' -SkipAutomaticLocation -DevCmdArguments '-arch=x64'
cmake -S cpp -B cpp/build-dawn -G Ninja -DCMAKE_BUILD_TYPE=Release -DMACH1_WEBGPU_BACKEND=dawn
cmake --build cpp/build-dawn --target mach1-chat mach1-api-engine -j 8
```

CMake copies `webgpu_dawn.dll` and the Windows SDK's `d3dcompiler_47.dll` beside each executable. Run from the repository root:

```powershell
.\cpp\build-dawn\mach1-chat.exe
```

This discovers `hf-cache\mach1-local` and `cpp\shaders` relative to the
executable, uses D3D12, and defaults to 2048 output tokens. The native
attention cache supports a 32768-token context. Optional overrides
remain available as `mach1-chat BACKEND MODEL_DIR SHADER_DIR MAX_TOKENS`.

### `wgpu-native` fallback

Install the native WebGPU SDK and JSON header:

```powershell
cd cpp
.\download-wgpu.ps1
```

Open a Visual Studio 2022 developer shell, or initialize one in PowerShell:

```powershell
Import-Module 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\Microsoft.VisualStudio.DevShell.dll'
Enter-VsDevShell -VsInstallPath 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools' -SkipAutomaticLocation -DevCmdArguments '-arch=x64'
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMACH1_WEBGPU_BACKEND=wgpu-native
cmake --build build --target mach1-chat
```

## Chat

D3D12:

```powershell
.\build\mach1-chat.exe
```

Vulkan:

```powershell
.\build\mach1-chat.exe vulkan ..\hf-cache\mach1-local .\shaders 128
```

Use `/quit` or `/exit` to stop. Only one full Mach runtime should be resident at once on a 12 GB GPU. Stop the Node API before starting C++ chat.

## Verification tools

Compile every frozen model shader under a selected backend:

```powershell
.\build\mach1-compile-shaders.exe d3d12 .\shaders
```

Load the complete model and run the deterministic newline parity gate:

```powershell
.\build\mach1-load-model.exe d3d12 ..\hf-cache\mach1-local .\shaders
```

The expected result is `newline -> token 2`. This matches the JavaScript/Dawn reference on both D3D12 and Vulkan.

Inspect a safetensors shard without loading the whole model:

```powershell
.\build\mach1-inspect.exe ..\hf-cache\mach1-local\packed\experts\L00.safetensors --list
```

## Architecture

- `safetensors.*`: bounded random-access tensor reader with F16/BF16 conversion.
- `codec.*`: exact F16 rounding and additive int4/bit-plane codebook packing.
- `model.*`: config, LUT4 embedding, 40 spine layers, 40 routed-expert layers, int5 head, state, and scratch allocation.
- `gpu_resources.*`: move-only buffers, pipeline library, bind groups, dispatch, and readback.
- `inference.*`: cached bind groups and the full 40-layer decode command graph.
- `tokenizer.*`: Qwen byte-level BPE and special-token handling.
- `shaders/`: 47 frozen model-specific WGSL programs plus a SHA-256 semantic catalog.

## Performance

On the tested Intel Arc B580 with D3D12 and the same model/prompt path:

| Runtime | Decode speed |
| --- | ---: |
| C++ / standalone Dawn, 128-token run | **33.17 tok/s** |
| Node / Dawn | 21-27 tok/s |
| C++ / `wgpu-native` | 5.9 tok/s |

The standalone Dawn run also measured 32.86 prefill tok/s. The large gain over `wgpu-native` comes from Dawn's WGSL compiler and D3D12 backend, not merely from replacing JavaScript. The C++ host caches bind groups, records the full token graph into one compute pass, and reads sampling data back in one staging-buffer map.
