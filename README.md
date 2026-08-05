# Mach-1 Native

Run Syzygy Research's Mach-1 Small model from a terminal, using its original
approximately 7 GB packed representation and compute kernels.

This project extracts the inference runtime from the Mach-1 browser demo and
hosts it in Node.js through [Dawn](https://dawn.googlesource.com/dawn), Google's
native WebGPU implementation. It does not open a browser, render a webpage, or
send prompts to a hosted inference API.

> [!IMPORTANT]
> The runtime still uses the WebGPU programming API internally because the
> original kernels are written in WGSL. On Windows, Dawn executes those kernels
> natively through D3D12. "Native" here means an ordinary local Node process,
> not JavaScript running in a browser tab.

## Features

- Original Mach-1 additive model and custom packed codecs
- Native D3D12 execution through Node/Dawn
- Native Vulkan execution through Dawn
- Local terminal chat with streamed tokens
- Local model-cache discovery
- Direct Hugging Face streaming when no local snapshot is available
- No API key, account, browser, or cloud inference service
- Configurable context size and sampling parameters

## Requirements

- Node.js 18 or newer; Node.js 24 is tested
- A GPU and driver supported by Dawn
- Approximately 8 GB of available GPU or unified memory
- Approximately 7 GB of disk space when keeping a local model snapshot
- An internet connection for the first load unless the model is already local

Tested on Windows with an Intel Arc B580 and driver `32.0.101.8864`. D3D12
loaded in roughly 40 seconds and short generations measured around 25-28
tokens/second. Vulkan loaded in roughly 19-20 seconds and a short greedy smoke
test measured around 9 tokens/second. Performance varies by GPU, driver,
context size, and prompt length; one-token smoke tests are not rigorous
benchmarks.

## Quick Start

Install the native Dawn binding and probe the GPU:

```powershell
npm install
npm run probe
```

Start the terminal chat:

```powershell
npm run chat
```

Or use the native Vulkan backend:

```powershell
npm run probe:vulkan
npm run chat:vulkan
```

The two backends use separate Dawn Node bindings because the primary `webgpu`
package's Vulkan loader fails on some Windows installations. The Vulkan script
selects `@kmamal/gpu`, which was validated through full model warmup and token
generation on the tested Arc system.

At the prompt, type a message and press Enter. Use `/quit` or `/exit` to stop.

```text
you> Reply with exactly: hello
mach> hello
[1 tokens, 25.34 tok/s]
```

## Model Files

The model weights are not stored in this repository.

The runtime first looks for a downloaded Hugging Face snapshot under:

```text
hf-cache/models--SyzygyResearch--Mach-1-Ternary-Additive-35B/snapshots/
```

If no snapshot exists, it streams the public files from:

```text
SyzygyResearch/Mach-1-Ternary-Additive-35B
```

To use a specific local snapshot:

```powershell
node native/chat.mjs --model-dir=D:\models\mach-1
```

The directory must contain `config.json`, `tokenizer.json`,
`extras.safetensors`, and the repository's `packed` directory.

## CLI Options

Show all options:

```powershell
npm run chat -- --help
```

Common examples:

```powershell
# Longer responses
node native/chat.mjs --max-tokens=1024

# Smaller context allocation
node native/chat.mjs --max-ctx=512

# Greedy decoding
node native/chat.mjs --temperature=0

# Explicit backend
node native/chat.mjs --backend=d3d12
```

| Option | Default | Description |
| --- | ---: | --- |
| `--model-dir` | auto | Path to a local Hugging Face snapshot |
| `--max-ctx` | `2048` | Maximum allocated token context |
| `--max-tokens` | `512` | Maximum tokens generated per response |
| `--temperature` | `0.7` | Sampling temperature; `0` is greedy |
| `--top-p` | `0.9` | Nucleus-sampling probability threshold |
| `--backend` | `d3d12` on Windows | Native graphics backend |
| `--add-only` | `1` | Use the multiply-free additive expert kernel |

The CLI prints the active generation settings after the model loads. If a
response always stops at an exact small token count, check `--max-tokens`. The
value `6`, for example, is intended only for smoke tests.

## How It Works

The original demo contains a complete model runtime implemented as ES modules.
The model does not use a standard GGUF quantization. Its weights are split
across several specialized formats:

- Routed experts use a roughly 1.7-bit trellis representation.
- Dense model layers use a canonical trellis codec.
- Token embeddings use packed int4 values.
- The output head uses an int5 grouped representation.

The runtime uploads those packed tensors directly to the GPU. WGSL compute
shaders decode and multiply the packed weights without first expanding the
entire model to FP16. This is why the working model remains near 7 GB instead
of requiring a roughly 70 GB expanded checkpoint.

The native host performs these steps:

1. `native/chat.mjs` selects the native Dawn provider for D3D12 or Vulkan.
2. A filesystem-backed `fetch` shim exposes a local Hugging Face snapshot to
   the original asynchronous model loader.
3. `native/engine/engine.js` loads the tokenizer, dense tensors, packed expert
   layers, embedding, and output head.
4. Dawn compiles the original WGSL kernels for the selected native backend.
5. The engine records the token pipeline and performs a warmup pass.
6. The terminal encodes each prompt, runs prefill, and streams decoded tokens.

The model pipeline stays GPU-resident during generation. CPU work is primarily
tokenization, command submission, and sampling the compacted output logits.

## Project Layout

```text
native/
  chat.mjs                 Terminal host and local-file adapter
  probe.mjs                GPU capability probe
  engine/
    engine.js              Model loading and inference pipeline
    gpu.js                 GPU resource and dispatch helpers
    shaders.js             Packed-codec compute shaders
    blocks_shaders.js      Transformer block shaders
    gdn_shaders.js         Linear-attention recurrence shaders
    safetensors.js         Safetensor reader
    bpe.js                 Tokenizer
    reference.js           Codec constants and reference helpers
    vendor/fzstd.js        Compressed-sidecar decoder
package.json               Commands and Dawn dependency
NOTICE.md                  Upstream attribution
```

## Troubleshooting

### `No native WebGPU adapter found`

Update the GPU driver and run `npm run probe`. On Windows, use D3D12:

```powershell
node native/chat.mjs --backend=d3d12
```

### Vulkan cannot load `vulkan-1.dll`

Confirm that the Vulkan loader and GPU driver are installed, then run:

```powershell
npm run probe:vulkan
npm run chat:vulkan
```

### Model loading fails with an HTTP error

Download the Hugging Face repository locally and pass `--model-dir`. This also
avoids repeated network transfers and Hugging Face anonymous rate limits.

### The process runs out of memory

Reduce the context allocation:

```powershell
node native/chat.mjs --max-ctx=512
```

The packed weights still require several gigabytes of GPU memory regardless of
context size.

### Output ends too soon

Run the plain `npm run chat` command or increase the cap explicitly:

```powershell
node native/chat.mjs --max-tokens=1024
```

The model can also emit its normal end-of-turn token before reaching the cap.

## Privacy

Prompts and generated tokens are processed locally. When using a local model
snapshot, inference requires no network access. When the snapshot is absent,
the runtime contacts Hugging Face only to download public model files.

## Attribution

This is an independent adaptation of the public Mach-1 browser runtime. See
[NOTICE.md](NOTICE.md) for upstream links. Mach-1 and the model artifacts are
provided by Syzygy Research and remain subject to their respective terms and
license. Dawn's Node binding is distributed under its own license.
