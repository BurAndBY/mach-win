import { readFile, readdir, stat } from 'node:fs/promises';
import path from 'node:path';
import process from 'node:process';
import readline from 'node:readline/promises';
import { fileURLToPath } from 'node:url';

import { initGPU } from './engine/gpu.js';
import { Engine } from './engine/engine.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');

function option(name, fallback) {
  const prefix = `--${name}=`;
  const inline = process.argv.find((arg) => arg.startsWith(prefix));
  if (inline) return inline.slice(prefix.length);
  const index = process.argv.indexOf(`--${name}`);
  return index >= 0 && process.argv[index + 1] ? process.argv[index + 1] : fallback;
}

if (process.argv.includes('--help')) {
  console.log(`Mach-1 native terminal

Usage: npm run chat -- [options]

  --model-dir PATH   Existing Mach-1 additive HF snapshot
  --max-ctx N        Context allocation (default: 2048)
  --max-tokens N     Maximum generated tokens (default: 512)
  --temperature N    Sampling temperature (default: 0.7)
  --top-p N          Nucleus sampling threshold (default: 0.9)
  --backend NAME     Dawn backend (default: d3d12 on Windows)
  --add-only 0|1     Multiply-free expert kernel (default: 1)
`);
  process.exit(0);
}

async function defaultModelDir() {
  const snapshots = path.join(
    root, 'hf-cache',
    'models--SyzygyResearch--Mach-1-Ternary-Additive-35B',
    'snapshots',
  );
  let entries;
  try {
    entries = await readdir(snapshots, { withFileTypes: true });
  } catch (error) {
    if (error.code === 'ENOENT') return null;
    throw error;
  }
  const candidates = entries.filter((entry) => entry.isDirectory()).map((entry) => path.join(snapshots, entry.name));
  if (!candidates.length) return null;
  candidates.sort();
  return candidates.at(-1);
}

const requestedModelDir = option('model-dir', null);
const cachedModelDir = requestedModelDir ? path.resolve(requestedModelDir) : await defaultModelDir();
const modelDir = cachedModelDir ? path.resolve(cachedModelDir) : null;
if (modelDir) await stat(path.join(modelDir, 'config.json'));
const remoteBase = 'https://huggingface.co/SyzygyResearch/Mach-1-Ternary-Additive-35B/resolve/main';

const nativeFetch = globalThis.fetch;
globalThis.fetch = async (input, init) => {
  const url = String(input);
  if (!url.startsWith('mach1://model/')) return nativeFetch(input, init);
  const relative = decodeURIComponent(url.slice('mach1://model/'.length));
  const target = path.resolve(modelDir, relative.replaceAll('/', path.sep));
  if (target !== modelDir && !target.startsWith(modelDir + path.sep)) {
    return new Response('invalid path', { status: 400 });
  }
  try {
    return new Response(await readFile(target), { status: 200 });
  } catch (error) {
    return new Response(String(error.message || error), { status: error.code === 'ENOENT' ? 404 : 500 });
  }
};

const isDeno = typeof globalThis.Deno !== 'undefined';
const backend = option('backend', isDeno ? 'vulkan' : (process.platform === 'win32' ? 'd3d12' : 'vulkan'));
let destroyGpu = null;
if (isDeno) {
  Deno.env.set('DENO_WEBGPU_BACKEND', backend);
  if (!navigator.gpu) throw new Error('Deno WebGPU is unavailable; run with --unstable-webgpu');
} else {
  let gpu;
  if (backend === 'vulkan') {
    const imported = await import('@kmamal/gpu');
    const provider = imported.default || imported;
    Object.assign(globalThis, provider);
    gpu = provider.create(['backend=vulkan']);
    destroyGpu = () => provider.destroy(gpu);
  } else {
    const { create, globals } = await import('webgpu');
    Object.assign(globalThis, globals);
    gpu = create([`backend=${backend}`]);
  }
  Object.defineProperty(globalThis, 'navigator', {
    value: { gpu }, configurable: true, writable: false,
  });
}

console.log(`model:   ${modelDir || remoteBase}`);
console.log(`backend: ${backend} (Dawn native)`);
console.log('initializing GPU...');
const { device, info } = await initGPU();
let shuttingDown = false;
device.lost.then((lost) => {
  if (!shuttingDown) console.error(`\nGPU device lost: ${lost.message || lost.reason}`);
});
if (info?.description || info?.device) console.log(`adapter: ${info.description || info.device}`);

let lastStage = '';
const started = performance.now();
const addOnly = option('add-only', '1') !== '0';
const engine = await Engine.load(device, modelDir ? 'mach1://model' : remoteBase, {
  model: 'additive',
  addOnly,
  splitSubmits: isDeno && backend === 'vulkan',
  maxCtx: Number(option('max-ctx', '2048')),
  onProgress(stage, fraction) {
    if (stage !== lastStage) {
      lastStage = stage;
      const pct = Math.round(fraction * 100);
      process.stdout.write(`\r${String(pct).padStart(3)}%  ${stage}`.padEnd(76));
    }
  },
});
console.log(`\nready in ${((performance.now() - started) / 1000).toFixed(1)}s`);

const terminal = readline.createInterface({ input: process.stdin, output: process.stdout });
const system = 'You are Mach-1 Small, running privately on the user\'s local GPU. Follow the user\'s requested format and level of detail.';
const maxTokens = Number(option('max-tokens', '512'));
const temperature = Number(option('temperature', '0.7'));
const topP = Number(option('top-p', '0.9'));
console.log(`generation: max ${maxTokens} tokens, temperature ${temperature}, top-p ${topP}, add-only ${addOnly}`);
if (maxTokens < 32) {
  console.warn(`warning: --max-tokens=${maxTokens} is a short test limit; use 512 or more for stories`);
}

function promptIds(userText) {
  const turn = (role, text) => `<|im_start|>${role}\n${text}<|im_end|>\n`;
  const prompt = turn('system', system)
    + turn('user', userText)
    + '<|im_start|>assistant\n<think>\n\n</think>\n\n';
  return engine.tok.encode(prompt);
}

try {
  while (true) {
    let prompt;
    try {
      prompt = (await terminal.question('\nyou> ')).trim();
    } catch (error) {
      if (error.code === 'ERR_USE_AFTER_CLOSE') break;
      throw error;
    }
    if (!prompt) continue;
    if (prompt === '/quit' || prompt === '/exit') break;
    const ids = promptIds(prompt);
    let decodeStart = 0;
    process.stdout.write('mach> ');
    const result = await engine.generate(ids, {
      maxTokens, temperature, topP,
      onPrefill(done, total) {
        if (done === total) decodeStart = performance.now();
      },
      onToken(piece) { process.stdout.write(piece); },
    });
    const seconds = (performance.now() - decodeStart) / 1000;
    console.log(`\n[${result.ids.length} tokens, ${(result.ids.length / seconds).toFixed(2)} tok/s]`);
  }
} finally {
  terminal.close();
  shuttingDown = true;
  device.destroy();
  destroyGpu?.();
  if (!isDeno) delete globalThis.navigator;
}
