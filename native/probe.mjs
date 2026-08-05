import process from 'node:process';

const inline = process.argv.find((arg) => arg.startsWith('--backend='));
const backend = inline?.slice('--backend='.length)
  || (process.argv.includes('--backend') ? process.argv[process.argv.indexOf('--backend') + 1] : null)
  || (process.platform === 'win32' ? 'd3d12' : 'vulkan');

let gpu;
let destroyGpu = () => {};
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

const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter) throw new Error(`No native ${backend} adapter found`);

console.log(`Native ${backend} adapter acquired`);
for (const name of ['maxBufferSize', 'maxStorageBufferBindingSize', 'maxComputeWorkgroupStorageSize']) {
  console.log(`${name}: ${adapter.limits[name]}`);
}
console.log('features:', [...adapter.features].sort().join(', '));

const requiredLimits = {
  maxBufferSize: adapter.limits.maxBufferSize,
  maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
  maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
};
const device = await adapter.requestDevice({ requiredLimits });
console.log('device ready');
device.destroy();
destroyGpu();
