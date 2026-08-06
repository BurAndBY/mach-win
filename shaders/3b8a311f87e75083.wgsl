
@group(0) @binding(0) var<storage, read_write> dst: array<f32>;   // [T, 2048]
@group(0) @binding(1) var<storage, read> src: array<f32>;         // [T, 2048]
@group(0) @binding(2) var<storage, read> gateLogit: array<f32>;   // [T]
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= arrayLength(&dst)) { return; }
  let t = gid.x / 2048u;
  let g = 1.0 / (1.0 + exp(-gateLogit[t]));
  dst[gid.x] = g * src[gid.x];
}