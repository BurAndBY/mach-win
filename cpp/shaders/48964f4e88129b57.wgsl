
@group(0) @binding(0) var<storage, read> kSrc: array<f32>;        // [512]
@group(0) @binding(1) var<storage, read> vSrc: array<f32>;        // [512]
@group(0) @binding(2) var<storage, read_write> kCache: array<f32>;
@group(0) @binding(3) var<storage, read_write> vCache: array<f32>;
@group(0) @binding(4) var<uniform> u: vec4<u32>;                  // u.x = pos + 1
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= 512u) { return; }
  let base = (u.x - 1u) * 512u;
  kCache[base + gid.x] = kSrc[gid.x];
  vCache[base + gid.x] = vSrc[gid.x];
}