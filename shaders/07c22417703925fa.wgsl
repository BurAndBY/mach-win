
@group(0) @binding(0) var<storage, read_write> moe: array<f32>;  // [2048]
@group(0) @binding(1) var<storage, read> dY: array<f32>;         // [8, 2048]
@group(0) @binding(2) var<storage, read> wts: array<f32>;        // [8]
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= 2048u) { return; }
  var acc = moe[i];
  for (var k = 0u; k < 8u; k = k + 1u) {
    acc = acc + wts[k] * dY[k * 2048u + i];
  }
  moe[i] = acc;
}