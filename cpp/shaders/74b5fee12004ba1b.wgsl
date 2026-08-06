
@group(0) @binding(0) var<storage, read> x: array<f32>;              // [8192]
@group(0) @binding(1) var<storage, read> w: array<f32>;              // [8192, 4]
@group(0) @binding(2) var<storage, read_write> state: array<f32>;    // [8192, 3]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;        // [8192]
fn silu(v: f32) -> f32 { return v / (1.0 + exp(-v)); }
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= 8192u) { return; }
  var acc = w[c * 4u + 3u] * x[c];
  for (var j = 0u; j < 3u; j = j + 1u) {
    acc = acc + w[c * 4u + j] * state[c * 3u + j];
  }
  y[c] = silu(acc);
  for (var j = 0u; j < 2u; j = j + 1u) {
    state[c * 3u + j] = state[c * 3u + j + 1u];
  }
  state[c * 3u + 2u] = x[c];
}