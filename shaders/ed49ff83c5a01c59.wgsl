
@group(0) @binding(0) var<storage, read_write> a: array<f32>;

fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x < 4096u) { a[gid.x] = silu(a[gid.x]) * a[gid.x + 4096u]; }
}