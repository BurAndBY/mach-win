
@group(0) @binding(0) var<storage, read_write> o: array<f32>;  // [T, 16, 256]
@group(0) @binding(1) var<storage, read> qg: array<f32>;       // [T, 16, 512]
struct P { tOffset: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= arrayLength(&o)) { return; }
  let td = gid.x / (16u * 256u);       // output-relative token
  let rem = gid.x % (16u * 256u);
  let h = rem / 256u;
  let d = rem % 256u;
  let g = qg[((td + p.tOffset) * 16u + h) * 512u + 256u + d];
  o[gid.x] = o[gid.x] * (1.0 / (1.0 + exp(-g)));
}