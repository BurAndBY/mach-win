
struct P { n: u32, thr: f32, pad0: u32, pad1: u32 }
struct Ctr { c: atomic<u32> }
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> mx: array<f32>;
@group(0) @binding(2) var<storage, read_write> ctr: Ctr;
@group(0) @binding(3) var<storage, read_write> outIdx: array<u32>;
@group(0) @binding(4) var<storage, read_write> outVal: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n) { return; }
  let v = logits[i];
  if (v >= mx[0] - p.thr) {
    let j = atomicAdd(&ctr.c, 1u);
    if (j < 4096u) {
      outIdx[j] = i;
      outVal[j] = v;
    }
  }
}