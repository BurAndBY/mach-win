
@group(0) @binding(0) var<storage, read> src: array<f32>;   // [T, 16, 512]
@group(0) @binding(1) var<storage, read> w: array<f32>;     // [256]
@group(0) @binding(2) var<storage, read> cosB: array<f32>;  // [T, 64]
@group(0) @binding(3) var<storage, read> sinB: array<f32>;  // [T, 64]
@group(0) @binding(4) var<storage, read_write> dst: array<f32>; // [T, 16, 256]
var<workgroup> sh: array<f32, 256>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  let t = wid.y;
  let d = lid.x;
  let v = src[(t * 16u + h) * 512u + d];
  sh[d] = v;
  red[d] = v * v;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (d < s) { red[d] = red[d] + red[d + s]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(red[0] / 256.0 + 0.000001);
  let n = sh[d] * inv * (1.0 + w[d]);        // zero-centered norm weight
  // stash normalized vector for the rope pair lookup
  workgroupBarrier();
  sh[d] = n;
  workgroupBarrier();
  var o = n;
  if (d < 64u) {
    let c = cosB[t * 64u + d];
    let s2 = sinB[t * 64u + d];
    if (d < 32u) { o = n * c - sh[d + 32u] * s2; }
    else { o = n * c + sh[d - 32u] * s2; }
  }
  dst[(t * 16u + h) * 256u + d] = o;
}