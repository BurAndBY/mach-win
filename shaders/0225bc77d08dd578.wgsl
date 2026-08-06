
struct P {
  nvec: u32,
  vecsPerExpert: u32,
  expertStride: u32,
  vecStride: u32,
  elemStride: u32,
  signMode: u32,
  gridX: u32,          // x-extent of the 2D dispatch (nvec can exceed 65535)
  pad1: u32,
}
@group(0) @binding(0) var<storage, read_write> data: array<f32>;
@group(0) @binding(1) var<storage, read> signs: array<f32>;   // [nExperts*DIM]
@group(0) @binding(2) var<uniform> p: P;
@group(0) @binding(3) var<storage, read> scales: array<f32>;  // [nExperts]
@group(0) @binding(4) var<storage, read> routeIdx: array<u32>;


fn div_sqrtdim(x: f32) -> f32 {
  let xu = bitcast<u32>(x);
  let sgn = xu & 0x80000000u;
  let ax = xu & 0x7FFFFFFFu;
  if (ax == 0u) { return bitcast<f32>(sgn); }            // ±0
  let ex = ax >> 23u;
  if (ex == 0u || ex == 255u) { return x / bitcast<f32>(0x41b504f3u); } // sub/inf/nan: punt
  let mx = (ax & 0x7FFFFFu) | 0x800000u;
  var eq = i32(ex) - 131 + 127;
  var rem = mx;
  var q = 0u;
  for (var i = 0u; i < 27u; i = i + 1u) {                // q = 27-bit quotient
    q = q << 1u;
    if (rem >= 11863283u) { rem = rem - 11863283u; q = q | 1u; }
    rem = rem << 1u;
  }
  var shift = 3u;                                        // q in [2^25, 2^27)
  if (q < 0x4000000u) { shift = 2u; eq = eq - 1; }       // quotient < 1
  let low = q & ((1u << shift) - 1u);
  var mant = q >> shift;                                 // 24 bits
  let mid = 1u << (shift - 1u);
  if (low > mid || (low == mid && (rem != 0u || (mant & 1u) == 1u))) {
    mant = mant + 1u;
    if (mant == 0x1000000u) { mant = 0x800000u; eq = eq + 1; }
  }
  if (eq <= 0 || eq >= 255) { return x / bitcast<f32>(0x41b504f3u); } // out of normal range
  return bitcast<f32>(sgn | (u32(eq) << 23u) | (mant & 0x7FFFFFu));
}
var<workgroup> sh: array<f32, 512>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  // one workgroup per vector, 2D grid (65535-per-dimension dispatch limit)
  let vidx = wid.y * p.gridX + wid.x;
  if (vidx >= p.nvec) { return; }        // uniform per-workgroup: barriers safe
  let expert = vidx / p.vecsPerExpert;
  let base = expert * p.expertStride + (vidx % p.vecsPerExpert) * p.vecStride;
  let re = routeIdx[expert & 7u] + select(0u, 256u, expert >= 8u);
  let sBase = re * 512u;
  for (var i = lid.x; i < 512u; i = i + 256u) {
    var v = data[base + i * p.elemStride];
    if (p.signMode == 1u) { v = v * signs[sBase + i]; }
    sh[i] = v;
  }
  workgroupBarrier();
  var span = 1u;
  while (span < 512u) {
    for (var pr = lid.x; pr < 256u; pr = pr + 256u) {
      let blk = pr / span;
      let k = pr % span;
      let i = blk * 2u * span + k;
      let a = sh[i];
      let b = sh[i + span];
      sh[i] = a + b;
      sh[i + span] = a - b;
    }
    workgroupBarrier();
    span = span << 1u;
  }
  let sc = scales[re * 64u];
  for (var i = lid.x; i < 512u; i = i + 256u) {
    var v = div_sqrtdim(sh[i]);
    if (p.signMode == 2u) { v = v * signs[sBase + i]; }
    data[base + i * p.elemStride] = v * sc;
  }
}