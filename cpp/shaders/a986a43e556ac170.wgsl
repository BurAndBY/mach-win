
@group(0) @binding(0) var<storage, read> conv: array<f32>;   // [T, 8192]
@group(0) @binding(1) var<storage, read> ab: array<f32>;     // [T, 64]
@group(0) @binding(2) var<storage, read> aLog: array<f32>;   // [32]
@group(0) @binding(5) var<storage, read> dtBias: array<f32>; // [32]
fn softplus(x: f32) -> f32 {
  if (x > 20.0) { return x; }
  return log(1.0 + exp(x));
}
@group(0) @binding(3) var<storage, read_write> S: array<f32>;    // [32, 128, 128]
@group(0) @binding(4) var<storage, read_write> normed: array<f32>; // [T, 4096]
@group(0) @binding(6) var<storage, read> zg: array<f32>;      // [T, 4096]
@group(0) @binding(7) var<storage, read> nw: array<f32>;      // [128]
fn silu_(x: f32) -> f32 { return x / (1.0 + exp(-x)); }
var<workgroup> nred: array<f32, 128>;
var<workgroup> qsh: array<f32, 128>;
var<workgroup> ksh: array<f32, 128>;
var<workgroup> red: array<f32, 128>;
var<workgroup> invQ: f32;
var<workgroup> invK: f32;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  let hk = h / 2u;                        // repeat_interleave of k-heads
  let j = lid.x;
  let sBase = (h * 128u + j) * 128u;
  for (var t = 0u; t < 1u; t = t + 1u) {
    // ---- load + l2norm q and k for this (t, head) — FLA eps INSIDE sqrt
    if (j < 128u) {
      let q = conv[t * 8192u + hk * 128u + j];
      let k = conv[t * 8192u + 2048u + hk * 128u + j];
      qsh[j] = q;
      ksh[j] = k;
      red[j] = q * q;
    }
    workgroupBarrier();
    for (var s = 64u; s > 0u; s = s >> 1u) {
      if (j < s) { red[j] = red[j] + red[j + s]; }
      workgroupBarrier();
    }
    if (j == 0u) { invQ = inverseSqrt(red[0] + 1e-6); }
    workgroupBarrier();
    if (j < 128u) { red[j] = ksh[j] * ksh[j]; }
    workgroupBarrier();
    for (var s = 64u; s > 0u; s = s >> 1u) {
      if (j < s) { red[j] = red[j] + red[j + s]; }
      workgroupBarrier();
    }
    if (j == 0u) { invK = inverseSqrt(red[0] + 1e-6); }
    workgroupBarrier();
    if (j < 128u) {
      qsh[j] = qsh[j] * invQ * 0.08838834764831843;
      ksh[j] = ksh[j] * invK;
    }
    workgroupBarrier();
    // ---- column phase: thread j owns S[h][j][*]
    let g_ = -exp(aLog[h]) * softplus(ab[t * 64u + h] + dtBias[h]);
    let gt = exp(g_);
    let bt = 1.0 / (1.0 + exp(-ab[t * 64u + 32u + h]));
    var kv = 0.0;
    for (var i = 0u; i < 128u; i = i + 1u) {
      let s = S[sBase + i] * gt;
      S[sBase + i] = s;
      kv = kv + s * ksh[i];
    }
    let delta = (conv[t * 8192u + 4096u + h * 128u + j] - kv) * bt;
    var o = 0.0;
    for (var i = 0u; i < 128u; i = i + 1u) {
      let s = S[sBase + i] + ksh[i] * delta;
      S[sBase + i] = s;
      o = o + s * qsh[i];
    }
    // gated RMSNorm fused in: same math as gatedNormWGSL, same dispatch
    // (core is not materialized — normed is this kernel's only output)
    nred[j] = o * o;
    workgroupBarrier();
    for (var s2 = 64u; s2 > 0u; s2 = s2 >> 1u) {
      if (j < s2) { nred[j] = nred[j] + nred[j + s2]; }
      workgroupBarrier();
    }
    let ninv = inverseSqrt(nred[0] / 128.0 + 0.000001);
    normed[t * 4096u + h * 128u + j] = o * ninv * nw[j]
      * silu_(zg[t * 4096u + h * 128u + j]);
    workgroupBarrier();                        // qsh/ksh reused next token
  }
}