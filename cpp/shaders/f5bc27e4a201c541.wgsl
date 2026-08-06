
@group(0) @binding(0) var<storage, read> logits: array<f32>;    // [256]
@group(0) @binding(1) var<storage, read_write> idxOut: array<u32>; // [8]
@group(0) @binding(2) var<storage, read_write> wOut: array<f32>;   // [8]
var<workgroup> v: array<f32, 256>;
var<workgroup> ix: array<u32, 256>;
var<workgroup> taken: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let i = lid.x;
  taken[i] = 0u;
  workgroupBarrier();
  for (var kk = 0u; kk < 8u; kk = kk + 1u) {
    v[i] = select(logits[i], -3.0e38, taken[i] == 1u);
    ix[i] = i;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
      if (i < s) {
        if (v[i + s] > v[i] || (v[i + s] == v[i] && ix[i + s] < ix[i])) {
          v[i] = v[i + s];
          ix[i] = ix[i + s];
        }
      }
      workgroupBarrier();
    }
    if (i == 0u) {
      idxOut[kk] = ix[0];
      wOut[kk] = v[0];          // stash the logit; softmaxed below
      taken[ix[0]] = 1u;
    }
    workgroupBarrier();
  }
  if (i == 0u) {
    let m = wOut[0];            // top-1 logit == max
    var den = 0.0;
    for (var kk = 0u; kk < 8u; kk = kk + 1u) {
      let p = exp(wOut[kk] - m);
      wOut[kk] = p;
      den = den + p;
    }
    for (var kk = 0u; kk < 8u; kk = kk + 1u) {
      wOut[kk] = wOut[kk] / den;
    }
  }
}