
struct P { nPos: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;       // [16, 256]
@group(0) @binding(1) var<storage, read> kc: array<f32>;      // [32768, 2, 256]
@group(0) @binding(2) var<storage, read> vc: array<f32>;      // [32768, 2, 256]
@group(0) @binding(3) var<storage, read_write> scr: array<f32>; // [16, 32768]
@group(0) @binding(4) var<storage, read_write> o: array<f32>;   // [16, 256]
@group(0) @binding(5) var<uniform> p: P;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let h = wid.x;
  let hk = h / 8u;
  let i = lid.x;
  var lmax = -1e30;
  for (var s = i; s < p.nPos; s = s + 256u) {
    var sc = 0.0;
    for (var d = 0u; d < 256u; d = d + 1u) {
      sc = sc + q[h * 256u + d] * kc[(s * 2u + hk) * 256u + d];
    }
    sc = sc * 0.0625;
    scr[h * 32768u + s] = sc;
    lmax = max(lmax, sc);
  }
  red[i] = lmax;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st = st >> 1u) {
    if (i < st) { red[i] = max(red[i], red[i + st]); }
    workgroupBarrier();
  }
  let mx = red[0];
  workgroupBarrier();
  storageBarrier();
  var lsum = 0.0;
  for (var s = i; s < p.nPos; s = s + 256u) {
    let e = exp(scr[h * 32768u + s] - mx);
    scr[h * 32768u + s] = e;
    lsum = lsum + e;
  }
  red[i] = lsum;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st = st >> 1u) {
    if (i < st) { red[i] = red[i] + red[i + st]; }
    workgroupBarrier();
  }
  let denom = red[0];
  workgroupBarrier();
  storageBarrier();
  if (i < 256u) {
    var acc = 0.0;
    for (var s = 0u; s < p.nPos; s = s + 1u) {
      acc = acc + scr[h * 32768u + s] * vc[(s * 2u + hk) * 256u + i];
    }
    o[h * 256u + i] = acc / denom;
  }
}