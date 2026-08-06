
@group(0) @binding(0) var<storage, read_write> data: array<f32>;
@group(0) @binding(1) var<storage, read> signs: array<f32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;


fn div_sqrtdim(x: f32) -> f32 {
  let xu = bitcast<u32>(x);
  let sgn = xu & 0x80000000u;
  let ax = xu & 0x7FFFFFFFu;
  if (ax == 0u) { return bitcast<f32>(sgn); }            // ±0
  let ex = ax >> 23u;
  if (ex == 0u || ex == 255u) { return x / bitcast<f32>(0x42b504f3u); } // sub/inf/nan: punt
  let mx = (ax & 0x7FFFFFu) | 0x800000u;
  var eq = i32(ex) - 133 + 127;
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
  if (eq <= 0 || eq >= 255) { return x / bitcast<f32>(0x42b504f3u); } // out of normal range
  return bitcast<f32>(sgn | (u32(eq) << 23u) | (mant & 0x7FFFFFu));
}
var<workgroup> sh: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let col = wid.x;
  let base = 0u;
  
  for (var i = lid.x; i < 64u; i = i + 64u) { sh[i] = data[base + i * 128u + col]; }
  workgroupBarrier();
  var span = 1u;
  while (span < 64u) {
    for (var pr = lid.x; pr < 32u; pr = pr + 64u) {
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
  let sc = scales[0];
  for (var i = lid.x; i < 64u; i = i + 64u) {
    let flat = i * 128u + col;
    var v = div_sqrtdim(sh[i]);
    v = v * signs[flat];
    data[base + flat] = v * sc;
  }
}