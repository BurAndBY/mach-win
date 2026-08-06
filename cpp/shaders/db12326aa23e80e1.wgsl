
struct Meta { nrows: u32, tlen: u32, yOff: u32, pad1: u32 }
@group(0) @binding(0) var<storage, read> qp: array<u32>;
@group(0) @binding(1) var<storage, read> gscale: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> mp: Meta;
var<workgroup> red: array<f32, 32>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let r = wid.x;
  let rowWordBase = r * ((mp.tlen / 8u) * 5u / 4u);
  let ng = mp.tlen / 64u;
  let nchunk = mp.tlen / 32u;
  var acc = 0.0;
  for (var cc = lid.x; cc < nchunk; cc = cc + 32u) {
    let wb = rowWordBase + cc * 5u;
    let w0 = qp[wb];
    let w1 = qp[wb + 1u];
    let w2 = qp[wb + 2u];
    let w3 = qp[wb + 3u];
    let w4 = qp[wb + 4u];
    let col0 = cc * 32u;
    var part = 0.0;
    part = part + (f32((w0 >> 0u) & 31u) - 16.0) * x[col0 + 0u];
    part = part + (f32((w0 >> 5u) & 31u) - 16.0) * x[col0 + 1u];
    part = part + (f32((w0 >> 10u) & 31u) - 16.0) * x[col0 + 2u];
    part = part + (f32((w0 >> 15u) & 31u) - 16.0) * x[col0 + 3u];
    part = part + (f32((w0 >> 20u) & 31u) - 16.0) * x[col0 + 4u];
    part = part + (f32((w0 >> 25u) & 31u) - 16.0) * x[col0 + 5u];
    part = part + (f32(((w0 >> 30u) | (w1 << 2u)) & 31u) - 16.0) * x[col0 + 6u];
    part = part + (f32((w1 >> 3u) & 31u) - 16.0) * x[col0 + 7u];
    part = part + (f32((w1 >> 8u) & 31u) - 16.0) * x[col0 + 8u];
    part = part + (f32((w1 >> 13u) & 31u) - 16.0) * x[col0 + 9u];
    part = part + (f32((w1 >> 18u) & 31u) - 16.0) * x[col0 + 10u];
    part = part + (f32((w1 >> 23u) & 31u) - 16.0) * x[col0 + 11u];
    part = part + (f32(((w1 >> 28u) | (w2 << 4u)) & 31u) - 16.0) * x[col0 + 12u];
    part = part + (f32((w2 >> 1u) & 31u) - 16.0) * x[col0 + 13u];
    part = part + (f32((w2 >> 6u) & 31u) - 16.0) * x[col0 + 14u];
    part = part + (f32((w2 >> 11u) & 31u) - 16.0) * x[col0 + 15u];
    part = part + (f32((w2 >> 16u) & 31u) - 16.0) * x[col0 + 16u];
    part = part + (f32((w2 >> 21u) & 31u) - 16.0) * x[col0 + 17u];
    part = part + (f32((w2 >> 26u) & 31u) - 16.0) * x[col0 + 18u];
    part = part + (f32(((w2 >> 31u) | (w3 << 1u)) & 31u) - 16.0) * x[col0 + 19u];
    part = part + (f32((w3 >> 4u) & 31u) - 16.0) * x[col0 + 20u];
    part = part + (f32((w3 >> 9u) & 31u) - 16.0) * x[col0 + 21u];
    part = part + (f32((w3 >> 14u) & 31u) - 16.0) * x[col0 + 22u];
    part = part + (f32((w3 >> 19u) & 31u) - 16.0) * x[col0 + 23u];
    part = part + (f32((w3 >> 24u) & 31u) - 16.0) * x[col0 + 24u];
    part = part + (f32(((w3 >> 29u) | (w4 << 3u)) & 31u) - 16.0) * x[col0 + 25u];
    part = part + (f32((w4 >> 2u) & 31u) - 16.0) * x[col0 + 26u];
    part = part + (f32((w4 >> 7u) & 31u) - 16.0) * x[col0 + 27u];
    part = part + (f32((w4 >> 12u) & 31u) - 16.0) * x[col0 + 28u];
    part = part + (f32((w4 >> 17u) & 31u) - 16.0) * x[col0 + 29u];
    part = part + (f32((w4 >> 22u) & 31u) - 16.0) * x[col0 + 30u];
    part = part + (f32((w4 >> 27u) & 31u) - 16.0) * x[col0 + 31u];
    acc = acc + part * gscale[r * ng + col0 / 64u];
  }
  red[lid.x] = acc;
  workgroupBarrier();
  var rw = 16u;
  while (rw > 0u) {
    if (lid.x < rw) { red[lid.x] = red[lid.x] + red[lid.x + rw]; }
    workgroupBarrier();
    rw = rw >> 1u;
  }
  if (lid.x == 0u) { y[mp.yOff + r] = red[0]; }
}