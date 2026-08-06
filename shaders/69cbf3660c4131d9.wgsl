
struct Meta { m: u32, n: u32, nExperts: u32, pad0: u32 }
@group(0) @binding(0) var<storage, read> W: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> x: array<f32>;       // [nExperts*n]
@group(0) @binding(2) var<storage, read_write> y: array<f32>; // [nExperts*m]
@group(0) @binding(3) var<uniform> mp: Meta;

var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  let expert = wid.y;
  let act = true;
  let n = mp.n;
  let xBase = expert * n;
  var acc = 0.0;
  if (act) {

  let rowBase = (0u + row) * (n / 4u);
  for (var cw = lid.x; cw < n / 4u; cw = cw + 256u) {
    let w4 = W[rowBase + cw];
    let xb = xBase + cw * 4u;
    acc = acc + w4.x * x[xb] + w4.y * x[xb + 1u]
              + w4.z * x[xb + 2u] + w4.w * x[xb + 3u];
  }
  }
  red[lid.x] = acc;
  workgroupBarrier();
  var rw = 128u;
  while (rw > 0u) {
    if (lid.x < rw) { red[lid.x] = red[lid.x] + red[lid.x + rw]; }
    workgroupBarrier();
    rw = rw >> 1u;
  }
  if (lid.x == 0u && act) {
    y[expert * mp.m + row] = red[0];
  }
}