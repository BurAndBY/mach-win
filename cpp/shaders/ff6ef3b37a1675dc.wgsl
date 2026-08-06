
@group(0) @binding(0) var<storage, read> x: array<f32>;      // [T, 2048]
@group(0) @binding(1) var<storage, read> w: array<f32>;      // [2048]
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = wid.x;
  var ss = 0.0;
  for (var i = lid.x; i < 2048u; i = i + 256u) {
    let v = x[t * 2048u + i];
    ss = ss + v * v;
  }
  red[lid.x] = ss;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (lid.x < s) { red[lid.x] = red[lid.x] + red[lid.x + s]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(red[0] / 2048.0 + 0.000001);
  for (var i = lid.x; i < 2048u; i = i + 256u) {
    y[t * 2048u + i] = (1.0 + w[i]) * x[t * 2048u + i] * inv;
  }
}