
@group(0) @binding(0) var<storage, read_write> x: array<f32>;   // [2048]
@group(0) @binding(1) var<storage, read> moe: array<f32>;       // [2048]
@group(0) @binding(2) var<storage, read> dY: array<f32>;        // [8, 2048]
@group(0) @binding(3) var<storage, read> wts: array<f32>;       // [8]
@group(0) @binding(4) var<storage, read> w: array<f32>;         // [2048]
@group(0) @binding(5) var<storage, read_write> y: array<f32>;   // [2048]
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  var ss = 0.0;
  for (var i = lid.x; i < 2048u; i = i + 256u) {
    var acc = moe[i];
    for (var k = 0u; k < 8u; k = k + 1u) {
      acc = acc + wts[k] * dY[k * 2048u + i];
    }
    let v = x[i] + acc;
    x[i] = v;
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
    y[i] = (1.0 + w[i]) * x[i] * inv;
  }
}