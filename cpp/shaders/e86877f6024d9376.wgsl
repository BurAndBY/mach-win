
@group(0) @binding(0) var<storage, read_write> data: array<f32>;
@group(0) @binding(1) var<storage, read> signs: array<f32>;
@group(0) @binding(2) var<storage, read> srcv: array<f32>;
@group(0) @binding(3) var<storage, read> routeIdx: array<u32>;
var<workgroup> sh: array<f32, 64>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let flat = wid.x * 64u;
  let base = wid.y * 2048u + flat;
  let sBase = (routeIdx[wid.y & 7u] + select(0u, 256u, wid.y >= 8u)) * 2048u;
  for (var i = lid.x; i < 64u; i = i + 256u) {
    var v = srcv[flat + i];
    v = v * signs[sBase + flat + i];
    sh[i] = v;
  }
  workgroupBarrier();
  var span = 1u;
  while (span < 64u) {
    for (var pr = lid.x; pr < 32u; pr = pr + 256u) {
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
  for (var i = lid.x; i < 64u; i = i + 256u) { data[base + i] = sh[i]; }
}