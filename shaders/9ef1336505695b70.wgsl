
@group(0) @binding(0) var<storage, read_write> data0: array<f32>;
@group(0) @binding(1) var<storage, read_write> data1: array<f32>;
@group(0) @binding(2) var<storage, read_write> data2: array<f32>;
@group(0) @binding(3) var<storage, read> signs0: array<f32>;
@group(0) @binding(4) var<storage, read> signs1: array<f32>;
@group(0) @binding(5) var<storage, read> signs2: array<f32>;
@group(0) @binding(6) var<storage, read> srcv: array<f32>;
var<workgroup> sh: array<f32, 64>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let flat = wid.x * 64u;
  if (wid.y == 0u) {
    for (var i = lid.x; i < 64u; i = i + 256u) { sh[i] = srcv[flat + i] * signs0[flat + i]; }
  } else if (wid.y == 1u) {
    for (var i = lid.x; i < 64u; i = i + 256u) { sh[i] = srcv[flat + i] * signs1[flat + i]; }
  } else if (wid.y == 2u) {
    for (var i = lid.x; i < 64u; i = i + 256u) { sh[i] = srcv[flat + i] * signs2[flat + i]; }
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
  if (wid.y == 0u) {
    for (var i = lid.x; i < 64u; i = i + 256u) { data0[flat + i] = sh[i]; }
  } else if (wid.y == 1u) {
    for (var i = lid.x; i < 64u; i = i + 256u) { data1[flat + i] = sh[i]; }
  } else if (wid.y == 2u) {
    for (var i = lid.x; i < 64u; i = i + 256u) { data2[flat + i] = sh[i]; }
  }
}