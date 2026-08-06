
@group(0) @binding(0) var<storage, read_write> data: array<f32>;



var<workgroup> sh: array<f32, 128>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let flat = wid.x * 128u;
  let base = flat;
  
  for (var i = lid.x; i < 128u; i = i + 256u) {
    var v = data[base + i];
    
    sh[i] = v;
  }
  workgroupBarrier();
  var span = 1u;
  while (span < 128u) {
    for (var pr = lid.x; pr < 64u; pr = pr + 256u) {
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
  for (var i = lid.x; i < 128u; i = i + 256u) { data[base + i] = sh[i]; }
}