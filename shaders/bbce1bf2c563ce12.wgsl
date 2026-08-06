
@group(0) @binding(0) var<storage, read> trellis: array<u32>;
@group(0) @binding(1) var<storage, read> tlut2: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> x0: array<f32>;
@group(0) @binding(3) var<storage, read> x1: array<f32>;
@group(0) @binding(4) var<storage, read> x2: array<f32>;
@group(0) @binding(5) var<storage, read_write> y0out: array<f32>;
@group(0) @binding(6) var<storage, read_write> y1out: array<f32>;
@group(0) @binding(7) var<storage, read_write> y2out: array<f32>;


fn read_u16(idx: u32) -> u32 {
  let w = trellis[idx >> 1u];
  return (w >> ((idx & 1u) * 16u)) & 0xFFFFu;
}
fn tile_bit(wordBase: u32, pos0: u32) -> u32 {
  var pos = pos0;
  if (pos >= 1024u) { pos = pos - 1024u; }   // tail-biting wrap
  let w = read_u16(wordBase + (pos >> 4u));
  return (w >> (15u - (pos & 15u))) & 1u;
}
fn f16_to_f32(h: u32) -> f32 {
  let sgn = select(1.0, -1.0, (h & 0x8000u) != 0u);
  let e = (h >> 10u) & 0x1Fu;
  let m = h & 0x3FFu;
  if (e == 0u) { return sgn * ldexp(f32(m), -24); }      // subnormal (exact)
  return sgn * ldexp(f32(m + 1024u), i32(e) - 25);       // normal (exact)
}
fn f16_round(x: f32) -> f32 {
  let u = bitcast<u32>(x);
  let sign16 = (u >> 16u) & 0x8000u;
  let a = u & 0x7FFFFFFFu;
  var h: u32;
  if (a >= 0x47800000u) {                                // overflow -> inf/nan
    h = select(sign16 | 0x7C00u, sign16 | 0x7E00u, a > 0x7F800000u);
  } else if (a < 0x38800000u) {                          // f16-subnormal range
    // q = round(m32 * 2^(e-126)) onto the 2^-24 subnormal grid
    let shift = 126u - (a >> 23u);
    if (shift > 24u) { h = sign16; }                     // underflow to zero
    else {
      let mant = (a & 0x7FFFFFu) | 0x800000u;
      let q = mant >> shift;
      let rem = mant & ((1u << shift) - 1u);
      let mid = 1u << (shift - 1u);
      var r = q;
      if (rem > mid || (rem == mid && (q & 1u) == 1u)) { r = r + 1u; }
      h = sign16 | r;
    }
  } else {                                               // normal, RNE on 13 bits
    let e = ((a >> 23u) - 112u) << 10u;
    var hh = sign16 | (e & 0x7C00u) | ((a >> 13u) & 0x3FFu);
    let rem = a & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hh & 1u) == 1u)) { hh = hh + 1u; }
    h = hh;
  }
  return f16_to_f32(h);
}
fn lut_row_neg(s: u32) -> vec2<u32> {
  let p = s * (s + 1u);                    // s < 2^16 -> exact in u32
  let row = (p >> 6u) & 511u;
  let neg = (p >> 15u) & 1u;
  return vec2<u32>(row, neg);
}

var<workgroup> acc: array<f32, 2048>;


@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {


  let tileRow = wid.x;
  var y0 = 0.0;
  var y1 = 0.0;
  var y2 = 0.0;
  var y3 = 0.0;
  var y4 = 0.0;
  var y5 = 0.0;
  var y6 = 0.0;
  var y7 = 0.0;
  var y8 = 0.0;
  var y9 = 0.0;
  var y10 = 0.0;
  var y11 = 0.0;
  var y12 = 0.0;
  var y13 = 0.0;
  var y14 = 0.0;
  var y15 = 0.0;
  for (var t = lid.x; t < 128u; t = t + 128u) {
    let tile = tileRow * 128u + t;
    let wordBase = tile * 64u;
    let colBase = t * 16u;
    var xv: array<f32, 16>;
  if (tileRow < 512u) {
    xv[0] = x0[colBase + 0u];
    xv[1] = x0[colBase + 1u];
    xv[2] = x0[colBase + 2u];
    xv[3] = x0[colBase + 3u];
    xv[4] = x0[colBase + 4u];
    xv[5] = x0[colBase + 5u];
    xv[6] = x0[colBase + 6u];
    xv[7] = x0[colBase + 7u];
    xv[8] = x0[colBase + 8u];
    xv[9] = x0[colBase + 9u];
    xv[10] = x0[colBase + 10u];
    xv[11] = x0[colBase + 11u];
    xv[12] = x0[colBase + 12u];
    xv[13] = x0[colBase + 13u];
    xv[14] = x0[colBase + 14u];
    xv[15] = x0[colBase + 15u];
  }
  else if (tileRow < 544u) {
    xv[0] = x1[colBase + 0u];
    xv[1] = x1[colBase + 1u];
    xv[2] = x1[colBase + 2u];
    xv[3] = x1[colBase + 3u];
    xv[4] = x1[colBase + 4u];
    xv[5] = x1[colBase + 5u];
    xv[6] = x1[colBase + 6u];
    xv[7] = x1[colBase + 7u];
    xv[8] = x1[colBase + 8u];
    xv[9] = x1[colBase + 9u];
    xv[10] = x1[colBase + 10u];
    xv[11] = x1[colBase + 11u];
    xv[12] = x1[colBase + 12u];
    xv[13] = x1[colBase + 13u];
    xv[14] = x1[colBase + 14u];
    xv[15] = x1[colBase + 15u];
  }
  else if (tileRow < 576u) {
    xv[0] = x2[colBase + 0u];
    xv[1] = x2[colBase + 1u];
    xv[2] = x2[colBase + 2u];
    xv[3] = x2[colBase + 3u];
    xv[4] = x2[colBase + 4u];
    xv[5] = x2[colBase + 5u];
    xv[6] = x2[colBase + 6u];
    xv[7] = x2[colBase + 7u];
    xv[8] = x2[colBase + 8u];
    xv[9] = x2[colBase + 9u];
    xv[10] = x2[colBase + 10u];
    xv[11] = x2[colBase + 11u];
    xv[12] = x2[colBase + 12u];
    xv[13] = x2[colBase + 13u];
    xv[14] = x2[colBase + 14u];
    xv[15] = x2[colBase + 15u];
  }
    var s = read_u16(wordBase);
    var bb = 0u;

    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y0 = y0 + select(t2.x, -t2.x, rn.y == 1u) * xv[0];
      y0 = y0 + t2.y * xv[1];
    }
    bb = read_u16(wordBase + 1u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y0 = y0 + select(t2.x, -t2.x, rn.y == 1u) * xv[2];
      y0 = y0 + t2.y * xv[3];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y0 = y0 + select(t2.x, -t2.x, rn.y == 1u) * xv[4];
      y0 = y0 + t2.y * xv[5];
    }
    bb = read_u16(wordBase + 2u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y0 = y0 + select(t2.x, -t2.x, rn.y == 1u) * xv[6];
      y0 = y0 + t2.y * xv[7];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y0 = y0 + select(t2.x, -t2.x, rn.y == 1u) * xv[8];
      y0 = y0 + t2.y * xv[9];
    }
    bb = read_u16(wordBase + 3u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y0 = y0 + select(t2.x, -t2.x, rn.y == 1u) * xv[10];
      y0 = y0 + t2.y * xv[11];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y0 = y0 + select(t2.x, -t2.x, rn.y == 1u) * xv[12];
      y0 = y0 + t2.y * xv[13];
    }
    bb = read_u16(wordBase + 4u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y0 = y0 + select(t2.x, -t2.x, rn.y == 1u) * xv[14];
      y0 = y0 + t2.y * xv[15];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y1 = y1 + select(t2.x, -t2.x, rn.y == 1u) * xv[0];
      y1 = y1 + t2.y * xv[1];
    }
    bb = read_u16(wordBase + 5u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y1 = y1 + select(t2.x, -t2.x, rn.y == 1u) * xv[2];
      y1 = y1 + t2.y * xv[3];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y1 = y1 + select(t2.x, -t2.x, rn.y == 1u) * xv[4];
      y1 = y1 + t2.y * xv[5];
    }
    bb = read_u16(wordBase + 6u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y1 = y1 + select(t2.x, -t2.x, rn.y == 1u) * xv[6];
      y1 = y1 + t2.y * xv[7];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y1 = y1 + select(t2.x, -t2.x, rn.y == 1u) * xv[8];
      y1 = y1 + t2.y * xv[9];
    }
    bb = read_u16(wordBase + 7u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y1 = y1 + select(t2.x, -t2.x, rn.y == 1u) * xv[10];
      y1 = y1 + t2.y * xv[11];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y1 = y1 + select(t2.x, -t2.x, rn.y == 1u) * xv[12];
      y1 = y1 + t2.y * xv[13];
    }
    bb = read_u16(wordBase + 8u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y1 = y1 + select(t2.x, -t2.x, rn.y == 1u) * xv[14];
      y1 = y1 + t2.y * xv[15];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y2 = y2 + select(t2.x, -t2.x, rn.y == 1u) * xv[0];
      y2 = y2 + t2.y * xv[1];
    }
    bb = read_u16(wordBase + 9u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y2 = y2 + select(t2.x, -t2.x, rn.y == 1u) * xv[2];
      y2 = y2 + t2.y * xv[3];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y2 = y2 + select(t2.x, -t2.x, rn.y == 1u) * xv[4];
      y2 = y2 + t2.y * xv[5];
    }
    bb = read_u16(wordBase + 10u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y2 = y2 + select(t2.x, -t2.x, rn.y == 1u) * xv[6];
      y2 = y2 + t2.y * xv[7];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y2 = y2 + select(t2.x, -t2.x, rn.y == 1u) * xv[8];
      y2 = y2 + t2.y * xv[9];
    }
    bb = read_u16(wordBase + 11u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y2 = y2 + select(t2.x, -t2.x, rn.y == 1u) * xv[10];
      y2 = y2 + t2.y * xv[11];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y2 = y2 + select(t2.x, -t2.x, rn.y == 1u) * xv[12];
      y2 = y2 + t2.y * xv[13];
    }
    bb = read_u16(wordBase + 12u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y2 = y2 + select(t2.x, -t2.x, rn.y == 1u) * xv[14];
      y2 = y2 + t2.y * xv[15];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y3 = y3 + select(t2.x, -t2.x, rn.y == 1u) * xv[0];
      y3 = y3 + t2.y * xv[1];
    }
    bb = read_u16(wordBase + 13u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y3 = y3 + select(t2.x, -t2.x, rn.y == 1u) * xv[2];
      y3 = y3 + t2.y * xv[3];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y3 = y3 + select(t2.x, -t2.x, rn.y == 1u) * xv[4];
      y3 = y3 + t2.y * xv[5];
    }
    bb = read_u16(wordBase + 14u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y3 = y3 + select(t2.x, -t2.x, rn.y == 1u) * xv[6];
      y3 = y3 + t2.y * xv[7];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y3 = y3 + select(t2.x, -t2.x, rn.y == 1u) * xv[8];
      y3 = y3 + t2.y * xv[9];
    }
    bb = read_u16(wordBase + 15u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y3 = y3 + select(t2.x, -t2.x, rn.y == 1u) * xv[10];
      y3 = y3 + t2.y * xv[11];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y3 = y3 + select(t2.x, -t2.x, rn.y == 1u) * xv[12];
      y3 = y3 + t2.y * xv[13];
    }
    bb = read_u16(wordBase + 16u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y3 = y3 + select(t2.x, -t2.x, rn.y == 1u) * xv[14];
      y3 = y3 + t2.y * xv[15];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y4 = y4 + select(t2.x, -t2.x, rn.y == 1u) * xv[0];
      y4 = y4 + t2.y * xv[1];
    }
    bb = read_u16(wordBase + 17u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y4 = y4 + select(t2.x, -t2.x, rn.y == 1u) * xv[2];
      y4 = y4 + t2.y * xv[3];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y4 = y4 + select(t2.x, -t2.x, rn.y == 1u) * xv[4];
      y4 = y4 + t2.y * xv[5];
    }
    bb = read_u16(wordBase + 18u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y4 = y4 + select(t2.x, -t2.x, rn.y == 1u) * xv[6];
      y4 = y4 + t2.y * xv[7];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y4 = y4 + select(t2.x, -t2.x, rn.y == 1u) * xv[8];
      y4 = y4 + t2.y * xv[9];
    }
    bb = read_u16(wordBase + 19u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y4 = y4 + select(t2.x, -t2.x, rn.y == 1u) * xv[10];
      y4 = y4 + t2.y * xv[11];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y4 = y4 + select(t2.x, -t2.x, rn.y == 1u) * xv[12];
      y4 = y4 + t2.y * xv[13];
    }
    bb = read_u16(wordBase + 20u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y4 = y4 + select(t2.x, -t2.x, rn.y == 1u) * xv[14];
      y4 = y4 + t2.y * xv[15];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y5 = y5 + select(t2.x, -t2.x, rn.y == 1u) * xv[0];
      y5 = y5 + t2.y * xv[1];
    }
    bb = read_u16(wordBase + 21u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y5 = y5 + select(t2.x, -t2.x, rn.y == 1u) * xv[2];
      y5 = y5 + t2.y * xv[3];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y5 = y5 + select(t2.x, -t2.x, rn.y == 1u) * xv[4];
      y5 = y5 + t2.y * xv[5];
    }
    bb = read_u16(wordBase + 22u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y5 = y5 + select(t2.x, -t2.x, rn.y == 1u) * xv[6];
      y5 = y5 + t2.y * xv[7];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y5 = y5 + select(t2.x, -t2.x, rn.y == 1u) * xv[8];
      y5 = y5 + t2.y * xv[9];
    }
    bb = read_u16(wordBase + 23u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y5 = y5 + select(t2.x, -t2.x, rn.y == 1u) * xv[10];
      y5 = y5 + t2.y * xv[11];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y5 = y5 + select(t2.x, -t2.x, rn.y == 1u) * xv[12];
      y5 = y5 + t2.y * xv[13];
    }
    bb = read_u16(wordBase + 24u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y5 = y5 + select(t2.x, -t2.x, rn.y == 1u) * xv[14];
      y5 = y5 + t2.y * xv[15];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y6 = y6 + select(t2.x, -t2.x, rn.y == 1u) * xv[0];
      y6 = y6 + t2.y * xv[1];
    }
    bb = read_u16(wordBase + 25u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y6 = y6 + select(t2.x, -t2.x, rn.y == 1u) * xv[2];
      y6 = y6 + t2.y * xv[3];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y6 = y6 + select(t2.x, -t2.x, rn.y == 1u) * xv[4];
      y6 = y6 + t2.y * xv[5];
    }
    bb = read_u16(wordBase + 26u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y6 = y6 + select(t2.x, -t2.x, rn.y == 1u) * xv[6];
      y6 = y6 + t2.y * xv[7];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y6 = y6 + select(t2.x, -t2.x, rn.y == 1u) * xv[8];
      y6 = y6 + t2.y * xv[9];
    }
    bb = read_u16(wordBase + 27u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y6 = y6 + select(t2.x, -t2.x, rn.y == 1u) * xv[10];
      y6 = y6 + t2.y * xv[11];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y6 = y6 + select(t2.x, -t2.x, rn.y == 1u) * xv[12];
      y6 = y6 + t2.y * xv[13];
    }
    bb = read_u16(wordBase + 28u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y6 = y6 + select(t2.x, -t2.x, rn.y == 1u) * xv[14];
      y6 = y6 + t2.y * xv[15];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y7 = y7 + select(t2.x, -t2.x, rn.y == 1u) * xv[0];
      y7 = y7 + t2.y * xv[1];
    }
    bb = read_u16(wordBase + 29u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y7 = y7 + select(t2.x, -t2.x, rn.y == 1u) * xv[2];
      y7 = y7 + t2.y * xv[3];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y7 = y7 + select(t2.x, -t2.x, rn.y == 1u) * xv[4];
      y7 = y7 + t2.y * xv[5];
    }
    bb = read_u16(wordBase + 30u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y7 = y7 + select(t2.x, -t2.x, rn.y == 1u) * xv[6];
      y7 = y7 + t2.y * xv[7];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y7 = y7 + select(t2.x, -t2.x, rn.y == 1u) * xv[8];
      y7 = y7 + t2.y * xv[9];
    }
    bb = read_u16(wordBase + 31u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y7 = y7 + select(t2.x, -t2.x, rn.y == 1u) * xv[10];
      y7 = y7 + t2.y * xv[11];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y7 = y7 + select(t2.x, -t2.x, rn.y == 1u) * xv[12];
      y7 = y7 + t2.y * xv[13];
    }
    bb = read_u16(wordBase + 32u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y7 = y7 + select(t2.x, -t2.x, rn.y == 1u) * xv[14];
      y7 = y7 + t2.y * xv[15];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y8 = y8 + select(t2.x, -t2.x, rn.y == 1u) * xv[0];
      y8 = y8 + t2.y * xv[1];
    }
    bb = read_u16(wordBase + 33u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y8 = y8 + select(t2.x, -t2.x, rn.y == 1u) * xv[2];
      y8 = y8 + t2.y * xv[3];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y8 = y8 + select(t2.x, -t2.x, rn.y == 1u) * xv[4];
      y8 = y8 + t2.y * xv[5];
    }
    bb = read_u16(wordBase + 34u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y8 = y8 + select(t2.x, -t2.x, rn.y == 1u) * xv[6];
      y8 = y8 + t2.y * xv[7];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y8 = y8 + select(t2.x, -t2.x, rn.y == 1u) * xv[8];
      y8 = y8 + t2.y * xv[9];
    }
    bb = read_u16(wordBase + 35u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y8 = y8 + select(t2.x, -t2.x, rn.y == 1u) * xv[10];
      y8 = y8 + t2.y * xv[11];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y8 = y8 + select(t2.x, -t2.x, rn.y == 1u) * xv[12];
      y8 = y8 + t2.y * xv[13];
    }
    bb = read_u16(wordBase + 36u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y8 = y8 + select(t2.x, -t2.x, rn.y == 1u) * xv[14];
      y8 = y8 + t2.y * xv[15];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y9 = y9 + select(t2.x, -t2.x, rn.y == 1u) * xv[0];
      y9 = y9 + t2.y * xv[1];
    }
    bb = read_u16(wordBase + 37u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y9 = y9 + select(t2.x, -t2.x, rn.y == 1u) * xv[2];
      y9 = y9 + t2.y * xv[3];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y9 = y9 + select(t2.x, -t2.x, rn.y == 1u) * xv[4];
      y9 = y9 + t2.y * xv[5];
    }
    bb = read_u16(wordBase + 38u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y9 = y9 + select(t2.x, -t2.x, rn.y == 1u) * xv[6];
      y9 = y9 + t2.y * xv[7];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y9 = y9 + select(t2.x, -t2.x, rn.y == 1u) * xv[8];
      y9 = y9 + t2.y * xv[9];
    }
    bb = read_u16(wordBase + 39u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y9 = y9 + select(t2.x, -t2.x, rn.y == 1u) * xv[10];
      y9 = y9 + t2.y * xv[11];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y9 = y9 + select(t2.x, -t2.x, rn.y == 1u) * xv[12];
      y9 = y9 + t2.y * xv[13];
    }
    bb = read_u16(wordBase + 40u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y9 = y9 + select(t2.x, -t2.x, rn.y == 1u) * xv[14];
      y9 = y9 + t2.y * xv[15];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y10 = y10 + select(t2.x, -t2.x, rn.y == 1u) * xv[0];
      y10 = y10 + t2.y * xv[1];
    }
    bb = read_u16(wordBase + 41u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y10 = y10 + select(t2.x, -t2.x, rn.y == 1u) * xv[2];
      y10 = y10 + t2.y * xv[3];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y10 = y10 + select(t2.x, -t2.x, rn.y == 1u) * xv[4];
      y10 = y10 + t2.y * xv[5];
    }
    bb = read_u16(wordBase + 42u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y10 = y10 + select(t2.x, -t2.x, rn.y == 1u) * xv[6];
      y10 = y10 + t2.y * xv[7];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y10 = y10 + select(t2.x, -t2.x, rn.y == 1u) * xv[8];
      y10 = y10 + t2.y * xv[9];
    }
    bb = read_u16(wordBase + 43u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y10 = y10 + select(t2.x, -t2.x, rn.y == 1u) * xv[10];
      y10 = y10 + t2.y * xv[11];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y10 = y10 + select(t2.x, -t2.x, rn.y == 1u) * xv[12];
      y10 = y10 + t2.y * xv[13];
    }
    bb = read_u16(wordBase + 44u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y10 = y10 + select(t2.x, -t2.x, rn.y == 1u) * xv[14];
      y10 = y10 + t2.y * xv[15];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y11 = y11 + select(t2.x, -t2.x, rn.y == 1u) * xv[0];
      y11 = y11 + t2.y * xv[1];
    }
    bb = read_u16(wordBase + 45u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y11 = y11 + select(t2.x, -t2.x, rn.y == 1u) * xv[2];
      y11 = y11 + t2.y * xv[3];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y11 = y11 + select(t2.x, -t2.x, rn.y == 1u) * xv[4];
      y11 = y11 + t2.y * xv[5];
    }
    bb = read_u16(wordBase + 46u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y11 = y11 + select(t2.x, -t2.x, rn.y == 1u) * xv[6];
      y11 = y11 + t2.y * xv[7];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y11 = y11 + select(t2.x, -t2.x, rn.y == 1u) * xv[8];
      y11 = y11 + t2.y * xv[9];
    }
    bb = read_u16(wordBase + 47u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y11 = y11 + select(t2.x, -t2.x, rn.y == 1u) * xv[10];
      y11 = y11 + t2.y * xv[11];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y11 = y11 + select(t2.x, -t2.x, rn.y == 1u) * xv[12];
      y11 = y11 + t2.y * xv[13];
    }
    bb = read_u16(wordBase + 48u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y11 = y11 + select(t2.x, -t2.x, rn.y == 1u) * xv[14];
      y11 = y11 + t2.y * xv[15];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y12 = y12 + select(t2.x, -t2.x, rn.y == 1u) * xv[0];
      y12 = y12 + t2.y * xv[1];
    }
    bb = read_u16(wordBase + 49u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y12 = y12 + select(t2.x, -t2.x, rn.y == 1u) * xv[2];
      y12 = y12 + t2.y * xv[3];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y12 = y12 + select(t2.x, -t2.x, rn.y == 1u) * xv[4];
      y12 = y12 + t2.y * xv[5];
    }
    bb = read_u16(wordBase + 50u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y12 = y12 + select(t2.x, -t2.x, rn.y == 1u) * xv[6];
      y12 = y12 + t2.y * xv[7];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y12 = y12 + select(t2.x, -t2.x, rn.y == 1u) * xv[8];
      y12 = y12 + t2.y * xv[9];
    }
    bb = read_u16(wordBase + 51u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y12 = y12 + select(t2.x, -t2.x, rn.y == 1u) * xv[10];
      y12 = y12 + t2.y * xv[11];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y12 = y12 + select(t2.x, -t2.x, rn.y == 1u) * xv[12];
      y12 = y12 + t2.y * xv[13];
    }
    bb = read_u16(wordBase + 52u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y12 = y12 + select(t2.x, -t2.x, rn.y == 1u) * xv[14];
      y12 = y12 + t2.y * xv[15];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y13 = y13 + select(t2.x, -t2.x, rn.y == 1u) * xv[0];
      y13 = y13 + t2.y * xv[1];
    }
    bb = read_u16(wordBase + 53u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y13 = y13 + select(t2.x, -t2.x, rn.y == 1u) * xv[2];
      y13 = y13 + t2.y * xv[3];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y13 = y13 + select(t2.x, -t2.x, rn.y == 1u) * xv[4];
      y13 = y13 + t2.y * xv[5];
    }
    bb = read_u16(wordBase + 54u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y13 = y13 + select(t2.x, -t2.x, rn.y == 1u) * xv[6];
      y13 = y13 + t2.y * xv[7];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y13 = y13 + select(t2.x, -t2.x, rn.y == 1u) * xv[8];
      y13 = y13 + t2.y * xv[9];
    }
    bb = read_u16(wordBase + 55u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y13 = y13 + select(t2.x, -t2.x, rn.y == 1u) * xv[10];
      y13 = y13 + t2.y * xv[11];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y13 = y13 + select(t2.x, -t2.x, rn.y == 1u) * xv[12];
      y13 = y13 + t2.y * xv[13];
    }
    bb = read_u16(wordBase + 56u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y13 = y13 + select(t2.x, -t2.x, rn.y == 1u) * xv[14];
      y13 = y13 + t2.y * xv[15];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y14 = y14 + select(t2.x, -t2.x, rn.y == 1u) * xv[0];
      y14 = y14 + t2.y * xv[1];
    }
    bb = read_u16(wordBase + 57u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y14 = y14 + select(t2.x, -t2.x, rn.y == 1u) * xv[2];
      y14 = y14 + t2.y * xv[3];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y14 = y14 + select(t2.x, -t2.x, rn.y == 1u) * xv[4];
      y14 = y14 + t2.y * xv[5];
    }
    bb = read_u16(wordBase + 58u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y14 = y14 + select(t2.x, -t2.x, rn.y == 1u) * xv[6];
      y14 = y14 + t2.y * xv[7];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y14 = y14 + select(t2.x, -t2.x, rn.y == 1u) * xv[8];
      y14 = y14 + t2.y * xv[9];
    }
    bb = read_u16(wordBase + 59u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y14 = y14 + select(t2.x, -t2.x, rn.y == 1u) * xv[10];
      y14 = y14 + t2.y * xv[11];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y14 = y14 + select(t2.x, -t2.x, rn.y == 1u) * xv[12];
      y14 = y14 + t2.y * xv[13];
    }
    bb = read_u16(wordBase + 60u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y14 = y14 + select(t2.x, -t2.x, rn.y == 1u) * xv[14];
      y14 = y14 + t2.y * xv[15];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y15 = y15 + select(t2.x, -t2.x, rn.y == 1u) * xv[0];
      y15 = y15 + t2.y * xv[1];
    }
    bb = read_u16(wordBase + 61u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y15 = y15 + select(t2.x, -t2.x, rn.y == 1u) * xv[2];
      y15 = y15 + t2.y * xv[3];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y15 = y15 + select(t2.x, -t2.x, rn.y == 1u) * xv[4];
      y15 = y15 + t2.y * xv[5];
    }
    bb = read_u16(wordBase + 62u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y15 = y15 + select(t2.x, -t2.x, rn.y == 1u) * xv[6];
      y15 = y15 + t2.y * xv[7];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y15 = y15 + select(t2.x, -t2.x, rn.y == 1u) * xv[8];
      y15 = y15 + t2.y * xv[9];
    }
    bb = read_u16(wordBase + 63u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y15 = y15 + select(t2.x, -t2.x, rn.y == 1u) * xv[10];
      y15 = y15 + t2.y * xv[11];
    }
    s = ((s << 8u) & 0xFFFFu) | (bb & 0xFFu);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y15 = y15 + select(t2.x, -t2.x, rn.y == 1u) * xv[12];
      y15 = y15 + t2.y * xv[13];
    }
    bb = read_u16(wordBase + 0u);
    s = ((s << 8u) & 0xFFFFu) | (bb >> 8u);
    {
      let rn = lut_row_neg(s);
      let t2 = tlut2[rn.x];
      y15 = y15 + select(t2.x, -t2.x, rn.y == 1u) * xv[14];
      y15 = y15 + t2.y * xv[15];
    }
  }
  acc[lid.x * 16u + 0u] = y0;
  acc[lid.x * 16u + 1u] = y1;
  acc[lid.x * 16u + 2u] = y2;
  acc[lid.x * 16u + 3u] = y3;
  acc[lid.x * 16u + 4u] = y4;
  acc[lid.x * 16u + 5u] = y5;
  acc[lid.x * 16u + 6u] = y6;
  acc[lid.x * 16u + 7u] = y7;
  acc[lid.x * 16u + 8u] = y8;
  acc[lid.x * 16u + 9u] = y9;
  acc[lid.x * 16u + 10u] = y10;
  acc[lid.x * 16u + 11u] = y11;
  acc[lid.x * 16u + 12u] = y12;
  acc[lid.x * 16u + 13u] = y13;
  acc[lid.x * 16u + 14u] = y14;
  acc[lid.x * 16u + 15u] = y15;
  workgroupBarrier();
  if (lid.x < 16u) {
    var total = 0.0;
    for (var t = 0u; t < 128u; t = t + 1u) {
      total = total + acc[t * 16u + lid.x];
    }
    if (tileRow < 512u) {
      y0out[(tileRow - 0u) * 16u + lid.x] = total;
    } else if (tileRow < 544u) {
      y1out[(tileRow - 512u) * 16u + lid.x] = total;
    } else if (tileRow < 576u) {
      y2out[(tileRow - 544u) * 16u + lid.x] = total;
    }
  }
}