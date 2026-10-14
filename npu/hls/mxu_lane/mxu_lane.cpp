#include "mxu_lane.h"

#pragma hls_design top
void mxu_lanes(blk_a_t a, blk_b_t b, ac_int<32, false> sa, vec32_t sb, vec32_t acc_in, vec32_t &acc_out) {
  f32 fsa;
  fsa.set_data(ac_int<32, true>(sa));
  vec32_t out = 0;
#pragma hls_unroll yes
  for (int l = 0; l < LANES; l++) {
    ac_int<20, true> dot = 0;
#pragma hls_unroll yes
    for (int k = 0; k < 32; k++) {
      ac_int<8, true> av = a.slc<8>(8 * k);
      ac_int<4, true> bv = b.slc<4>(4 * (l * 32 + k));
      dot += av * bv;
    }
    f32 fsb, acc;
    fsb.set_data((ac_int<32, true>)sb.slc<32>(32 * l));
    acc.set_data((ac_int<32, true>)acc_in.slc<32>(32 * l));
    f32 s = fsa * fsb;
    f32 d(dot);
    f32 r = d.fma<AC_RND_CONV, false>(s, acc);
    out.set_slc(32 * l, r.data_ac_int());
  }
  acc_out = out;
}
