// HLS reference implementation of an 8-lane MXU slice (Catapult C++), used to
// cross-check the Chisel MXU lane PPA.  Same arithmetic as the ISA:
//   dot = sum_{k<32} a_k * b_k   (INT8 x INT4, exact)
//   s   = fp32(sa * sb)
//   acc = fma(float(dot), s, acc)
#pragma once
#include <ac_int.h>
#include <ac_std_float.h>

static const int LANES = 8;
typedef ac_std_float<32, 8> f32;
typedef ac_int<32 * 8, false> blk_a_t;              // 32 x int8
typedef ac_int<LANES * 32 * 4, false> blk_b_t;      // LANES x 32 x int4
typedef ac_int<LANES * 32, false> vec32_t;          // LANES x fp32 bits

#pragma hls_design top
void mxu_lanes(blk_a_t a, blk_b_t b, ac_int<32, false> sa, vec32_t sb, vec32_t acc_in, vec32_t &acc_out);
