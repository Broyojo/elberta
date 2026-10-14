#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mc_scverify.h>
#include "mxu_lane.h"

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

CCS_MAIN(int argc, char **argv) {
  srand(1);
  int bad = 0;
  for (int it = 0; it < 2000; it++) {
    blk_a_t a = 0; blk_b_t b = 0; vec32_t sb = 0, acc = 0, out;
    int av[32], bv[LANES][32];
    float fsb[LANES], facc[LANES];
    for (int k = 0; k < 32; k++) { av[k] = rand() % 255 - 127; a.set_slc(8 * k, ac_int<8, true>(av[k])); }
    for (int l = 0; l < LANES; l++) {
      for (int k = 0; k < 32; k++) { bv[l][k] = rand() % 16 - 8; b.set_slc(4 * (l * 32 + k), ac_int<4, true>(bv[l][k])); }
      fsb[l] = (rand() % 1000 + 1) * 1e-5f; facc[l] = (rand() % 20001 - 10000) * 0.37f;
      sb.set_slc(32 * l, ac_int<32, false>(f2u(fsb[l])));
      acc.set_slc(32 * l, ac_int<32, false>(f2u(facc[l])));
    }
    float fsa = (rand() % 1000 + 1) * 1e-4f;
    CCS_DESIGN(mxu_lanes)(a, b, ac_int<32, false>(f2u(fsa)), sb, acc, out);
    for (int l = 0; l < LANES; l++) {
      int dot = 0;
      for (int k = 0; k < 32; k++) dot += av[k] * bv[l][k];
      float s = fsa * fsb[l];
      float ref = std::fma((float)dot, s, facc[l]);
      if (f2u(ref) != (uint32_t)out.slc<32>(32 * l).to_uint()) { if (bad < 5) printf("lane %d: %08x vs %08x\n", l, f2u(ref), (unsigned)out.slc<32>(32 * l).to_uint()); bad++; }
    }
  }
  printf(bad ? "HLS TB FAILED %d\n" : "HLS TB PASSED (bit-exact vs std::fma)\n", bad);
  CCS_RETURN(bad != 0);
}
