// VXU microprogram interpreter -- the architectural definition of every uop
// (see npu_isa.h).  The RTL vector unit is checked bit-exactly against this.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "npusim.h"
#include "vxu_ops.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace npu {

namespace {
constexpr int C = NPU_VCHUNK;

struct Stream {
  uint64_t base = 0;
  int64_t rs = 0, cs = 0, bs = 0;
  unsigned dt = NPU_DT_F32;
};

inline unsigned esz(unsigned dt) { return dt == NPU_DT_I4 ? 1 : npu_dtype_bits(dt) / 8; }

struct RowCtx {
  float v[NPU_VREGS][C];
  float s[NPU_SREGS];
  float bc[C];  // broadcast scratch
};
}  // namespace

void Sim::vec(const npu_desc_t &d, DescStats &st) {
  const unsigned x = NPU_D_X(d.s[0]);
  Stream in[3], out[2];
  in[0].dt = x & 15; in[1].dt = (x >> 4) & 15; out[0].dt = (x >> 8) & 15; in[2].dt = (x >> 12) & 15;
  out[1].dt = in[2].dt;
  const int64_t R = slot(d, 2), Cols = slot(d, 3);
  const int64_t batch = std::max<uint32_t>(1, slot(d, 5));
  in[0].base = addr(d, 6); in[1].base = addr(d, 8); out[0].base = addr(d, 10); in[2].base = addr(d, 12);
  out[1].base = in[2].base;
  in[0].rs = (int32_t)slot(d, 14); in[1].rs = (int32_t)slot(d, 15); out[0].rs = (int32_t)slot(d, 16); in[2].rs = (int32_t)slot(d, 17);
  in[0].cs = (int32_t)slot(d, 18); in[1].cs = (int32_t)slot(d, 19); out[0].cs = (int32_t)slot(d, 20); in[2].cs = (int32_t)slot(d, 21);
  in[0].bs = slot(d, 25); in[1].bs = slot(d, 26); out[0].bs = slot(d, 27); in[2].bs = slot(d, 28);
  out[1].rs = in[2].rs; out[1].cs = in[2].cs; out[1].bs = in[2].bs;
  float imm[4] = {npu_u2f(slot(d, 22)), npu_u2f(slot(d, 23)), npu_u2f(slot(d, 24)), npu_u2f(slot(d, 29))};
  const uint64_t pa = addr(d, 30);
  // descriptors the RTL rejects with NPU_ERR_ENGINE (VxuEngine sStart): column strides other than 0 and 1 (as
  // unsigned 32-bit slots), int4 inputs, packed int4 outputs other than unit-stride with an even column count
  {
    auto dt_ok = [](unsigned t) { return t != NPU_DT_I4 && t <= NPU_DT_I64; };
    bool bad = false;
    for (int k = 0; k < 3; k++)
      if (in[k].base && ((uint32_t)in[k].cs > 1 || !dt_ok(in[k].dt))) bad = true;
    for (int o = 0; o < 2; o++)
      if (out[o].base && ((uint32_t)out[o].cs > 1 ||
                          (out[o].dt == NPU_DT_I4 ? (out[o].cs != 1 || (Cols & 1)) : !dt_ok(out[o].dt))))
        bad = true;
    if (bad) { error |= NPU_ERR_ENGINE; return; }
  }
  st.fn = slot(d, 4); st.M = R; st.N = Cols; st.batch = batch;

  std::vector<uint64_t> prog(NPU_UPROG_MAX);
  {
    const uint8_t *p = mem_->ptr(pa, NPU_UPROG_MAX * 8, false);
    memcpy(prog.data(), p, NPU_UPROG_MAX * 8);
    mem_->done(pa, NPU_UPROG_MAX * 8, false);
  }
  uint64_t ld_elems = 0, st_elems = 0, uops_exec = 0;

  const int64_t rows_total = batch * R;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads > 0 ? threads : omp_get_max_threads()) \
    reduction(+ : ld_elems, st_elems, uops_exec) if (rows_total * Cols > (1 << 14))
  for (int64_t br = 0; br < rows_total; br++) {
    const int64_t b = br / R, r = br % R;
    RowCtx *cx = new RowCtx();
    memset(cx->s, 0, sizeof(cx->s));
    memset(cx->v, 0, sizeof(cx->v));
    int pc = 0, pass_start = -1;
    int64_t base = 0, n = 0, valid = 0;

    auto opnd = [&](unsigned sel) -> const float * {
      if (sel < 16) return cx->v[sel];
      float val;
      if (sel < 20) val = imm[sel - 16];
      else if (sel == NPU_SEL_CONST) val = npu_u2f((uint32_t)(prog[pc] >> 32));
      else if (sel == NPU_SEL_ROW) val = (float)r;
      else if (sel == NPU_SEL_COLS) val = (float)Cols;
      else if (sel == NPU_SEL_BATCH) val = (float)b;
      else if (sel >= NPU_SEL_S0) val = cx->s[sel - NPU_SEL_S0];
      else val = 0.f;
      for (int i = 0; i < C; i++) cx->bc[i] = val;
      return cx->bc;
    };
    auto scal = [&](unsigned sel) -> float {
      if (sel < 16) return cx->v[sel][0];
      return opnd(sel)[0];
    };

    for (int guard = 0; guard < 1 << 24; guard++) {
      const uint64_t u = prog[pc];
      const unsigned opc = u & 0xff, dd = (u >> 8) & 31, aa = (u >> 13) & 31, bb = (u >> 18) & 31, cc = (u >> 23) & 31,
                     fl = (u >> 28) & 15;
      const uint32_t k = (uint32_t)(u >> 32);
      uops_exec++;
      if (opc == NPU_U_END) break;
      if (opc == NPU_U_PASS) {
        n = k == 0 ? Cols : k == 1 ? Cols / 2 : k == 2 ? (Cols + 31) / 32 : 1;
        base = 0;
        valid = std::min<int64_t>(C, n);
        pass_start = pc + 1;
        if (n <= 0) {  // empty range: skip to matching ENDPASS
          while ((prog[pc] & 0xff) != NPU_U_ENDPASS) pc++;
        }
        pc++;
        continue;
      }
      if (opc == NPU_U_WFENCE) { pc++; continue; }  // ordering only: the model executes in program order
      if (opc == NPU_U_ENDPASS) {
        base += C;
        if (base < n) { valid = std::min<int64_t>(C, n - base); pc = pass_start; }
        else pc++;
        continue;
      }
      float *D = dd < 16 ? cx->v[dd] : nullptr;
      switch (opc) {
      case NPU_U_LD: {
        const Stream &S = in[aa % 3];
        const int64_t off = base + ((fl & 1) ? Cols / 2 : 0) + ((fl & 4) ? (int64_t)(k & 15) * Cols : 0);
        if (!S.base) { for (int i = 0; i < C; i++) D[i] = 0.f; break; }
        for (int i = 0; i < C; i++) {
          if (i >= valid) { D[i] = 0.f; continue; }
          int64_t e = off + i;
          if (S.dt == NPU_DT_I4) {
            uint64_t row = S.base + b * S.bs + r * S.rs;
            int64_t ni = e * S.cs;
            const uint8_t *p = mem_->ptr(row + (ni >> 1), 1, false);
            D[i] = load_elem(p, NPU_DT_I4, ni & 1);
            mem_->done(row + (ni >> 1), 1, false);
          } else {
            uint64_t a = S.base + b * S.bs + r * S.rs + e * S.cs * (int64_t)esz(S.dt);
            const uint8_t *p = mem_->ptr(a, esz(S.dt), false);
            D[i] = load_elem(p, S.dt, 0);
            mem_->done(a, esz(S.dt), false);
          }
        }
        ld_elems += valid;
        break;
      }
      case NPU_U_ST: {
        const Stream &S = out[dd % 2];
        if (!S.base) break;
        const float *A = opnd(aa);
        int64_t cnt = valid, off = base + ((fl & 1) ? Cols / 2 : 0) + ((fl & 4) ? (int64_t)(k & 15) * Cols : 0);
        if (fl & 2) { cnt = (valid + 31) / 32; off = base / 32; }
        for (int64_t i = 0; i < cnt; i++) {
          if (S.dt == NPU_DT_I4) {  // packed, two per byte (low nibble first)
            uint64_t row = S.base + b * S.bs + r * S.rs;
            int64_t ni = (off + i) * S.cs;
            uint8_t *p = mem_->ptr(row + (ni >> 1), 1, true);
            store_elem(p, NPU_DT_I4, ni & 1, A[i]);
            mem_->done(row + (ni >> 1), 1, true);
            continue;
          }
          uint64_t a = S.base + b * S.bs + r * S.rs + (off + i) * S.cs * (int64_t)esz(S.dt);
          uint8_t *p = mem_->ptr(a, esz(S.dt), true);
          store_elem(p, S.dt, 0, A[i]);
          mem_->done(a, esz(S.dt), true);
        }
        st_elems += cnt;
        break;
      }
      case NPU_U_RSUM: case NPU_U_RMAX: case NPU_U_RMIN: case NPU_U_RMUL: {
        const float *A = opnd(aa);
        float t = vxu::tree_reduce(opc, A, (int)valid);
        float &s = cx->s[(dd - NPU_SEL_S0) & 7];
        s = vxu::combine(opc, s, t);
        break;
      }
      case NPU_U_RARGMAX: case NPU_U_RARGMIN: {
        const float *A = opnd(aa);
        float tv, ti;
        vxu::tree_arg(opc == NPU_U_RARGMAX, A, (int)valid, (float)base, &tv, &ti);
        unsigned si = (dd - NPU_SEL_S0) & 7;
        float &sv = cx->s[si], &sx = cx->s[(si + 1) & 7];
        if (!vxu::arg_better(opc == NPU_U_RARGMAX, sv, tv)) { sv = tv; sx = ti; }
        break;
      }
      case NPU_U_SET: cx->s[(dd - NPU_SEL_S0) & 7] = scal(aa); break;
      case NPU_U_SCAN: {
        const float *A = opnd(aa);
        float &s = cx->s[(cc - NPU_SEL_S0) & 7];
        float acc = s, tmp[C];
        for (int i = 0; i < C; i++) { if (i < valid) acc = vxu::canon(acc + A[i]); tmp[i] = i < valid ? acc : 0.f; }
        s = acc;
        memcpy(D, tmp, sizeof(tmp));
        break;
      }
      case NPU_U_SEG32MAX: {
        const float *A = opnd(aa);
        float tmp[C];
        for (int j = 0; j < C; j++) tmp[j] = 0.f;
        for (int j = 0; j < C / 32; j++) {
          bool any = false;
          float m = 0.f;
          for (int i = 32 * j; i < 32 * j + 32 && i < valid; i++) { m = any ? vxu::fmax_nan(m, A[i]) : A[i]; any = true; }
          tmp[j] = any ? m : 0.f;
        }
        memcpy(D, tmp, sizeof(tmp));
        break;
      }
      case NPU_U_EXPAND32: {
        const float *A = opnd(aa);
        float tmp[C];
        for (int i = 0; i < C; i++) tmp[i] = A[i >> 5];
        memcpy(D, tmp, sizeof(tmp));
        break;
      }
      case NPU_U_IOTA:
        for (int i = 0; i < C; i++) D[i] = (float)(base + i);
        break;
      default: {
        // lane-parallel elementwise ops; operands copied first so d may alias
        float A[C], B[C], Cc[C];
        memcpy(A, opnd(aa), sizeof(A));
        memcpy(B, opnd(bb), sizeof(B));
        memcpy(Cc, opnd(cc), sizeof(Cc));
        for (int i = 0; i < C; i++) D[i] = vxu::alu(opc, A[i], B[i], Cc[i], out[1].dt);
        break;
      }
      }
      pc++;
    }
    delete cx;
  }
  auto eb = [&](unsigned dt) { return std::max(1u, esz(dt)); };
  st.vec_elems = uops_exec * (uint64_t)C;  // lane-ops issued (incl. padding)
  st.bytes_rd = ld_elems * eb(in[0].dt);
  st.bytes_wr = st_elems * eb(out[0].dt);
}

}  // namespace npu
