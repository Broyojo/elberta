// Spike ISS extension "xnpu": executes the Xnpu custom-0 instructions with the
// NPU functional model.  NPU memory accesses go through the hart's MMU, so
// virtual addresses are translated with the live page tables (unified memory);
// a translation fault sets the NPU's sticky error bit (as the RTL does) instead
// of trapping the hart.
#include <riscv/extension.h>
#include <riscv/mmu.h>
#include <riscv/processor.h>
#include <riscv/rocc.h>
#include <riscv/trap.h>

#include <cstring>
#include <map>
#include <vector>

#include "npusim.h"

namespace {

struct SpikeMem : npu::Mem {
  processor_t *p = nullptr;
  bool fault = false;
  struct Buf { uint64_t va; size_t n; std::vector<uint8_t> data; };
  std::multimap<uint64_t, Buf> live;  // keyed by va
  uint8_t *ptr(uint64_t va, size_t n, bool write) override {
    Buf b{va, n, std::vector<uint8_t>(n ? n : 1)};
    mmu_t *m = p->get_mmu();
    try {
      size_t i = 0;
      for (; i + 8 <= n && ((va + i) & 7) == 0; i += 8) { uint64_t v = m->load<uint64_t>(va + i); memcpy(&b.data[i], &v, 8); }
      for (; i < n; i++) b.data[i] = m->load<uint8_t>(va + i);
    } catch (trap_t &) {
      fault = true;
      std::fill(b.data.begin(), b.data.end(), 0);
    }
    auto it = live.emplace(va, std::move(b));
    (void)write;
    return it->second.data.data();
  }
  void done(uint64_t va, size_t n, bool write) override {
    auto range = live.equal_range(va);
    for (auto it = range.first; it != range.second; ++it) {
      if (it->second.n != n) continue;
      if (write) {
        mmu_t *m = p->get_mmu();
        try {
          for (size_t i = 0; i < n; i++) m->store<uint8_t>(va + i, it->second.data[i]);
        } catch (trap_t &) { fault = true; }
      }
      live.erase(it);
      return;
    }
  }
};

class xnpu_t : public extension_t {
 public:
  SpikeMem mem;
  npu::Sim sim{&mem};
  xnpu_t() { sim.threads = 1; }
  const char *name() const override { return "xnpu"; }

  reg_t exec(processor_t *p, insn_t insn, reg_t xs1, reg_t xs2) {
    mem.p = p;
    const unsigned f = insn.bits() >> 25;
    switch (f) {
    case NPU_F_EXEC: sim.exec_many(xs1, xs2); break;
    case NPU_F_SETR: sim.preg[xs2 % NPU_NUM_PREGS] = xs1; break;
    case NPU_F_GETR: return sim.preg[xs1 % NPU_NUM_PREGS];
    case NPU_F_FENCE: { reg_t e = sim.error | (mem.fault ? 4 : 0); sim.error = 0; mem.fault = false; return e; }
    case NPU_F_STATUS: return (uint64_t)(sim.error | (mem.fault ? 4 : 0)) << 48;
    case NPU_F_CFG:
      if (xs2 == NPU_CFG_PERF_RESET) memset(sim.perf, 0, sizeof(sim.perf));
      break;
    case NPU_F_PERF: return xs1 < NPU_PERF_NUM ? sim.perf[xs1] : 0;
    default: break;
    }
    return 0;
  }

  static reg_t insn_func(processor_t *p, insn_t insn, reg_t pc) {
    auto *self = static_cast<xnpu_t *>(p->get_extension("xnpu"));
    // (Rocket additionally requires mstatus.XS != 0; Spike hardwires XS, so not modelled here)
    rocc_insn_union_t u;
    u.i = insn;
    state_t *st = p->get_state();
    reg_t xs1 = u.r.xs1 ? st->XPR[insn.rs1()] : 0;
    reg_t xs2 = u.r.xs2 ? st->XPR[insn.rs2()] : 0;
    reg_t r = self->exec(p, insn, xs1, xs2);
    if (u.r.xd) st->XPR.write(insn.rd(), r);
    return pc + 4;
  }

  std::vector<insn_desc_t> get_instructions(const processor_t &) override {
    std::vector<insn_desc_t> v;
    push_custom_insn(v, ROCC_OPCODE0, ROCC_OPCODE_MASK, insn_func, insn_func);
    return v;
  }
  std::vector<disasm_insn_t *> get_disasms(const processor_t *) override { return {}; }
};

}  // namespace

REGISTER_EXTENSION(xnpu, []() { return new xnpu_t; })
