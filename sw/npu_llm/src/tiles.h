// Tensor parallelism across NPU tiles (one NPU per hart).  A captured graph is
// split into one command buffer per tile: large GEMMs are divided by output
// columns (weights stream once, each tile its own slice) or by batch (heads),
// large row-local VEC ops by rows or batch; everything else runs on tile 0;
// P-register control descriptors run on every tile so the register files stay
// identical.  Tiles synchronise among
// themselves with STORER (bump a per-tile flag word to the barrier epoch, kept
// in P[kEpochReg]) and WAITR (wait for the other tiles' flags):
//   tile-0 op after a split op   : join  (tiles 1.. publish, tile 0 waits)
//   split op after a tile-0 op   : fork  (tile 0 publishes, tiles 1.. wait)
//   split op after a split op    : full  (everyone publishes and waits)
// so a decode step is still one npu.exec per tile with the CPU out of the loop.
#pragma once
#include <cstdint>
#include <vector>

#include "npu_desc.h"
#include "npu_isa.h"

namespace nl {

constexpr int kMaxTiles = 8;
constexpr int kEpochReg = 7;  // barrier epoch: unused by both engines (Qwen P0-5, P8-60; Gemma P8-55, P56-63)

// P-register writes from the CPU, mirrored to every tile before its next run
void psetr(unsigned idx, uint64_t v);

struct TileSplitStats {
  int split_n = 0, split_batch = 0, split_vec = 0, tile0 = 0, barriers = 0;
  std::vector<int> how;  // per input descriptor: 0 tile 0 / all, 1 columns, 2 batch, 3 VEC rows, 4 VEC batch
};

// split one graph's descriptors into per-tile command buffers (NL_TILES_NO_VEC=1: split GEMMs only);
// flags = T uint64 words, one 64-byte line apart
std::vector<std::vector<npu_desc_t>> split_tiles(const std::vector<npu_desc_t> &d, int T, volatile uint64_t *flags,
                                                 TileSplitStats *st = nullptr);

// one tile's command buffer with the VEC ops that divide into rows or batches run side by side on E VXU engines
// (NPU_VF_ASYNC); *split counts the ops divided
std::vector<npu_desc_t> split_engines(const std::vector<npu_desc_t> &d, int E, int *split = nullptr);
// VXU engines per tile: NL_VXU_ENGINES, else the NPU's capability word
int vxu_engines();

// the team of tiles: tile 0 is the calling thread, tiles 1..T-1 are worker threads (host emulation, riscv
// Linux: pinned to hart h) or the other harts (bare metal, entering tile_worker from the secondary-hart entry)
int tiles();
void set_tiles(int T);              // before the first graph is finalised
volatile uint64_t *tile_flags();    // T flag words, 64 bytes apart
// npu.exec + npu.fence of buf[h] on every tile; returns the OR of the tiles' error status
uint64_t tiles_run(const npu_desc_t *const *buf, const size_t *n);

}  // namespace nl

extern "C" void nl_tile_worker(int hart);  // bare metal: secondary harts call this and never return
