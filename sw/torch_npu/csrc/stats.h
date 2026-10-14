#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "npu_host.h"

namespace tnpu {

struct OpStat {
  uint64_t calls = 0, descs = 0, bytes_rd = 0, bytes_wr = 0, macs = 0, fmacs = 0, vec_elems = 0;
};

struct TraceRec {
  std::string op;
  npu_host_desc_rec_t rec;
};

std::map<std::string, OpStat> get_native_stats();
std::map<std::string, uint64_t> get_fallback_stats();
void reset_stats();
void set_native_enabled(bool on);
void set_op_disabled(const std::string &op, bool disabled);
void trace_start();
std::vector<TraceRec> trace_stop();

}  // namespace tnpu
