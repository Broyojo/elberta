package chipyard

import org.chipsalliance.cde.config.Config
import npu.{NpuParams, WithNpu}

// Small NPU for fast RTL simulation (functional verification, Linux boot)
class NpuRocketConfig extends Config(
  new WithNpu(NpuParams(mt = 2, nt = 4, fmaLat = 4, vlanes = 8)) ++
  new chipyard.config.WithSystemBusWidth(256) ++
  new freechips.rocketchip.rocket.WithNHugeCores(1) ++
  new chipyard.config.AbstractConfig)

// Same, without DRAMSim timing (faster simulation)
class NpuRocketFastMemConfig extends Config(
  new WithNpu(NpuParams(mt = 2, nt = 4, fmaLat = 4, vlanes = 8)) ++
  new chipyard.config.WithSystemBusWidth(256) ++
  new freechips.rocketchip.rocket.WithNHugeCores(1) ++
  new chipyard.config.AbstractConfig)

// Performance-oriented: bigger MXU, deep DMA, 4 L2 banks, 4 memory channels
class NpuPerfConfig extends Config(
  new WithNpu(NpuParams(mt = 4, nt = 8, fmaLat = 4, mres = 2, vlanes = 16, dmaReadSlots = 64, dmaWriteSlots = 16)) ++
  new chipyard.config.WithSystemBusWidth(256) ++
  new freechips.rocketchip.subsystem.WithNBanks(4) ++
  new freechips.rocketchip.subsystem.WithNMemoryChannels(4) ++
  new freechips.rocketchip.rocket.WithNHugeCores(1) ++
  new chipyard.config.AbstractConfig)

// One NPU DMA port against a 64-byte system bus (4 L2 banks, 8 memory channels): measures whether a single
// port sustains 64 B/cycle (an L2-resident weight stream removes the DRAM model from the path)
class NpuPerf64Config extends Config(
  new WithNpu(NpuParams(mt = 4, nt = 8, fmaLat = 4, mres = 2, vlanes = 16, dmaReadSlots = 128, dmaWriteSlots = 16)) ++
  new chipyard.config.WithSystemBusWidth(512) ++
  new freechips.rocketchip.subsystem.WithNBanks(4) ++
  new freechips.rocketchip.subsystem.WithNMemoryChannels(8) ++
  new freechips.rocketchip.rocket.WithNHugeCores(1) ++
  new chipyard.config.AbstractConfig)

// NpuPerf64Config with 2 and 4 VXU engines (test_veng, bare-metal npu-llm with VEC ops split over the engines)
class NpuPerf64V2Config extends Config(
  new WithNpu(NpuParams(mt = 4, nt = 8, fmaLat = 4, mres = 2, vlanes = 16, vengines = 2, dmaReadSlots = 128, dmaWriteSlots = 16)) ++
  new chipyard.config.WithSystemBusWidth(512) ++
  new freechips.rocketchip.subsystem.WithNBanks(4) ++
  new freechips.rocketchip.subsystem.WithNMemoryChannels(8) ++
  new freechips.rocketchip.rocket.WithNHugeCores(1) ++
  new chipyard.config.AbstractConfig)

class NpuPerf64V4Config extends Config(
  new WithNpu(NpuParams(mt = 4, nt = 8, fmaLat = 4, mres = 2, vlanes = 16, vengines = 4, dmaReadSlots = 128, dmaWriteSlots = 16)) ++
  new chipyard.config.WithSystemBusWidth(512) ++
  new freechips.rocketchip.subsystem.WithNBanks(4) ++
  new freechips.rocketchip.subsystem.WithNMemoryChannels(8) ++
  new freechips.rocketchip.rocket.WithNHugeCores(1) ++
  new chipyard.config.AbstractConfig)

// Two tiles, each with an NPU and its own master port, on the 64-byte bus of NpuPerf64Config (test_mcbw)
class NpuDualPerf64Config extends Config(
  new WithNpu(NpuParams(mt = 4, nt = 8, fmaLat = 4, mres = 2, vlanes = 16, dmaReadSlots = 128, dmaWriteSlots = 16)) ++
  new chipyard.config.WithSystemBusWidth(512) ++
  new freechips.rocketchip.subsystem.WithNBanks(4) ++
  new freechips.rocketchip.subsystem.WithNMemoryChannels(8) ++
  new freechips.rocketchip.rocket.WithNHugeCores(2) ++
  new chipyard.config.AbstractConfig)

// Four NPU tiles (the product's port count) on the same memory system (test_mcbw4)
class NpuQuadPerf64Config extends Config(
  new WithNpu(NpuParams(mt = 4, nt = 8, fmaLat = 4, mres = 2, vlanes = 16, dmaReadSlots = 128, dmaWriteSlots = 16)) ++
  new chipyard.config.WithSystemBusWidth(512) ++
  new freechips.rocketchip.subsystem.WithNBanks(4) ++
  new freechips.rocketchip.subsystem.WithNMemoryChannels(8) ++
  new freechips.rocketchip.rocket.WithNHugeCores(4) ++
  new chipyard.config.AbstractConfig)

// NpuLinuxConfig (the SoC signed off through P&R) with four VXU engines: does a DMA of 17 + 9 clients close timing?
class NpuLinuxV4Config extends Config(
  new Config((site, here, up) => { case npu.NpuKey => up(npu.NpuKey).map(_.copy(vengines = 4)) }) ++
  new NpuLinuxConfig)

// Minimal NPU for long Linux-boot RTL simulations (same ISA, smallest datapath)
// UART at 32x115200 so console output does not dominate RTL boot time (build.sh adds current-speed to the DTB)
class NpuLinuxConfig extends Config(
  new chipyard.config.WithUARTInitBaudRate(BigInt(3686400)) ++
  new WithNpu(NpuParams(mt = 1, nt = 4, fmaLat = 2, mres = 1, vlanes = 8, abufBytes = 4096)) ++
  new chipyard.config.WithSystemBusWidth(256) ++
  new freechips.rocketchip.rocket.WithNHugeCores(1) ++
  new chipyard.config.AbstractConfig)

// Out-of-order superscalar host: SonicBOOM (medium) + NPU
class NpuBoomConfig extends Config(
  new WithNpu(NpuParams(mt = 2, nt = 4, fmaLat = 4, vlanes = 8)) ++
  new chipyard.config.WithSystemBusWidth(256) ++
  new boom.v3.common.WithNMediumBooms(1) ++
  new chipyard.config.AbstractConfig)

// Dual-core Rocket, an NPU per hart (Linux may schedule NPU work on any hart)
class NpuDualRocketConfig extends Config(
  new WithNpu(NpuParams(mt = 1, nt = 4, fmaLat = 2, mres = 1, vlanes = 8, abufBytes = 4096)) ++
  new chipyard.config.WithSystemBusWidth(256) ++
  new freechips.rocketchip.rocket.WithNHugeCores(2) ++
  new chipyard.config.AbstractConfig)

// Dual-core Rocket for SMP Linux boots in RTL simulation (fast UART as in NpuLinuxConfig)
class NpuDualLinuxConfig extends Config(
  new chipyard.config.WithUARTInitBaudRate(BigInt(3686400)) ++
  new WithNpu(NpuParams(mt = 1, nt = 4, fmaLat = 2, mres = 1, vlanes = 8, abufBytes = 4096)) ++
  new chipyard.config.WithSystemBusWidth(256) ++
  new freechips.rocketchip.rocket.WithNHugeCores(2) ++
  new chipyard.config.AbstractConfig)

// ---- VCU128 FPGA prototype (fpga/vcu128) ----
// All buses at fMHz; 2 GB of the board's DDR4 behind the AXI4 memory port (0x8000_0000); a 64-bit AXI4 slave
// port into the front bus, through which the host (PCIe) reaches memory coherently (via the L2) and the MMIO
// devices while the SoC runs; no serial-tl; 115200-baud UART on the board's FT4232H. The custom-boot pin
// (driven by the host) starts hart 0 at 0x8000_0000 after the host has loaded memory.
class WithVcu128(fMHz: Double = 50, memBytes: BigInt = BigInt(2) << 30) extends Config(
  new chipyard.config.WithUARTInitBaudRate(BigInt(115200)) ++
  new chipyard.config.WithSystemBusFrequency(fMHz) ++
  new chipyard.config.WithPeripheryBusFrequency(fMHz) ++
  new chipyard.config.WithControlBusFrequency(fMHz) ++
  new chipyard.config.WithFrontBusFrequency(fMHz) ++
  new chipyard.config.WithMemoryBusFrequency(fMHz) ++
  new chipyard.config.WithOffchipBusFrequency(fMHz) ++
  new freechips.rocketchip.subsystem.WithExtMemSize(memBytes) ++
  new freechips.rocketchip.subsystem.WithDefaultSlavePort ++
  new testchipip.serdes.WithNoSerialTL ++
  new freechips.rocketchip.subsystem.WithoutTLMonitors)

// NpuLinuxConfig's SoC (the P&R'd one) on the VCU128
class NpuFpgaConfig extends Config(
  new WithVcu128 ++
  new WithNpu(NpuParams(mt = 1, nt = 4, fmaLat = 2, mres = 1, vlanes = 8, abufBytes = 4096)) ++
  new chipyard.config.WithSystemBusWidth(256) ++
  new freechips.rocketchip.rocket.WithNHugeCores(1) ++
  new chipyard.config.AbstractConfig)

// The same SoC with 12 GB (the VCU128's 8 GB HBM + 4 GB DDR4; fpga/vcu128 "hbm" block design): room for 9-12 B models
class NpuFpgaBigConfig extends Config(
  new WithVcu128(memBytes = BigInt(12) << 30) ++
  new WithNpu(NpuParams(mt = 1, nt = 4, fmaLat = 2, mres = 1, vlanes = 8, abufBytes = 4096)) ++
  new chipyard.config.WithSystemBusWidth(256) ++
  new freechips.rocketchip.rocket.WithNHugeCores(1) ++
  new chipyard.config.AbstractConfig)

// Memory-bus (and so AXI4 memory port) width in bytes
class WithMemoryBusWidth(bytes: Int) extends Config((site, here, up) => {
  case freechips.rocketchip.subsystem.MemoryBusKey => up(freechips.rocketchip.subsystem.MemoryBusKey, site).copy(beatBytes = bytes)
})

// Product-size NPU tile on the VCU128 (12 GB): NpuPerf64Config's NPU and buses, one 64-byte memory port, so FPGA
// measurements see the product's bytes per cycle (64 B/cycle = 64 GB/s at 1 GHz; 3.2 GB/s at the FPGA's 50 MHz)
class NpuFpgaPerfConfig extends Config(
  new WithVcu128(memBytes = BigInt(12) << 30) ++
  new WithMemoryBusWidth(64) ++
  new WithNpu(NpuParams(mt = 4, nt = 8, fmaLat = 4, mres = 2, vlanes = 16, dmaReadSlots = 128, dmaWriteSlots = 16)) ++
  new chipyard.config.WithSystemBusWidth(512) ++
  new freechips.rocketchip.subsystem.WithNBanks(4) ++
  new freechips.rocketchip.rocket.WithNHugeCores(1) ++
  new chipyard.config.AbstractConfig)

// NpuFpgaPerfConfig with two VXU engines (socperf_v17): VEC ops split on the board
class NpuFpgaPerfV2Config extends Config(
  new WithVcu128(memBytes = BigInt(12) << 30) ++
  new WithMemoryBusWidth(64) ++
  new WithNpu(NpuParams(mt = 4, nt = 8, fmaLat = 4, mres = 2, vlanes = 16, vengines = 2, dmaReadSlots = 128, dmaWriteSlots = 16)) ++
  new chipyard.config.WithSystemBusWidth(512) ++
  new freechips.rocketchip.subsystem.WithNBanks(4) ++
  new freechips.rocketchip.rocket.WithNHugeCores(1) ++
  new chipyard.config.AbstractConfig)

// NpuFpgaPerfConfig's SoC for RTL simulation (default harness memory, serial-tl): the same NPU, L2 and one 64-byte
// memory port, to separate SoC-internal bandwidth limits from the FPGA memory path
class NpuPerf1PortConfig extends Config(
  new WithMemoryBusWidth(64) ++
  new WithNpu(NpuParams(mt = 4, nt = 8, fmaLat = 4, mres = 2, vlanes = 16, dmaReadSlots = 128, dmaWriteSlots = 16)) ++
  new chipyard.config.WithSystemBusWidth(512) ++
  new freechips.rocketchip.subsystem.WithNBanks(4) ++
  new freechips.rocketchip.rocket.WithNHugeCores(1) ++
  new chipyard.config.AbstractConfig)

// identical to NpuPerf1PortConfig (a second simulator binary for A/B RTL comparisons)
class NpuPerf1PortBConfig extends Config(new NpuPerf1PortConfig)

// NpuPerf1PortConfig behind 40 extra pipelined cycles each way in the harness memory (~110-cycle load latency,
// LPDDR5X-like at 1 GHz): measures whether the SoC keeps enough reads in flight to stream at product latency
class NpuPerf1PortLat80Config extends Config(
  new chipyard.harness.WithBlackBoxSimMem(40) ++
  new NpuPerf1PortConfig)

// the same with the L2 sized for a 60-cycle memory round trip (InclusiveCache MSHRs per bank = 2 + memCycles; more
// overflows the 8 source bits of the simulation serial-TL port)
class NpuPerf1PortLat80M60Config extends Config(
  new chipyard.harness.WithBlackBoxSimMem(40) ++
  new freechips.rocketchip.subsystem.WithInclusiveCache(outerLatencyCycles = 60) ++
  new NpuPerf1PortConfig)
