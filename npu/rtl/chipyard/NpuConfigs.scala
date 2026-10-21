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
