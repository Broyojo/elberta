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
