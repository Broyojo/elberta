// Standalone build of the rocket-chip-independent NPU engines (npu/rtl/src/main/scala/npu/core)
// for fast unit simulation.  Needs CHIPYARD (for the HardFloat sources).
val cy = sys.env.getOrElse("CHIPYARD", sys.env("HOME") + "/work/chipyard")
ThisBuild / scalaVersion := "2.13.16"
lazy val root = (project in file("."))
  .settings(
    name := "npu-unit",
    libraryDependencies += "org.chipsalliance" %% "chisel" % "6.7.0",
    addCompilerPlugin("org.chipsalliance" % "chisel-plugin" % "6.7.0" cross CrossVersion.full),
    scalacOptions ++= Seq("-deprecation", "-feature", "-language:reflectiveCalls", "-Ymacro-annotations"),
    Compile / unmanagedSourceDirectories := Seq(
      baseDirectory.value / ".." / "src" / "main" / "scala" / "npu" / "core",
      file(cy) / "generators" / "hardfloat" / "hardfloat" / "src" / "main" / "scala"),
    fork := true,
    javaOptions ++= Seq("-Xmx16G", "-Xss16M")
  )
