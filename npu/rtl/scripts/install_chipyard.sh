#!/bin/bash
# Install the NPU generator into a Chipyard checkout (idempotent).
#   usage: install_chipyard.sh <repo-root> <chipyard-dir>
set -e
REPO=$1; CY=$2
mkdir -p $CY/generators/npu
rsync -a --delete $REPO/npu/rtl/src/ $CY/generators/npu/src/
rsync -a --delete $REPO/npu/rtl/chipyard/ $CY/generators/npu/chipyard/
if ! grep -q 'lazy val npu = ' $CY/build.sbt; then
  cat >> $CY/build.sbt <<'SBT'

// ---- edge-llm-soc NPU generator (added by npu/rtl/scripts/install_chipyard.sh)
lazy val npu = (project in file("generators/npu"))
  .dependsOn(rocketchip)
  .settings(libraryDependencies ++= rocketLibDeps.value)
  .settings(commonSettings)
SBT
  # make the chipyard project depend on npu and see its Chipyard-facing configs
  python3 - $CY/build.sbt <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
s = s.replace("      constellation, barf, shuttle, rerocc,\n    ).map(sbt.Project.projectToRef)",
              "      constellation, barf, shuttle, rerocc, npu,\n    ).map(sbt.Project.projectToRef)", 1)
s = s.replace("    .settings(dspExcludeSettings: _*)\n",
              "    .settings(dspExcludeSettings: _*)\n    .settings(Compile / unmanagedSourceDirectories += file(\"generators/npu/chipyard\"))\n", 1)
open(p, "w").write(s)
PY
fi
grep -n "npu" $CY/build.sbt | head
