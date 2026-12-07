#!/bin/bash
[ -f "$HOME/.eda_site.sh" ] && . "$HOME/.eda_site.sh"   # site paths and license servers (see npu/syn/eda_site.example.sh)
# Build Fusion Compiler reference libraries (.ndm) and timing libraries (.db) for TSMC 28HPC+ high-speed
# single-port SRAM macros from the PDK's LEF + NLDM .lib (TT 0.9 V 25 C).  Foundry data stays on eic:
# outputs go to $MACRO_LIB (default ~/work/sram_mc/lib), never into the repo.
#   mk_macro_ndm.sh <macro> [<macro> ...]      e.g. tem5n28hpcplvta256x64m4swso_110a
set -e
OUTD=${MACRO_LIB:-$HOME/work/sram_mc/lib}
mkdir -p $OUTD; cd $OUTD
S=${TN28HPCP:?set TN28HPCP to the TSMC 28HPC+ library root}/ORG/tsmc/SRAM
TF=${TN28HPCP:?set TN28HPCP to the TSMC 28HPC+ library root}/ORG/tsmc/PDK_Complete_Package/APR_Tech/Synopsys/tn28clpr002s1_1_9_1a/PRTF_ICC_28nm_Syn_V19_1a/tsmcn28_9lm6X1Z1UUTRDL.tf
export SNPSLMD_LICENSE_FILE="${SNPSLMD_LICENSE_FILE:?set SNPSLMD_LICENSE_FILE to your Synopsys license server}"
export LM_LICENSE_FILE=$SNPSLMD_LICENSE_FILE
export LD_PRELOAD="/lib64/libcrypto.so.1.1 /lib64/libk5crypto.so.3"
LC=/tools/software/synopsys/lc/latest/bin/lc_shell
LM=/tools/software/synopsys/fusioncompiler/latest/bin/icc2_lm_shell
for m in "$@"; do
  [ -d $m.ndm ] && { echo "$m.ndm exists"; continue; }
  lib=$(find $S -name "${m}_tt0p9v25c.lib" | head -1)
  lef=$(find $S -name "$m.lef" | head -1)
  [ -n "$lib" ] && [ -n "$lef" ] || { echo "views for $m not found"; exit 1; }
  cat > $m.lc.tcl <<EOF
read_lib $lib
write_lib ${m}_tt0p9v25c -format db -output $OUTD/${m}_tt0p9v25c.db
exit
EOF
  $LC -f $m.lc.tcl > $m.lc.log 2>&1 || { tail $m.lc.log; exit 1; }
  cat > $m.lm.tcl <<EOF
create_workspace -flow normal -technology $TF ${m}_ws
read_lef $lef
read_db $OUTD/${m}_tt0p9v25c.db
check_workspace
commit_workspace -output $OUTD/$m.ndm
exit
EOF
  $LM -f $m.lm.tcl > $m.lm.log 2>&1 || { tail $m.lm.log; exit 1; }
  ls -d $OUTD/$m.ndm
done
