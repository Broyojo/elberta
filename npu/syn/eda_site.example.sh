# Copy to ~/.eda_site.sh and fill in for your site. The flow scripts source it if present.
export SNPSLMD_LICENSE_FILE="port@license-server"        # Synopsys licenses
export MGLS_LICENSE_FILE="port@license-server"           # Siemens (Catapult) licenses
export TN28HPCP=/path/to/TN28HPCP                         # TSMC 28HPC+ library root (CAT, SYN, ORG/tsmc/...)
export SNPS_TOOLS=/path/to/synopsys                       # holds syn/T-2022.03-SP3 and vcs/V-2023.12-SP2-1
export XILINX_ROOT=/path/to/Xilinx                        # holds Vivado/2022.1
export MACRO_AREAS=$HOME/.elberta_macro_areas.json        # {"<macro cell>": area_um2, ...} for npu/syn/fc/mem_macros.py
