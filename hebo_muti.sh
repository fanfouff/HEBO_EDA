#! /bin/bash

AE_LIB="2025_EDA_case1"
AE_CELL="OPA"
AE_VIEW="schematic"
MDE_CELL="OPA_loopgain"
# MDE_VIEW="spe_state1"
MDE_VIEW="spe_state1_Corner"
PROCESS=2
# execute copy
# pythone HEBO_muti_EDA.py --copy --ae_lib ${AE_LIB} --ae_cell ${AE_CELL} --ae_view ${AE_VIEW} --mde_cell ${MDE_CELL} --mde_view ${MDE_VIEW}
# execute optimi
pythone HEBO_muti_EDA.py --ae_lib ${AE_LIB} --ae_cell ${AE_CELL} --ae_view ${AE_VIEW} --mde_cell ${MDE_CELL} --mde_view ${MDE_VIEW} --process ${PROCESS}