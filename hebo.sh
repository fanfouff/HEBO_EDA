#! /bin/bash

AE_LIB="2025_EDA_case1"
AE_CELL="OPA"
AE_VIEW="schematic"
MDE_CELL="OPA_loopgain"
# MDE_VIEW="spe_state1"
MDE_VIEW="spe_state1_Corner"
PARAM_FILE="./case1_extractcdfVal_0.txt"
BEST_PARAM_FILE="./case1_best_params.txt"
# execute optimi
pythone HEBO_EDA_auto.py --ae_lib ${AE_LIB} --ae_cell ${AE_CELL} --ae_view ${AE_VIEW} --mde_cell ${MDE_CELL} --mde_view ${MDE_VIEW} --param_file ${PARAM_FILE} --best_param_file ${BEST_PARAM_FILE}