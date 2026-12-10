#!/bin/bash
# Runs the whole example: models, observed data, then the three inversions,
# each in its own directory. Usage: ./run.sh [number of MPI ranks]
set -e
NP=${1:-1}
cd "$(dirname "$0")"
python make_models.py
mpirun -n "$NP" utilities2D-modeling common.toml modeling.toml
for case in classic rom_current rom_fused; do
    mkdir -p "run_$case"
    (cd "run_$case" && mpirun -n "$NP" utilities2D-fwi ../common.toml "../fwi_$case.toml" > fwi.log 2>&1)
    echo "run_$case: $(tail -n 1 "run_$case/fullCostFunction.txt")"
done
