#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python3 prepare.py
cd ..
octave --quiet --eval "setup_paths; check_training; train_brinkman();"
cd brinkman
python3 validate.py
python3 experiments.py
