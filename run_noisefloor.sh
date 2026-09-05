#!/usr/bin/env bash
# Step 0.5: score N weight-perturbed copies of the shipped term on the holdout.
#
# The perturbations are physics-free by construction (0.2% relative RMS, the
# measured distance between big_clim_vt and big_insol_vt), so the spread of the
# five metrics across these runs IS the metric's noise floor. Any later claim
# that feature A beats feature B has to clear that spread to mean anything.
set -euo pipefail
cd "$(dirname "$0")"

GPU="${GPU:-5}"
N="${N:-5}"

for i in $(seq 0 $((N - 1))); do
    echo "=== noisefloor_p$i ==="
    M4_YEAR=2016 M4_DAYS=2645 M4_OUT_DIR="$PWD/eval_out_holdout" \
    M4_TERM="jcm/data/bias_correction/noisefloor_p$i.npz" \
    M4_TAG="noisefloor_p$i" \
    CUDA_VISIBLE_DEVICES="$GPU" XLA_PYTHON_CLIENT_PREALLOCATE=false \
    .venv/bin/python m4_eval.py
done
echo "NOISE FLOOR SWEEP DONE"
