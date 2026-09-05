#!/usr/bin/env bash
# Step 1: does time-varying sea-ice fraction help where the static land mask failed?
#
# `fmask` failed because a static map calls winter sea ice "ocean" exactly where
# the DJF bias lives. `sice` is the time-varying version of the same signal.
# Warm-started from online_term_t31_big.npz (no context), so this is an exact
# apples-to-apples swap for the shipped fmask and insol runs.
#
# --new-row-lr is the difference from those runs: Adam's step is bounded by lr,
# so at 210 updates x 2.5e-5 a zero row cannot exceed 5.3e-3 against a Glorot
# scale of 8.3e-2. Both shipped context terms landed at 0.4% of Glorot and are
# numerically inert. Without the masked rate this run would repeat that.
set -euo pipefail
cd "$(dirname "$0")"

GPU="${GPU:-7}"
TAG="${TAG:-big_sice}"
CTX="${CTX:-sice}"
NEWLR="${NEWLR:-1e-3}"
D=jcm/data/bias_correction

export CUDA_VISIBLE_DEVICES="$GPU"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=.venv/bin/python

echo "=== stage 3: climatology with --context $CTX (new-row lr $NEWLR) ==="
$PY finetune_climatology.py \
    "$D/online_term_t31_big.npz" "$D/online_term_t31_${TAG}.npz" \
    --years 1995-2015 --start-pool 21 --n-steps 1440 --rollout-steps 48 \
    --lam 1.0 --updates 210 --lr 2.5e-5 --pole-floor 0.3 \
    --context "$CTX" --new-row-lr "$NEWLR" --report-new-rows

echo "=== stage 4: surface taper (CPU) ==="
CUDA_VISIBLE_DEVICES= $PY add_surface_taper.py \
    "$D/online_term_t31_${TAG}.npz" "$D/online_term_t31_${TAG}_vt.npz" 0.7 1.0

echo "=== holdout eval ==="
M4_YEAR=2016 M4_DAYS=2645 M4_OUT_DIR="$PWD/eval_out_holdout" \
M4_TERM="$D/online_term_t31_${TAG}_vt.npz" M4_TAG="${TAG}_vt" $PY m4_eval.py

echo "SICE RUN DONE"
