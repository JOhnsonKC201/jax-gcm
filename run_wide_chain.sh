#!/usr/bin/env bash
# Full four-stage chain at a chosen hidden width, then holdout scoring.
#
# The offline capacity sweep is only a proxy: it measures whether the network
# CAN represent the recorded nudging tendency, not whether the free-running
# climate improves. The project has been burned by exactly that inference
# before (more data lowered offline error and made DJF worse), so a width that
# wins offline still has to be carried through rollout + climatology + taper
# and scored on the holdout climate metrics before it means anything.
#
#   WIDTH=512,512,512 TAG=w512 GPU=4 ./run_wide_chain.sh
set -euo pipefail
cd "$(dirname "$0")"

WIDTH="${WIDTH:-512,512,512}"
TAG="${TAG:-w512}"
GPU="${GPU:-4}"
STEPS="${STEPS:-2000}"     # offline steps; 2000 is the shipped default and
                           # undertrains every width tested (tail slope < 0)
ACT="${ACT:-tanh}"         # hidden activation; tanh is shipped, gelu scored
                           # held-out 0.2983 vs tanh 0.3422 at 512 wide
SEED="${SEED:-0}"          # seeds stages 1 and 2 only; finetune_climatology
                           # has no seed, it is deterministic given the warm
                           # start. Seed matters more than it looks: the same
                           # config at seed 0 vs 7 scored 2.53 vs 3.70 at
                           # 500 hPa, so single-seed rankings are not safe.
YEARS="${YEARS:-1995-2015}"
VAL_YEARS="${VAL_YEARS:-2016-2022}"
D=jcm/data/bias_correction

export CUDA_VISIBLE_DEVICES="$GPU"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=.venv/bin/python

echo "=== stage 1: offline (${WIDTH}, ${ACT}, ${STEPS} steps) ==="
$PY train_offline_multiyear.py --years "$YEARS" --val-years "$VAL_YEARS" \
    --hidden "$WIDTH" --steps "$STEPS" --activation "$ACT" --seed "$SEED" \
    --out "$D/offline_term_t31_${TAG}.npz"

echo "=== stage 2: rollout curriculum ==="
$PY train_online_multiyear.py \
    "$D/offline_term_t31_${TAG}.npz" "$D/online_term_t31_${TAG}.npz" \
    --years "$YEARS" --start-pool 21 --seed "$SEED"

echo "=== stage 3: climatology + rollout combined ==="
$PY finetune_climatology.py \
    "$D/online_term_t31_${TAG}.npz" "$D/online_term_t31_${TAG}_clim.npz" \
    --years "$YEARS" --start-pool 21 --n-steps 1440 --rollout-steps 48 \
    --lam 1.0 --updates 210 --lr 2.5e-5 --pole-floor 0.3

echo "=== stage 4: surface taper (CPU) ==="
CUDA_VISIBLE_DEVICES= $PY add_surface_taper.py \
    "$D/online_term_t31_${TAG}_clim.npz" \
    "$D/online_term_t31_${TAG}_clim_vt.npz" 0.7 1.0

echo "=== holdout eval ==="
M4_YEAR=2016 M4_DAYS=2645 M4_OUT_DIR="$PWD/eval_out_holdout" \
M4_TERM="$D/online_term_t31_${TAG}_clim_vt.npz" M4_TAG="${TAG}_clim_vt" \
    $PY m4_eval.py

echo "WIDE CHAIN DONE ($WIDTH $ACT $STEPS)"
