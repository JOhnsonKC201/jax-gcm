#!/usr/bin/env bash
# Does covering the seasonal cycle in the climatology loss fix the DJF/JJA trade?
#
# The shipped climatology stage trains on ONE window: with 21 cached years and
# --start-pool 21 every start is day 11.25, so the 30-day free run is mid-Jan to
# mid-Feb, i.e. DJF only. That is deliberate (climatology_starts: "one seasonal
# window, many independent realisations"), and the pool cannot escape it -- the
# day of year advances by one save (1.25 d) per completed year-cycle, so even
# pool 84 spans 11.25 to 15.0 days.
#
# Meanwhile gelu/512 posted the best JJA of any term (3.47) and the worst DJF
# (3.89), so summer and winter respond oppositely to expressiveness. This asks
# whether showing the loss all four seasons gets both.
#
# --start-pool is years x days so each season keeps 21 realisations. --updates
# is held at the shipped 210 so the optimisation budget is unchanged and the
# only variable is which windows the gradient sees.
set -euo pipefail
cd "$(dirname "$0")"

GPU="${GPU:-4}"
TAG="${TAG:-big_seas4}"
DAYS="${DAYS:-11.25,101.25,191.25,281.25}"
# Warm start selects the SEED. --seed only affects stages 1-2 and
# finetune_climatology has none, so a seed replicate of this experiment means
# starting from that seed's stage-2 term, not rerunning the whole chain.
WARM="${WARM:-online_term_t31_big}"
POOL="${POOL:-84}"
D=jcm/data/bias_correction

export CUDA_VISIBLE_DEVICES="$GPU"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=.venv/bin/python

echo "=== stage 3: climatology, days=$DAYS pool=$POOL ==="
$PY finetune_climatology.py \
    "$D/${WARM}.npz" "$D/online_term_t31_${TAG}.npz" \
    --years 1995-2015 --start-pool "$POOL" --n-steps 1440 --rollout-steps 48 \
    --lam 1.0 --updates 210 --lr 2.5e-5 --pole-floor 0.3 \
    --clim-days "$DAYS"

echo "=== stage 4: surface taper (CPU) ==="
CUDA_VISIBLE_DEVICES= $PY add_surface_taper.py \
    "$D/online_term_t31_${TAG}.npz" "$D/online_term_t31_${TAG}_vt.npz" 0.7 1.0

echo "=== holdout eval ==="
M4_YEAR=2016 M4_DAYS=2645 M4_OUT_DIR="$PWD/eval_out_holdout" \
M4_TERM="$D/online_term_t31_${TAG}_vt.npz" M4_TAG="${TAG}_vt" $PY m4_eval.py

echo "SEASONAL RUN DONE ($TAG)"
