#!/usr/bin/env bash
# Campaign phase 2, item C1: context features that actually train.
#
# Why this is the first retrain worth doing. Adam bounds each step by the
# learning rate, so a freshly added input row cannot travel further than
# `updates x lr`. At our settings that caps it at 5.3e-3 against a Glorot
# initialisation scale of 8.3e-2, and the two context rows we ship sit at
# 3.4e-4 and 3.0e-4, about 0.4% of that scale. They are numerically inert.
# Everything we believe about insolation beating the profile-only term is
# therefore about the training trajectory, not about the input.
#
# `--new-row-lr` gives added rows their own learning rate and was only ever
# used once, for sea ice, where the row trained to thirty times the magnitude
# of the shipped ones. So no context feature except sea ice has ever had a real
# test. This runs that test.
#
# Pairing: the control for each run is the no-context term from the SAME warm
# start, which already exists, so the seed cancels and the controls are free.
#
#   GPU=5 ./run_campaign2_context.sh
#   GPU=5 FEATURES="insol fmask orog ps" SEEDS="big big_s7" ./run_campaign2_context.sh
set -euo pipefail
cd "$(dirname "$0")"

GPU="${GPU:-5}"
# The two shipped features first: they are the ones whose comparison the whole
# project has been quoting. The surface fields are speculative by comparison.
FEATURES="${FEATURES:-insol fmask}"
NEWLR="${NEWLR:-1e-3}"
YEARS="${YEARS:-7}"
D=jcm/data/bias_correction
PY=.venv/bin/python
DAYS=$((90 + YEARS * 365))
OUT="$PWD/eval_out_campaign${YEARS}y"

# One warm start per seed. Discovered rather than hardcoded, so this picks up
# whichever seeds exist on this machine.
if [ -z "${SEEDS:-}" ]; then
    SEEDS=""
    for w in "$D"/online_term_t31_big.npz "$D"/online_term_t31_big_s?.npz; do
        [ -f "$w" ] || continue
        b=$(basename "$w" .npz); SEEDS="${SEEDS:+$SEEDS }${b#online_term_t31_}"
    done
fi
echo "seeds (warm starts): $SEEDS"
echo "features:            $FEATURES"

mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES="$GPU"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

for seed in $SEEDS; do
    warm="$D/online_term_t31_${seed}.npz"
    if [ ! -f "$warm" ]; then echo "skip $seed: no warm start"; continue; fi
    for feat in $FEATURES; do
        tag="${seed}_${feat}lr"          # `lr` marks the trained-row variant
        raw="$D/online_term_t31_${tag}.npz"
        vt="$D/online_term_t31_${tag}_vt.npz"

        if [ -f "$vt" ]; then
            echo "=== $tag already trained, scoring only ==="
        else
            echo "=== stage 3: $seed + $feat, new-row lr $NEWLR ==="
            # Same settings as the shipped chain in every respect except
            # --new-row-lr, so the difference is the trained row and nothing
            # else. --report-new-rows prints how far the row actually moved:
            # without it a null result and an untrained row look identical.
            $PY finetune_climatology.py "$warm" "$raw" \
                --years 1995-2015 --start-pool 21 --n-steps 1440 \
                --rollout-steps 48 --lam 1.0 --updates 210 --lr 2.5e-5 \
                --pole-floor 0.3 --context "$feat" \
                --new-row-lr "$NEWLR" --report-new-rows

            echo "=== stage 4: surface taper (CPU) ==="
            CUDA_VISIBLE_DEVICES= $PY add_surface_taper.py "$raw" "$vt" 0.7 1.0
        fi

        echo "=== score $tag ==="
        M4_YEAR=2016 M4_DAYS="$DAYS" M4_OUT_DIR="$OUT" \
        M4_CHUNK_DAYS=1825 M4_BLOCK_YEARS=7 \
        M4_REF_YEARS=2016-2022 M4_REF2_YEAR=none \
        M4_TERM="$vt" M4_TAG="${tag}_vt" $PY m4_eval.py
    done
done

echo "=== table (read the PAIRED section, not the raw rows) ==="
$PY holdout_table.py --dir "$OUT" --suffix "_2016_${DAYS}d"
echo "CAMPAIGN C1 DONE"
