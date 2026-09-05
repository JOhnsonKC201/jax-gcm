#!/usr/bin/env bash
# Campaign phase 1: everything that can beat the shipped term without training
# anything new.
#
# The reasoning. Reseeding the same recipe moves annual surface temperature by
# 0.89 K and 500 hPa by 2.79 K, which is larger than the difference between any
# two terms we have trained. A single term is therefore one draw from a wide
# distribution, and we own several draws already. Averaging them is the
# standard way to spend compute that has already been spent, and it is the one
# change with a mechanism behind it: the variance of a mean of N independent
# draws falls like 1/N, while the part of the correction they agree on
# survives.
#
# Nothing here trains. Every run is one forward rollout of an existing term or
# an average of existing terms, so the whole phase is a handful of GPU-hours
# and it either finds a better term or rules the idea out.
#
#   GPU=5 ./run_campaign1.sh              # 7-year screen (default)
#   GPU=5 YEARS=21 ./run_campaign1.sh     # 21-year confirmation of the winners
set -euo pipefail
cd "$(dirname "$0")"

GPU="${GPU:-5}"
YEARS="${YEARS:-7}"
D=jcm/data/bias_correction
PY=.venv/bin/python
DAYS=$((90 + YEARS * 365))
OUT="$PWD/eval_out_campaign${YEARS}y"

mkdir -p "$OUT"

export CUDA_VISIBLE_DEVICES="$GPU"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export M4_YEAR=2016
export M4_DAYS="$DAYS"
export M4_OUT_DIR="$OUT"
export M4_CHUNK_DAYS=1825
# One-year blocks, not seven: a 7-year screen cannot hold two 7-year blocks,
# but it holds seven 1-year ones, so every config reports its own sampling
# spread alongside its score. Divide that spread by sqrt(7) to compare it with
# a 7-year number, or read the directly comparable 7-year floor off the long
# run in run_longeval.sh.
export M4_BLOCK_YEARS=1
export M4_REF_YEARS=2016-2022
export M4_REF2_YEAR=none

have() { [ -f "$D/online_term_t31_$1.npz" ] && echo "$D/online_term_t31_$1.npz"; }

# Join the members that actually exist on this machine. An ensemble of one is
# just its member, so a group that loses too many members is skipped rather
# than silently scored as something it is not.
join_existing() {
    local out="" n=0
    for tag in "$@"; do
        local p; p=$(have "$tag") || true
        if [ -n "$p" ]; then out="${out:+$out,}$p"; n=$((n + 1)); fi
    done
    echo "$n|$out"
}

run_one() {   # tag, comma-separated term paths
    echo "=== $1 ==="
    M4_TERM="$2" M4_TAG="$1" $PY m4_eval.py
}

# --- the single terms, as the baseline every ensemble has to beat ------------
for tag in big_insol_vt big_clim_vt big_fmask_vt; do
    p=$(have "$tag") || true
    [ -n "$p" ] && run_one "$tag" "$p"
done

# --- E1: same recipe, different seeds ---------------------------------------
# The purest test of the mechanism: identical recipe, so anything the average
# gains is variance reduction and nothing else.
r=$(join_existing big_insol_vt big_s1_insol_vt big_s7_insol_vt)
n=${r%%|*}; paths=${r#*|}
if [ "$n" -ge 2 ]; then run_one "ens_seed_insol_n$n" "$paths";
else echo "skip ens_seed_insol: only $n member(s) present"; fi

r=$(join_existing big_clim_vt big_s1_clim_vt big_s7_clim_vt)
n=${r%%|*}; paths=${r#*|}
if [ "$n" -ge 2 ]; then run_one "ens_seed_clim_n$n" "$paths";
else echo "skip ens_seed_clim: only $n member(s) present"; fi

# --- E2: different context features, same size ------------------------------
# These disagree about more than a seed does, so the average has more to gain
# and more to lose. If E2 beats E1 the diversity is doing work; if it does not,
# the context features never mattered, which is its own answer.
r=$(join_existing big_clim_vt big_fmask_vt big_insol_vt)
n=${r%%|*}; paths=${r#*|}
if [ "$n" -ge 2 ]; then run_one "ens_ctx_n$n" "$paths";
else echo "skip ens_ctx: only $n member(s) present"; fi

# --- E3: everything wide we own ---------------------------------------------
r=$(join_existing big_clim_vt big_fmask_vt big_insol_vt \
                  big_s1_clim_vt big_s1_insol_vt \
                  big_s7_clim_vt big_s7_insol_vt big_sice_vt)
n=${r%%|*}; paths=${r#*|}
if [ "$n" -ge 3 ]; then run_one "ens_all_n$n" "$paths";
else echo "skip ens_all: only $n member(s) present"; fi

echo "=== table ==="
$PY holdout_table.py --dir "$OUT" --suffix "_2016_${DAYS}d"
echo "CAMPAIGN PHASE 1 DONE"
