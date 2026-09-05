#!/usr/bin/env bash
# Campaign phase 1b, item C4: the taper bounds, swept properly.
#
# Both tapers are applied post-hoc to an already-trained term on the CPU, so
# generating a variant is free and only the scoring costs anything. That makes
# this the cheapest retunable knob we have, and it is also one of the most
# load-bearing: removing the surface taper takes the shipped term from DJF 3.32
# to 5.33 and from 5 of 5 to 2 of 5. A knob with that much authority was chosen
# once, on one seed, and never swept.
#
# The variants are generated from an already-trained term, so this measures the
# taper alone rather than a taper confounded with a fine-tuning run. If a
# setting wins here it should then be retrained with that taper in place, which
# is a phase 2 job.
#
#   GPU=5 ./run_campaign1b_taper.sh
#   GPU=5 BASE=big_clim ./run_campaign1b_taper.sh
set -euo pipefail
cd "$(dirname "$0")"

GPU="${GPU:-5}"
YEARS="${YEARS:-7}"
# The base is the UNTAPERED term, since the taper is what we are varying.
BASE="${BASE:-big_insol}"
# sigma0,sigma1 pairs. The shipped setting is 0.7,1.0. Wider fades more of the
# column, narrower fades only the very bottom.
SURFACE="${SURFACE:-0.6,1.0 0.7,1.0 0.8,1.0 0.7,0.95 0.5,1.0}"
# lat0,lat1 in degrees, applied on top of the shipped surface taper. Empty
# skips the polar sweep.
POLAR="${POLAR:-}"
D=jcm/data/bias_correction
PY=.venv/bin/python
DAYS=$((90 + YEARS * 365))
OUT="$PWD/eval_out_campaign${YEARS}y"

src="$D/online_term_t31_${BASE}.npz"
[ -f "$src" ] || { echo "no untapered base at $src"; exit 1; }
mkdir -p "$OUT"

export CUDA_VISIBLE_DEVICES="$GPU"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export M4_YEAR=2016 M4_DAYS="$DAYS" M4_OUT_DIR="$OUT"
export M4_CHUNK_DAYS=1825 M4_BLOCK_YEARS=7
export M4_REF_YEARS=2016-2022 M4_REF2_YEAR=none

for pair in $SURFACE; do
    s0=${pair%%,*}; s1=${pair##*,}
    tag="${BASE}_st${s0}_${s1}"
    tag=${tag//./}                       # 0.7 -> 07, so the filename is clean
    out="$D/online_term_t31_${tag}.npz"
    echo "=== surface taper $s0 to $s1 ==="
    CUDA_VISIBLE_DEVICES= $PY add_surface_taper.py "$src" "$out" "$s0" "$s1"
    M4_TERM="$out" M4_TAG="$tag" $PY m4_eval.py
done

for pair in $POLAR; do
    l0=${pair%%,*}; l1=${pair##*,}
    tag="${BASE}_pt${l0}_${l1}"
    tag=${tag//./}
    mid="$D/online_term_t31_${BASE}_stship.npz"
    out="$D/online_term_t31_${tag}.npz"
    echo "=== polar taper $l0 to $l1 (on top of the shipped surface taper) ==="
    CUDA_VISIBLE_DEVICES= $PY add_surface_taper.py "$src" "$mid" 0.7 1.0
    CUDA_VISIBLE_DEVICES= $PY add_polar_taper.py "$mid" "$out" "$l0" "$l1"
    M4_TERM="$out" M4_TAG="$tag" $PY m4_eval.py
done

echo "=== table ==="
$PY holdout_table.py --dir "$OUT" --suffix "_2016_${DAYS}d"
echo "CAMPAIGN C4 DONE"
