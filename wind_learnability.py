"""Stage 0 part B: can a per-column MLP actually learn the wind nudge label?

The attribution run (wind_nudge_probe.py) asks whether pinning the winds fixes
the T/q bias -- i.e. whether there is headroom. This asks the other necessary
question: whether the wind label is a function of the column at all. Both must
hold for the swap to work, and this one is the sharper falsifier because it
fails for a reason no amount of tuning fixes.

The concern is structural. SPEEDY's radiation, convection, condensation and
surface fluxes are all column schemes, so "SPEEDY's T/q tendency error" is
close to being a genuine function of the column and the existing offline fit is
well posed almost by construction. Momentum error is not like that: it is
dominated by the divergence of eddy momentum fluxes and by pressure-gradient
error, which are horizontal-derivative quantities. Vorticity is dv/dx - du/dy,
which a single column cannot evaluate even in principle.

So the wind label decomposes into

    a small, stationary, genuinely per-column part  (drag deficiency)
  + a large, transient, fundamentally non-local part (eddy phase error)

and a per-column network can only learn the first. Two numbers measure this:

  stationary fraction   mean(label.mean(time)**2) / mean(label**2), the share
                        of label variance that is a persistent pattern rather
                        than transient. Needs no training at all.
  explained variance    1 - mse(trained) / mse(zero), the share the MLP
                        actually captures. The honest ceiling.

Both are computed for winds AND for temperature/humidity on an identical
window, sample count and network width, so the wind number has a like-for-like
reference rather than being read against a remembered figure.

    CUDA_VISIBLE_DEVICES=5 XLA_PYTHON_CLIENT_PREALLOCATE=false \
        python wind_learnability.py

Environment knobs mirror m4_eval.py / finetune_climatology.py (M4_TRUNC,
M4_DT_MIN).
"""
import argparse
import os
import time

# Use the GPU pinned via CUDA_VISIBLE_DEVICES (do NOT force CPU here).
# The server repo lives at a fixed path; fall back to the current directory so
# the helpers below can still be imported and smoke-tested on the laptop.
REPO = os.path.expanduser("~/reu_JKC/jax-gcm")
if os.path.isdir(REPO):
    os.chdir(REPO)
else:
    REPO = os.getcwd()

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
import jax_datetime as jdt
from importlib import resources

from jcm.model import Model
from jcm.terrain import TerrainData
from jcm.forcing import ForcingData, make_time_series, BY_DATE
from jcm.nudging import NudgingConfig, NudgingTarget, with_nudging
from jcm.physics.speedy.speedy_coords import get_speedy_coords
from jcm.physics.speedy.speedy_terms import speedy_physics
from jcm.physics.bias_correction.era5_data import load_era5
from jcm.physics.bias_correction.nn_bias_correction import FIELD_ORDER, init_mlp
from jcm.physics.bias_correction.offline_training import (
    assemble_training_arrays, compute_norm_stats, normalized_mse,
    recompute_target_tendencies, train)

ap = argparse.ArgumentParser()
ap.add_argument("--days", type=float, default=180.0,
                help="nudged run length; the fit uses everything after "
                     "--spinup-days")
ap.add_argument("--spinup-days", type=float, default=30.0)
ap.add_argument("--tau-hours", type=float, default=6.0)
ap.add_argument("--steps", type=int, default=5000,
                help="offline fit steps; matches the shipped M2 recipe")
ap.add_argument("--batch-size", type=int, default=4096)
ap.add_argument("--lr", type=float, default=1e-3)
a = ap.parse_args()

t0 = time.time()
TRUNC = int(os.environ.get("M4_TRUNC", "31"))
DT_MIN = float(os.environ.get("M4_DT_MIN", "30"))
SAVE = 1.0          # day; frame i is the state at day (i+1)*SAVE
SLOTS_PER_DAY = 4   # ERA5 is 6-hourly
START_YEAR = 2001

coords = get_speedy_coords(layers=8, spectral_truncation=TRUNC)
nlev = len(np.asarray(coords.vertical.centers))
bc = resources.files("jcm.data.bc.t30.clim")
terrain = TerrainData.from_file(bc / "terrain.nc", coords=coords)
base_forcing = ForcingData.from_file(bc / "forcing.nc", coords=coords)
start = jdt.to_datetime("%d-01-01" % START_YEAR)

print("T%d grid %s  dt %g min" % (TRUNC, coords.horizontal.nodal_shape, DT_MIN),
      flush=True)

# One ERA5 load serves both runs. +2 days of margin so the last model step
# still finds a target slot.
n_days = int(a.days) + 2
fields, time_seconds = load_era5(coords, START_YEAR, n_days, cadence_hours=6)
target_series = NudgingTarget(**{
    k: make_time_series(jnp.asarray(v), jnp.asarray(time_seconds),
                        align_mode=BY_DATE)
    for k, v in fields.items()})
print("era5: %d slots (+%.0fs)" % (len(time_seconds), time.time() - t0),
      flush=True)


def label_stats(tend, name):
    """Stationary vs transient split of one field's label.

    A per-column network can only represent the part of the label that is a
    persistent function of the column state. The time-mean pattern is an upper
    bound on that; whatever is left is transient eddy phase error, which is
    not a function of the column and will be averaged away by the fit.
    """
    x = np.asarray(getattr(tend, name))          # (ntime, nlev, *horiz)
    total = float(np.mean(x ** 2))
    stationary = float(np.mean(np.mean(x, axis=0) ** 2))
    return stationary / total if total > 0 else float("nan"), total


def probe(label, config, correct):
    """Run nudged, recompute labels, report stationarity and explained variance."""
    print("\n=== %s ===" % label, flush=True)
    model = Model(coords=coords, terrain=terrain,
                  physics=with_nudging(speedy_physics(), config),
                  start_date=start, calendar="365_day", time_step=DT_MIN)
    preds = model.run(forcing=base_forcing.replace(nudging_target=target_series),
                      save_interval=SAVE, total_time=float(a.days))
    states = preds.dynamics
    ntime = int(np.asarray(states.temperature).shape[0])
    print("  frames %d (+%.0fs)" % (ntime, time.time() - t0), flush=True)

    # model.run saves at SAVE, 2*SAVE, ... so frame i is at day (i+1)*SAVE.
    # Pairing frame i with ERA5 day i instead lags every label by one save
    # interval, which is the bug notebook 07 records; it silently teaches the
    # network to correct toward yesterday's atmosphere.
    slots = np.rint((np.arange(ntime) + 1) * SAVE * SLOTS_PER_DAY).astype(int)
    if slots[-1] >= len(time_seconds):
        raise SystemExit("era5 window too short: need slot %d of %d"
                         % (slots[-1], len(time_seconds)))
    target_frames = NudgingTarget(**{
        k: jnp.asarray(fields[k][slots]) for k in fields})

    tends = recompute_target_tendencies(states, target_frames, config)

    drop = int(round(a.spinup_days / SAVE))
    states_kept = jtu.tree_map(lambda x: x[drop:], states)
    tends_kept = jtu.tree_map(lambda x: x[drop:], tends)

    for name in correct:
        frac, total = label_stats(tends_kept, name)
        # Converted to per-day so the magnitude is readable next to the
        # physics it would supplement.
        rms_day = np.sqrt(total) * 86400.0
        print("  %-18s stationary %.3f   label RMS %.3g /day"
              % (name, frac, rms_day), flush=True)

    feats, targets = assemble_training_arrays(states_kept, tends_kept)
    print("  rows %d x %d" % feats.shape, flush=True)
    in_mean, in_std, out_scale = compute_norm_stats(feats, targets, correct)

    n_io = len(FIELD_ORDER) * nlev
    sizes = (n_io, 64, 64, n_io)
    # zero_last_layer=True is the genuine no-op baseline the term ships with,
    # so mse(zero) is the error of predicting no correction at all.
    zero_layers = init_mlp(jax.random.key(0), sizes, zero_last_layer=True)
    start_layers = init_mlp(jax.random.key(0), sizes, zero_last_layer=False)

    base_mse = normalized_mse(zero_layers, feats, targets, in_mean, in_std,
                              out_scale, correct)
    trained, _ = train(start_layers, feats, targets, in_mean, in_std, out_scale,
                       correct, steps=a.steps, batch_size=a.batch_size,
                       lr=a.lr, key=jax.random.key(1))
    fit_mse = normalized_mse(trained, feats, targets, in_mean, in_std,
                             out_scale, correct)
    ev = 1.0 - fit_mse / base_mse if base_mse > 0 else float("nan")
    print("  mse zero %.4f -> trained %.4f   explained variance %.3f (+%.0fs)"
          % (base_mse, fit_mse, ev, time.time() - t0), flush=True)

    for i, name in enumerate(FIELD_ORDER):
        if name in correct:
            sl = slice(i * nlev, (i + 1) * nlev)
            print("  %-18s out_scale/day min %.3g max %.3g"
                  % (name, float(jnp.min(out_scale[sl])) * 86400.0,
                     float(jnp.max(out_scale[sl])) * 86400.0), flush=True)
    return ev


ev_uv = probe("winds nudged -> fit u,v",
              NudgingConfig.winds_only(nlev, tau_seconds=a.tau_hours * 3600.0),
              ("u_wind", "v_wind"))
ev_tq = probe("T/q nudged -> fit T,q (reference)",
              NudgingConfig.temp_humidity(nlev,
                                          tau_seconds=a.tau_hours * 3600.0),
              ("temperature", "specific_humidity"))

print("\n%s" % ("=" * 72))
print("explained variance   winds %.3f   T/q %.3f   ratio %.2f"
      % (ev_uv, ev_tq, ev_uv / ev_tq if ev_tq > 0 else float("nan")))
print("=" * 72)
print("The T/q number is the reference: it is what the shipped term achieves")
print("on this same window and net width, and it works. If the wind number is")
print("a small fraction of it, a per-column wind correction is near-zero")
print("amplitude noise and the swap is dead regardless of how much headroom")
print("the attribution run finds.")
print("Cross-check with the stationary fractions above: a low wind stationary")
print("fraction means the label is mostly transient eddy phase error, which is")
print("not a function of the column and is the mechanism behind a low EV.")
print("WIND LEARNABILITY DONE (+%.0fs)" % (time.time() - t0), flush=True)
