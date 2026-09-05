"""Is 148k parameters still underfitting? Offline-stage capacity sweep.

Why this exists. The project's central finding was that the winter failure was
network CAPACITY, not a missing input: going from 8,352 to 148,512 parameters
fixed DJF while the context feature did nothing. That raises an obvious question
nobody has tested -- whether 148k exhausts the capacity gain, or whether the
same curve keeps going. This answers it at the OFFLINE stage, which costs one
dataset load and a few minutes per width instead of a full rollout + climatology
chain per width.

Reading the output:

  train ratio falls, val ratio falls      -> still underfitting, go wider
  train ratio falls, val ratio flat/rises -> capacity exhausted, now overfitting
  both flat AND tail slope still negative -> UNDERTRAINED, not underfit; the
                                             width is fine but 2000 steps is not

That last case is the trap: a wider net needs more steps to converge, so a flat
result at fixed `--steps` can look like "capacity does not help" when it only
means the bigger net never finished fitting. The tail slope is printed so the
two cannot be confused.

All widths share one dataset, one set of normalisation stats and one seed, so
the only thing varying is the architecture.

    python capacity_sweep.py --years 1995-2015 --val-years 2016-2022
"""
# ruff: noqa: E402
import argparse
import os
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp

from jcm.physics.speedy.speedy_coords import get_speedy_coords
from jcm.physics.bias_correction.era5_cache import cache_meta
from jcm.physics.bias_correction.multiyear import offline_dataset, parse_year_span
from jcm.physics.bias_correction.nn_bias_correction import (
    FIELD_ORDER, init_mlp, mlp)
from jcm.physics.bias_correction.offline_training import (
    compute_norm_stats, corrected_feature_mask, train)

TRUNC = int(os.environ.get("M4_TRUNC", "31"))
DT_MIN = float(os.environ.get("M4_DT_MIN", "30"))
CORRECT = ("temperature", "specific_humidity")

def chunked_mse(layers, feats, targets, in_mean, in_std, out_scale,
                correct=CORRECT, chunk=1 << 19, act=None) -> float:
    """`offline_training.normalized_mse`, accumulated in chunks.

    The library version vmaps the net over the whole array at once (its
    docstring says "no minibatching"). At 7M rows a 1024-wide net would
    materialise ~29 GB of hidden activations per layer and OOM the card, which
    would make the widest rung of this sweep untestable for a reason that has
    nothing to do with capacity. The metric is a plain mean, so summing the
    numerator over chunks and dividing once at the end is exact.
    """
    nlev = feats.shape[1] // len(FIELD_ORDER)
    weight = jnp.asarray(corrected_feature_mask(nlev, correct),
                         dtype=jnp.float32)

    @jax.jit
    def part(fb, tb):
        pred = jax.vmap(lambda f: mlp(f, layers, act) if act is not None
                        else mlp(f, layers))((fb - in_mean) / in_std)
        return jnp.sum(weight * (pred - tb / out_scale) ** 2)

    total = 0.0
    for i in range(0, feats.shape[0], chunk):
        total += float(part(feats[i:i + chunk], targets[i:i + chunk]))
    return total / (feats.shape[0] * float(jnp.sum(weight)))


ap = argparse.ArgumentParser()
ap.add_argument("--years", default="1995-2015")
ap.add_argument("--val-years", default="2016-2022")
ap.add_argument("--root", default=None)
ap.add_argument("--widths", default="64,64|128,128,128|256,256,256|512,512,512|1024,1024,1024",
                help="pipe-separated hidden-layer specs to compare")
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--batch-size", type=int, default=4096)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--frame-stride", type=int, default=4)
ap.add_argument("--activations", default="tanh",
                help="pipe-separated hidden activations to compare. tanh is "
                     "the shipped default and the only one a saved term can "
                     "currently express, so anything else is a DIAGNOSTIC "
                     "until NNBiasCorrection learns to store it.")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--cadence-hours", type=int, default=6)
ap.add_argument("--save-days", type=float, default=1.25)
ap.add_argument("--tau-hours", type=float, default=6.0)
ap.add_argument("--spinup-days", type=float, default=10.0)
a = ap.parse_args()

root = a.root or os.path.expanduser(f"~/era5_cache_t{TRUNC}")
coords = get_speedy_coords(layers=8, spectral_truncation=TRUNC)
meta = cache_meta(coords, cadence_hours=a.cadence_hours, save_days=a.save_days,
                  tau_seconds=a.tau_hours * 3600.0, time_step_minutes=DT_MIN,
                  spinup_days=a.spinup_days)

print(f"T{TRUNC} grid {coords.horizontal.nodal_shape}   cache {root}", flush=True)

t0 = time.time()
feats, targets = offline_dataset(root, parse_year_span(a.years), meta=meta,
                                 frame_stride=a.frame_stride)
v_feats, v_targets = offline_dataset(root, parse_year_span(a.val_years), meta=meta,
                                     frame_stride=a.frame_stride)
print(f"train {feats.shape[0]:,} rows | val {v_feats.shape[0]:,} rows "
      f"| {time.time() - t0:.0f}s", flush=True)

# Stats come from the TRAINING data only and are then held fixed across every
# width, so a wider net cannot win by being handed a different normalisation.
in_mean, in_std, out_scale = compute_norm_stats(feats, targets, CORRECT)

ACTIVATIONS = {"tanh": jax.nn.tanh, "relu": jax.nn.relu,
               "gelu": jax.nn.gelu, "swish": jax.nn.swish,
               "softplus": jax.nn.softplus}
unknown = [x for x in a.activations.split("|") if x not in ACTIVATIONS]
if unknown:
    raise SystemExit(f"unknown activation(s) {unknown}; "
                     f"choose from {sorted(ACTIVATIONS)}")

n_io = feats.shape[1]
rows = []
for act_name in a.activations.split("|"):
    act = ACTIVATIONS[act_name]
    for spec in a.widths.split("|"):
        hidden = tuple(int(x) for x in spec.split(",") if x.strip())
        sizes = (n_io, *hidden, n_io)
        n_par = sum(p * q + q for p, q in zip(sizes[:-1], sizes[1:], strict=True))

        zero = init_mlp(jax.random.key(a.seed), sizes, zero_last_layer=True)
        start = init_mlp(jax.random.key(a.seed), sizes, zero_last_layer=False)

        base = float(chunked_mse(zero, feats, targets, in_mean, in_std, out_scale, CORRECT, act=act))
        v_base = float(chunked_mse(zero, v_feats, v_targets, in_mean, in_std, out_scale, CORRECT, act=act))

        t1 = time.time()
        fitted, hist = train(start, feats, targets, in_mean, in_std, out_scale,
                             CORRECT, steps=a.steps, batch_size=a.batch_size,
                             lr=a.lr, key=jax.random.key(a.seed + 1),
                             activation=act)
        fit = float(chunked_mse(fitted, feats, targets, in_mean, in_std, out_scale, CORRECT, act=act))
        v_fit = float(chunked_mse(fitted, v_feats, v_targets, in_mean, in_std, out_scale, CORRECT, act=act))

        # Slope over the last quarter of the logged history, as a fraction of the
        # current loss per logged sample. Clearly negative means it was still
        # descending when the step budget ran out.
        tail = [loss for _, loss in hist[-max(2, len(hist) // 4):]]
        slope = (tail[-1] - tail[0]) / max(1, len(tail) - 1) / max(tail[-1], 1e-12)

        rows.append((f"{act_name}/{spec}", n_par, fit / base, v_fit / v_base,
                     v_fit / v_base - fit / base, slope, time.time() - t1))
        print(f"  {act_name + '/' + spec:24s} {n_par:>10,}  train {fit/base:.4f}  "
              f"val {v_fit/v_base:.4f}  tail {slope:+.4f}  {time.time()-t1:.0f}s",
              flush=True)

print()
print(f"{'activation/hidden':24s} {'params':>10s} {'train':>8s} {'val':>8s} "
      f"{'gap':>8s} {'tail':>8s}")
print("-" * 72)
for spec, n_par, tr, va, gap, slope, _ in rows:
    print(f"{spec:24s} {n_par:>10,} {tr:>8.4f} {va:>8.4f} {gap:>+8.4f} {slope:>+8.4f}")
print()
print("ratio = MSE / zero-network MSE, so lower explains more of the nudge.")
print("gap   = val - train. Growing gap with width = overfitting.")
print("tail  = fractional loss slope over the last quarter of training.")
print("        Clearly negative means that width was still improving at "
      f"{a.steps} steps and is UNDERTRAINED, not capacity-limited.")
print("CAPACITY SWEEP DONE", flush=True)
