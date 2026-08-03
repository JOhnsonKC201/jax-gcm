r"""Measure what SPEEDY-at-T63 costs relative to T31, before changing anything.

Runs plain SPEEDY for a few days at T31 and at T63 and reports wall time and
finiteness for each, so the cost multiple is measured rather than guessed before
any training plumbing is changed.

T63 needs a shorter step for stability. The repo's own production T63 config
(jcm/config/run/longrun.yaml) settled on 12 minutes, so that is what is used
here; T31 keeps the 30 minutes the REU work has always used. That is 4x the
columns (192x96 vs 96x48) and 2.5x the steps, so expect roughly 10x per
simulated day.

    CUDA_VISIBLE_DEVICES=<gpu> XLA_PYTHON_CLIENT_PREALLOCATE=false \
        python t63_probe.py [days]
"""
import os
import sys
import time

REPO = os.environ.get("M4_ROOT") or os.path.expanduser("~/reu_JKC/jax-gcm")
os.chdir(REPO)

import numpy as np
import jax_datetime as jdt
from importlib import resources

from jcm.model import Model
from jcm.terrain import TerrainData
from jcm.forcing import ForcingData
from jcm.physics.speedy.speedy_coords import get_speedy_coords
from jcm.physics.speedy.speedy_terms import speedy_physics

DAYS = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
START = jdt.to_datetime("2001-01-01")
BC = resources.files("jcm.data.bc.t30.clim")

# (label, spectral truncation, time step in minutes)
CONFIGS = [
    ("T31", 31, 30.0),
    ("T63", 63, 12.0),
]

print(f"plain SPEEDY, {DAYS:g} simulated days per configuration\n", flush=True)
results = []

for label, trunc, dt_min in CONFIGS:
    try:
        coords = get_speedy_coords(layers=8, spectral_truncation=trunc)
        shape = coords.horizontal.nodal_shape
        # The boundary files are T30; from_file interpolates them onto whatever
        # grid it is handed, so no new BC data is needed for T63.
        terrain = TerrainData.from_file(BC / "terrain.nc", coords=coords)
        forcing = ForcingData.from_file(BC / "forcing.nc", coords=coords)

        model = Model(coords=coords, terrain=terrain, physics=speedy_physics(),
                      start_date=START, calendar="365_day", time_step=dt_min)

        # Run twice at the same length: the first call pays JIT compilation,
        # which at these short horizons dominates and made T63 look cheaper
        # per step than T31. The second call is the number that matters.
        t0 = time.time()
        preds = model.run(forcing=forcing, save_interval=DAYS, total_time=DAYS)
        temps = np.asarray(preds.to_xarray()["temperature"].values)
        first = time.time() - t0

        t1 = time.time()
        preds = model.run(forcing=forcing, save_interval=DAYS, total_time=DAYS)
        np.asarray(preds.to_xarray()["temperature"].values)   # force completion
        wall = time.time() - t1

        finite = bool(np.isfinite(temps).all())
        steps = int(round(DAYS * 24 * 60 / dt_min))
        print(f"{label}: grid {shape}  dt {dt_min:g} min  {steps} steps  "
              f"finite={finite}  {wall:.1f}s warm  ({wall / DAYS:.2f}s per "
              f"sim-day, {1000 * wall / steps:.1f}ms per step; "
              f"first call {first:.1f}s incl. compile)", flush=True)
        if not finite:
            print(f"  WARNING {label} went non-finite: the step is too long "
                  f"for this resolution", flush=True)
        results.append((label, wall, finite, shape, steps))
    except Exception as exc:                      # keep going to the next config
        print(f"{label}: FAILED -> {type(exc).__name__}: {exc}", flush=True)
        results.append((label, None, False, None, None))

if len(results) == 2 and all(r[1] for r in results):
    print(f"\nT63 costs {results[1][1] / results[0][1]:.1f}x T31 "
          f"per simulated day, measured.", flush=True)
