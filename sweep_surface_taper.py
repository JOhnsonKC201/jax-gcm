"""Sweep surface-taper edges; run each 450 days, report seasonal T RMS vs ERA5.

Reuses the cached plain + ERA5 fields in eval_out/. For each (sigma0, sigma1)
it builds the baseline term with that surface taper (post-hoc, no retrain), runs
SPEEDY 450 days, and prints cos-lat area-weighted RMS for near-surface T
(annual / DJF / JJA), 500 hPa T, and humidity -- so we can pick edges that fix
DJF without losing the other wins. Plain is printed as the reference row.

    CUDA_VISIBLE_DEVICES=5 XLA_PYTHON_CLIENT_PREALLOCATE=false \
        python sweep_surface_taper.py 0.8,1.0 0.7,1.0 0.6,1.0 0.6,0.9 0.5,0.9
"""
import os
import sys

os.chdir(os.path.expanduser("~/reu_JKC/jax-gcm"))

import numpy as np
import xarray as xr
import jax_datetime as jdt
from importlib import resources

from jcm.model import Model
from jcm.terrain import TerrainData
from jcm.forcing import ForcingData
from jcm.physics.speedy.speedy_coords import get_speedy_coords
from jcm.physics.speedy.speedy_terms import speedy_physics
from jcm.physics.bias_correction.nn_bias_correction import (
    NNBiasCorrection, load_bias_correction)

TOTAL_DAYS, SAVE_DAYS, DROP_DAYS = 450.0, 5.0, 90.0
SEASONS = {
    "annual": lambda doy: np.ones_like(doy, dtype=bool),
    "djf": lambda doy: (doy >= 334) | (doy < 59),
    "jja": lambda doy: (doy >= 151) & (doy < 243),
}
BASE = "jcm/data/bias_correction/online_term_t31.npz"

coords = get_speedy_coords()
bc = resources.files("jcm.data.bc.t30.clim")
terrain = TerrainData.from_file(bc / "terrain.nc", coords=coords)
forcing = ForcingData.from_file(bc / "forcing.nc", coords=coords)
start = jdt.to_datetime("2001-01-01")
refs = xr.open_dataset("eval_out/eval_fields_era5.nc")
sig = np.asarray(coords.vertical.centers)
MID = len(sig) - 1 - int(np.argmin(np.abs(sig - 0.5)))


def sim_days(ds):
    t = np.asarray(ds.time.values)
    return ((t - np.datetime64("2001-01-01")) / np.timedelta64(1, "D")).astype(float)


def season_mean(ds, var, mask_fn):
    days = sim_days(ds)
    keep = (days >= DROP_DAYS) & mask_fn(days % 365.0)
    m = ds[var].isel(time=np.where(keep)[0]).mean("time")
    return m.copy(data=np.asarray(m.data))


def wrms(bias):
    b = np.asarray(bias)
    w = np.broadcast_to(np.cos(np.deg2rad(np.asarray(bias.lat))), b.shape)
    return float(np.sqrt((w * b * b).sum() / w.sum()))


def metrics(ds, surf):
    out = {}
    for s in ("annual", "djf", "jja"):
        out["T_" + s] = wrms(season_mean(ds, "temperature", SEASONS[s]).isel(level=surf)
                             - refs[f"era5_t2m_{s}"])
    out["T_500"] = wrms(season_mean(ds, "temperature", SEASONS["annual"]).isel(level=MID)
                        - refs["era5_t500"])
    out["q"] = wrms(season_mean(ds, "specific_humidity", SEASONS["annual"]).isel(level=surf)
                    - refs["era5_q925"])
    return out


def run_taper(s0, s1):
    base = load_bias_correction(BASE)
    term = NNBiasCorrection(
        base.weights.get_value(), base.in_mean.get_value(),
        base.in_std.get_value(), base.out_scale.get_value(), base.correct,
        output_cap=base.output_cap, polar_taper=base.polar_taper,
        surface_taper=(s0, s1), context_features=base.context_features)
    model = Model(coords=coords, terrain=terrain, physics=speedy_physics() + term,
                  start_date=start, calendar="365_day")
    ds = model.run(forcing=forcing, save_interval=SAVE_DAYS,
                   total_time=TOTAL_DAYS).to_xarray()
    ds = ds.assign_coords({c: np.asarray(ds[c].values) for c in ds.coords})
    surf = int(season_mean(ds, "temperature", SEASONS["annual"]).mean(["lon", "lat"]).argmax("level"))
    return metrics(ds, surf)


# plain reference from the cached fields
plain = xr.open_dataset("eval_out/eval_fields_plain.nc")
psurf = int(plain["t_surf_annual"].mean(["lon", "lat"]).argmax("level")) if "level" in plain["t_surf_annual"].dims else None
pl = {"T_annual": wrms(plain["t_surf_annual"] - refs["era5_t2m_annual"]),
      "T_djf": wrms(plain["t_surf_djf"] - refs["era5_t2m_djf"]),
      "T_jja": wrms(plain["t_surf_jja"] - refs["era5_t2m_jja"]),
      "T_500": wrms(plain["t_mid_annual"] - refs["era5_t500"]),
      "q": wrms(plain["q_surf_annual"] - refs["era5_q925"])}

hdr = f"{'config':>12} | {'T_ann':>6} {'T_DJF':>6} {'T_JJA':>6} | {'T_500':>6} {'q':>6}"
print(hdr, flush=True)
print(f"{'plain':>12} | {pl['T_annual']:6.2f} {pl['T_djf']:6.2f} {pl['T_jja']:6.2f} | {pl['T_500']:6.2f} {pl['q']:6.2f}", flush=True)
for arg in sys.argv[1:]:
    s0, s1 = (float(x) for x in arg.split(","))
    r = run_taper(s0, s1)
    print(f"{arg:>12} | {r['T_annual']:6.2f} {r['T_djf']:6.2f} {r['T_jja']:6.2f} | {r['T_500']:6.2f} {r['q']:6.2f}", flush=True)
print("done", flush=True)
