"""M4 evaluation data generator: run a config, save the mean fields.

Runs SPEEDY (plain and/or with a bias-correction term) for 450 days
(Jan 1 start, first 90 days dropped so the seasonal windows are spin-up
free), computes the time-mean fields, and saves them to small NetCDFs under
OUT_DIR so figures can be restyled without re-running:

  eval_fields_<tag>.nc   per config: t_surf_annual/djf/jja, t_mid_annual
                         (~500 hPa), q_surf_annual
  eval_fields_era5.nc    the regridded ERA5 references (written once)

Linux port of C:\\HDSI\\m4_eval.py: paths point at the server repo and the
run uses the GPU pinned via CUDA_VISIBLE_DEVICES (no forced CPU). Run with:

    CUDA_VISIBLE_DEVICES=5 XLA_PYTHON_CLIENT_PREALLOCATE=false python m4_eval.py

Environment knobs:

  M4_TAG      tag for the term config's output file (default "term")
  M4_TERM     .npz artifact to evaluate (default the repo online term)
  M4_TRUNC    spectral truncation (default 31)
  M4_DT_MIN   model step in minutes (default 30)
  M4_OUT_DIR  where the .nc files are read and written (default <repo>/eval_out)

The cached plain and ERA5 references are tied to the MODEL GRID, because the
ERA5 fields are interpolated onto it. A run at a different M4_TRUNC therefore
needs its own M4_OUT_DIR: reusing the T31 directory would score a T63 term
against T31-grid references, which xarray aligns to an empty intersection and
reports as NaN rather than as an error. The grid check below refuses that.

Plain SPEEDY is evaluated only if eval_fields_plain.nc does not exist yet.

Stats print BOTH unweighted grid means and cos(lat) area-weighted ones (the
area-true statistic; see the July 9 audit).
"""
import os
import time

# Use the GPU pinned via CUDA_VISIBLE_DEVICES (do NOT force CPU here).
REPO = os.path.expanduser("~/reu_JKC/jax-gcm")
os.chdir(REPO)

import numpy as np
import xarray as xr
import jax_datetime as jdt
from importlib import resources

from jcm.model import Model
from jcm.terrain import TerrainData
from jcm.forcing import ForcingData
from jcm.physics.speedy.speedy_coords import get_speedy_coords
from jcm.physics.speedy.speedy_terms import speedy_physics
from jcm.physics.bias_correction import load_bias_correction

OUT_DIR = os.environ.get("M4_OUT_DIR") or os.path.join(REPO, "eval_out")
os.makedirs(OUT_DIR, exist_ok=True)

TOTAL_DAYS = 450.0
SAVE_DAYS = 5.0
DROP_DAYS = 90.0          # spin-up excluded from every window
WB2 = ("gs://weatherbench2/datasets/era5/"
       "1959-2023_01_10-6h-64x32_equiangular_conservative.zarr")

TAG = os.environ.get("M4_TAG", "term")
TERM_PATH = os.environ.get("M4_TERM",
                           "jcm/data/bias_correction/online_term_t31.npz")

t0 = time.time()
# Resolution/step follow the same env knobs as finetune_climatology.py so an
# evaluation always matches the run it is scoring. Defaults are T31 at 30 min,
# which is what every reported number used.
TRUNC = int(os.environ.get("M4_TRUNC", "31"))
DT_MIN = float(os.environ.get("M4_DT_MIN", "30"))
coords = get_speedy_coords(layers=8, spectral_truncation=TRUNC)
print("T%d grid %s  dt %g min  out %s"
      % (TRUNC, coords.horizontal.nodal_shape, DT_MIN, OUT_DIR), flush=True)
bc = resources.files("jcm.data.bc.t30.clim")
terrain = TerrainData.from_file(bc / "terrain.nc", coords=coords)
forcing = ForcingData.from_file(bc / "forcing.nc", coords=coords)
start = jdt.to_datetime("2001-01-01")

# day-of-year windows on the 365-day calendar
SEASONS = {
    "annual": lambda doy: np.ones_like(doy, dtype=bool),
    "djf": lambda doy: (doy >= 334) | (doy < 59),
    "jja": lambda doy: (doy >= 151) & (doy < 243),
}


def run_config(label, physics):
    print("running: %s ..." % label, flush=True)
    model = Model(coords=coords, terrain=terrain, physics=physics,
                  start_date=start, calendar="365_day", time_step=DT_MIN)
    preds = model.run(forcing=forcing, save_interval=SAVE_DAYS,
                      total_time=TOTAL_DAYS)
    ds = preds.to_xarray()
    ds = ds.assign_coords({c: np.asarray(ds[c].values) for c in ds.coords})
    finite = bool(np.isfinite(np.asarray(ds["temperature"].values)).all())
    print("  finite=%s (+%.0fs)" % (finite, time.time() - t0), flush=True)
    return ds if finite else None


def sim_days(ds):
    """Elapsed run days from the time coordinate.

    ModelPredictions.to_xarray writes ABSOLUTE datetime64 dates; the original
    float cast here yielded nanoseconds-since-1970, so `days >= DROP_DAYS`
    dropped nothing (20% spin-up contamination) and `days % 365` scrambled
    the season masks into near-annual noise (July 9 audit, finding S1).
    Anchor on the run start date instead.
    """
    t = np.asarray(ds.time.values)
    if np.issubdtype(t.dtype, np.datetime64):
        return ((t - np.datetime64("2001-01-01")) / np.timedelta64(1, "D")
                ).astype(float)
    return t.astype(float)


def season_mean(ds, var, mask_fn):
    days = sim_days(ds)
    keep = (days >= DROP_DAYS) & mask_fn(days % 365.0)
    mean = ds[var].isel(time=np.where(keep)[0]).mean("time")
    return mean.copy(data=np.asarray(mean.data))


def config_fields(ds):
    """The plotted fields for one config, all (lon, lat)."""
    t_annual = season_mean(ds, "temperature", SEASONS["annual"])
    surf = int(t_annual.mean(["lon", "lat"]).argmax("level"))
    # ~500 hPa: sigma nearest 0.5 in coords.vertical.centers (top-down),
    # flipped because the xarray level axis is surface-first.
    sigmas = np.asarray(coords.vertical.centers)
    mid = len(sigmas) - 1 - int(np.argmin(np.abs(sigmas - 0.5)))

    out = {}
    for season, mask_fn in SEASONS.items():
        out[f"t_surf_{season}"] = season_mean(
            ds, "temperature", mask_fn).isel(level=surf)
    out["t_mid_annual"] = t_annual.isel(level=mid)
    out["q_surf_annual"] = season_mean(
        ds, "specific_humidity", SEASONS["annual"]).isel(level=surf)
    return out


def save_fields(fields, path):
    xr.Dataset({k: v.reset_coords(drop=True) for k, v in fields.items()}
               ).to_netcdf(path)
    print("wrote", path, flush=True)


# --- ERA5 references (written once) -----------------------------------------
def era5_climatology(var, year, months=None, level=None):
    era5 = xr.open_zarr(WB2, consolidated=True,
                        storage_options={"token": "anon"})
    era5 = era5.rename({"latitude": "lat", "longitude": "lon"})
    da = era5[var].sel(time=str(year)).isel(time=slice(0, None, 4))
    if months is not None:
        da = da.sel(time=da["time"].dt.month.isin(months))
    if level is not None:
        da = da.sel(level=level)
    da = da.mean("time")
    if float(da.lon.min()) < 0:
        da = da.assign_coords(lon=(da.lon % 360)).sortby("lon")
    return da


def on_model_grid(da, like):
    tgt_lon = like.lon % 360
    out = da.interp(lat=like.lat, lon=tgt_lon,
                    kwargs={"fill_value": "extrapolate"})
    return out.assign_coords(lon=like.lon)


def stats(bias):
    """(unweighted mean, unweighted RMS, cos-lat-weighted mean, weighted RMS).

    Unweighted matches every number reported before July 9. The weighted pair
    is the area-true statistic: an equal-angle lat-lon grid over-weights the
    poles ~2.4x, which both inflated the polar band's RMS contribution and
    let it spuriously cancel the tropical mean bias (audit finding S2).
    """
    b = np.asarray(bias)
    w = np.broadcast_to(np.cos(np.deg2rad(np.asarray(bias.lat))), b.shape)
    return (float(b.mean()), float(np.sqrt((b ** 2).mean())),
            float((w * b).sum() / w.sum()),
            float(np.sqrt((w * b * b).sum() / w.sum())))


# --- run the configs ---------------------------------------------------------
plain_path = os.path.join(OUT_DIR, "eval_fields_plain.nc")
era5_path = os.path.join(OUT_DIR, "eval_fields_era5.nc")

if not os.path.exists(plain_path):
    ds = run_config("plain SPEEDY", speedy_physics())
    if ds is None:
        raise SystemExit("plain SPEEDY went non-finite")
    plain_fields = config_fields(ds)
    save_fields(plain_fields, plain_path)
else:
    plain_fields = {k: v for k, v in xr.open_dataset(plain_path).items()}
    cached = plain_fields["t_surf_annual"]
    got = (cached.sizes["lon"], cached.sizes["lat"])
    want = tuple(coords.horizontal.nodal_shape)
    if got != want:
        raise SystemExit(
            "%s is on a %s grid but this run is %s (M4_TRUNC=%d). Point "
            "M4_OUT_DIR at a directory for this resolution -- reusing the "
            "other one scores against mismatched references, which aligns to "
            "an empty intersection and prints NaN instead of failing."
            % (plain_path, got, want, TRUNC))
    print("plain fields loaded from cache", flush=True)

term = load_bias_correction(TERM_PATH)
print("evaluating term:", TERM_PATH, "| tag:", TAG,
      "| output_cap:", term.output_cap, flush=True)
ds = run_config("+ term (%s)" % TAG, speedy_physics() + term)
if ds is None:
    raise SystemExit("term run went non-finite")
term_fields = config_fields(ds)
save_fields(term_fields, os.path.join(OUT_DIR, f"eval_fields_{TAG}.nc"))

if not os.path.exists(era5_path):
    like = plain_fields["t_surf_annual"]
    months = {"annual": None, "djf": [12, 1, 2], "jja": [6, 7, 8]}
    refs = {}
    for season, mm in months.items():
        refs[f"era5_t2m_{season}"] = on_model_grid(
            era5_climatology("2m_temperature", 2001, months=mm), like)
    refs["era5_t2m_2002_annual"] = on_model_grid(
        era5_climatology("2m_temperature", 2002), like)
    refs["era5_t500"] = on_model_grid(
        era5_climatology("temperature", 2001, level=500), like)
    refs["era5_q925"] = on_model_grid(
        era5_climatology("specific_humidity", 2001, level=925), like) * 1000.0
    save_fields(refs, era5_path)
else:
    refs = {k: v for k, v in xr.open_dataset(era5_path).items()}
    print("era5 refs loaded from cache", flush=True)

# --- stats table --------------------------------------------------------------
# Two pairs per line: unweighted (comparable to pre-July-9 reports) and
# cos(lat)-weighted (area-true; the headline statistic going forward).
for label, fields in (("plain SPEEDY", plain_fields), (TAG, term_fields)):
    for season in ("annual", "djf", "jja"):
        gm, rm, wgm, wrm = stats(
            fields[f"t_surf_{season}"] - refs[f"era5_t2m_{season}"])
        print("%-14s T %-7s mean %+.2f K  RMS %.2f K | wgt mean %+.2f K  RMS %.2f K"
              % (label, season, gm, rm, wgm, wrm), flush=True)
    gm, rm, wgm, wrm = stats(fields["t_mid_annual"] - refs["era5_t500"])
    print("%-14s T 500hPa mean %+.2f K  RMS %.2f K | wgt mean %+.2f K  RMS %.2f K"
          % (label, gm, rm, wgm, wrm), flush=True)
    gm, rm, wgm, wrm = stats(fields["q_surf_annual"] - refs["era5_q925"])
    print("%-14s q annual mean %+.2f    RMS %.2f g/kg | wgt mean %+.2f  RMS %.2f"
          % (label, gm, rm, wgm, wrm), flush=True)
    gm, rm, wgm, wrm = stats(
        fields["t_surf_annual"] - refs["era5_t2m_2002_annual"])
    print("%-14s T vs2002 mean %+.2f K  RMS %.2f K | wgt mean %+.2f K  RMS %.2f K"
          % (label, gm, rm, wgm, wrm), flush=True)

print("M4 EVAL DONE (+%.0fs)" % (time.time() - t0), flush=True)
