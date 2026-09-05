"""Stage 0 attribution: is SPEEDY's T/q bias circulation-driven or local physics?

Pins the winds to ERA5 (Newtonian relaxation, tau = 6 h) and lets temperature
and humidity run completely free, then measures the T/q bias that survives.
This is the specified-dynamics attribution run, and it decides whether a
learned WIND correction could ever help before any wind training code exists:

  * bias largely gone with winds pinned -> the error is circulation-driven,
    the current T/q correction is patching a symptom, a wind correction has
    real headroom.
  * bias close to the free run -> the error is local physics (radiation,
    convection, condensation), no wind correction can reach it, and the swap
    is falsified.

It also answers a second question for free: whether letting the winds run free
during the T/q nudged run is contaminating the recorded labels. If pinning the
winds moves the bias a lot, nudging all four fields while KEEPING the T/q
correction is a smaller and more promising change than swapping.

--sso adds a physics control. speedy_physics() composes no gravity-wave drag
and no sub-grid orographic drag at all -- SpeedySurfaceFlux and
SpeedyVerticalDiffusion are its only momentum sinks -- so a chunk of the wind
error is probably just missing drag. Lott-Miller SSO already exists in the
repo, unused. If it closes much of the wind bias there is a physics answer
here and the ML question becomes "learn the residual after SSO" rather than
"learn drag from scratch". Note the T30 terrain supplies SSO orography
descriptors (orostd, orosig, ...) via the documented fallback estimates in
terrain.py, not measured data, so treat the control as indicative.

Output matches the eval_fields_<tag>.nc schema m4_eval.py writes, so the
regional breakdown comes free and unmodified:

    CUDA_VISIBLE_DEVICES=5 XLA_PYTHON_CLIENT_PREALLOCATE=false \
        python wind_nudge_probe.py
    CUDA_VISIBLE_DEVICES="" python djf_diagnosis.py windnudge

Reuses the cached eval_out/eval_fields_plain.nc and eval_fields_era5.nc that
m4_eval.py already wrote, so the free-run baseline costs nothing and every
averaging window matches the reported scorecard exactly. Run m4_eval.py first
if those caches are missing. ERA5 wind references are fetched here because the
cached reference file predates any wind metric.

Budget: a 450-day T31 run is ~175 s of compute plus ~150 s compile
(benchmark_results/jcm-bench-cpu-c4.json: 360 days in 139 s on one CPU core),
so the cost is dominated by streaming ERA5, not by the model.

Environment knobs mirror m4_eval.py / finetune_climatology.py:

  M4_TRUNC    spectral truncation (default 31)
  M4_DT_MIN   model step in minutes (default 30)
  M4_OUT_DIR  where the .nc files are read and written (default <repo>/eval_out)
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

import numpy as np
import xarray as xr
import jax.numpy as jnp
import jax_datetime as jdt
from importlib import resources

from jcm.model import Model
from jcm.terrain import TerrainData
from jcm.forcing import ForcingData, make_time_series, BY_DATE
from jcm.nudging import NudgingConfig, NudgingTarget, with_nudging
from jcm.physics.speedy.speedy_coords import get_speedy_coords
from jcm.physics.speedy.speedy_terms import speedy_physics
from jcm.physics.bias_correction.era5_data import load_era5_span

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="windnudge")
ap.add_argument("--tau-hours", type=float, default=6.0,
                help="wind relaxation timescale; 6 h matches the T/q nudge the "
                     "training labels were recorded with, so the two runs are "
                     "directly comparable")
ap.add_argument("--pbl-levels", type=int, default=0,
                help="suppress wind nudging in the bottom N levels. Default 0 "
                     "pins the whole column, which is the honest attribution "
                     "question; raise it if the boundary layer fights the drag "
                     "and vertical-diffusion terms that already own the "
                     "momentum budget there")
ap.add_argument("--sso", action="store_true",
                help="also run the Lott-Miller SSO drag control (no nudging), "
                     "to separate 'missing drag' from 'needs a learned "
                     "correction'")
a = ap.parse_args()

t0 = time.time()
TRUNC = int(os.environ.get("M4_TRUNC", "31"))
DT_MIN = float(os.environ.get("M4_DT_MIN", "30"))
OUT_DIR = os.environ.get("M4_OUT_DIR") or os.path.join(REPO, "eval_out")
os.makedirs(OUT_DIR, exist_ok=True)

# Identical to m4_eval.py: the cached plain/ERA5 references were built with
# these windows, and the whole point of this probe is a like-for-like bias.
TOTAL_DAYS = 450.0
SAVE_DAYS = 5.0
DROP_DAYS = 90.0
START_YEAR = 2001
WB2 = ("gs://weatherbench2/datasets/era5/"
       "1959-2023_01_10-6h-64x32_equiangular_conservative.zarr")

coords = get_speedy_coords(layers=8, spectral_truncation=TRUNC)
nlev = len(np.asarray(coords.vertical.centers))
bc = resources.files("jcm.data.bc.t30.clim")
terrain = TerrainData.from_file(bc / "terrain.nc", coords=coords)
base_forcing = ForcingData.from_file(bc / "forcing.nc", coords=coords)
start = jdt.to_datetime("%d-01-01" % START_YEAR)

print("T%d grid %s  dt %g min  out %s"
      % (TRUNC, coords.horizontal.nodal_shape, DT_MIN, OUT_DIR), flush=True)

SEASONS = {
    "annual": lambda doy: np.ones_like(doy, dtype=bool),
    "djf": lambda doy: (doy >= 334) | (doy < 59),
    "jja": lambda doy: (doy >= 151) & (doy < 243),
}


def sim_days(ds):
    """Elapsed run days from the time coordinate, anchored on the start date."""
    t = np.asarray(ds.time.values)
    if np.issubdtype(t.dtype, np.datetime64):
        return ((t - np.datetime64("%d-01-01" % START_YEAR))
                / np.timedelta64(1, "D")).astype(float)
    return t.astype(float)


def season_mean(ds, var, mask_fn):
    days = sim_days(ds)
    keep = (days >= DROP_DAYS) & mask_fn(days % 365.0)
    mean = ds[var].isel(time=np.where(keep)[0]).mean("time")
    return mean.copy(data=np.asarray(mean.data))


def level_for_sigma(sigma_target):
    """Surface-first xarray level index nearest ``sigma_target``.

    coords.vertical.centers runs top-down; the xarray level axis is
    surface-first, hence the flip.
    """
    sigmas = np.asarray(coords.vertical.centers)
    return len(sigmas) - 1 - int(np.argmin(np.abs(sigmas - sigma_target)))


def config_fields(ds):
    """Compute the scored fields for one config, all (lon, lat)."""
    t_annual = season_mean(ds, "temperature", SEASONS["annual"])
    surf = int(t_annual.mean(["lon", "lat"]).argmax("level"))
    mid = level_for_sigma(0.5)
    # The 8-layer SPEEDY sigma centres put 0.200 almost exactly at 200 hPa,
    # which is the jet level, and 0.835 near 850 hPa for the low-level flow.
    jet = level_for_sigma(0.20)
    low = level_for_sigma(0.85)

    out = {}
    for season, mask_fn in SEASONS.items():
        out[f"t_surf_{season}"] = season_mean(
            ds, "temperature", mask_fn).isel(level=surf)
    out["t_mid_annual"] = t_annual.isel(level=mid)
    out["q_surf_annual"] = season_mean(
        ds, "specific_humidity", SEASONS["annual"]).isel(level=surf)
    # Wind metrics exist so the nudge itself can be verified: if the pinned run
    # does not actually sit close to ERA5 winds, a null T/q result says nothing.
    out["u_jet_annual"] = season_mean(
        ds, "u_wind", SEASONS["annual"]).isel(level=jet)
    out["u_jet_djf"] = season_mean(ds, "u_wind", SEASONS["djf"]).isel(level=jet)
    out["u_low_annual"] = season_mean(
        ds, "u_wind", SEASONS["annual"]).isel(level=low)
    return out


def stats(bias):
    """Return (unweighted mean, unweighted RMS, cos-lat-weighted mean, RMS)."""
    b = np.asarray(bias)
    w = np.broadcast_to(np.cos(np.deg2rad(np.asarray(bias.lat))), b.shape)
    return (float(b.mean()), float(np.sqrt((b ** 2).mean())),
            float((w * b).sum() / w.sum()),
            float(np.sqrt((w * b * b).sum() / w.sum())))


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


def run_config(label, physics, forcing):
    print("running: %s ..." % label, flush=True)
    model = Model(coords=coords, terrain=terrain, physics=physics,
                  start_date=start, calendar="365_day", time_step=DT_MIN)
    preds = model.run(forcing=forcing, save_interval=SAVE_DAYS,
                      total_time=TOTAL_DAYS)
    ds = preds.to_xarray()
    ds = ds.assign_coords({c: np.asarray(ds[c].values) for c in ds.coords})
    if not bool(np.isfinite(np.asarray(ds["temperature"].values)).all()):
        raise SystemExit("%s went non-finite" % label)
    print("  finite=True (+%.0fs)" % (time.time() - t0), flush=True)
    return config_fields(ds)


# --- the winds-nudged run -----------------------------------------------------
# A couple of days of margin so the last model step still finds a target slot.
fields, time_seconds = load_era5_span(coords, START_YEAR,
                                      int(TOTAL_DAYS) + 3, cadence_hours=6)
target = NudgingTarget(**{
    k: make_time_series(jnp.asarray(v), jnp.asarray(time_seconds),
                        align_mode=BY_DATE)
    for k, v in fields.items()})
print("era5 target: %d slots (+%.0fs)"
      % (len(time_seconds), time.time() - t0), flush=True)

# winds_only zeroes the T and q relaxation, so the thermodynamics is entirely
# free to drift and whatever bias survives is attributable to the physics
# rather than to circulation error.
config = NudgingConfig.winds_only(nlev, tau_seconds=a.tau_hours * 3600.0,
                                  pbl_levels=a.pbl_levels)
probe_path = os.path.join(OUT_DIR, f"eval_fields_{a.tag}.nc")
if os.path.exists(probe_path):
    # The wind-nudged run is deterministic given the same tau and pbl_levels,
    # so re-running it while iterating on --sso just costs five minutes.
    # Delete the file (or pass a different --tag) to force a rebuild.
    probe_fields = {k: v for k, v in xr.open_dataset(probe_path).items()}
    print("winds-nudged run loaded from %s" % probe_path, flush=True)
else:
    probe_fields = run_config(
        "winds nudged, T/q free (tau %gh, pbl_levels %d)"
        % (a.tau_hours, a.pbl_levels),
        with_nudging(speedy_physics(), config),
        base_forcing.replace(nudging_target=target))
    xr.Dataset({k: v.reset_coords(drop=True) for k, v in probe_fields.items()}
               ).to_netcdf(probe_path)
    print("wrote", probe_path, flush=True)

runs = [("winds nudged", probe_fields)]

if a.sso:
    # MoistAirColumnState supplies pressure_full/pressure_half/height_full,
    # which LottMillerSso requires and no SPEEDY term provides.
    #
    # Note SPEEDY cannot be run column-vectorized to suit LottMillerSso:
    # speedy_shortwave.get_zonal_average_fields computes ZONAL averages and so
    # genuinely needs the (kx, ix, il) grid, since flattening the horizontal
    # destroys the longitude axis it averages over. LottMillerSso is instead
    # rank-agnostic as of the fix in its __call__, so it composes directly.
    from jcm.physics.diagnostics.moist_air_state import MoistAirColumnState
    from jcm.physics.gravity_waves.sso.lott_miller import LottMillerSso
    sso_fields = run_config(
        "plain + Lott-Miller SSO drag (no nudging)",
        speedy_physics() + MoistAirColumnState() + LottMillerSso(),
        base_forcing)
    sso_path = os.path.join(OUT_DIR, "eval_fields_sso.nc")
    xr.Dataset({k: v.reset_coords(drop=True) for k, v in sso_fields.items()}
               ).to_netcdf(sso_path)
    print("wrote", sso_path, flush=True)
    runs.append(("+ SSO drag", sso_fields))

# --- compare against the cached free run and ERA5 ------------------------------
plain_path = os.path.join(OUT_DIR, "eval_fields_plain.nc")
era5_path = os.path.join(OUT_DIR, "eval_fields_era5.nc")
for p in (plain_path, era5_path):
    if not os.path.exists(p):
        raise SystemExit("missing %s -- run m4_eval.py first to build the "
                         "cached free-run and ERA5 references" % p)
plain_fields = {k: v for k, v in xr.open_dataset(plain_path).items()}
refs = {k: v for k, v in xr.open_dataset(era5_path).items()}

cached = plain_fields["t_surf_annual"]
got = (cached.sizes["lon"], cached.sizes["lat"])
want = tuple(coords.horizontal.nodal_shape)
if got != want:
    raise SystemExit(
        "%s is on a %s grid but this run is %s (M4_TRUNC=%d). Point M4_OUT_DIR "
        "at a directory for this resolution -- reusing the other one scores "
        "against mismatched references, which aligns to an empty intersection "
        "and prints NaN instead of failing." % (plain_path, got, want, TRUNC))

# The cached ERA5 reference file predates any wind metric, so fetch the wind
# references here rather than invalidating that cache.
like = plain_fields["t_surf_annual"]
print("fetching era5 wind references ...", flush=True)
refs["era5_u200"] = on_model_grid(
    era5_climatology("u_component_of_wind", 2001, level=200), like)
refs["era5_u200_djf"] = on_model_grid(
    era5_climatology("u_component_of_wind", 2001, months=[12, 1, 2],
                     level=200), like)
refs["era5_u850"] = on_model_grid(
    era5_climatology("u_component_of_wind", 2001, level=850), like)

T_ROWS = [("t_surf_annual", "era5_t2m_annual", "T surf annual", "K"),
          ("t_surf_djf", "era5_t2m_djf", "T surf DJF", "K"),
          ("t_surf_jja", "era5_t2m_jja", "T surf JJA", "K"),
          ("t_mid_annual", "era5_t500", "T 500hPa", "K"),
          ("q_surf_annual", "era5_q925", "q 925hPa", "g/kg")]
U_ROWS = [("u_jet_annual", "era5_u200", "u 200hPa annual", "m/s"),
          ("u_jet_djf", "era5_u200_djf", "u 200hPa DJF", "m/s"),
          ("u_low_annual", "era5_u850", "u 850hPa annual", "m/s")]

# m4_eval.py's config_fields computes only T and q, so its cached
# eval_fields_plain.nc never contains winds -- deleting it and re-running
# m4_eval would destroy the canonical baseline and STILL produce no wind
# column. The free-run winds have to be computed here instead. It costs one
# extra plain SPEEDY run (~2 min) and it is what makes the nudge verifiable:
# without u at 200 hPa there is no way to tell "the circulation was pinned and
# the T/q bias survived anyway" from "the nudge silently did nothing".
if "u_jet_annual" not in plain_fields:
    print("\ncached plain run has no winds (m4_eval scores only T/q); "
          "running plain SPEEDY here to get them ...", flush=True)
    plain_wind_path = os.path.join(OUT_DIR, "eval_fields_plain_winds.nc")
    if os.path.exists(plain_wind_path):
        extra = {k: v for k, v in xr.open_dataset(plain_wind_path).items()}
        print("  loaded from %s" % plain_wind_path, flush=True)
    else:
        extra = run_config("plain SPEEDY (for wind baseline)",
                           speedy_physics(), base_forcing)
        xr.Dataset({k: v.reset_coords(drop=True) for k, v in extra.items()}
                   ).to_netcdf(plain_wind_path)
        print("  wrote %s" % plain_wind_path, flush=True)
    # Only the wind fields are taken; the T/q columns stay on the canonical
    # cached run so every number here remains comparable to the scorecard.
    for key in ("u_jet_annual", "u_jet_djf", "u_low_annual"):
        if key in extra:
            plain_fields[key] = extra[key]

have_plain_winds = "u_jet_annual" in plain_fields

print("\n%s" % ("=" * 88))
print("Residual bias vs ERA5 2001, cos-lat weighted. f = fraction of the free")
print("run's error removed; f near 1 means that run fixed it, f near 0 means")
print("the error survives untouched.")
print("=" * 88)
print("%-18s %6s | %10s | %10s %6s" % ("metric", "unit", "free", "run", "f"))

for label, f in runs:
    print("-- %s" % label)
    for key, ref, name, unit in T_ROWS + U_ROWS:
        # A metric is only comparable if the cached free run scored it too.
        if key not in plain_fields or key not in f:
            continue
        _, _, _, free_rms = stats(plain_fields[key] - refs[ref])
        _, _, _, run_rms = stats(f[key] - refs[ref])
        frac = 1.0 - run_rms / free_rms if free_rms > 0 else float("nan")
        print("%-18s %6s | %10.3f | %10.3f %+6.2f"
              % (name, unit, free_rms, run_rms, frac))

if not have_plain_winds:
    print("\nNOTE: no free-run wind baseline, so the nudge could not be")
    print("verified and the T/q rows above are NOT interpretable: a null")
    print("result is indistinguishable from a nudge that did nothing.")
    print("Do NOT delete eval_fields_plain.nc to fix this -- m4_eval.py scores")
    print("no winds either, so that would destroy the canonical baseline for")
    print("nothing. This script computes the wind baseline itself.")

print("\nRead it this way:")
print("  u 200hPa f near 1  -> the nudge really did pin the circulation, so")
print("                        the T/q rows below are a valid attribution.")
print("  T/q f large        -> bias is circulation-driven, a wind correction")
print("                        has headroom.")
print("  T/q f near 0       -> bias is local physics; no wind correction can")
print("                        reach it and the swap is falsified.")
print("Regional split, including the NH>60 land DJF regime the current term")
print("fails (plain sits at +2.30 K there and every T/q term makes it worse):")
print("    CUDA_VISIBLE_DEVICES=\"\" python djf_diagnosis.py %s" % a.tag)
print("WIND NUDGE PROBE DONE (+%.0fs)" % (time.time() - t0), flush=True)
