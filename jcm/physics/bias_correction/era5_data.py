"""ERA5-on-the-model-grid loading for the bias-correction trainers.

The M2 notebook carried this regrid inline; M3 needs the same preprocessing
at 6-hourly cadence (the online targets live at sub-daily lead times), so the
shared piece is promoted here rather than copied a third time. Notebook 07
keeps its inline copy deliberately: it documents the M2 run exactly as it was
executed.

Everything returns **model-state units**: u, v in m/s, T in K, and specific
humidity in g/kg. ERA5 stores q in kg/kg; the conversion happens here, once,
because feeding kg/kg into a g/kg state silently relaxes the model toward
~1/1000 of the intended humidity (the M2 units bug).

The regrid is intentionally simple, matching M2: horizontal interpolation
onto the model lon/lat (in degrees), and a log-pressure vertical remap onto
``sigma * p0`` with a single reference surface pressure. Per-column surface
pressure is a later refinement.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import xarray as xr

from jcm.data.bc.interpolate_ozone import _vertical_interp_log_p

WB2_URL = ("gs://weatherbench2/datasets/era5/"
           "1959-2023_01_10-6h-64x32_equiangular_conservative.zarr")
VARS_3D = ("u_wind", "v_wind", "temperature", "specific_humidity")
P0 = 1.0e5  # Pa, reference surface pressure for the sigma -> pressure map

# The WB2 zarr is 6-hourly; cadences are expressed in these source steps.
_SOURCE_HOURS = 6


def cadence_slicing(cadence_hours: int, n_days: int) -> tuple[int, int]:
    """Slot arithmetic for sampling the 6-hourly source at ``cadence_hours``.

    Kept as a pure function because notebook 08's target-slot indexing
    depends on it lining up with the loaded time axis: a change here that
    is not mirrored there mis-pairs rollout ends with ERA5 targets.

    Returns:
        ``(stride, n_slices)``: take every ``stride``-th source slot,
        ``n_slices`` of them covering ``n_days``.

    """
    if cadence_hours % _SOURCE_HOURS:
        raise ValueError(f"cadence_hours must be a multiple of {_SOURCE_HOURS}")
    stride = cadence_hours // _SOURCE_HOURS
    per_day = 24 // _SOURCE_HOURS
    return stride, n_days * per_day


def era5_ds_to_model_grid(ds: xr.Dataset, coords) -> dict[str, np.ndarray]:
    """Regrid an ERA5-convention dataset onto the model grid.

    Args:
        ds: dataset with variables :data:`VARS_3D` on
            ``(time, level, lat, lon)``; ``level`` in hPa, ``lat``/``lon`` in
            degrees, humidity in kg/kg (raw ERA5 conventions).
        coords: model CoordinateSystem.

    Returns:
        ``{name: (ntime, nlev, nlon, nlat) ndarray}`` in model-state units.

    """
    lat_deg = np.degrees(np.asarray(coords.horizontal.latitudes))
    lon_deg = np.degrees(np.asarray(coords.horizontal.longitudes))

    # Longitude is periodic (0 == 360), but xarray's interp treats it as a
    # bounded axis and would linearly EXTRAPOLATE past the last source
    # longitude, corrupting the model columns near the seam (e.g. the T31
    # 356.25 column against WB2's last source lon 354.375). Append a cyclic
    # point carrying the first column's values at lon0 + 360 so the seam
    # interpolates by wrapping. fill_value stays for latitude, where the
    # Gaussian grid can poke marginally past the source cell centers.
    src = ds[list(VARS_3D)]
    wrap = src.isel(lon=0).assign_coords(lon=float(src.lon[0]) + 360.0)
    src = xr.concat([src, wrap], dim="lon")
    horiz = src.interp({"lat": lat_deg, "lon": lon_deg},
                       kwargs={"fill_value": "extrapolate"})

    p_src = np.asarray(ds.level.values) * 100.0          # hPa -> Pa
    p_tgt = np.asarray(coords.vertical.centers) * P0     # sigma * p0
    fields = {}
    for v in VARS_3D:
        a = np.asarray(horiz[v].transpose("time", "level", "lon", "lat").values)
        fields[v] = _vertical_interp_log_p(a, p_src, p_tgt)

    # kg/kg -> g/kg, the PhysicsState convention (see module docstring).
    fields["specific_humidity"] = fields["specific_humidity"] * 1000.0
    return fields


def times_to_seconds(times) -> np.ndarray:
    """Time coordinate values -> seconds since 1970, the TimeSeries clock."""
    seconds = (pd.DatetimeIndex(np.asarray(times))
               - pd.Timestamp("1970-01-01")).total_seconds().to_numpy()
    return np.asarray(seconds, dtype=float)


def _resolve_era5_url(url):
    """Caller arg wins; else the JCM_ERA5_URL env var; else the default store."""
    return url if url is not None else os.environ.get("JCM_ERA5_URL", WB2_URL)


def _open_kwargs(url):
    """gs:// needs the anonymous gcsfs token; a local path must NOT get it."""
    if url.startswith("gs://"):
        return {"consolidated": True, "storage_options": {"token": "anon"}}
    return {"consolidated": None, "storage_options": None}


def load_era5(coords, year: int, n_days: int, *,
              cadence_hours: int = 6, url: str | None = None):
    """Stream ERA5 u, v, T, q for one year onto the model grid.

    Args:
        coords: model CoordinateSystem.
        year: calendar year to load (pick a non-leap year when pairing with
            the model's 365_day calendar).
        n_days: number of days from 1 January.
        cadence_hours: sampling cadence; must be a multiple of the source's
            6 h (6 for online targets, 24 reproduces M2's daily slices).
        url: zarr store; defaults to the JCM_ERA5_URL env var, else the
            64x32 WeatherBench2 store (anonymous). Local paths open without
            the gcsfs anon token.

    Returns:
        ``(fields, time_seconds)`` where ``fields[name]`` is
        ``(nt, nlev, nlon, nlat)`` in model-state units and ``time_seconds``
        is the sample axis in seconds since 1970.

    """
    stride, n_slices = cadence_slicing(cadence_hours, n_days)

    url = _resolve_era5_url(url)
    era5 = xr.open_zarr(url, **_open_kwargs(url))
    era5 = era5.rename({"latitude": "lat", "longitude": "lon",
                        "u_component_of_wind": "u_wind",
                        "v_component_of_wind": "v_wind"})
    sub = era5.sel(time=str(year)).isel(time=slice(0, n_slices, stride))

    fields = era5_ds_to_model_grid(sub, coords)
    return fields, times_to_seconds(sub.time.values)
