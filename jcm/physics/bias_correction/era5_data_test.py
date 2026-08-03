"""Tests for the ERA5 regrid helper (synthetic dataset, no cloud access)."""

import unittest

import numpy as np
import pandas as pd
import xarray as xr

from jcm.physics.bias_correction.era5_data import (
    cadence_slicing,
    era5_ds_to_model_grid,
    times_to_seconds,
)
from jcm.physics.speedy.speedy_coords import get_speedy_coords


def _synthetic_era5(ntime=2, nlev=5, nlat=8, nlon=16):
    """ERA5-convention dataset: (time, level, lat, lon), level in hPa, q in kg/kg."""
    times = pd.date_range("2001-01-01", periods=ntime, freq="6h")
    levels = np.array([100.0, 300.0, 500.0, 700.0, 925.0])[:nlev]
    lats = np.linspace(-80, 80, nlat)
    lons = np.linspace(0, 337.5, nlon)
    shape = (ntime, nlev, nlat, nlon)

    def var(value):
        return (("time", "level", "lat", "lon"),
                np.full(shape, value, dtype=np.float32))

    return xr.Dataset(
        {
            "u_wind": var(10.0),
            "v_wind": var(-3.0),
            "temperature": var(260.0),
            "specific_humidity": var(5e-3),   # kg/kg, raw ERA5 convention
        },
        coords={"time": times, "level": levels, "lat": lats, "lon": lons},
    )


class TestCadenceSlicing(unittest.TestCase):
    """The slot arithmetic notebook 08's target indexing relies on."""

    def test_six_hourly_takes_every_slot(self):
        stride, n_slices = cadence_slicing(6, 363)
        self.assertEqual(stride, 1)
        self.assertEqual(n_slices, 1452)   # covers the 96-step lead boundary

    def test_daily_reproduces_m2_slices(self):
        stride, n_slices = cadence_slicing(24, 360)
        self.assertEqual(stride, 4)
        self.assertEqual(n_slices, 1440)
        # slice(0, 1440, 4) yields exactly 360 daily 00Z slots
        self.assertEqual(len(range(0, n_slices, stride)), 360)

    def test_rejects_off_grid_cadence(self):
        with self.assertRaises(ValueError):
            cadence_slicing(5, 10)


class TestEra5Regrid(unittest.TestCase):
    """Shapes, ordering, and the kg/kg -> g/kg conversion."""

    def setUp(self):
        self.coords = get_speedy_coords(layers=8, spectral_truncation=21)
        self.ds = _synthetic_era5()

    def test_output_shapes_match_model_grid(self):
        fields = era5_ds_to_model_grid(self.ds, self.coords)
        nlev = self.coords.vertical.layers
        nlon, nlat = self.coords.horizontal.nodal_shape
        for name, a in fields.items():
            self.assertEqual(a.shape, (2, nlev, nlon, nlat), name)

    def test_humidity_converted_to_g_per_kg(self):
        fields = era5_ds_to_model_grid(self.ds, self.coords)
        # Constant 5e-3 kg/kg must arrive as 5.0 g/kg everywhere.
        np.testing.assert_allclose(fields["specific_humidity"], 5.0,
                                   rtol=1e-5)
        # And the non-humidity fields are untouched.
        np.testing.assert_allclose(fields["temperature"], 260.0, rtol=1e-5)

    def test_times_to_seconds_matches_epoch(self):
        seconds = times_to_seconds(self.ds.time.values)
        start_2001 = (pd.Timestamp("2001-01-01")
                      - pd.Timestamp("1970-01-01")).total_seconds()
        self.assertEqual(seconds[0], start_2001)
        self.assertEqual(seconds[1] - seconds[0], 6 * 3600.0)

    def test_longitude_seam_wraps_not_extrapolates(self):
        # Longitude is periodic; the regrid must wrap past the last source
        # longitude, not linearly extrapolate. Constant fields cannot detect
        # this (extrapolating a constant is accidentally correct), so use a
        # smooth lon-dependent field: T = 260 + 10*cos(lon). Model longitudes
        # beyond the source's last column (337.5 deg here) must interpolate
        # between lon=337.5 and lon=360(=0), staying within the true wrapped
        # values -- extrapolation instead continues the local slope and
        # overshoots badly near the seam.
        ds = self.ds.copy(deep=True)
        lon_rad = np.deg2rad(np.asarray(ds.lon.values))
        pattern = 10.0 * np.cos(lon_rad)                     # (nlon,)
        t = np.full((2, 5, 8, 16), 260.0) + pattern[None, None, None, :]
        ds["temperature"] = (("time", "level", "lat", "lon"),
                             t.astype(np.float32))
        fields = era5_ds_to_model_grid(ds, self.coords)
        lon_model = np.degrees(
            np.asarray(self.coords.horizontal.longitudes))    # (nlon,)
        truth = 260.0 + 10.0 * np.cos(np.deg2rad(lon_model))
        got = fields["temperature"][0, 0, :, 0]               # (nlon,) one lat
        # Linear interp of a smooth cosine on a 22.5-deg grid is accurate to
        # well under 1 K; the pre-fix extrapolation error at the seam was
        # several K and growing with distance past the last source column.
        seam = lon_model > float(ds.lon.values.max())
        self.assertTrue(seam.any(), "test needs model lons past the source max")
        np.testing.assert_allclose(got[seam], truth[seam], atol=1.0)
        np.testing.assert_allclose(got, truth, atol=1.0)


if __name__ == "__main__":
    unittest.main()
