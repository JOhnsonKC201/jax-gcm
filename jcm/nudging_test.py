"""Tests for ``jcm/nudging.py``.

The previous spectral-space implementation has been promoted to a
:class:`PhysicsTerm` whose reference target rides on :class:`ForcingData`
(sliced per step by the Model). These tests cover the new gridpoint
plumbing.
"""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

from jcm.forcing import ForcingData
from jcm.model import Model
from jcm.nudging import (
    NudgingConfig, NudgingTarget,
    nudging_tendency, with_nudging,
)
from jcm.physics.speedy.speedy_coords import get_speedy_coords
from jcm.physics.speedy.speedy_terms import speedy_physics
from jcm.physics_interface import PhysicsState
from jcm.terrain import TerrainData


def _zero_winds_target_dataset(nlev, nlon, nlat, T_K=250.0):
    """Synthetic 'observation' dataset on the model grid (no time axis).

    Zero winds, isothermal T. Used as a deterministic relaxation target
    to pin the sign of the tendency.
    """
    return xr.Dataset({
        'u':  (('lev', 'lon', 'lat'), np.zeros((nlev, nlon, nlat), dtype=np.float32)),
        'v':  (('lev', 'lon', 'lat'), np.zeros((nlev, nlon, nlat), dtype=np.float32)),
        'T':  (('lev', 'lon', 'lat'), np.full((nlev, nlon, nlat), T_K, dtype=np.float32)),
    })


class TestNudgingConfig(unittest.TestCase):

    def setUp(self):
        coords = get_speedy_coords()
        self.nlev = coords.vertical.layers

    def test_winds_only_zeros_temperature(self):
        cfg = NudgingConfig.winds_only(self.nlev)
        self.assertTrue(jnp.all(cfg.inv_tau_temperature == 0.0))

    def test_winds_only_pbl_mask(self):
        # ``pbl_levels=2`` zeros the bottom two levels of the wind tau.
        cfg = NudgingConfig.winds_only(self.nlev, pbl_levels=2)
        self.assertTrue(jnp.all(cfg.inv_tau_wind[:-2] > 0.0))
        self.assertTrue(jnp.all(cfg.inv_tau_wind[-2:] == 0.0))

    def test_winds_only_zeros_humidity(self):
        cfg = NudgingConfig.winds_only(self.nlev)
        self.assertTrue(jnp.all(cfg.inv_tau_humidity == 0.0))

    def test_temp_humidity_zeros_winds(self):
        # The offline-warmup config nudges T and q, leaves winds free.
        cfg = NudgingConfig.temp_humidity(self.nlev, tau_seconds=86400.0)
        self.assertTrue(jnp.all(cfg.inv_tau_wind == 0.0))
        self.assertTrue(jnp.all(cfg.inv_tau_temperature > 0.0))
        self.assertTrue(jnp.all(cfg.inv_tau_humidity > 0.0))


class TestNudgingTendencyDirection(unittest.TestCase):
    """The relaxation tendency should drive the state toward the target."""

    def test_tendency_points_toward_target(self):
        coords = get_speedy_coords()
        nlev = coords.vertical.layers
        nlon, nlat = coords.horizontal.nodal_shape
        shape = (nlev, nlon, nlat)

        ds = _zero_winds_target_dataset(nlev, nlon, nlat, T_K=250.0)
        target = NudgingTarget.from_dataset(ds, time_var=None)
        config = NudgingConfig(
            inv_tau_wind=jnp.ones(nlev),
            inv_tau_temperature=jnp.ones(nlev),
            inv_tau_humidity=jnp.ones(nlev),
        )
        state = PhysicsState(
            u_wind=jnp.full(shape, 5.0),
            v_wind=jnp.full(shape, -3.0),
            temperature=jnp.full(shape, 280.0),
            specific_humidity=jnp.full(shape, 0.01),
            geopotential=jnp.zeros(shape),
            normalized_surface_pressure=jnp.ones((nlon, nlat)),
            tracers={},
        )
        tend = nudging_tendency(state, target, config)
        self.assertTrue(jnp.all(tend.u_wind <= 0.0))
        self.assertTrue(jnp.all(tend.v_wind >= 0.0))         # state v < target v
        self.assertTrue(jnp.all(tend.temperature <= 0.0))    # state T > target T
        self.assertTrue(jnp.all(tend.specific_humidity <= 0.0))  # state q > target q (0)


class TestNudgingTendencyBroadcasting(unittest.TestCase):
    """The tendency is broadcasting-native: column block agrees with the grid."""

    def test_column_block_matches_grid(self):
        nlev, nlon, nlat = 4, 6, 3
        ncols = nlon * nlat
        key = jax.random.split(jax.random.key(0), 4)
        config = NudgingConfig(
            inv_tau_wind=jnp.linspace(0.5, 1.5, nlev),
            inv_tau_temperature=jnp.linspace(1.0, 2.0, nlev),
            inv_tau_humidity=jnp.linspace(0.1, 0.4, nlev),
        )

        def make(shape, horiz):
            return PhysicsState(
                u_wind=jax.random.normal(key[0], shape),
                v_wind=jax.random.normal(key[1], shape),
                temperature=250.0 + jax.random.normal(key[2], shape),
                specific_humidity=1.0 + jax.random.uniform(key[3], shape),
                geopotential=jnp.zeros(shape),
                normalized_surface_pressure=jnp.ones(horiz),
                tracers={},
            )

        grid = make((nlev, nlon, nlat), (nlon, nlat))
        block = jax.tree_util.tree_map(
            lambda a: a.reshape((nlev, ncols) if a.ndim == 3 else (ncols,)),
            grid)
        target_grid = jax.tree_util.tree_map(jnp.zeros_like, grid)
        target_block = jax.tree_util.tree_map(jnp.zeros_like, block)
        t_grid = nudging_tendency(
            grid, NudgingTarget(target_grid.u_wind, target_grid.v_wind,
                                target_grid.temperature,
                                target_grid.specific_humidity), config)
        t_block = nudging_tendency(
            block, NudgingTarget(target_block.u_wind, target_block.v_wind,
                                 target_block.temperature,
                                 target_block.specific_humidity), config)
        self.assertEqual(t_block.temperature.shape, (nlev, ncols))
        np.testing.assert_allclose(
            np.asarray(t_grid.temperature).reshape(nlev, ncols),
            np.asarray(t_block.temperature), rtol=1e-6)
        np.testing.assert_allclose(
            np.asarray(t_grid.specific_humidity).reshape(nlev, ncols),
            np.asarray(t_block.specific_humidity), rtol=1e-6)


class TestNudgingTargetHumidity(unittest.TestCase):
    """``from_dataset`` carries specific humidity when present, zeros when not."""

    def test_humidity_absent_is_zero(self):
        nlev, nlon, nlat = 4, 8, 6
        ds = _zero_winds_target_dataset(nlev, nlon, nlat)
        target = NudgingTarget.from_dataset(ds, time_var=None)
        self.assertEqual(target.specific_humidity.shape, (nlev, nlon, nlat))
        self.assertTrue(jnp.all(target.specific_humidity == 0.0))

    def test_humidity_present_is_loaded(self):
        nlev, nlon, nlat = 4, 8, 6
        q = np.full((nlev, nlon, nlat), 5e-3, dtype=np.float32)
        ds = _zero_winds_target_dataset(nlev, nlon, nlat)
        ds["q"] = (("lev", "lon", "lat"), q)
        target = NudgingTarget.from_dataset(ds, time_var=None)
        np.testing.assert_allclose(np.asarray(target.specific_humidity), q)


class TestNudgingTermInPhysicsStack(unittest.TestCase):
    """``NudgingTerm`` runs cleanly inside a ``ComposablePhysics`` term list.

    The user adds the term to physics and attaches the target to forcing;
    the Model slices the target per step via ``forcing.select(date, ...)``.
    """

    def test_aquaplanet_winds_shrink_with_nudging(self):
        coords = get_speedy_coords()
        terrain = TerrainData.aquaplanet(coords)
        nlev = coords.vertical.layers
        nlon, nlat = coords.horizontal.nodal_shape

        ds = _zero_winds_target_dataset(nlev, nlon, nlat)
        target = NudgingTarget.from_dataset(ds, time_var=None)
        config = NudgingConfig.winds_only(nlev=nlev, tau_seconds=86400.0)

        forcing = ForcingData.zeros(coords.horizontal.nodal_shape)
        nudging_forcing = forcing.replace(nudging_target=target)

        nudged_physics = with_nudging(speedy_physics(), config)
        preds_nudged = Model(
            coords=coords, terrain=terrain, physics=nudged_physics,
        ).run(forcing=nudging_forcing, save_interval=1, total_time=2)

        preds_free = Model(
            coords=coords, terrain=terrain, physics=speedy_physics(),
        ).run(forcing=forcing, save_interval=1, total_time=2)

        u_n = float(jnp.mean(jnp.abs(preds_nudged.dynamics.u_wind[-1])))
        u_f = float(jnp.mean(jnp.abs(preds_free.dynamics.u_wind[-1])))
        self.assertLess(u_n, u_f,
                        msg=f"nudging didn't shrink winds: |u_n|={u_n} vs |u_f|={u_f}")


class TestNudgingTermInertWithoutTarget(unittest.TestCase):
    """A ``NudgingTerm`` whose forcing carries no target emits zero tendency."""

    def test_default_forcing_makes_term_a_noop(self):
        coords = get_speedy_coords()
        terrain = TerrainData.aquaplanet(coords)
        nlev = coords.vertical.layers
        config = NudgingConfig.winds_only(nlev=nlev, tau_seconds=86400.0)

        # Forcing has nudging_target=None by default — the term should
        # produce no change relative to a baseline run.
        nudged = Model(
            coords=coords, terrain=terrain,
            physics=with_nudging(speedy_physics(), config),
        ).run(save_interval=1, total_time=1)
        plain = Model(
            coords=coords, terrain=terrain, physics=speedy_physics(),
        ).run(save_interval=1, total_time=1)

        self.assertTrue(jnp.allclose(
            nudged.dynamics.u_wind, plain.dynamics.u_wind, atol=1e-6,
        ))


class TestModelRunsNormallyWithoutNudging(unittest.TestCase):
    """A Model without any ``NudgingTerm`` runs as before."""

    def test_default_model_runs_normally(self):
        coords = get_speedy_coords()
        terrain = TerrainData.aquaplanet(coords)
        preds = Model(
            coords=coords, terrain=terrain, physics=speedy_physics(),
        ).run(save_interval=1, total_time=1)
        self.assertEqual(preds.dynamics.u_wind.shape[0], 1)
        self.assertTrue(jnp.all(jnp.isfinite(preds.dynamics.u_wind)))


if __name__ == "__main__":
    unittest.main()
