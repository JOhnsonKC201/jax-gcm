"""Newtonian relaxation toward an external reference state.

Implements nudging as a composable :class:`PhysicsTerm`. The relaxation
tendency ``dX/dt = inv_tau · (X_ref − X)`` is computed in gridpoint
space on the physics-facing :class:`PhysicsState`, returned as a
:class:`PhysicsTendency`, and folded into the same forward-Euler op-split
add the rest of the physics stack uses. The dycore stays nudging-free.

The reference target rides on :class:`ForcingData` like every other
per-step input: the user assembles a :class:`NudgingTarget` (static or
:class:`TimeSeries`-backed) and attaches it via
``forcing.copy(nudging_target=target)``. The Model slices it per step
inside ``forcing.select(date, calendar)`` so :class:`NudgingTerm` only
ever sees an already-current target — physics never touches the date.

Per-variable, per-level relaxation timescales are configurable so the
common case ("nudge winds above the PBL") is expressible without
subclassing.

The previous version composed the relaxation tendency directly into the
dinosaur IMEX-RK substages by transforming everything to modal space at
load time. That coupled the relaxation API to a single dycore. Moving to
a :class:`PhysicsTerm` keeps it physics-agnostic — any dycore that
satisfies the :class:`DynamicalCore` protocol gets nudging for free.

Reference: Krishnamurti et al. (1991), *Tellus 43AB*, 53–81.
"""

from __future__ import annotations

from typing import ClassVar, Optional

import jax.numpy as jnp
import tree_math
from flax import nnx

from jcm.forcing import ForcingData, BY_DATE, make_time_series
from jcm.physics.composable_physics import ComposablePhysics
from jcm.physics.physics_term import PhysicsTerm
from jcm.physics_interface import PhysicsState, PhysicsTendency
from jcm.terrain import TerrainData


# ---------------------------------------------------------------------------
# Reference fields
# ---------------------------------------------------------------------------


@tree_math.struct
class NudgingTarget:
    """Gridpoint reference fields the relaxation drives the state toward.

    All fields are dimensional in the model's native conventions: ``u_wind``
    and ``v_wind`` in m/s, ``temperature`` in K, ``specific_humidity`` in
    g/kg, the :class:`PhysicsState` convention (the state bridge
    dimensionalizes humidity as gram/kilogram). A kg/kg reference such as raw
    ERA5 must be multiplied by 1000 before it lands here, otherwise the
    relaxation silently drives the model toward ~1/1000 of the intended
    humidity. Fields are on the ``(nlev, *horizontal_shape)`` layout via
    ``coords.horizontal.nodal_shape``. Each leaf can be a bare
    ``jnp.ndarray`` (static target) or a :class:`jcm.forcing.TimeSeries`
    leaf with a leading time axis that ``select(date, calendar)`` slices
    per step.

    Use :meth:`from_dataset` to build one from an xarray Dataset of
    nodal (lat / lon / level) reference fields.
    """

    u_wind: jnp.ndarray
    v_wind: jnp.ndarray
    temperature: jnp.ndarray
    specific_humidity: jnp.ndarray

    @classmethod
    def from_dataset(cls, ds, *,
                     u_var: str = "u", v_var: str = "v",
                     T_var: str = "T", q_var: str = "q",
                     time_var: Optional[str] = "time") -> "NudgingTarget":
        """Build a :class:`NudgingTarget` from an xarray Dataset.

        Args:
            ds: ``xarray.Dataset`` carrying ``u``, ``v``, ``T`` and
                optionally ``q`` (or names overridden by the ``*_var``
                kwargs). Each is expected with axes
                ``(time, lev, lat, lon)``; time is optional (see
                ``time_var``). Loaded verbatim onto the model grid;
                regridding is the user's responsibility before loading.
            u_var, v_var, T_var, q_var: netCDF variable names. ``q_var``
                may be absent, in which case ``specific_humidity`` is
                filled with zeros and only matters when paired with a
                non-zero ``inv_tau_humidity``.
            time_var: Time coord name. ``None`` for static (climatology)
                reference data.

        Returns:
            A :class:`NudgingTarget` ready to attach to a
            :class:`NudgingTerm`.

        """
        import numpy as np
        from jcm.forcing import _time_axis_seconds_from_ds

        is_time_varying = time_var is not None and time_var in ds.coords

        def to_jax(name):
            return jnp.asarray(np.asarray(ds[name].values))

        u = to_jax(u_var)
        v = to_jax(v_var)
        T = to_jax(T_var)
        # Humidity is optional: a wind/temperature-only target (the original
        # use case) carries no q field, so fall back to zeros.
        q = to_jax(q_var) if q_var in ds else jnp.zeros_like(T)

        if is_time_varying:
            time_seconds = _time_axis_seconds_from_ds(ds.rename({time_var: "time"}))

            def ts(a):
                return make_time_series(a, time_seconds, align_mode=BY_DATE)

            return cls(u_wind=ts(u), v_wind=ts(v),
                       temperature=ts(T), specific_humidity=ts(q))
        return cls(u_wind=u, v_wind=v, temperature=T, specific_humidity=q)


# ---------------------------------------------------------------------------
# What to nudge, with what timescale
# ---------------------------------------------------------------------------


@tree_math.struct
class NudgingConfig:
    """Per-variable, per-level inverse relaxation timescales (1 / s).

    All values are dimensional (per second). Zero entries mean "no nudging"
    for that variable / level, which is how the common "winds above the PBL
    only" pattern is expressed: ``inv_tau_wind`` non-zero from the free
    troposphere upwards, zero below, with ``inv_tau_temperature`` and
    ``inv_tau_humidity`` zero everywhere.

    Wind nudging applies symmetrically to ``u_wind`` and ``v_wind`` (one
    inverse-timescale profile covers both). Surface-pressure nudging is
    deliberately not supported through the physics path: the dycore
    advances surface pressure via the continuity equation, and a ps
    nudging tendency would require extending :class:`PhysicsTendency` with
    a ``normalized_surface_pressure`` field. Add it only when a concrete
    use case lands.
    """

    inv_tau_wind: jnp.ndarray         # (nlev,) applied to both u and v
    inv_tau_temperature: jnp.ndarray  # (nlev,)
    inv_tau_humidity: jnp.ndarray     # (nlev,) applied to specific humidity

    @classmethod
    def winds_only(cls, nlev: int, *, tau_seconds: float = 21600.0,
                   pbl_levels: int = 0) -> "NudgingConfig":
        """Nudge winds everywhere except the bottom ``pbl_levels`` layers.

        Args:
            nlev: Number of vertical levels.
            tau_seconds: Relaxation timescale in seconds (default 6 h).
            pbl_levels: Number of levels at the bottom of the column
                (highest sigma) where wind nudging is suppressed. Default
                0 (nudge all levels).

        """
        inv_tau = 1.0 / float(tau_seconds)
        # Convention: level 0 is TOA, level nlev-1 is the surface.
        mask = jnp.ones(nlev).at[nlev - pbl_levels:].set(0.0) if pbl_levels else jnp.ones(nlev)
        return cls(
            inv_tau_wind=inv_tau * mask,
            inv_tau_temperature=jnp.zeros(nlev),
            inv_tau_humidity=jnp.zeros(nlev),
        )

    @classmethod
    def temp_humidity(cls, nlev: int, *, tau_seconds: float = 21600.0) -> "NudgingConfig":
        """Nudge temperature and specific humidity on every level, winds free.

        This is the offline-warmup target for the NN bias correction: the
        temperature and humidity nudge recorded from a nudged-to-ERA5 run is
        the supervised target the network learns to reproduce (see
        ``jcm/physics/bias_correction``).

        Args:
            nlev: Number of vertical levels.
            tau_seconds: Relaxation timescale in seconds (default 6 h),
                shared by temperature and humidity.

        """
        inv_tau = 1.0 / float(tau_seconds)
        ones = jnp.ones(nlev)
        return cls(
            inv_tau_wind=jnp.zeros(nlev),
            inv_tau_temperature=inv_tau * ones,
            inv_tau_humidity=inv_tau * ones,
        )


# ---------------------------------------------------------------------------
# Tendency helper (split out so unit tests can call it without a Model)
# ---------------------------------------------------------------------------


def nudging_tendency(state: PhysicsState, target: NudgingTarget,
                     config: NudgingConfig) -> PhysicsTendency:
    """Newtonian relaxation tendency in gridpoint space.

    ``dX/dt = inv_tau * (X_ref - X)`` per relaxed variable. Variables with
    zero ``inv_tau`` get zero tendency, so temperature, winds, and specific
    humidity are each nudged only where their ``inv_tau`` profile is
    non-zero. Tracers are never nudged; the tendency carries zeros for them
    so the :class:`PhysicsTendency` pytree shape matches the state's tracer
    dict.

    Args:
        state: Current gridpoint state.
        target: Reference fields. Call ``target.select(date)`` *before*
            this for time-varying references.
        config: Per-variable inverse-tau profiles.

    Returns:
        A :class:`PhysicsTendency` with the relaxation tendencies. Caller
        is responsible for converting it to the dycore's native tendency
        representation if needed.

    """
    # Broadcasting-native: reshape the (nlev,) profiles against however many
    # trailing horizontal axes the state carries, so the same code runs on a
    # bare column, a column block, or the full grid.
    vshape = (-1,) + (1,) * (state.temperature.ndim - 1)
    inv_tau_wind = config.inv_tau_wind.reshape(vshape)
    inv_tau_temp = config.inv_tau_temperature.reshape(vshape)
    inv_tau_q = config.inv_tau_humidity.reshape(vshape)

    u_t = inv_tau_wind * (target.u_wind - state.u_wind)
    v_t = inv_tau_wind * (target.v_wind - state.v_wind)
    T_t = inv_tau_temp * (target.temperature - state.temperature)
    q_t = inv_tau_q * (target.specific_humidity - state.specific_humidity)
    tracer_zeros = {name: jnp.zeros_like(t) for name, t in state.tracers.items()}

    return PhysicsTendency(
        u_wind=u_t, v_wind=v_t, temperature=T_t,
        specific_humidity=q_t, tracers=tracer_zeros,
    )


# ---------------------------------------------------------------------------
# Composable PhysicsTerm
# ---------------------------------------------------------------------------


class NudgingTerm(PhysicsTerm):
    """Composable Newtonian-relaxation physics term.

    Holds only the :class:`NudgingConfig` (timescales). The reference
    target rides on :class:`ForcingData` and the Model has already
    sliced it for the current step by the time this term is invoked, so
    :class:`NudgingTerm` never sees the date.

    Drop it into any ``ComposablePhysics`` term list and attach the
    target to forcing::

        physics = speedy_physics() + NudgingTerm(config)
        forcing = forcing.copy(nudging_target=target)
        model.run(forcing=forcing)

    A ``NudgingTerm`` whose ``forcing.nudging_target`` is ``None`` emits a
    zero tendency — that's the right behaviour when the user adds the
    term but hasn't (yet) wired a target into forcing.
    """

    name: ClassVar[str] = "nudging"
    category: ClassVar[str] = "nudging"

    # ``config`` is a tree_math struct of JAX arrays — annotate with
    # ``nnx.data`` so flax's pytree machinery traverses it.
    config: NudgingConfig = nnx.data(None)

    def __init__(self, config: NudgingConfig):
        """Initialise the term with the relaxation timescales."""
        self.config = config

    def __call__(self, state: PhysicsState, diagnostics: dict,
                 forcing: ForcingData, terrain: TerrainData):
        """Compute the per-step relaxation tendency.

        Reads ``forcing.nudging_target`` (already sliced by the Model via
        ``forcing.select(date, calendar)``). If no target is wired,
        emits zero — keeping the term inert until forcing is set up.
        """
        target = getattr(forcing, "nudging_target", None)
        if target is None:
            zero = jnp.zeros_like(state.temperature)
            tend = PhysicsTendency(
                u_wind=zero, v_wind=zero, temperature=zero,
                specific_humidity=zero,
                tracers={name: jnp.zeros_like(t) for name, t in state.tracers.items()},
            )
            return tend, diagnostics
        return nudging_tendency(state, target, self.config), diagnostics


# ---------------------------------------------------------------------------
# Convenience helper for the common "free-running physics + nudging" case
# ---------------------------------------------------------------------------


def with_nudging(physics, config: NudgingConfig):
    """Return ``physics`` extended with a :class:`NudgingTerm`.

    Equivalent to ``physics + NudgingTerm(config)`` for any
    :class:`ComposablePhysics`. Discoverable as a paired helper with the
    forcing-side ``forcing.copy(nudging_target=target)`` — the canonical
    way to wire nudging is "add the term to physics; attach the target
    to forcing".
    """
    if not isinstance(physics, ComposablePhysics):
        raise TypeError(
            f"with_nudging expects a ComposablePhysics, got {type(physics).__name__}"
        )
    return physics + NudgingTerm(config)
