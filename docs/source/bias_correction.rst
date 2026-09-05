.. _bias_correction:

Neural Bias Correction
======================

Overview
--------

Intermediate-complexity models such as SPEEDY buy their speed by simplifying
the physics, and the price is a systematic error that repeats from year to
year. This module learns that error and removes it from inside the running
model, rather than post-processing the output.

The correction is a small multilayer perceptron applied independently to every
atmospheric column, with weights shared across the whole grid. It is trained
**through** the model: rollouts are differentiated end to end, so the loss sees
the downstream consequences of a correction rather than only its instantaneous
value. Once trained, the network reads the model's own state and needs no
reanalysis at run time.

.. note::

   This distinguishes the approach from nudging. Nudging requires the target
   field at every step and therefore only works over periods that have already
   been observed. The correction here uses ERA5 as a training signal only.

Architecture
------------

Each column supplies ``4 * nlev`` values, the profiles of temperature, specific
humidity and both wind components, in the order given by
:data:`~jcm.physics.bias_correction.nn_bias_correction.FIELD_ORDER`. At the
default T31L8 configuration that is 32 inputs per column and 4,608 columns.

Optional per-column *context features* are appended to the standardised
profiles. These carry information a single column cannot infer from its own
state, such as whether it sits over land or how much sunlight it is receiving.
The shipped term uses one, ``insol``.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Component
     - Description
   * - Input
     - ``4 * nlev`` standardised profile values plus ``n_context`` features
   * - Hidden layers
     - Three layers of 256 units, ``tanh`` activation
   * - Output
     - ``4 * nlev`` values, scaled by ``out_scale`` into per-second tendencies
   * - Applied to
     - Temperature and specific humidity; wind outputs are computed and discarded
   * - Parameters
     - 148,512 for the shipped term, shared by every column

Inputs are standardised per level and per field against climatological
statistics, because temperature and specific humidity differ by several orders
of magnitude and an unstandardised network cannot learn from both. Context
features bypass this step, since
:func:`~jcm.physics.bias_correction.nn_bias_correction.build_context`
normalises them to order one as it builds them.

Training
--------

Four stages, each addressing a specific failure of the one before it.

**Stage 1, offline.** Run the model nudged toward ERA5 and record the nudging
tendency, which estimates the model's instantaneous error. Fit the network to
predict it. This converges quickly but optimises a proxy: a network that scores
well here can still degrade the free-running climate, because offline its
mistakes have no downstream consequences.

**Stage 2, online rollout.** Start from a balanced near-ERA5 state, integrate
forward with the correction active, and compare the final state against ERA5 at
that lead time. The error is backpropagated through every timestep into the
weights. Rollout length grows across a curriculum of 12, 24, 48 and 96 steps,
which at a 30-minute timestep is 6 h, 12 h, 24 h and 48 h. The curriculum stops
there because gradients through a chaotic system grow without bound as the
window lengthens.

**Stage 3, climatology.** Short rollouts reward short-horizon accuracy, which
is not the same objective as a faithful long-run climate. This stage fine-tunes
against long-period means.

**Stage 4, surface taper.** Applied after training rather than learned. The
raw correction improves the mid-troposphere while degrading the near-surface
temperature, so it is faded smoothly to zero in the lowest model levels by
:func:`~jcm.physics.bias_correction.nn_bias_correction.surface_taper_factor`.

Evaluation protocol
-------------------

Results are area-weighted RMS errors of the time-mean bias against ERA5, taken
from free-running integrations with no nudging and no reanalysis input. The
first 90 days of every run are discarded as spin-up.
:mod:`~jcm.physics.bias_correction.eval_protocol` pins the canonical
configuration so published numbers remain reproducible.

The shipped term was trained on 1995-2015 and is evaluated here on 2016-2022,
seven years absent from training. Each configuration is compared against plain
SPEEDY **over the same period**: the model's prescribed ocean is a fixed
climatology, so its own error is not constant across eras, and a single fixed
baseline would flatter or penalise a term according to which years it was
tested on.

Sampling noise and window length
--------------------------------

Every metric here is read off a finite mean of a free-running integration, so
it carries the model's own internal variability. Seven years does not average
that out. Two things follow, and both are measurable rather than matters of
opinion.

A run can be scored in consecutive blocks. Set ``M4_BLOCK_YEARS`` and give
``m4_eval.py`` a run several blocks long: it writes an extra ``_blkN`` file per
block, each holding the same trained network and a different stretch of the
same trajectory. The spread of a metric across those blocks is sampling noise
with the network held fixed, which is the smallest difference between two
terms that can mean anything at that window length. Blocks are anchored at the
spin-up drop and are a whole number of years long, so the first block of a long
run covers exactly the days the 2645-day holdout scored.

A run can also simply be longer. The free run is forced by a climatology, so
its calendar year selects which ERA5 years the reference averages and nothing
else; lengthening the run buys down the model side of the sampling noise and
leaves the observed side untouched, and the observed side is common to every
configuration so it cannot change a ranking. ``M4_CHUNK_DAYS`` integrates such
a run in segments, reducing each to per-season sums before the next, so a
21-year run does not have to be held in memory at once. Segments are threaded
through ``Model.resume``, which carries the cross-step physics state, so they
form one trajectory rather than a sequence of restarts. ``run_longeval.sh``
drives the whole thing.

Comparisons against plain SPEEDY are unaffected by any of this: those gaps are
several times larger than the spread. What the spread governs is comparisons
between corrected terms, which are much closer together.

Results
-------

Held-out evaluation, 2016-2022. Lower is better.

+----------------------------+----------------+------------------+------------+
| Metric                     | plain SPEEDY   | with correction  | reduction  |
+============================+================+==================+============+
| Near-surface T, annual     | 3.64 K         | 3.29 K           | 10 %       |
+----------------------------+----------------+------------------+------------+
| Near-surface T, DJF        | 3.60 K         | 3.32 K           | 8 %        |
+----------------------------+----------------+------------------+------------+
| Near-surface T, JJA        | 4.17 K         | 3.87 K           | 7 %        |
+----------------------------+----------------+------------------+------------+
| T at 500 hPa, annual       | 4.73 K         | 2.53 K           | 46 %       |
+----------------------------+----------------+------------------+------------+
| Specific humidity, annual  | 1.46 g/kg      | 0.79 g/kg        | 46 %       |
+----------------------------+----------------+------------------+------------+

The correction improves every metric. Gains are largest in the free
troposphere and in moisture, and smallest near the surface, where a single
column carries little information about the underlying surface type.

These are the numbers for one training run. Retraining the same recipe from a
different random seed moves them by up to 0.89 K on annual near-surface
temperature and 2.79 K at 500 hPa, and one such seed improves three of the five
metrics rather than five. The improvement over plain SPEEDY is far larger than
that spread and is not in question; a ranking of one corrected term against
another on this window is, and needs the paired-seed treatment in
``holdout_table.py`` or a longer window.

Network capacity
^^^^^^^^^^^^^^^^

December-February near-surface temperature was not improved by any
configuration until the network was enlarged. The following comparison
isolates the cause.

+------------------------+-----------+-----------------+-----------+
| Configuration          | Weights   | Training years  | DJF RMS   |
+========================+===========+=================+===========+
| plain SPEEDY           | n/a       | n/a             | 3.60 K    |
+------------------------+-----------+-----------------+-----------+
| ``clim_vt``            | 8,352     | 2001            | 3.69 K    |
+------------------------+-----------+-----------------+-----------+
| ``20yr_clim_vt``       | 8,352     | 1995-2015       | 3.89 K    |
+------------------------+-----------+-----------------+-----------+
| ``big_clim_vt``        | 148,256   | 1995-2015       | 3.55 K    |
+------------------------+-----------+-----------------+-----------+
| ``big_fmask_vt``       | 148,512   | 1995-2015       | 3.39 K    |
+------------------------+-----------+-----------------+-----------+
| ``big_insol_vt``       | 148,512   | 1995-2015       | 3.32 K    |
+------------------------+-----------+-----------------+-----------+

The 8,352-parameter network fails on this metric whether it is trained on one
year or twenty one, and additional data makes it worse, which is characteristic
of underfitting rather than of missing information. At 148k parameters the
metric improves with a seasonal input, with a static land-sea mask, or with no
context feature at all. The context features account for 256 weights, so
capacity rather than feature choice is the operative difference.

Seed sensitivity
^^^^^^^^^^^^^^^^

Two independent trainings differing only in weight initialisation.

+----------------------------+--------------+--------------+
| Metric                     | seed 0       | seed 7       |
+============================+==============+==============+
| Near-surface T, annual     | 3.29 K       | 3.23 K       |
+----------------------------+--------------+--------------+
| Near-surface T, DJF        | 3.32 K       | 3.38 K       |
+----------------------------+--------------+--------------+
| Near-surface T, JJA        | 3.87 K       | 3.85 K       |
+----------------------------+--------------+--------------+
| T at 500 hPa, annual       | 2.53 K       | 3.70 K       |
+----------------------------+--------------+--------------+
| Specific humidity, annual  | 0.79 g/kg    | 1.00 g/kg    |
+----------------------------+--------------+--------------+

The number of metrics improved is reproducible; the magnitude at 500 hPa is
not, varying by roughly 1 K between seeds. Quote the score with confidence and
the mid-tropospheric reduction with the appropriate caveat.

Shipped terms
-------------

Trained weights live in ``jcm/data/bias_correction/``, catalogued file by file
in ``TERMS_README.md``. ``online_term_t31_big_insol_vt.npz`` is the reference
term; the others named above are included so the capacity comparison can be
reproduced without retraining.

.. code-block:: python

   from jcm.model import Model
   from jcm.physics.bias_correction import load_bias_correction
   from jcm.physics.speedy.speedy_coords import get_speedy_coords
   from jcm.physics.speedy.speedy_terms import speedy_physics

   coords = get_speedy_coords(layers=8, spectral_truncation=31)
   term = load_bias_correction(
       "jcm/data/bias_correction/online_term_t31_big_insol_vt.npz")
   model = Model(coords=coords, terrain=terrain,
                 physics=speedy_physics() + term)

The term is an ordinary :class:`~jcm.physics.physics_term.PhysicsTerm` with
empty ``requires`` and ``provides``, so it composes anywhere in the stack.
Append it last.

Reproducing these results
-------------------------

The full chain, from an empty cache to a scored term. Every stage needs a GPU
except the taper. ``JCM_REPO`` overrides the repo root when a driver is run
from outside the checkout.

.. code-block:: bash

   # 0. per-year ERA5 and nudged-state cache. Lives outside the repo,
   #    roughly 1.1 GB per year, and is resumable.
   python build_era5_cache.py --years 1995-2015
   python build_era5_cache.py --years 2016-2022

   # 1. offline warm start
   python train_offline_multiyear.py --years 1995-2015 --val-years 2016-2022 \
       --hidden 256,256,256 \
       --out jcm/data/bias_correction/offline_term_t31_big.npz

   # 2. rollout curriculum
   python train_online_multiyear.py \
       jcm/data/bias_correction/offline_term_t31_big.npz \
       jcm/data/bias_correction/online_term_t31_big.npz \
       --years 1995-2015 --start-pool 21 --updates 500,500,500,250

   # 3. climatology fine-tune, adding the insolation input
   python finetune_climatology.py \
       jcm/data/bias_correction/online_term_t31_big.npz \
       jcm/data/bias_correction/online_term_t31_big_insol.npz \
       --years 1995-2015 --start-pool 21 --n-steps 1440 --rollout-steps 48 \
       --lam 1.0 --updates 210 --lr 2.5e-5 --pole-floor 0.3 --context insol

   # 4. surface taper (no GPU)
   CUDA_VISIBLE_DEVICES="" python add_surface_taper.py \
       jcm/data/bias_correction/online_term_t31_big_insol.npz \
       jcm/data/bias_correction/online_term_t31_big_insol_vt.npz 0.7 1.0

   # 5. score on the held-out years
   M4_YEAR=2016 M4_DAYS=2645 M4_OUT_DIR=$PWD/eval_out_holdout \
       M4_TERM=jcm/data/bias_correction/online_term_t31_big_insol_vt.npz \
       M4_TAG=big_insol_vt python m4_eval.py

Drop ``--context insol`` in step 3 to reproduce ``big_clim_vt``, or use
``--context fmask`` for ``big_fmask_vt``. Drop ``--hidden 256,256,256`` in
step 1 to reproduce the 8,352-parameter network.

Three settings in this recipe were found by the term going non-finite in
evaluation rather than by reasoning ahead: the rollout stage needs roughly 1750
updates, the climatology window must be 30 days rather than 90, and rollout
starts must be spread across the seasonal cycle as well as across years.
``TERMS_README.md`` records what each of those failures looked like.

Limitations
-----------

- **Climate, not weather.** Every quantity reported is a multi-year mean. The
  correction is not evaluated at synoptic timescales.
- **Configuration-specific.** The shipped term is trained for SPEEDY at T31L8.
  Transfer to a finer grid of the same model was poor, and transfer to a
  different model is untested.
- **Column-local.** Each column is corrected without reference to its
  neighbours, so error driven by horizontal structure is out of reach by
  construction. This is a plausible contributor to the modest near-surface
  gains.
- **Not attributable.** The correction reduces the aggregate error but does
  not identify which parameterisation is deficient.

Module reference
----------------

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Module
     - Purpose
   * - :mod:`~jcm.physics.bias_correction.nn_bias_correction`
     - The ``PhysicsTerm``, the network, and context features
   * - :mod:`~jcm.physics.bias_correction.offline_training`
     - Stage 1: supervised fit to recorded nudging tendencies
   * - :mod:`~jcm.physics.bias_correction.online_training`
     - Stage 2: rollout loss and curriculum driver
   * - :mod:`~jcm.physics.bias_correction.era5_data`
     - ERA5 on the model grid, leap-safe across multi-year spans
   * - :mod:`~jcm.physics.bias_correction.era5_cache`
     - Per-year on-disk cache for multi-year training
   * - :mod:`~jcm.physics.bias_correction.multiyear`
     - Sampling start states across seasons and years
   * - :mod:`~jcm.physics.bias_correction.eval_protocol`
     - The pinned evaluation configuration
   * - :mod:`~jcm.physics.bias_correction.optim`
     - Shared Adam with gradient clipping

Repository map
--------------

Everything importable lives in ``jcm/physics/bias_correction/`` and is listed
above. The scripts below sit at the repo root because they are experiment
drivers rather than library code: they chdir to the repo root, assume a GPU,
and are run once per experiment rather than imported.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Script
     - Role
   * - ``build_era5_cache.py``
     - Stage 0. Builds the per-year ERA5 and nudged-state cache.
   * - ``train_offline_multiyear.py``
     - Stage 1. Supervised warm start across the cached years.
   * - ``train_online_multiyear.py``
     - Stage 2. Rollout curriculum across seasons and years.
   * - ``finetune_climatology.py``
     - Stage 3. Long-horizon climatology or combined fine-tune. Also where a
       context feature is added and the first layer widened.
   * - ``add_surface_taper.py``
     - Stage 4. Applies the post-hoc near-surface taper that makes a term
       ``_vt``.
   * - ``m4_eval.py``
     - Runs a free simulation and writes the mean fields used for scoring.
   * - ``results_table.py``
     - Renders the scorecard from those fields. Reads no model, needs no GPU.

Which artifact backs which claim: the held-out scorecard comes from
``online_term_t31_big_insol_vt.npz``; the capacity argument compares it against
``online_term_t31_clim_vt.npz`` and ``online_term_t31_20yr_clim_vt.npz`` at
8,352 parameters; the claim that the context feature is not doing the work
compares it against ``online_term_t31_big_clim_vt.npz`` and
``online_term_t31_big_fmask_vt.npz`` at the same width. All five ship, so none
of those comparisons needs retraining.
