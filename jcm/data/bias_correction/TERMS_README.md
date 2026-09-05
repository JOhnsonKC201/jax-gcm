# Bias-correction terms (T31 SPEEDY)

What each `.npz` in this directory is and how to regenerate it. A "term" is a
trained `NNBiasCorrection` saved with `term.save(path)`; load one with
`load_bias_correction(path)`.

**The method, the results and the limitations are documented in
`docs/source/bias_correction.rst`. That page is the source of truth.** This file
is the artifact index and the reproduction recipe, nothing more. If the two ever
disagree, the .rst is right and this file needs fixing.

## Scores

Cos-latitude area-weighted RMS error against ERA5 over **2016-2022**, seven
years no term was trained on, from a free run with no nudging and no reanalysis
input. Lower is better. Temperatures in K, humidity in g/kg. Produced by
`m4_eval.py` writing `eval_out_holdout/`, and regenerated as a table by
`noctx_figures.py`, which prints the same rows and writes `wide_terms_table.md`.
(`results_table.py` is a different, older table: it reads `eval_out/`, which is
the in-sample 2001 reference, and its rows are the 8k experiment sweep. It does
not cover the 148k terms below.)

| Term | net | surf ann | surf DJF | surf JJA | 500 hPa | humidity | beats plain |
|---|---:|---:|---:|---:|---:|---:|:---:|
| plain SPEEDY, no term | - | 3.64 | 3.60 | 4.17 | 4.73 | 1.46 | - |
| `online_term_t31_clim_vt.npz` | 8k | 3.15 | 3.69 | 3.28 | 4.20 | 0.84 | 4 of 5 |
| `online_term_t31_20yr_clim_vt.npz` | 8k | 3.14 | 3.89 | 3.63 | 5.02 | 0.74 | 3 of 5 |
| `online_term_t31_big_clim_vt.npz` | 148k | 3.44 | 3.55 | 3.78 | **2.25** | 0.80 | 5 of 5 |
| `online_term_t31_big_fmask_vt.npz` | 148k | 3.15 | 3.39 | 3.89 | 2.67 | 0.97 | 5 of 5 |
| **`online_term_t31_big_insol_vt.npz`** | 148k | 3.29 | **3.32** | 3.87 | 2.53 | 0.79 | **5 of 5** |

`online_term_t31_big_insol_vt.npz` is the reference term. It is not best on
every row: `big_clim_vt` is better aloft (2.25 against 2.53) and `clim_vt` is
better in summer. It is chosen because it is the only term that is best where
the others fail, which is winter, and because it beats plain on all five.

As a share of plain's error, the two wide terms win in different places.
`big_clim_vt` removes **52%** aloft and **45%** of the humidity error, but only
**1%** of the winter error. `big_insol_vt` removes **46%** aloft, **46%** of the
humidity error and **8%** of the winter error. Percentages are round-half-up on
the *unrounded* RMS. Deriving them from the two-decimal values in the table
gives 47 for `big_insol_vt` aloft, which is wrong by a point and has shipped
once already.

## What the table shows

The first two rows are the same 8,352-parameter network, trained on one year and
on twenty-one. More data moved surface annual and humidity but left winter worse
than doing nothing (3.69 and 3.89 against plain's 3.60), and the 21-year term is
worse aloft than plain as well.

The last three rows are the same recipe at 148k parameters. All three beat plain
on all five metrics, with or without a context feature. That is the finding: the
winter failure was network capacity, not a missing input. It was diagnosed for
weeks as a limit of correcting each column in isolation, and that diagnosis was
wrong.

Among the three wide terms, the context feature only separates them in winter
(3.55 none, 3.39 land mask, 3.32 insolation). The extra input is 256 weights out
of 148,512, which is too small a share to be doing the work on its own.

## What each file is

- `offline_stats_t31.nc` - input normalisation statistics. Every warm start is
  rebuilt from these, so a term without them is not reproducible. Shipped for
  that reason.
- `offline_term_t31.npz` - the offline-pretrained warm start. Never run
  standalone; it is unstable by construction, and the rollout stage is what
  fixes that.
- `online_term_t31.npz` - the base term: offline warm start plus online rollout
  fine-tuning, no taper. Good aloft and on humidity, hurts the surface. This is
  what notebooks 07 and 08 produce.
- `online_term_t31_clim_vt.npz` - the base re-fine-tuned with the combined loss
  (48-step rollout plus climatology), then surface-tapered. The best small
  network on a single training year, and the previous headline.
- `online_term_t31_20yr_clim_vt.npz` - the same small network trained on
  1995-2015 from the per-year cache. Kept because it is the control that shows
  more data did not fix winter.
- `online_term_t31_big_clim_vt.npz` - 148k network, no context feature.
- `online_term_t31_big_fmask_vt.npz` - 148k network with the static land/sea
  mask as context.
- `online_term_t31_big_insol_vt.npz` - 148k network with daily-mean
  top-of-atmosphere insolation as context. **The shipped reference term.**

The `_vt` suffix means a post-hoc surface taper over sigma 0.7 to 1.0: the
near-surface temperature correction is faded to zero while the correction aloft
and the humidity correction are kept. It is applied by `add_surface_taper.py`
after training. Without it the near-surface temperature correction makes the
surface worse; with the shipped term, removing it takes winter from 3.32 to 5.33
and turns 5 of 5 into 2 of 5.

Terms from the wider experiment set (seed repeats, lambda sweeps, level-weighted
losses, the T63 transfer, the 30-day climatology-window control) are not shipped.
They exist in the project record but nothing in the repo references them.

## Reproduce

Every stage needs a GPU except the taper. `JCM_REPO` overrides the repo root if
you run these from outside the checkout.

```bash
# 0. build the per-year ERA5 and nudged-state cache. Lives OUTSIDE the repo:
#    roughly 1.1 GB per year. Resumable.
python build_era5_cache.py --years 1995-2015
python build_era5_cache.py --years 2016-2022      # the held-out span

# 1. offline warm start on the training years
python train_offline_multiyear.py --years 1995-2015 --val-years 2016-2022 \
    --hidden 256,256,256 \
    --out jcm/data/bias_correction/offline_term_t31_big.npz

# 2. rollout curriculum. The update count matters, see the note below.
python train_online_multiyear.py \
    jcm/data/bias_correction/offline_term_t31_big.npz \
    jcm/data/bias_correction/online_term_t31_big.npz \
    --years 1995-2015 --start-pool 21 --updates 500,500,500,250

# 3. climatology fine-tune, 30-day window, adding the insolation input
python finetune_climatology.py \
    jcm/data/bias_correction/online_term_t31_big.npz \
    jcm/data/bias_correction/online_term_t31_big_insol.npz \
    --years 1995-2015 --start-pool 21 --n-steps 1440 --rollout-steps 48 \
    --lam 1.0 --updates 210 --lr 2.5e-5 --pole-floor 0.3 --context insol

# 4. surface taper. No GPU.
CUDA_VISIBLE_DEVICES="" python add_surface_taper.py \
    jcm/data/bias_correction/online_term_t31_big_insol.npz \
    jcm/data/bias_correction/online_term_t31_big_insol_vt.npz 0.7 1.0

# 5. score on the held-out years
M4_YEAR=2016 M4_DAYS=2645 M4_OUT_DIR=$PWD/eval_out_holdout \
    M4_TERM=jcm/data/bias_correction/online_term_t31_big_insol_vt.npz \
    M4_TAG=big_insol_vt python m4_eval.py
```

Drop `--context insol` in step 3 for `big_clim_vt`, or use `--context fmask` for
`big_fmask_vt`. Drop `--hidden 256,256,256` in step 1 for the 8k network.

### Figures

The figure scripts read `eval_out_holdout/` and need no GPU. Each defaults to
the `big_insol_vt` story, so an unqualified run reproduces the existing set;
the environment variables below redraw the same figures for a different term.
Always redirect `M4_FIG_OUT`, or the redraw overwrites the figures a deck was
built from.

```bash
# maps, schematic, architecture and bar chart, for the profile-only term
M4_HEAD_TAG=big_clim_vt M4_FIG_OUT=<dir> python talk_figures.py

# same, for the wide F2 variant a slide may use instead of the standard one
M4_HEAD_TAG=big_clim_vt M4_FIG_OUT=<dir> python F2_where_it_helps_v2.py

# side-by-side scorecard; pick the terms and which row is boxed
M4_WIDE_TERMS=big_clim_vt,big_insol_vt M4_HILITE=big_insol_vt \
    M4_G2_HEIGHT=3.25 M4_FIG_OUT=<dir> python noctx_figures.py

# cost-vs-result chart. Both numbers are stated, not derived; see the note in
# the script about why the percentage is not computed from the two it prints.
M4_NETWORK_ERR=2.25 M4_GAIN=52 python cost_comparison_figure.py <dir>
```

`talk_figures.py` derives its input count (32 or 33), the "+ sunlight" caption
and the weight count (148,256 or 148,512) from `M4_HEAD_TAG`, so the schematic
and architecture diagrams cannot disagree with the term the maps were drawn
for.

### Three settings that were found the hard way

Each of these was found by the term going non-finite in the 450-day evaluation,
not by reasoning about it in advance.

- The rollout stage needs roughly **1750 updates**, not a count scaled to the
  start pool. An offline term is unstable by construction and this stage is what
  fixes it. 147 updates left it diverging while every training loss looked
  healthy.
- The climatology window must be **30 days, not 90**. With 21 start years a
  90-day window gave gradients of 1e5 to 1e7 and the loss rose every epoch.
  30 days gives about 4 and it descends.
- Rollout starts must be spread across the **seasonal cycle** as well as across
  years. The climatology stage can keep a fixed window; a rollout term cannot.

### Why the winter diagnosis changed

Before the wide network, the record here argued that winter was a structural
limit of correcting a column in isolation. The reasoning was that in DJF plain
SPEEDY is too cold globally but too warm over northern high-latitude land, so
that region's bias has the opposite sign to the one the correction was trained
to remove, and a single column's profile cannot carry the sign of its own local
bias. Two different added inputs, a land mask and an insolation signal, both
failed the same way at 8k parameters, which looked like confirmation.

The wide network beats plain in winter with no context feature at all, so that
explanation was wrong. What the small network lacked was capacity to represent a
correction that changes sign by region, not information about which region it
was in. The earlier argument is kept here because the evidence for it was real
and the way it failed is the useful part.
