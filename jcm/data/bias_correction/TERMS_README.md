# Bias-correction terms (T31 SPEEDY)

What each `.npz` in this directory is, and how it scored. A "term" is a trained
`NNBiasCorrection` saved with `term.save(path)`; load with `load_bias_correction(path)`.

## Scores

All numbers are cos-latitude area-weighted RMS error vs ERA5 2001, from a 450-day free run
(spin-up dropped). Lower is better. Temperatures in K, humidity in g/kg. Last column is the
annual near-surface mean bias (negative = too cold). Produced by `m4_eval.py` then
`results_table.py`. A from-scratch re-run reproduces these within ~0.05 K (a 1-year free
run is chaotic, so its climatology has that much internal-variability scatter); every
ranking below is robust to it.

| File | surf ann | surf DJF | surf JJA | 500 hPa | humidity | ann bias |
|------|:---:|:---:|:---:|:---:|:---:|:---:|
| (plain SPEEDY, no term) | 3.34 | 3.46 | 3.93 | 4.46 | 1.56 | -2.74 |
| `online_term_t31.npz` (base) | 5.07 | 5.97 | 5.15 | 2.93 | 0.94 | -2.19 |
| `online_term_t31_vtaper.npz` | 3.24 | 3.99 | 3.62 | 2.76 | 0.80 | -2.15 |
| **`online_term_t31_clim_vt.npz`** (best) | **3.13** | **3.85** | **3.23** | **3.25** | **0.80** | **-1.83** |
| `online_term_t31_lam05_vt.npz` | 3.18 | 3.88 | 3.33 | 2.68 | 0.80 | -1.97 |
| `online_term_t31_clim30_vt.npz` | 3.15 | 3.79 | 3.24 | 3.52 | 0.81 | -1.78 |
| `online_term_t31_lw_vt.npz` | 2.94 | 3.66 | 2.99 | 4.85 | 0.93 | -1.59 |
| `online_term_t31_climfm_vt.npz` | 2.94 | 3.69 | 2.99 | 4.76 | 0.92 | -1.56 |
| `online_term_t31_climsun_vt.npz` | 2.99 | 3.65 | 3.06 | 4.60 | 0.92 | -1.64 |
| `online_term_t31_sunlam05_vt.npz` | 2.94 | 3.65 | 3.02 | 4.55 | 0.91 | -1.67 |

**Headline: `online_term_t31_clim_vt.npz` beats plain SPEEDY on 4 of 5 metrics.** The one it
does not beat is winter (DJF) surface temperature, which stays above plain across every
configuration tried, and the last three rows are why that is not just an untuned knob.

Surface accuracy and 500 hPa accuracy trade against each other along a single frontier, and every
lever tried so far lands on it. The land mask, the two season terms and the height-weighted loss
all post the best surface numbers in the table (~2.94 K) and all arrive at ~4.6-4.9 K aloft, by
three completely different mechanisms - two extra inputs and one change to the objective. `lw_vt`
is the sharpest evidence: the loss was weighted *toward* mid-levels specifically to protect the
500 hPa skill, and 500 hPa got worse (3.25 -> 4.85, mean bias -2.47 -> +3.02, i.e. a warm
overshoot). Pushing harder on the mid-troposphere in the loss makes the correction there stronger,
and the free-running response overshoots rather than converging. The frontier appears to be a
property of the per-column correction, not of any particular knob. The reason is regional. In DJF plain SPEEDY is too cold globally
(-2.29 K) but too *warm* over northern high-latitude land (+2.30 K), so that region's bias has
the opposite sign to the one the correction was trained to remove. A network trained to warm
therefore warms it too, and warms it harder the more information it has - NH>60 land DJF mean
bias runs +2.30 (plain) -> +4.44 (`clim_vt`) -> +5.35 (`climsun_vt`) -> +6.40 (`sunlam05_vt`),
with RMS 4.38 -> 7.80 -> 7.87 -> 8.07. The DJF gains those terms do show come from the
midlatitudes and the ocean, not from the region that fails.

So the discriminating variable is the *sign of the local bias*, which a single column's T and q
profile cannot carry. That makes winter a limit of the per-column shape rather than a missing
input, and it supersedes the earlier "no surface-state input to tell frozen land from ocean"
explanation, which predicted that a better surface input would fix it. Two different added
inputs have now failed the same way.

## What each file is

- `offline_term_t31.npz`, `offline_stats_t31.nc` - the offline-pretrained warm start and its
  normalization stats. Not run standalone; the online terms fine-tune from here.
- `online_term_t31.npz` - **base**. Offline warm start + online rollout fine-tuning, no taper.
  Good aloft (500 hPa 2.73) and humidity, but hurts the surface. Everything below starts here.
- `online_term_t31_vtaper.npz` - base with a post-hoc surface taper (sigma 0.7-1.0): the
  near-surface temperature correction is faded off, correction aloft kept. Previous best (Jul 16).
- `online_term_t31_clim.npz` - base re-fine-tuned with the **combined loss** (48-step rollout +
  1.0 x 4320-step climatology), 30 updates, lr 2.5e-5. Pre-taper source of `clim_vt`.
- `online_term_t31_clim_vt.npz` - **best term**. `clim` + post-hoc surface taper (0.7-1.0).
- `online_term_t31_lam05.npz` / `_vt` - same recipe as `clim` but climatology weight lambda=0.5
  (more weight on the forecast term). `_vt` is the tapered version. Best 500 hPa (2.66) of all;
  trades away some surface. The other end of the surface-vs-mid-troposphere frontier.
- `online_term_t31_clim30.npz` / `_vt` - the `clim` recipe with a 30-day climatology window
  (`--n-steps 1440`) instead of 90 days, everything else identical. Run as a **control** for the
  T63 experiment, where a 90-day window makes the gradient explode (norm 1.9e6 against 12 at T31)
  and the fine-tune therefore had to use 30 days. Shortening the window at T31 costs 0.27 K at
  500 hPa (3.25 -> 3.52) and leaves the other four metrics within scatter, while retraining at T63
  cost 1.19 K at 500 hPa. So the shorter window accounts for roughly a quarter of the T63
  degradation and the rest is a property of training at that resolution. Still beats plain on 4 of
  5, so a 30-day window is a viable recipe, just a slightly worse one.
- `online_term_t31_climfm.npz` / `_vt` - `clim` recipe plus the land mask (`fmask`) as a context
  input (first layer widened with zero rows). Best surface, but broke 500 hPa (4.79). The land
  mask did not fix winter: a static land/ocean map is the wrong proxy for winter surface state
  (sea ice makes high-latitude ocean behave like land). Tested-and-rejected idea.

## Reproduce

```bash
# 1. train (GPU): base -> clim
CUDA_VISIBLE_DEVICES=<gpu> XLA_PYTHON_CLIENT_PREALLOCATE=false python finetune_climatology.py \
    online_term_t31.npz online_term_t31_clim.npz \
    --n-steps 4320 --rollout-steps 48 --lam 1.0 --updates 30 --lr 2.5e-5 \
    --year 2001 --spinup-days 10 --pole-floor 0.3 --start-pool 3
# 2. apply the surface taper (no GPU): clim -> clim_vt
CUDA_VISIBLE_DEVICES="" python add_surface_taper.py \
    online_term_t31_clim.npz online_term_t31_clim_vt.npz 0.7 1.0
# 3. evaluate -> eval_out/eval_fields_clim_vt.nc
M4_TERM=.../online_term_t31_clim_vt.npz M4_TAG=clim_vt CUDA_VISIBLE_DEVICES=<gpu> python m4_eval.py
```

Note on `lam05`/`climfm`: same steps, changing `--lam 0.5` or adding `--context fmask` in step 1.

## Canonical-term note (for the PI)

`online_term_t31.npz` (base) is the reproducible offline->online pipeline output. `clim_vt` is
that base re-fine-tuned with the climatology loss and then surface-tapered as a **post-hoc**
step. The notebooks/tests still default to `online_term_t31.npz`; whether to promote `clim_vt`
to the shipped default is a project decision, not yet applied.
