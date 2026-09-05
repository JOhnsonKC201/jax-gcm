"""One designed table: what each bias-correction term IS, and how it SCORES.

Reads only the cached eval_out/eval_fields_*.nc (no model run, no GPU) and
recomputes every number from the fields so nothing can drift from a hand-typed
value. Renders a matplotlib scorecard: config columns on the left, the five
area-weighted RMS metrics as a diverging heatmap keyed to plain SPEEDY (green =
beats plain, red = worse), and an annual mean-bias column. The value is printed
in every cell, so colour is redundant (colour-blind safe).

    CUDA_VISIBLE_DEVICES="" python results_table.py

Set M4_ROOT to the folder holding eval_out/ and figures/ to run this against a
mirrored copy of the results (the laptop backup) instead of the server repo; the
script only reads NetCDF, so it needs no JAX, no GPU and no model run.
"""
import os

import numpy as np
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

# M4_ROOT points at the results mirror when one is in use; otherwise fall back
# to this script's own directory, which is the repo root for these drivers.
REPO = (os.environ.get("M4_ROOT") or os.environ.get("JCM_REPO")
        or os.path.dirname(os.path.abspath(__file__)))
IN_DIR = os.path.join(REPO, "eval_out")
FIG_OUT = os.path.join(REPO, "figures")
os.makedirs(FIG_OUT, exist_ok=True)

# ---- palette (diverging polarity: cool-green better, warm-red worse) --------
INK = "#1f2430"
MUTED = "#6b7280"
GRID = "#d7dbe0"
GREEN = np.array([27, 122, 77]) / 255.0     # beats plain
RED = np.array([192, 57, 43]) / 255.0       # worse than plain
NEUTRAL = np.array([242, 243, 245]) / 255.0  # plain's own reference cells
BEST_EDGE = "#1b4f8a"
MAXSAT = 0.42                                # cap on fill saturation

# ---- rows: (tag, label, training, lambda, surface taper, network inputs) ----
# Ordered as the story runs: baseline, raw correction, the two masks/losses that
# fixed it, the two extra-input experiments (land mask, season), and finally the
# one that changed the DATA rather than the model or the objective.
ROWS = [
    ("plain",       "plain SPEEDY",       "—",             "—", "—",     "—"),
    ("base",        "+ correction (raw)", "offline + rollout",  "—", "no",         "T, q"),
    ("vtaper",      "+ surface taper",    "offline + rollout",  "—", "0.7–1.0", "T, q"),
    ("clim_vt",     "+ climatology loss", "rollout + clim",     "1.0",    "0.7–1.0", "T, q"),
    ("lam05_vt",    "λ = 0.5 variant", "rollout + clim",   "0.5",    "0.7–1.0", "T, q"),
    ("lw_vt",       "+ height-weighted loss", "rollout + clim", "1.0", "0.7–1.0", "T, q"),
    ("climfm_vt",   "+ land mask",        "rollout + clim",     "1.0",    "0.7–1.0", "T, q, fmask"),
    ("climsun_vt",  "+ season (insolation)", "rollout + clim",  "1.0",    "0.7–1.0", "T, q, insol"),
    ("sunlam05_vt", "+ season, λ = 0.5", "rollout + clim", "0.5",    "0.7–1.0", "T, q, insol"),
    ("20yr_clim_vt", "+ 20 years of data", "rollout + clim", "1.0",  "0.7–1.0", "T, q"),
]
BEST = "clim_vt"

# ---- metrics: (term field, era5 ref field, header) --------------------------
METRICS = [
    ("t_surf_annual", "era5_t2m_annual", "surface\nannual"),
    ("t_surf_djf",    "era5_t2m_djf",    "surface\nDJF"),
    ("t_surf_jja",    "era5_t2m_jja",    "surface\nJJA"),
    ("t_mid_annual",  "era5_t500",       "500 hPa"),
    ("q_surf_annual", "era5_q925",       "humidity"),
]


def _w(bias):
    return np.broadcast_to(np.cos(np.deg2rad(np.asarray(bias.lat))), np.asarray(bias).shape)


def wrms(bias):
    b, w = np.asarray(bias), _w(bias)
    return float(np.sqrt((w * b * b).sum() / w.sum()))


def wmean(bias):
    b, w = np.asarray(bias), _w(bias)
    return float((w * b).sum() / w.sum())


refs = xr.open_dataset(os.path.join(IN_DIR, "eval_fields_era5.nc"))

# Load each row's fields; drop rows whose eval file is missing (same guard as
# board_figure.py) so a partial run still renders.
rows, rms, mbias = [], {}, {}
for tag, *cfg in ROWS:
    path = os.path.join(IN_DIR, f"eval_fields_{tag}.nc")
    if not os.path.exists(path):
        print(f"[results_table] skipping '{tag}' (no {os.path.basename(path)})")
        continue
    ds = xr.open_dataset(path)
    rms[tag] = [wrms(ds[f] - refs[r]) for f, r, _ in METRICS]
    mbias[tag] = wmean(ds["t_surf_annual"] - refs["era5_t2m_annual"])
    rows.append((tag, *cfg))

# Verification dump to stdout.
print(f"\n{'term':>18} | " + " ".join(f"{h.replace(chr(10),' '):>13}" for _, _, h in METRICS)
      + " | ann mean bias")
for tag, *_ in rows:
    print(f"{tag:>18} | " + " ".join(f"{v:>13.2f}" for v in rms[tag])
          + f" |   {mbias[tag]:+.2f}")

plain_rms = rms["plain"]
plain_mb = mbias["plain"]


def rms_fill(tag, j):
    if tag == "plain":
        return NEUTRAL
    delta = (rms[tag][j] - plain_rms[j]) / plain_rms[j]     # <0 better, >0 worse
    inten = min(abs(delta) / 0.6, 1.0) * MAXSAT
    base = GREEN if delta < 0 else RED
    return 1.0 - inten * (1.0 - base)                       # blend white->hue


def mb_fill(tag):
    if tag == "plain":
        return NEUTRAL
    improve = (abs(plain_mb) - abs(mbias[tag])) / abs(plain_mb)  # >0 closer to zero
    inten = min(abs(improve) / 0.6, 1.0) * MAXSAT
    base = GREEN if improve > 0 else RED
    return 1.0 - inten * (1.0 - base)


# ---- geometry (axes coords) -------------------------------------------------
# columns: label, 4 config, gap, 5 metric, gap, mean-bias
COLW = [0.200, 0.130, 0.050, 0.085, 0.090, 0.018,
        0.070, 0.070, 0.070, 0.070, 0.070, 0.018, 0.090]
xs = np.concatenate([[0.0], np.cumsum(COLW)])
TOTAL = float(xs[-1])                    # columns sum past 1.0; use this, not 1.0
CFG_HDR = ["", "training", "λ", "surface\ntaper", "network inputs"]
GAP1, M0 = 5, 6                       # spacer index, first metric col index
GAP2, MB = 11, 12                     # spacer, mean-bias col index

n = len(rows)
HEAD_H = 0.16
row_h = (0.86 - HEAD_H) / n
top = 0.86

fig, ax = plt.subplots(figsize=(13.2, 0.72 * n + 2.6), dpi=200)
ax.set_xlim(-0.004, TOTAL + 0.010)       # keep the right-most mean-bias column inside
ax.set_ylim(0, 1)
ax.axis("off")


def cx(i):
    return xs[i] + COLW[i] / 2.0


# The RMS group header floats well above the five two-line metric sub-headers
# so it does not crowd them; the mean-bias column header sits inline with the
# sub-header row (it has no group header above it).
ax.text((xs[M0] + xs[M0 + 5]) / 2.0, top + 0.092, "error vs ERA5  —  area-weighted RMS  (K; humidity g/kg)",
        ha="center", va="bottom", fontsize=10.5, color=INK, fontweight="bold")
ax.text(cx(MB), top + 0.008, "annual\nmean bias (K)", ha="center", va="bottom",
        fontsize=9, color=INK, fontweight="bold")

# header row
for i, h in enumerate(CFG_HDR):
    ax.text(xs[i] + 0.008 if i == 0 else cx(i), top + 0.008, h,
            ha="left" if i == 0 else "center", va="bottom",
            fontsize=9.5, color=MUTED, fontweight="bold")
for k, (_, _, h) in enumerate(METRICS):
    ax.text(cx(M0 + k), top + 0.008, h, ha="center", va="bottom",
            fontsize=9.5, color=MUTED, fontweight="bold")
ax.plot([0, TOTAL], [top, top], color=INK, lw=1.4)

# data rows
for r, (tag, label, train, lam, taper, inp) in enumerate(rows):
    y = top - (r + 1) * row_h
    is_best = tag == BEST
    # config cells
    cfg_vals = [label, train, lam, taper, inp]
    for i, val in enumerate(cfg_vals):
        if i == 0:
            txt = ("★ " + val) if is_best else val
            ax.text(xs[0] + 0.008, y + row_h / 2, txt, ha="left", va="center",
                    fontsize=10.5, color=INK, fontweight="bold" if is_best else "normal")
        else:
            ax.text(cx(i), y + row_h / 2, val, ha="center", va="center",
                    fontsize=9.5, color=MUTED)
    # metric cells (heatmap)
    for k in range(5):
        i = M0 + k
        ax.add_patch(Rectangle((xs[i], y), COLW[i], row_h,
                               facecolor=rms_fill(tag, k), edgecolor="white", lw=1.2))
        ax.text(cx(i), y + row_h / 2, f"{rms[tag][k]:.2f}", ha="center", va="center",
                fontsize=10.5, color=INK, family="monospace",
                fontweight="bold" if is_best else "normal")
    # mean-bias cell
    ax.add_patch(Rectangle((xs[MB], y), COLW[MB], row_h,
                           facecolor=mb_fill(tag), edgecolor="white", lw=1.2))
    ax.text(cx(MB), y + row_h / 2, f"{mbias[tag]:+.2f}", ha="center", va="center",
            fontsize=10.5, color=INK, family="monospace",
            fontweight="bold" if is_best else "normal")
    # thin separators
    ax.plot([0, TOTAL], [y, y], color=GRID, lw=0.6)
    # highlight the best row
    if is_best:
        ax.add_patch(FancyBboxPatch((0.002, y + 0.004), TOTAL - 0.004, row_h - 0.008,
                     boxstyle="round,pad=0,rounding_size=0.006",
                     fill=False, edgecolor=BEST_EDGE, lw=2.0))

# vertical rule separating config block from metrics
ax.plot([xs[GAP1] + COLW[GAP1] / 2] * 2, [0.86 - n * row_h, top + 0.048],
        color=GRID, lw=0.8)

# ---- title, legend, caption -------------------------------------------------
fig.suptitle("SPEEDY bias correction: what each term is, and how it scores",
             x=0.5, y=0.985, ha="center", fontsize=15, fontweight="bold", color=INK)

leg_y = 0.86 - n * row_h - 0.055
for dx, col, lab in [(0.0, GREEN, "beats plain SPEEDY"),
                     (0.235, RED, "worse than plain"),
                     (0.44, None, "★  best all-round (clim_vt)")]:
    if col is not None:
        ax.add_patch(Rectangle((dx, leg_y), 0.022, 0.022,
                     facecolor=1 - MAXSAT * (1 - col), edgecolor=GRID, lw=0.6,
                     transform=ax.transAxes))
        ax.text(dx + 0.03, leg_y + 0.011, lab, ha="left", va="center",
                fontsize=9, color=MUTED, transform=ax.transAxes)
    else:
        ax.text(dx, leg_y + 0.011, lab, ha="left", va="center",
                fontsize=9, color=INK, transform=ax.transAxes)

cap = (
    "Cos-latitude area-weighted RMS vs ERA5 2001; lower is better. RMS = typical error size; "
    "mean bias = systematic offset. For the best term both fall together (annual mean bias "
    f"{plain_mb:+.2f} → {mbias.get('clim_vt', float('nan')):+.2f} K), so the reduction is real "
    "— not the poles over-warming to cancel a cold bias elsewhere. Surface accuracy and 500 hPa "
    "accuracy trade against each other along one frontier, and every lever tried lands on it: "
    "extra inputs (land mask, season), weighting the loss toward mid-levels, and training on "
    "twenty-one years instead of one all buy surface and pay aloft, by six unrelated mechanisms. "
    "clim_vt sits at the knee, so it stays the best all-round. The 20-year term is the only one "
    "also scored on years it never saw (2016-2022), where it keeps the same 3-of-5 pattern. "
    "Winter (DJF) is the one metric no term beats. (An undertrained 12-start variant is omitted.)"
)
fig.text(0.5, 0.028, cap, ha="center", va="bottom", fontsize=8.4, color=MUTED, wrap=True)

fig.subplots_adjust(left=0.012, right=0.988, top=0.93, bottom=0.11)
out = os.path.join(FIG_OUT, "results_table.png")
# pad_inches keeps the right-most mean-bias values and the highlight box from
# being clipped by the tight bounding box.
fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.18, facecolor="white")
print("\nwrote", out)
