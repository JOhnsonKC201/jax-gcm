r"""Render plain-vs-corrected bias maps from eval_out NetCDFs (publication figures).

Reads eval_fields_{plain,clim_vt,era5}.nc from eval_out/ and writes M4_fig*.png
into figures/. Atlantic-centered PlateCarree, coastlines, CenteredNorm bias
palettes. Each figure is one row: one bias panel per config on a shared colour
scale, so plain SPEEDY and the corrected run sit side by side. Any CONFIGS tag
whose eval_fields_<tag>.nc is missing is skipped with a warning, so this runs
even if only some configs have been evaluated.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from matplotlib.colors import CenteredNorm

REPO = os.path.expanduser("~/reu_JKC/jax-gcm")
IN_DIR = os.path.join(REPO, "eval_out")
FIG_OUT = os.path.join(REPO, "figures")
os.makedirs(FIG_OUT, exist_ok=True)
PROJ = ccrs.PlateCarree()
DATA_CRS = ccrs.PlateCarree()
DPI = 200

ALL_CONFIGS = [
    ("plain", "plain SPEEDY"),
    ("clim_vt", "+ correction (best term)"),
]

# Keep only configs whose eval file exists (so a partial run still plots).
CONFIGS = []
for tag, label in ALL_CONFIGS:
    if os.path.exists(os.path.join(IN_DIR, f"eval_fields_{tag}.nc")):
        CONFIGS.append((tag, label))
    else:
        print(f"[m4_figures] skipping '{tag}' (no eval_fields_{tag}.nc)")

fields = {tag: xr.open_dataset(os.path.join(IN_DIR, f"eval_fields_{tag}.nc"))
          for tag, _ in CONFIGS}
refs = xr.open_dataset(os.path.join(IN_DIR, "eval_fields_era5.nc"))


def stats(bias):
    return float(bias.mean()), float(np.sqrt((bias ** 2).mean()))


def panel(ax, field, title, cmap, label, *, norm=None, vmin=None, vmax=None,
          col=0):
    # shift lon 0-360 -> -180..180 for an Atlantic-centered map; sortby keeps
    # the axis monotonic so pcolormesh has no wrap seam.
    field = field.assign_coords(lon=(((field.lon + 180) % 360) - 180)).sortby("lon")
    cmap_kw = dict(norm=norm) if norm is not None else dict(vmin=vmin, vmax=vmax)
    field.plot.pcolormesh(ax=ax, x="lon", y="lat", cmap=cmap,
                          transform=DATA_CRS, cbar_kwargs={"label": label},
                          **cmap_kw)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, color="black")
    ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.4, alpha=0.4)
    ax.set_global()
    ax.gridlines(draw_labels=False, linewidth=0.3, color="gray",
                 alpha=0.4, linestyle=":")
    ax.set_xticks([-120, -60, 0, 60, 120], crs=DATA_CRS)
    ax.set_yticks([-60, -30, 0, 30, 60], crs=DATA_CRS)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    if col > 0:
        ax.tick_params(labelleft=False)
    ax.set_title(title, fontweight="bold", fontsize=11)


def comparison_figure(var, ref, halfrange, cmap, unit, suptitle, outname):
    """One row: one bias panel per config, shared color scale, vs ERA5."""
    n = len(CONFIGS)
    fig, axes = plt.subplots(1, n, figsize=(7.5 * n, 4.2),
                             subplot_kw={"projection": PROJ}, squeeze=False)
    for i, (tag, label) in enumerate(CONFIGS):
        ax = axes[0, i]
        bias = fields[tag][var] - refs[ref]
        gm, rm = stats(bias)
        panel(ax, bias, "%s\nmean %+.2f, RMS %.2f %s" % (label, gm, rm, unit),
              cmap, unit, norm=CenteredNorm(halfrange=halfrange), col=i)
    fig.suptitle(suptitle, fontweight="bold", fontsize=14, y=1.02)
    fig.tight_layout()
    path = os.path.join(FIG_OUT, outname)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path, flush=True)


# fig 0: orientation, absolute fields (model vs reference)
fig, axes = plt.subplots(1, 2, figsize=(15, 4.2),
                         subplot_kw={"projection": PROJ})
panel(axes[0], fields["plain"]["t_surf_annual"] - 273.15,
      "SPEEDY near-surface T (1-yr mean)", "RdYlBu_r", "deg C",
      vmin=-40, vmax=40, col=0)
panel(axes[1], refs["era5_t2m_annual"] - 273.15,
      "ERA5 2-m T (2001)", "RdYlBu_r", "deg C", vmin=-40, vmax=40, col=1)
fig.suptitle("Context: model vs reference", fontweight="bold", fontsize=14,
             y=1.03)
fig.tight_layout()
fig.savefig(os.path.join(FIG_OUT, "M4_fig0_context.png"), dpi=DPI,
            bbox_inches="tight")
plt.close(fig)
print("wrote M4_fig0_context.png", flush=True)

comparison_figure("t_surf_annual", "era5_t2m_annual", 12.0, "RdBu_r", "K",
                  "Near-surface temperature bias vs ERA5 2001, annual",
                  "M4_fig1_annual_T_bias.png")
comparison_figure("t_surf_djf", "era5_t2m_djf", 12.0, "RdBu_r", "K",
                  "Near-surface temperature bias vs ERA5 2001, DJF (Dec-Feb)",
                  "M4_fig2_DJF_T_bias.png")
comparison_figure("t_surf_jja", "era5_t2m_jja", 12.0, "RdBu_r", "K",
                  "Near-surface temperature bias vs ERA5 2001, JJA (Jun-Aug)",
                  "M4_fig3_JJA_T_bias.png")
comparison_figure("t_mid_annual", "era5_t500", 8.0, "RdBu_r", "K",
                  "Mid-tropospheric (~500 hPa) temperature bias vs ERA5 2001",
                  "M4_fig4_midtrop_T_bias.png")
comparison_figure("q_surf_annual", "era5_q925", 5.0, "BrBG", "g/kg",
                  "Near-surface specific-humidity bias vs ERA5 2001",
                  "M4_fig5_surface_q_bias.png")

print("M4 FIGURES DONE", flush=True)
