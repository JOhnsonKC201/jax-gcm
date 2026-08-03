"""The two figures the result actually needs: where the correction helps, and where it hurts.

m4_figures.py plots each config's bias side by side, which shows the fields but
leaves the reader to difference two maps by eye. The panel that carries the
argument is the third one here: |corrected error| - |plain error|, so blue is
"the correction improved this cell" and red is "it made it worse". That single
map is the land-vs-ocean finding, visible without reading a table.

Reads only the cached eval_out NetCDFs, so no model run and no GPU. Cartopy is
optional; without it the maps still draw, just without coastlines.

    CUDA_VISIBLE_DEVICES="" python board_figure.py [tag]        # default clim_vt
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import CenteredNorm

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAVE_CARTOPY = True
except ImportError:                       # coastlines are nice, not required
    HAVE_CARTOPY = False
    print("[fig] cartopy not installed, drawing without coastlines", flush=True)

TAG = sys.argv[1] if len(sys.argv) > 1 else "clim_vt"
REPO = os.path.expanduser("~/reu_JKC/jax-gcm")
IN_DIR = os.path.join(REPO, "eval_out")
FIG_OUT = os.path.join(REPO, "figures")
os.makedirs(FIG_OUT, exist_ok=True)
DPI = 200

refs = xr.open_dataset(os.path.join(IN_DIR, "eval_fields_era5.nc"))
plain = xr.open_dataset(os.path.join(IN_DIR, "eval_fields_plain.nc"))
term = xr.open_dataset(os.path.join(IN_DIR, f"eval_fields_{TAG}.nc"))


def atlantic(field):
    """Shift lon to -180..180 so the map is centred on the prime meridian."""
    return field.assign_coords(lon=(((field.lon + 180) % 360) - 180)).sortby("lon")


def wrms(bias):
    """Cos-lat area-weighted RMS, the same statistic m4_eval.py reports."""
    b = np.asarray(bias)
    w = np.broadcast_to(np.cos(np.deg2rad(np.asarray(bias.lat))), b.shape)
    return float(np.sqrt((w * b * b).sum() / w.sum()))


def panel(ax, field, title, cmap, unit, halfrange):
    atlantic(field).plot.pcolormesh(
        ax=ax, x="lon", y="lat", cmap=cmap,
        norm=CenteredNorm(halfrange=halfrange),
        cbar_kwargs={"label": unit, "shrink": 0.8},
        **({"transform": ccrs.PlateCarree()} if HAVE_CARTOPY else {}))
    if HAVE_CARTOPY:
        ax.add_feature(cfeature.COASTLINE, linewidth=0.7, color="black")
        ax.set_global()
    ax.set_title(title, fontweight="bold", fontsize=11)
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")


def triptych(var, ref, unit, halfrange, season, outname):
    """plain bias | corrected bias | who won, on a shared scale."""
    bias_p = plain[var] - refs[ref]
    bias_t = term[var] - refs[ref]
    # Positive = the corrected run sits further from ERA5 than plain does.
    better = np.abs(bias_t) - np.abs(bias_p)

    kw = {"subplot_kw": {"projection": ccrs.PlateCarree()}} if HAVE_CARTOPY else {}
    fig, axes = plt.subplots(1, 3, figsize=(19, 4.4), **kw)

    panel(axes[0], bias_p, f"plain SPEEDY\nweighted RMS {wrms(bias_p):.2f} {unit}",
          "RdBu_r", unit, halfrange)
    panel(axes[1], bias_t, f"+ correction ({TAG})\nweighted RMS {wrms(bias_t):.2f} {unit}",
          "RdBu_r", unit, halfrange)
    panel(axes[2], better,
          "did the correction help?\nblue = better, red = worse",
          "RdBu_r", unit, halfrange * 0.6)

    fig.suptitle(f"{season} bias vs ERA5 2001", fontweight="bold", fontsize=14, y=1.03)
    fig.tight_layout()
    path = os.path.join(FIG_OUT, outname)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path, flush=True)


# The problem: winter surface T, where the third panel should light up red over
# northern land and blue over ocean.
triptych("t_surf_djf", "era5_t2m_djf", "K", 12.0,
         "Winter (DJF) near-surface temperature", f"BOARD_djf_{TAG}.png")

# The win: mid-troposphere, where the correction should be broadly blue.
triptych("t_mid_annual", "era5_t500", "K", 8.0,
         "Mid-troposphere (500 hPa) temperature, annual", f"BOARD_500hPa_{TAG}.png")

print("BOARD FIGURES DONE", flush=True)
