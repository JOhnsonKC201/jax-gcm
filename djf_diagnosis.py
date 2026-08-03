"""Where does the DJF surface-T error actually live? Plain vs a trained term.

Reads only the cached eval_out/ fields, so there is no model run and no GPU.
Splits the cos-lat weighted DJF bias by latitude band, hemisphere and land vs
ocean, and reports where the term loses to plain. DJF is northern winter, so
the NH high-latitude band is the polar-night regime; if the loss concentrates
there the next lever is an input the net is missing (season / insolation),
not another taper edge.

    CUDA_VISIBLE_DEVICES="" python djf_diagnosis.py [tag]
"""
import sys
from importlib import resources

import numpy as np
import xarray as xr

from jcm.terrain import TerrainData
from jcm.physics.speedy.speedy_coords import get_speedy_coords

TAG = sys.argv[1] if len(sys.argv) > 1 else "clim_vt"

coords = get_speedy_coords()
bc = resources.files("jcm.data.bc.t30.clim")
terrain = TerrainData.from_file(bc / "terrain.nc", coords=coords)

refs = xr.open_dataset("eval_out/eval_fields_era5.nc")
plain = xr.open_dataset("eval_out/eval_fields_plain.nc")
term = xr.open_dataset(f"eval_out/eval_fields_{TAG}.nc")

truth = refs["era5_t2m_djf"]
bias_p = np.asarray(plain["t_surf_djf"] - truth)
bias_t = np.asarray(term["t_surf_djf"] - truth)

lat1d = np.asarray(refs["era5_t2m_djf"].lat)
weight = np.broadcast_to(np.cos(np.deg2rad(lat1d)), bias_p.shape)
lat = np.broadcast_to(lat1d, bias_p.shape)

fmask = np.asarray(terrain.fmask)
if fmask.shape != bias_p.shape:                 # tolerate (lat, lon) vs (lon, lat)
    fmask = fmask.T
assert fmask.shape == bias_p.shape, (fmask.shape, bias_p.shape)
land = fmask > 0.5

REGIONS = [
    ("global",            np.ones_like(land, dtype=bool)),
    ("tropics |lat|<30",  np.abs(lat) < 30),
    ("midlat 30-60",      (np.abs(lat) >= 30) & (np.abs(lat) < 60)),
    ("polar |lat|>60",    np.abs(lat) >= 60),
    ("NH winter >60",     lat >= 60),
    ("SH summer <-60",    lat <= -60),
    ("land",              land),
    ("ocean",             ~land),
    ("NH>60 land",        (lat >= 60) & land),
    ("NH>60 ocean",       (lat >= 60) & ~land),
]

# Total weighted squared error, so each region's share of the budget is visible.
tot_p = float((weight * bias_p ** 2).sum())
tot_t = float((weight * bias_t ** 2).sum())


def stats(bias, m):
    w = weight[m]
    b = bias[m]
    return (float((w * b).sum() / w.sum()),
            float(np.sqrt((w * b * b).sum() / w.sum())),
            float((w * b * b).sum()))


print(f"DJF surface temperature, term = {TAG}")
print(f"{'region':>18} | {'plain mean':>10} {'plain RMS':>9} | "
      f"{'term mean':>9} {'term RMS':>8} | {'dRMS':>6} | {'share%':>6}")
for name, m in REGIONS:
    mp, rp, _ = stats(bias_p, m)
    mt, rt, st = stats(bias_t, m)
    print(f"{name:>18} | {mp:10.2f} {rp:9.2f} | {mt:9.2f} {rt:8.2f} | "
          f"{rt - rp:+6.2f} | {100 * st / tot_t:6.1f}")

print(f"\ntotal weighted SSE: plain {tot_p:.1f}, {TAG} {tot_t:.1f} "
      f"({100 * (tot_t - tot_p) / tot_p:+.1f}%)")
print("dRMS > 0 means the term is WORSE than plain there. "
      "share% = that region's fraction of the term's total squared error.")
