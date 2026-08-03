"""Headless runner: exec a notebook's code cells with SMOKE flipped to False.

Optional env overrides for experiment variants (default = baseline, unchanged):
  JCM_OFFLINE_SUFFIX  appended to the offline term/stats names -- the nb07
                      WRITE and the nb08 warm-start READ. E.g. "_hires".
  JCM_ONLINE_SUFFIX   appended to the online term name -- the nb08 WRITE.
                      E.g. "_taper". Lets the online output be named
                      independently of the offline warm-start it reads.
  JCM_POLAR_TAPER     "lat0,lat1" in degrees -> sets the notebook's
                      POLAR_TAPER = (lat0, lat1); fades the correction to zero
                      poleward of lat1 so those latitudes revert to plain.
  JCM_SURFACE_TAPER   "sigma0,sigma1" -> injects SURFACE_TAPER = (sigma0, sigma1)
                      and passes it to build_term; fades the near-surface
                      TEMPERATURE correction to zero (sigma >= sigma1) so the
                      surface levels revert to plain while the correction aloft
                      and the humidity correction are kept.
  JCM_CONTEXT         comma list of per-column context features, e.g.
                      "fmask,orog,sin_lat,cos_lat,ps" -> sets CONTEXT_FEATURES;
                      the network also sees land-sea mask, orography, latitude,
                      and surface pressure (the warm start is zero-widened so it
                      starts identical and learns to use them).
  JCM_ERA5_URL        picks the ERA5 store; handled inside era5_data.load_era5.
"""
import json
import os
import sys

nb_path = sys.argv[1]
nb = json.load(open(nb_path, encoding="utf-8"))
src = "\n".join(
    "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    for c in nb["cells"] if c["cell_type"] == "code"
)

assert src.count("SMOKE = True") == 1, f"expected one 'SMOKE = True' in {nb_path}"
src = src.replace("SMOKE = True", "SMOKE = False")

off = os.environ.get("JCM_OFFLINE_SUFFIX", "")
if off:
    src = src.replace("offline_term_t31.npz", f"offline_term_t31{off}.npz")
    src = src.replace("offline_stats_t31.nc", f"offline_stats_t31{off}.nc")
    print(f"[run_nb] offline suffix: {off}")

on = os.environ.get("JCM_ONLINE_SUFFIX", "")
if on:
    src = src.replace("online_term_t31.npz", f"online_term_t31{on}.npz")
    print(f"[run_nb] online suffix: {on}")

taper = os.environ.get("JCM_POLAR_TAPER")
if taper:
    a, b = (float(x) for x in taper.split(","))
    assert src.count("POLAR_TAPER = None") == 1, "POLAR_TAPER = None not found once"
    src = src.replace("POLAR_TAPER = None", f"POLAR_TAPER = ({a}, {b})")
    print(f"[run_nb] polar taper: ({a}, {b})")

surf = os.environ.get("JCM_SURFACE_TAPER")
if surf:
    a, b = (float(x) for x in surf.split(","))
    anchor = 'ART_DIR = "jcm/data/bias_correction"'
    assert src.count(anchor) == 1, "run_nb: SURFACE_TAPER anchor not found once"
    src = src.replace(anchor, f"{anchor}\nSURFACE_TAPER = ({a}, {b})", 1)
    n = src.count("polar_taper=POLAR_TAPER")
    assert n >= 1, "run_nb: no build_term polar_taper= call to attach surface_taper"
    src = src.replace("polar_taper=POLAR_TAPER",
                      "polar_taper=POLAR_TAPER, surface_taper=SURFACE_TAPER")
    print(f"[run_nb] surface taper: ({a}, {b}) on {n} build_term call(s)")

ctx = os.environ.get("JCM_CONTEXT")
if ctx:
    names = tuple(s.strip() for s in ctx.split(",") if s.strip())
    literal = "(" + ", ".join(repr(n) for n in names) + ("," if len(names) == 1 else "") + ")"
    assert src.count("CONTEXT_FEATURES = ()") == 1, "CONTEXT_FEATURES = () not found once"
    src = src.replace("CONTEXT_FEATURES = ()", f"CONTEXT_FEATURES = {literal}", 1)
    print(f"[run_nb] context features: {names}")

era5_url = os.environ.get("JCM_ERA5_URL")
if era5_url:
    print(f"[run_nb] ERA5 source: {era5_url}")

exec(compile(src, nb_path, "exec"), {})
print(f"=== REAL RUN DONE: {nb_path} ===")
