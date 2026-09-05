r"""Slide figure and table for the wide term with no context input, big_clim_vt.

The talk figures all draw big_insol_vt, so the "no sunlight, just the network and
SPEEDY" configuration exists only as a row in TERMS_README. This draws it.

Two outputs, both from the 2016-2022 held-out eval fields m4_eval.py already
wrote. No model run, no GPU.

  G1_winter_context.png  winter change in |error| for the three 148k terms:
                         no extra input, land mask, insolation. They land within
                         a quarter of a kelvin of each other, which is the point:
                         winter was fixed by capacity, not by the extra input.
  G2_wide_terms.png      the same three terms against plain SPEEDY on all five
                         held-out metrics.

Conventions match talk_figures.py so the output drops into the same deck:
Atlantic-centred PlateCarree, CenteredNorm, PuOr_r for change-in-error panels,
cos-lat weighted RMS.

    M4_ROOT=C:\HDSI_History python noctx_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import CenteredNorm
from matplotlib.patches import FancyBboxPatch, Rectangle

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAVE_CARTOPY = True
except ImportError:               # coastlines are nice, not required
    HAVE_CARTOPY = False
    print("[noctx] cartopy missing, drawing without coastlines", flush=True)

ROOT = os.environ.get("M4_ROOT", r"C:\HDSI_History")
IN_DIR = os.path.join(ROOT, "eval_out_holdout")
# Overridable so a redraw can land in a dated folder instead of overwriting the
# figures a deck was built from.
FIG_OUT = os.environ.get("M4_FIG_OUT", os.path.join(ROOT, "figures_noctx_2026-08-10"))
os.makedirs(FIG_OUT, exist_ok=True)

SUFFIX = "_2016_2645d"
PERIOD = "2016-2022, held out"
DPI = 200

NAVY, BLUE, TEAL, MUTED = "#182B48", "#00629B", "#00C6D7", "#7A8699"
GREY, GRID = "#6b7280", "#d7dbe0"
GREEN = np.array([27, 122, 77]) / 255.0     # beats plain
RED = np.array([192, 57, 43]) / 255.0       # worse than plain
NEUTRAL = np.array([242, 243, 245]) / 255.0
MAXSAT = 0.42

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
    "font.size": 13,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def load(tag):
    path = os.path.join(IN_DIR, f"eval_fields_{tag}{SUFFIX}.nc")
    if not os.path.exists(path):
        raise SystemExit(f"[noctx] missing {path}\nPull eval_out_holdout first.")
    return xr.open_dataset(path)


def atlantic(field):
    """Shift lon to -180..180 so the map is centred on the prime meridian."""
    return field.assign_coords(lon=(((field.lon + 180) % 360) - 180)).sortby("lon")


def wrms(bias):
    """Cos-lat area-weighted RMS, the statistic m4_eval.py reports."""
    b = np.asarray(bias)
    w = np.broadcast_to(np.cos(np.deg2rad(np.asarray(bias.lat))), b.shape)
    return float(np.sqrt((w * b * b).sum() / w.sum()))


refs = load("era5")
plain = load("plain")

# The three 148k terms differ only in the one extra input appended to the column
# profile. Ordered no-input first: the slide's claim is that the first panel
# already works, so it has to be read first.
WIDE = [("big_clim_vt", "no extra input (32)", "T, q, winds"),
        ("big_fmask_vt", "+ land / sea map (33)", "+ fmask"),
        ("big_insol_vt", "+ sunlight (33)", "+ insolation")]
# The talk needs a two-term cut of this table (no sunlight vs sunlight) as well
# as the full three, so the set and the highlighted row are both overridable.
# Defaults reproduce the original figure.
_want = os.environ.get("M4_WIDE_TERMS")
if _want:
    _keep = [t.strip() for t in _want.split(",") if t.strip()]
    WIDE = [row for row in WIDE if row[0] in _keep]
    if len(WIDE) != len(_keep):
        raise SystemExit(f"[noctx] unknown tag in M4_WIDE_TERMS={_want!r}")
terms = {tag: load(tag) for tag, _, _ in WIDE}

METRICS = [("t_surf_annual", "era5_t2m_annual", "surface\nannual"),
           ("t_surf_djf", "era5_t2m_djf", "surface\nDJF"),
           ("t_surf_jja", "era5_t2m_jja", "surface\nJJA"),
           ("t_mid_annual", "era5_t500", "500 hPa"),
           ("q_surf_annual", "era5_q925", "humidity")]

score = {tag: [wrms(ds[f] - refs[r]) for f, r, _ in METRICS]
         for tag, ds in terms.items()}
score["plain"] = [wrms(plain[f] - refs[r]) for f, r, _ in METRICS]

# Which story the figures tell follows the highlighted row, so the headline can
# never contradict the box drawn around a different term.
HILITE = os.environ.get("M4_HILITE", "big_clim_vt")
LEAD = ("Sunlight is the input that moves winter"
        if HILITE == "big_insol_vt" else
        "Winter improves with no extra input at all")
# "beats plain on everything" is a measured claim, so measure it.
BEATS_ALL = all(score[tag][k] < score["plain"][k]
                for tag, _, _ in WIDE for k in range(5))

print(f"\n{'term':>14} | " + " ".join(f"{h.replace(chr(10), ' '):>14}" for *_, h in METRICS))
for tag in ["plain"] + [t for t, _, _ in WIDE]:
    print(f"{tag:>14} | " + " ".join(f"{v:>14.2f}" for v in score[tag]))


def save(fig, name):
    path = os.path.join(FIG_OUT, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path, flush=True)


# ----------------------------------------------------------------- G1 --------
# Winter, the metric that separated the configurations. Every panel is
# |after| - |before| against the SAME plain-SPEEDY winter bias, so the three are
# directly comparable and purple always means the correction moved that region
# closer to ERA5. Bias maps use RdBu_r elsewhere; this is a different quantity
# and takes a different palette so nobody carries "blue = too cold" into it.
bp_djf = plain["t_surf_djf"] - refs["era5_t2m_djf"]
w_plain = wrms(bp_djf)

kw = {"subplot_kw": {"projection": ccrs.PlateCarree()}} if HAVE_CARTOPY else {}


def winter_panels(with_suptitle, outname):
    """Draw the three-panel winter comparison.

    Emitted twice. The standalone copy carries its own heading; the slide copy
    does not, because the slide title already says it and a duplicated heading
    costs the vertical space the panels need to be legible from the back.
    """
    fig, ax = plt.subplots(1, 3, figsize=(19, 4.4), **kw)
    # One shared colourbar, not one per panel. All three panels share a norm, so
    # three identical bars would just eat map width and invite the audience to
    # look for a difference between them.
    for k, (tag, label, _) in enumerate(WIDE):
        bt = terms[tag]["t_surf_djf"] - refs["era5_t2m_djf"]
        delta = np.abs(bt) - np.abs(bp_djf)
        mesh = atlantic(delta).plot.pcolormesh(
            ax=ax[k], x="lon", y="lat", cmap="PuOr_r",
            norm=CenteredNorm(halfrange=7), add_colorbar=False,
            **({"transform": ccrs.PlateCarree()} if HAVE_CARTOPY else {}))
        if HAVE_CARTOPY:
            # Heavy black to survive projection, matching talk_figures.py.
            ax[k].add_feature(cfeature.COASTLINE, linewidth=1.4, color="black")
            ax[k].set_global()
        # The colour shows where it helped; the number is what the audience will
        # actually compare, so both the term's error and plain's sit in the title.
        ax[k].set_title(f"{label}\n{wrms(bt):.2f} K, down from {w_plain:.2f}",
                        fontweight="bold", fontsize=16,
                        color=BLUE if k == 0 else NAVY, pad=9)
        ax[k].set_xlabel("")
        ax[k].set_ylabel("latitude" if k == 0 else "")
    if with_suptitle:
        fig.suptitle(f"{LEAD}  |  " + PERIOD,
                     fontweight="bold", fontsize=18, color=NAVY, y=1.06)
    fig.tight_layout()
    cb = fig.colorbar(mesh, ax=ax, orientation="vertical", shrink=0.86,
                      pad=0.012, aspect=22)
    cb.set_label("change in |error| (K)   purple = error reduced", fontsize=12)
    save(fig, outname)


winter_panels(True, "G1_winter_context.png")
winter_panels(False, "G1_winter_context_slide.png")


# ----------------------------------------------------------------- G2 --------
# Scorecard. Colour is keyed to plain SPEEDY and every value is printed, so the
# table reads without colour at all.
ROWS = [("plain", "plain SPEEDY, no correction", "-")] + \
       [(tag, label, inp) for tag, label, inp in WIDE]
def fill(tag, j):
    if tag == "plain":
        return NEUTRAL
    delta = (score[tag][j] - score["plain"][j]) / score["plain"][j]
    inten = min(abs(delta) / 0.6, 1.0) * MAXSAT
    base = GREEN if delta < 0 else RED
    return 1.0 - inten * (1.0 - base)


COLW = [0.300, 0.150, 0.020] + [0.106] * 5
xs = np.concatenate([[0.0], np.cumsum(COLW)])
TOTAL = float(xs[-1])
M0 = 3
n = len(ROWS)
top, row_h = 0.80, 0.66 / len(ROWS)

# Height is overridable because the deck wants this table in a wide, short
# band. Shrinking a tall figure to fit would scale the type down with it; a
# shorter figure keeps the point size and stays readable from the back.
_g2_h = float(os.environ.get("M4_G2_HEIGHT", 0)) or (0.86 * n + 2.2)
fig, ax = plt.subplots(figsize=(13.0, _g2_h), dpi=DPI)
ax.set_xlim(-0.004, TOTAL + 0.008)
ax.set_ylim(0, 1)
ax.axis("off")


def cx(i):
    return xs[i] + COLW[i] / 2.0


ax.text((xs[M0] + xs[M0 + 5]) / 2.0, top + 0.115,
        "error against ERA5, area-weighted RMS  (K; humidity g/kg)  -  lower is better",
        ha="center", va="bottom", fontsize=11.5, color=NAVY, fontweight="bold")
ax.text(xs[0] + 0.006, top + 0.012, "term", ha="left", va="bottom",
        fontsize=10.5, color=GREY, fontweight="bold")
ax.text(cx(1), top + 0.012, "network inputs", ha="center", va="bottom",
        fontsize=10.5, color=GREY, fontweight="bold")
for k, (*_, h) in enumerate(METRICS):
    ax.text(cx(M0 + k), top + 0.012, h, ha="center", va="bottom",
            fontsize=10.5, color=GREY, fontweight="bold")
ax.plot([0, TOTAL], [top, top], color=NAVY, lw=1.6)

for r, (tag, label, inp) in enumerate(ROWS):
    y = top - (r + 1) * row_h
    is_hi = tag == HILITE
    ax.text(xs[0] + 0.006, y + row_h / 2, label,
            ha="left", va="center", fontsize=12,
            color=BLUE if is_hi else NAVY,
            fontweight="bold" if is_hi else "normal")
    ax.text(cx(1), y + row_h / 2, inp, ha="center", va="center",
            fontsize=11, color=GREY, family="monospace")
    for k in range(5):
        i = M0 + k
        ax.add_patch(Rectangle((xs[i], y), COLW[i], row_h,
                               facecolor=fill(tag, k), edgecolor="white", lw=1.2))
        ax.text(cx(i), y + row_h / 2, f"{score[tag][k]:.2f}", ha="center",
                va="center", fontsize=13, color=NAVY, family="monospace",
                fontweight="bold" if is_hi else "normal")
    ax.plot([0, TOTAL], [y, y], color=GRID, lw=0.6)
    if is_hi:
        ax.add_patch(FancyBboxPatch((0.002, y + 0.004), TOTAL - 0.004, row_h - 0.008,
                                    boxstyle="round,pad=0,rounding_size=0.006",
                                    fill=False, edgecolor=BLUE, lw=2.2))

for dx, col, lab in [(0.0, GREEN, "beats plain SPEEDY"),
                     (0.26, RED, "worse than plain")]:
    ax.add_patch(Rectangle((dx, 0.055), 0.020, 0.030,
                           facecolor=1 - MAXSAT * (1 - col), edgecolor=GRID, lw=0.6,
                           transform=ax.transAxes))
    ax.text(dx + 0.028, 0.070, lab, ha="left", va="center", fontsize=10.5,
            color=GREY, transform=ax.transAxes)

_sup = fig.suptitle(LEAD + (", and every network still beats plain SPEEDY on all five"
                            if BEATS_ALL else ""),
                    x=0.5, y=0.975, ha="center", fontsize=15.5,
                    fontweight="bold", color=NAVY)
fig.text(0.5, 0.012,
         f"{PERIOD}. Free run, no nudging and no reanalysis input. "
         "Every network is about 148k weights trained on 1995-2015; they differ "
         "only in the one extra input appended to each column.",
         ha="center", va="bottom", fontsize=10, color=GREY)
fig.subplots_adjust(left=0.012, right=0.988, top=0.92, bottom=0.10)
fig.savefig(os.path.join(FIG_OUT, "G2_wide_terms.png"), dpi=DPI,
            bbox_inches="tight", facecolor="white")
print("wrote", os.path.join(FIG_OUT, "G2_wide_terms.png"), flush=True)
# Slide variant, mirroring G1: the deck carries the headline in its own font,
# which stays crisp on a projector and stays editable.
_sup.set_visible(False)
save(fig, "G2_wide_terms_slide.png")

# Markdown for the deck, which builds its tables natively rather than pasting an
# image. Same numbers as G2, printed rather than drawn.
md = ["| term | inputs | " + " | ".join(h.replace("\n", " ") for *_, h in METRICS) + " |",
      "|---|---|" + "---:|" * 5]
for tag, label, inp in ROWS:
    md.append(f"| {label} | {inp} | " +
              " | ".join(f"{v:.2f}" for v in score[tag]) + " |")
table_md = "\n".join(md)
with open(os.path.join(FIG_OUT, "wide_terms_table.md"), "w", encoding="utf-8") as fh:
    fh.write(table_md + "\n")
print("\n" + table_md)
print("\nwrote", os.path.join(FIG_OUT, "wide_terms_table.md"))
