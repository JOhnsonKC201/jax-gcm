"""The cost-and-result comparison for the talk's closing slide, drawn not narrated.

Two routes to a smaller bias: add the network, or refine the grid. The chart has
one job, make the trade obvious with no narration: what you pay on the left,
what you get on the right.

A log axis was tried first and rejected: it compresses 300x into about three bar
lengths, so the audience reads "a bit more expensive" when the point is "two
orders of magnitude more expensive". Linear with the third bar running off the
axis is the honest reading, because running off the chart is exactly what that
option does.

The error column exists because a cost-only chart invites the audience to assume
all three give the same answer. They do not. The third row has no measured error
and says so rather than guessing, which also makes the point that it is a price
with no product attached here.

MEASURED, on this laptop, CPU only, T31 with 8 levels and a 30 minute step, two
365-day legs each with the minimum taken: the two timing figures.
MEASURED, held-out years 2016-2022, area-weighted RMS: the two error figures,
from jcm/data/bias_correction/TERMS_README.md, plain row and big_insol_vt row.
ESTIMATED, from resolution scaling: the 300x. 100 km and about 40 levels is 4x
finer in each horizontal direction (16x), a timestep halved twice (4x) and five
times the levels, so roughly 300x. A floor, not a ceiling, since a real model
also carries an ocean, sea ice and chemistry.

Run: python cost_comparison_figure.py [outdir]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else r"C:\HDSI_History\figures_talk_2026-08-12"
os.makedirs(OUT_DIR, exist_ok=True)

# Deck palette, matching talk_figures.py and the slide master.
NAVY, BLUE, TEAL, MUTED = "#182B48", "#00629B", "#00C6D7", "#7A8699"
WARM = "#A63D31"

PLAIN_MIN, NETWORK_MIN = 2.27, 2.90     # measured, minutes per simulated year
PLAIN_ERR = 4.73                        # measured, K at 500 hPa, held out
SCALING = 300                           # estimated
XMAX = 4.0                              # axis stops here; bar 3 keeps going

# Which term the chart is drawn for. The talk pitches the profile-only network
# and reveals the sunlight one at the end, so both sets have to be reachable.
# Defaults are the 33-input term, unchanged.
NETWORK_ERR = float(os.environ.get("M4_NETWORK_ERR", 2.53))
# NOT computed from the two numbers above. For the 33-input term the displayed
# 4.73 and 2.53 give 46.5, which rounds to 47, while the unrounded RMS values
# give 46.44 -> 46, which is what the results table and the error-reduction
# slide quote. That discrepancy shipped in the deck once already and had to be
# corrected, so this stays a stated value rather than a derived one.
GAIN = int(os.environ.get("M4_GAIN", 46))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

rows = [
    ("SPEEDY", 1.0, MUTED, False, "2.3 min", "1x", f"{PLAIN_ERR:.2f} K", None),
    ("SPEEDY + my network", NETWORK_MIN / PLAIN_MIN, TEAL, False, "2.9 min",
     "1.3x", f"{NETWORK_ERR:.2f} K", f"{GAIN}% better"),
    ("Supercomputer-class resolution", XMAX, WARM, True, "about 11 hours",
     f"{SCALING}x", "not measured", None),
]

# The runaway bar fills the whole plot, so the error column cannot live inside
# it. Second axis, no frame, sharing the row positions.
fig, (ax, axr) = plt.subplots(
    1, 2, figsize=(10.4, 2.35), gridspec_kw={"width_ratios": [3.05, 1]})
fig.subplots_adjust(wspace=0.04)
y = np.arange(len(rows))[::-1]

for yi, (_, value, colour, hatched, _, _, _, _) in zip(y, rows):
    ax.barh(yi, value, height=0.6, color=colour, zorder=3,
            hatch="///" if hatched else None,
            edgecolor="white" if hatched else "none", linewidth=0)

for yi, (_, value, colour, hatched, when, mult, _, _) in zip(y, rows):
    if hatched:
        # A white plate behind the label, otherwise the hatching runs straight
        # through the glyphs and the most important number is hardest to read.
        ax.text(XMAX * 0.5, yi, f"{mult}   {when}   (estimated)", va="center",
                ha="center", fontsize=13.5, fontweight="bold", color=WARM,
                zorder=5,
                bbox=dict(facecolor="white", edgecolor="none",
                          boxstyle="round,pad=0.3"))
        # An arrow past the bar's end says it does not stop there. It lives
        # inside the axis limits so bbox_inches="tight" cannot crop it.
        ax.annotate("", xy=(XMAX + 0.30, yi), xytext=(XMAX + 0.02, yi),
                    zorder=5,
                    arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.6",
                                    color=WARM, lw=3))
    else:
        ax.text(value + 0.09, yi, f"{mult}   {when}", va="center", ha="left",
                fontsize=13.5, fontweight="bold", color=colour, zorder=4)

ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in rows], fontsize=13.5, color=NAVY)
ax.tick_params(axis="y", length=0, pad=8)
ax.set_xlim(0, XMAX + 0.4)   # headroom for the runaway arrow
ax.set_xticks([])
for side in ("top", "right", "left", "bottom"):
    ax.spines[side].set_visible(False)

# Right column: the result, on the same rows.
axr.set_ylim(ax.get_ylim())
axr.set_xlim(0, 1)
axr.set_axis_off()
for yi, (_, _, colour, hatched, _, _, err, gain) in zip(y, rows):
    if hatched:
        axr.text(0.06, yi, err, va="center", ha="left", fontsize=13.5,
                 fontstyle="italic", color=MUTED)
    elif gain:
        axr.text(0.06, yi + 0.13, err, va="center", ha="left", fontsize=13.5,
                 fontweight="bold", color=colour)
        axr.text(0.06, yi - 0.20, gain, va="center", ha="left", fontsize=11,
                 fontweight="bold", color=colour)
    else:
        axr.text(0.06, yi, err, va="center", ha="left", fontsize=13.5,
                 fontweight="bold", color=colour)

# Column headers, so the chart says which side is which without being told.
head = dict(fontsize=12, fontweight="bold", color=NAVY, va="bottom")
ax.text(0.0, len(rows) - 0.45, "what it costs", transform=ax.transData, **head)
axr.text(0.06, len(rows) - 0.45, "error 5.5 km up", transform=axr.transData, **head)

fig.text(0.5, -0.02,
         "one simulated year on this laptop, and the error against reality on "
         "seven held-out years.  The 300x is estimated from resolution scaling.",
         ha="center", fontsize=10.5, color=MUTED)

path = os.path.join(OUT_DIR, "F11_cost_comparison.png")
fig.savefig(path, dpi=200, bbox_inches="tight")
plt.close(fig)
print("wrote", path)
