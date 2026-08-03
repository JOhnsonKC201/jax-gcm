"""Post-hoc: load a trained term, add a latitude (polar) taper, re-save.

Fades the high-latitude correction of an ALREADY-trained term without
retraining, so the taper can be judged on its own instead of confounded with
a fine-tuning run. The vertical mirror of this is add_surface_taper.py; note
the polar taper scales the WHOLE correction (T and q), while the surface
taper touches only T. If it helps, retrain with the same polar_taper for the
polished result.

    python add_polar_taper.py <in.npz> <out.npz> <lat0_deg> <lat1_deg>
"""
import sys

import numpy as np
import jax.numpy as jnp

from jcm.physics.speedy.speedy_coords import get_speedy_coords
from jcm.physics.bias_correction.nn_bias_correction import (
    NNBiasCorrection, load_bias_correction, polar_taper_factor)

src, dst = sys.argv[1], sys.argv[2]
l0, l1 = float(sys.argv[3]), float(sys.argv[4])

# Show what the taper does per latitude so the profile is visible before saving.
lat = np.asarray(get_speedy_coords().horizontal.latitudes)   # radians
w = np.asarray(polar_taper_factor(jnp.asarray(lat), l0, l1))
print("latitude  deg :", np.round(np.degrees(lat), 1))
print("taper weight  :", np.round(w, 3), " (1 = full correction, 0 = off)")

base = load_bias_correction(src)
tapered = NNBiasCorrection(
    base.weights.get_value(),
    base.in_mean.get_value(), base.in_std.get_value(), base.out_scale.get_value(),
    base.correct,
    output_cap=base.output_cap,
    polar_taper=(l0, l1),
    surface_taper=base.surface_taper,
    context_features=base.context_features,
)
tapered.save(dst)
print(f"wrote {dst}  (polar_taper=({l0}, {l1}))")
