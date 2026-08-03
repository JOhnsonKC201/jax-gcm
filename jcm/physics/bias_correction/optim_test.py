"""Tests for the shared hand-rolled optimizer helpers."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from jcm.physics.bias_correction.optim import (
    adam_init,
    adam_update,
    clip_by_global_norm,
    global_norm,
)


class TestGlobalNorm(unittest.TestCase):
    """Norm and clipping across a multi-leaf pytree."""

    def test_global_norm_spans_leaves(self):
        tree = {"a": jnp.array([3.0]), "b": jnp.array([4.0])}
        self.assertAlmostEqual(float(global_norm(tree)), 5.0, places=6)

    def test_clip_scales_large_tree_to_max_norm(self):
        tree = {"a": jnp.array([3.0]), "b": jnp.array([4.0])}   # norm 5
        clipped, norm = clip_by_global_norm(tree, 1.0)
        self.assertAlmostEqual(float(norm), 5.0, places=6)
        self.assertAlmostEqual(float(global_norm(clipped)), 1.0, places=5)
        # Direction is preserved, only the magnitude shrinks.
        np.testing.assert_allclose(np.asarray(clipped["a"]) * 5.0,
                                   np.asarray(tree["a"]), rtol=1e-5)

    def test_clip_leaves_small_tree_untouched(self):
        tree = (jnp.array([0.3, 0.4]),)                          # norm 0.5
        clipped, norm = clip_by_global_norm(tree, 1.0)
        self.assertAlmostEqual(float(norm), 0.5, places=6)
        np.testing.assert_array_equal(np.asarray(clipped[0]),
                                      np.asarray(tree[0]))

    def test_clip_zero_tree_is_finite(self):
        clipped, norm = clip_by_global_norm((jnp.zeros(3),), 1.0)
        self.assertEqual(float(norm), 0.0)
        self.assertTrue(bool(jnp.all(jnp.isfinite(clipped[0]))))


class TestAdam(unittest.TestCase):
    """The extracted Adam reproduces the standard update."""

    def test_first_step_matches_hand_computation(self):
        # With zero moments and t=1 the bias-corrected step is exactly
        # lr * g / (|g| * sqrt(1-b2)/sqrt(1-b2) + eps) ~= lr * sign(g).
        params = (jnp.array([1.0]),)
        grads = (jnp.array([2.0]),)
        m, v = adam_init(params)
        lr = 1e-3
        new_params, m, v = adam_update(params, grads, m, v,
                                       jnp.asarray(1.0), lr)
        b1, b2, eps = 0.9, 0.999, 1e-8
        mm = (1 - b1) * 2.0
        vv = (1 - b2) * 4.0
        scale = lr * jnp.sqrt(1 - b2) / (1 - b1)
        expected = 1.0 - scale * mm / (jnp.sqrt(vv) + eps)
        self.assertAlmostEqual(float(new_params[0][0]), float(expected),
                               places=7)

    def test_converges_on_quadratic(self):
        # Minimise |x - 3|^2; Adam should get close in a few hundred steps.
        params = (jnp.array([0.0]),)
        m, v = adam_init(params)
        loss = lambda p: jnp.sum((p[0] - 3.0) ** 2)
        for t in range(1, 400):
            grads = jax.grad(loss)(params)
            params, m, v = adam_update(params, grads, m, v,
                                       jnp.asarray(float(t)), lr=5e-2)
        self.assertLess(abs(float(params[0][0]) - 3.0), 0.05)

    def test_jit_compatible(self):
        params = (jnp.ones(4),)
        grads = (jnp.ones(4),)
        m, v = adam_init(params)
        step = jax.jit(lambda p, g, m, v, t: adam_update(p, g, m, v, t, 1e-3))
        out, _, _ = step(params, grads, m, v, jnp.asarray(1.0))
        self.assertTrue(bool(jnp.all(jnp.isfinite(out[0]))))


if __name__ == "__main__":
    unittest.main()
