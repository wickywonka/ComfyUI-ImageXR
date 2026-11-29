"""Pure-torch unit tests for the ImageXR stereo math (no ComfyUI runtime).

Run from the repo root:  py -3.10 tests/test_stereo.py
stereo.py / depth_refine.py import only torch, so they load without comfy_api.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

import stereo
import depth_refine


class SafeQuantileTest(unittest.TestCase):
    def test_small_matches_exact(self):
        torch.manual_seed(0)
        x = torch.rand(1000)
        q = torch.tensor([0.01, 0.98])
        got = stereo._safe_quantile(x, q)
        want = torch.quantile(x, q)
        self.assertTrue(torch.equal(got, want))

    def test_scalar_q(self):
        x = torch.rand(5000)
        self.assertAlmostEqual(
            float(stereo._safe_quantile(x, 0.5)),
            float(torch.quantile(x, 0.5)), places=6,
        )

    def test_large_no_crash_and_accurate(self):
        # 20MP uniform noise: above torch.quantile's ~16.7M cap.
        torch.manual_seed(1)
        x = torch.rand(5000, 4000)
        med = float(stereo._safe_quantile(x, 0.5))
        self.assertAlmostEqual(med, 0.5, delta=0.01)
        lo, hi = stereo._safe_quantile(x, torch.tensor([0.01, 0.98]))
        self.assertAlmostEqual(float(lo), 0.01, delta=0.01)
        self.assertAlmostEqual(float(hi), 0.98, delta=0.01)

    def test_percentile_depth_large_image(self):
        torch.manual_seed(2)
        z = torch.rand(5000, 4000) * 50.0 + 0.1
        d = stereo._percentile_depth(z)
        self.assertEqual(tuple(d.shape), (5000, 4000))
        self.assertGreaterEqual(float(d.min()), 0.0)
        self.assertLessEqual(float(d.max()), 1.0)

    def test_auto_max_depth_m_large(self):
        z = torch.full((5000, 4000), 10.0)
        self.assertAlmostEqual(stereo.auto_max_depth_m(z), 10.0, places=4)


class NormalEdgeTest(unittest.TestCase):
    def test_none_unchanged(self):
        edge = torch.rand(32, 32)
        self.assertTrue(torch.equal(depth_refine.apply_normal_edge(edge, None), edge))

    def test_flat_normal_no_uniform_bias(self):
        # Unit normals all pointing the same way: no direction change anywhere,
        # so the edge map must come back exactly as it went in.
        edge = torch.zeros(32, 32)
        normal = torch.zeros(32, 32, 3)
        normal[..., 2] = 1.0
        out = depth_refine.apply_normal_edge(edge, normal)
        self.assertTrue(torch.equal(out, edge))

    def test_step_normal_localized(self):
        # Vertical direction step at column 32: enhancement must sit on the
        # step and stay zero far from it.
        h = w = 64
        normal = torch.zeros(h, w, 3)
        normal[:, :32, 2] = 1.0
        normal[:, 32:, 0] = 1.0
        edge = torch.zeros(h, w)
        out = depth_refine.apply_normal_edge(edge, normal)
        self.assertGreater(float(out.max()), 0.0)
        self.assertEqual(float(out[:, :16].max()), 0.0)
        self.assertEqual(float(out[:, 48:].max()), 0.0)

    def test_nan_normal_safe(self):
        normal = torch.full((32, 32, 3), float("nan"))
        edge = torch.rand(32, 32)
        out = depth_refine.apply_normal_edge(edge, normal)
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)