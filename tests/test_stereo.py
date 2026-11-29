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


class PXDepthContractTest(unittest.TestCase):
    """The adapter itself needs the pxdepth runtime; these guard the math
    contract its exp-restore relies on, against the real percentile path."""

    def test_affine_log_spacing_preserved(self):
        torch.manual_seed(3)
        z = torch.rand(200, 200) * 50.0 + 0.1
        log_affine = 2.0 * torch.log1p(z) + 0.7      # affine-invariant log depth
        pseudo = torch.exp(log_affine.clamp(-30.0, 30.0))  # adapter restore
        got = stereo._percentile_depth(pseudo.clamp(min=stereo.MIN_DEPTH_M))
        # Reference: direct percentile stretch of the true log depth.
        ref_src = -torch.log1p(z)
        lo, hi = torch.quantile(ref_src.flatten(), torch.tensor([0.01, 0.98]))
        want = ((ref_src - lo) / (hi - lo)).clamp(0.0, 1.0)
        self.assertTrue(torch.allclose(got, want, atol=1e-3))

    def test_negative_log_no_nan(self):
        log_affine = torch.linspace(-5.0, 5.0, 10000).reshape(100, 100)
        pseudo = torch.exp(log_affine.clamp(-30.0, 30.0))
        d = stereo._percentile_depth(pseudo.clamp(min=stereo.MIN_DEPTH_M))
        self.assertTrue(torch.isfinite(d).all())


class WarpReachTest(unittest.TestCase):
    def _case(self):
        torch.manual_seed(4)
        h, w = 48, 64
        d = torch.rand(h, w)
        d[:8] += 3.0          # a few rows with much larger disparity than the rest
        image = torch.rand(3, h, w)
        edgeW = stereo._edge_fade(w, d.device)
        return image, d, edgeW

    def _assert_same(self, a, b):
        for k in ("left_valid", "left_depth", "right_valid", "right_depth"):
            self.assertTrue(torch.equal(a[2][k], b[2][k]), k)
        # Source positions are mathematically identical; root_t = (idx + f) - reach
        # rounds differently at ~1e-6 when reach changes, far below 8-bit quantisation.
        self.assertTrue(torch.allclose(a[0], b[0], atol=1e-5, rtol=0))
        self.assertTrue(torch.allclose(a[1], b[1], atol=1e-5, rtol=0))

    def test_per_row_equals_global(self):
        image, d, edgeW = self._case()
        glob = stereo._warp_eyes(image, d, 0.02, 0.5, edgeW, chunk_rows=d.shape[0])
        per_row = stereo._warp_eyes(image, d, 0.02, 0.5, edgeW, chunk_rows=1)
        self._assert_same(per_row, glob)

    def test_partial_blocks_equal_global(self):
        image, d, edgeW = self._case()
        glob = stereo._warp_eyes(image, d, 0.02, 0.5, edgeW, chunk_rows=d.shape[0])
        part = stereo._warp_eyes(image, d, 0.02, 0.5, edgeW, chunk_rows=7)
        self._assert_same(part, glob)


class EdgeSuppressTest(unittest.TestCase):
    def test_constant_retains_parallax(self):
        self.assertGreater(stereo.EDGE_SUPPRESS_MAX, 0.0)
        self.assertLess(stereo.EDGE_SUPPRESS_MAX, 1.0)

    def test_full_edge_map_still_shifts(self):
        # Even fully suppressed edges keep (1 - EDGE_SUPPRESS_MAX) of the shift,
        # so the silhouette is not pinned flat.
        h, w = 32, 64
        d = torch.linspace(0, 1, w).view(1, w).expand(h, w).contiguous()
        image = torch.rand(3, h, w)
        edgeW = stereo._edge_fade(w, d.device)
        left, right, _ = stereo._warp_eyes(
            image, d, 0.02, 0.5, edgeW, edge_map=torch.ones(h, w))
        self.assertFalse(torch.equal(left, right))


class MergeStretchTest(unittest.TestCase):
    def test_overall_stretch_removed(self):
        self.assertFalse(hasattr(stereo, "_overall_stretch"))
        self.assertEqual(stereo.DEPTH_EXPAND_NEAR, 3.0)

    def _depth(self):
        h = w = 64
        z = torch.linspace(1.0, 20.0, w).view(1, w).expand(h, w).contiguous()
        z[20:44, 20:44] = 1.5          # a near subject blob
        return z

    def test_chain_smoke(self):
        image = torch.rand(3, 64, 64)
        z = self._depth()
        for processing in (True, False):
            left, right, meta = stereo.synthesize_stereo(
                image, z, strength=0.006, depth_processing=processing, range_expand=True)
            self.assertEqual(tuple(left.shape), (3, 64, 64))
            self.assertTrue(torch.isfinite(left).all())
            self.assertTrue(torch.isfinite(right).all())
            for k in ("convergence", "final_depth", "consistency", "disocclusion"):
                self.assertIn(k, meta)


class FarDisparityTest(unittest.TestCase):
    def test_near_branch_unchanged(self):
        conv = 0.6
        d = conv + torch.linspace(0.0, 0.4, 100)
        out = stereo._compress_far_disparity(d, conv)
        self.assertTrue(torch.allclose(out, d, atol=1e-6))

    def test_far_branch_capped(self):
        conv = 0.6
        d = conv - torch.linspace(0.0, 10.0, 100)
        delta = stereo._compress_far_disparity(d, conv) - conv
        self.assertLessEqual(float(delta.min()), 0.0)
        self.assertGreater(float(delta.min()), -stereo.FAR_DISPARITY_LIMIT)

    def test_far_monotonic(self):
        conv = 0.5
        d = conv - torch.linspace(0.0, 5.0, 50)
        out = stereo._compress_far_disparity(d, conv)
        # farther input stays farther output (ordering preserved), just compressed
        self.assertTrue(torch.all(out[1:] <= out[:-1] + 1e-6))

    def test_zero_continuous(self):
        conv = 0.5
        d = torch.tensor([conv])
        out = stereo._compress_far_disparity(d, conv)
        self.assertAlmostEqual(float(out[0]), conv, places=6)

    def test_far_slope_value(self):
        self.assertEqual(stereo.DEPTH_EXPAND_FAR, 0.8)

    def test_weak_compression_preserves_detail(self):
        # A bookshelf on a far wall sits at moderate far distance; the weak cap
        # must leave its local depth nearly intact (near-linear).
        conv = 0.6
        u = 0.5
        out = stereo._compress_far_disparity(torch.tensor([conv - u]), conv)
        got = conv - float(out[0])
        self.assertGreater(got, u * 0.97)

    def test_synthesize_far_bounded(self):
        image = torch.rand(3, 64, 64)
        z = torch.linspace(0.5, 60.0, 64).view(1, 64).expand(64, 64).contiguous()
        _, _, meta = stereo.synthesize_stereo(image, z, strength=0.006, range_expand=True)
        delta = meta["final_depth"] - meta["convergence"]
        self.assertGreater(float(delta.min()), -stereo.FAR_DISPARITY_LIMIT - 1e-5)


class SubjectBandTest(unittest.TestCase):
    def _scene(self):
        h = w = 64
        z = torch.linspace(10.0, 50.0, w).view(1, w).expand(h, w).contiguous()
        fg = torch.zeros(h, w, dtype=torch.bool)
        fg[20:44, 20:44] = True
        z[20:44, 20:44] = torch.linspace(1.0, 1.3, 24).view(1, 24).expand(24, 24)
        return z, fg

    def test_subject_detail_expanded(self):
        z, fg = self._scene()
        d_sub = stereo._percentile_depth(z, fg)
        d_glob = stereo._percentile_depth(z)
        interior = self._interior(fg)
        span_sub = float(d_sub[interior].max() - d_sub[interior].min())
        span_glob = float(d_glob[interior].max() - d_glob[interior].min())
        self.assertGreater(span_sub, 0.8)
        self.assertLess(span_glob, 0.2)

    @staticmethod
    def _interior(fg):
        m = fg.float()[None, None]
        return (-torch.nn.functional.max_pool2d(-m, 3, stride=1, padding=1)[0, 0]) > 0.5

    def test_boundary_step_global_scale(self):
        # The silhouette step must stay at the global scale; the amplified
        # subject-band step is what widened the disocclusion halo.
        z, fg = self._scene()
        d = stereo._percentile_depth(z, fg)
        dg = stereo._percentile_depth(z)
        m = fg.float()[None, None]
        dil = torch.nn.functional.max_pool2d(m, 3, stride=1, padding=1)[0, 0] > 0.5
        dil2 = torch.nn.functional.max_pool2d(dil.float()[None, None], 3, stride=1, padding=1)[0, 0] > 0.5
        inner = self._interior(fg)          # 1px inside, past the feather
        outer = dil2 & ~dil                 # 2px outside, past the feather
        jump = float(d[inner].mean() - d[outer].mean())
        jump_glob = float(dg[inner].mean() - dg[outer].mean())
        self.assertGreater(jump, jump_glob * 0.8)
        self.assertLess(jump, jump_glob * 1.2)

    def test_no_mask_unchanged(self):
        z, _ = self._scene()
        self.assertTrue(torch.equal(stereo._percentile_depth(z),
                                    stereo._percentile_depth(z, None)))

    def test_background_gradient_kept(self):
        z, fg = self._scene()
        bg = stereo._percentile_depth(z, fg)[~fg]
        bg_glob = stereo._percentile_depth(z)[~fg]
        self.assertLess(float(bg.min()), 0.0)
        span = float(bg.max() - bg.min())
        span_glob = float(bg_glob.max() - bg_glob.min())
        self.assertGreater(span, span_glob * 0.9)
        self.assertLess(span, span_glob * 1.1)

    def test_flat_subject_collapses(self):
        z = torch.full((64, 64), 5.0)
        fg = torch.zeros(64, 64, dtype=torch.bool)
        fg[20:44, 20:44] = True
        z[fg] = 1.2
        d = stereo._percentile_depth(z, fg)
        self.assertTrue(torch.allclose(d, torch.full_like(d, 0.5)))


class ReliefTest(unittest.TestCase):
    def test_bump_direction(self):
        # A known gaussian bump: its analytic normals must integrate back to a
        # relief whose high-pass correlates with the bump (sign convention sane).
        h = w = 64
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        z = torch.exp(-(((xx - 32) ** 2 + (yy - 32) ** 2).float()) / (2 * 8.0 ** 2))
        zx = torch.zeros_like(z); zx[:, 1:-1] = (z[:, 2:] - z[:, :-2]) / 2
        zy = torch.zeros_like(z); zy[1:-1, :] = (z[2:, :] - z[:-2, :]) / 2
        n = torch.stack([-zx, -zy, torch.ones_like(z)], dim=-1)
        n = n / n.norm(dim=-1, keepdim=True)
        mask = torch.ones(h, w, dtype=torch.bool)
        D = depth_refine.relief_from_normal(n, mask)
        self.assertGreater(float(D[32, 32]), 0.0)
        hp = z - depth_refine._gauss_blur(z, 4.0)
        a, b = D.flatten(), hp.flatten()
        corr = ((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std())
        self.assertGreater(float(corr), 0.6)

    def test_nz_guard_no_nan(self):
        n = torch.zeros(32, 32, 3); n[..., 2] = 1.0
        n[10, 10, 2] = 0.0; n[10, 10, 0] = 1.0   # grazing pixel
        D = depth_refine.relief_from_normal(n, torch.ones(32, 32, dtype=torch.bool))
        self.assertTrue(torch.isfinite(D).all())

    def test_mask_zeroing(self):
        n = torch.zeros(32, 32, 3); n[..., 2] = 1.0; n[..., 0] = 0.1
        n = n / n.norm(dim=-1, keepdim=True)
        mask = torch.zeros(32, 32, dtype=torch.bool); mask[8:24, 8:24] = True
        D = depth_refine.relief_from_normal(n, mask)
        self.assertEqual(float(D[~mask].abs().max()), 0.0)

    def test_none_normal(self):
        self.assertIsNone(depth_refine.relief_from_normal(None))

    def test_synthesize_with_relief_runs(self):
        image = torch.rand(3, 64, 64)
        z = torch.linspace(1.0, 20.0, 64).view(1, 64).expand(64, 64).contiguous()
        fg = torch.zeros(64, 64, dtype=torch.bool); fg[20:44, 20:44] = True
        normal = torch.zeros(64, 64, 3); normal[..., 2] = 1.0
        left, right, meta = stereo.synthesize_stereo(
            image, z, strength=0.006, fg=fg, normal=normal)
        self.assertTrue(torch.isfinite(left).all())
        self.assertTrue(torch.isfinite(meta["final_depth"]).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)