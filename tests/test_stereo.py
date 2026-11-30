"""Pure-torch unit tests for the ImageXR stereo math (no ComfyUI runtime).

Run from the repo root:  py -3.10 tests/test_stereo.py
stereo.py / depth_refine.py import only torch, so they load without comfy_api.
"""
import os
import sys
import unittest
import importlib.util
import math
from unittest import mock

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
        self.assertEqual(stereo.DEPTH_NEAR_SLOPE, 3.0)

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
        self.assertEqual(stereo.DEPTH_FAR_SLOPE, 0.8)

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


class DepthReliefTest(unittest.TestCase):
    def _scene(self):
        h = w = 64
        z = torch.linspace(10.0, 50.0, w).view(1, w).expand(h, w).contiguous()
        fg = torch.zeros(h, w, dtype=torch.bool)
        fg[20:44, 20:44] = True
        yy, xx = torch.meshgrid(torch.arange(24), torch.arange(24), indexing="ij")
        bump = torch.exp(-(((xx - 12) ** 2 + (yy - 12) ** 2).float()) / (2 * 5.0 ** 2))
        z[20:44, 20:44] = 1.3 - 0.3 * bump
        return z, fg

    def test_relief_adds_subject_variation(self):
        z, fg = self._scene()
        base = stereo._percentile_depth(z)
        relief = depth_refine.relief_from_depth(z, fg)
        combined = base + stereo.DEPTH_RELIEF_GAIN * relief
        interior = fg[8:-8, 8:-8]
        self.assertGreater(float(combined[8:-8, 8:-8][interior].std()),
                           float(base[8:-8, 8:-8][interior].std()))

    def test_relief_fades_outside(self):
        z, fg = self._scene()
        relief = depth_refine.relief_from_depth(z, fg)
        self.assertAlmostEqual(float(relief[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(relief[-1, -1]), 0.0, places=6)

    def test_boundary_not_amplified(self):
        # The continuous base + feathered relief must not create a silhouette
        # cliff larger than the global map's own step (no halo / jaggies).
        z, fg = self._scene()
        base = stereo._percentile_depth(z)
        relief = depth_refine.relief_from_depth(z, fg)
        combined = base + stereo.DEPTH_RELIEF_GAIN * relief
        def maxgrad(t):
            return max(float((t[:, 1:] - t[:, :-1]).abs().max()),
                       float((t[1:, :] - t[:-1, :]).abs().max()))
        self.assertLess(maxgrad(combined), maxgrad(base) * 2.0 + 0.05)

    def test_no_mask_none(self):
        z, _ = self._scene()
        self.assertIsNone(depth_refine.relief_from_depth(z, None))

    def test_flat_subject_none(self):
        z = torch.full((64, 64), 5.0)
        fg = torch.zeros(64, 64, dtype=torch.bool)
        fg[20:44, 20:44] = True
        z[fg] = 1.2
        self.assertIsNone(depth_refine.relief_from_depth(z, fg))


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


class MetricParallaxTest(unittest.TestCase):
    def test_percentile_range_roundtrip(self):
        torch.manual_seed(5)
        z = torch.rand(64, 64) * 10.0 + 0.1
        d, lo, hi = stereo._percentile_depth_and_range(z)
        back = torch.exp(-(lo + d * (hi - lo)))
        inside = (d > 0.001) & (d < 0.999)
        self.assertTrue(torch.allclose(back[inside], z[inside], atol=1e-3))

    def test_shift_zero_at_convergence(self):
        d = torch.tensor([0.3, 0.5, 0.8])
        shift = stereo._metric_shift(
            d, torch.tensor(0.0), torch.tensor(2.0),
            convergence=0.5, focal_px=1000.0, baseline_mm=63.5,
            max_depth_m=100.0, span=1000,
        )
        self.assertLess(float(shift[0]), 0.0)
        self.assertAlmostEqual(float(shift[1]), 0.0, places=6)
        self.assertGreater(float(shift[2]), 0.0)

    def test_shift_is_capped(self):
        shift = stereo._metric_shift(
            torch.tensor([1.0]), torch.tensor(0.0), torch.tensor(10.0),
            convergence=0.0, focal_px=1000.0, baseline_mm=63.5,
            max_depth_m=100.0, span=1000,
        )
        self.assertAlmostEqual(float(shift[0]),
                               stereo.METRIC_MAX_SHIFT_FRAC * 1000, places=4)

    def test_mode_switch_and_meta(self):
        torch.manual_seed(6)
        h, w = 48, 64
        z = torch.full((h, w), 4.0)
        z[:, :32] = 1.0
        image = torch.rand(3, h, w)

        _, _, rel = stereo.synthesize_stereo(image, z, strength=0.006)
        self.assertEqual(rel["parallax"]["mode"], "relative")
        self.assertIsNone(rel["parallax"]["max_shift_px"])

        left, right, met = stereo.synthesize_stereo(
            image, z, strength=0.006, focal_px=100.0, baseline_mm=63.5)
        self.assertEqual(met["parallax"]["mode"], "metric")
        self.assertAlmostEqual(met["parallax"]["focal_px"], 100.0)
        self.assertIsNotNone(met["parallax"]["max_shift_px"])
        self.assertFalse(torch.equal(left, right))

    def test_zero_baseline_keeps_relative(self):
        torch.manual_seed(7)
        z = torch.rand(32, 48) * 5.0 + 0.5
        image = torch.rand(3, 32, 48)
        _, _, meta = stereo.synthesize_stereo(
            image, z, strength=0.006, focal_px=800.0, baseline_mm=0.0)
        self.assertEqual(meta["parallax"]["mode"], "relative")

    def test_metric_shift_reaches_raised_cap(self):
        h, w = 96, 128
        z = torch.full((h, w), 10.0)
        z[:, : w // 2] = 0.5
        torch.manual_seed(21)
        image = torch.rand(3, h, w)
        _, _, meta = stereo.synthesize_stereo(
            image, z, focal_px=1000.0, baseline_mm=63.5, screen_distance_m=1.0)
        cap = stereo.METRIC_MAX_SHIFT_FRAC * min(h, w)
        self.assertGreater(meta["parallax"]["max_shift_px"], cap * 0.9)
        self.assertLessEqual(meta["parallax"]["max_shift_px"], cap + 1e-3)

    def test_metric_ignores_range_expand(self):
        torch.manual_seed(8)
        h, w = 48, 64
        z = torch.full((h, w), 5.0)
        z[:, 32:] = 1.0
        image = torch.rand(3, h, w)
        _, _, on = stereo.synthesize_stereo(
            image, z, strength=0.006, focal_px=100.0, baseline_mm=63.5,
            range_expand=True)
        _, _, off = stereo.synthesize_stereo(
            image, z, strength=0.006, focal_px=100.0, baseline_mm=63.5,
            range_expand=False)
        self.assertTrue(on["parallax"]["range_expand_skipped"])
        self.assertFalse(off["parallax"]["range_expand_skipped"])
        self.assertTrue(torch.equal(on["final_depth"], off["final_depth"]))
        # The depth axis stays inside the normalized range (no expansion).
        self.assertGreaterEqual(float(on["final_depth"].min()), -1e-5)
        self.assertLessEqual(float(on["final_depth"].max()), 1.0 + 1e-5)

        # Relative mode still applies the expansion.
        _, _, rel_on = stereo.synthesize_stereo(
            image, z, strength=0.006, range_expand=True)
        _, _, rel_off = stereo.synthesize_stereo(
            image, z, strength=0.006, range_expand=False)
        self.assertFalse(torch.equal(rel_on["final_depth"], rel_off["final_depth"]))

    def test_metric_uniform_depth_no_shift(self):
        torch.manual_seed(9)
        z = torch.full((32, 48), 2.0)
        image = torch.rand(3, 32, 48)
        left, right, meta = stereo.synthesize_stereo(
            image, z, focal_px=100.0, baseline_mm=63.5, range_expand=True)
        self.assertAlmostEqual(meta["parallax"]["max_shift_px"], 0.0, places=6)
        self.assertTrue(torch.equal(left, right))

    def test_metric_display_contract_auto(self):
        torch.manual_seed(13)
        z = torch.full((32, 48), 2.0)
        image = torch.rand(3, 32, 48)
        _, _, meta = stereo.synthesize_stereo(
            image, z, focal_px=100.0, baseline_mm=63.5)
        self.assertEqual(meta["parallax"]["mode"], "metric")
        self.assertAlmostEqual(meta["display"]["distance_m"], 2.0, places=5)
        self.assertAlmostEqual(meta["display"]["focal_px"], 100.0)
        self.assertAlmostEqual(meta["display"]["fov_h_deg"],
                               math.degrees(2 * math.atan(48 / 200.0)), places=4)
        self.assertAlmostEqual(meta["display"]["fov_v_deg"],
                               math.degrees(2 * math.atan(32 / 200.0)), places=4)

    def test_metric_auto_distance_clamped(self):
        torch.manual_seed(14)
        z = torch.full((32, 48), 20.0)
        image = torch.rand(3, 32, 48)
        _, _, meta = stereo.synthesize_stereo(
            image, z, focal_px=100.0, baseline_mm=63.5)
        self.assertAlmostEqual(meta["display"]["distance_m"],
                               stereo.SCREEN_DISTANCE_AUTO_MAX_M, places=5)

    def test_metric_manual_distance(self):
        torch.manual_seed(15)
        z = torch.full((32, 48), 2.0)
        image = torch.rand(3, 32, 48)
        _, _, meta = stereo.synthesize_stereo(
            image, z, focal_px=100.0, baseline_mm=63.5, screen_distance_m=1.0)
        self.assertAlmostEqual(meta["display"]["distance_m"], 1.0)
        # Uniform depth: every pixel sits at 2 m, the plane at 1 m, so the whole
        # image gets one constant (non-zero) shift.
        self.assertGreater(float(meta["parallax"]["max_shift_px"]), 0.0)

    def test_legacy_has_no_display_contract(self):
        torch.manual_seed(16)
        z = 1.0 + 8.0 * torch.rand(32, 48)
        image = torch.rand(3, 32, 48)
        _, _, meta = stereo.synthesize_stereo(image, z)
        self.assertIsNone(meta["display"])
        self.assertEqual(meta["parallax"]["mode"], "relative")


class NearestAxisTest(unittest.TestCase):
    def test_horizontal_indices(self):
        valid = torch.tensor([[False, False, True, False, False, True]])
        lo, dl, hi, dh = stereo._nearest_axis(valid, 1)
        self.assertEqual(lo.tolist(), [[-1, -1, 2, 2, 2, 5]])
        self.assertEqual(hi.tolist(), [[2, 2, 2, 5, 5, 5]])
        self.assertEqual(dl.tolist(), [[6.0, 6.0, 0.0, 1.0, 2.0, 0.0]])
        self.assertEqual(dh.tolist(), [[2.0, 1.0, 0.0, 2.0, 1.0, 0.0]])

    def test_vertical_axis(self):
        valid = torch.tensor([[True], [False], [False], [True]])
        lo, dl, hi, dh = stereo._nearest_axis(valid, 0)
        self.assertEqual(lo.tolist(), [[0], [0], [0], [3]])
        self.assertEqual(hi.tolist(), [[0], [3], [3], [3]])
        self.assertEqual(dl.tolist(), [[0.0], [1.0], [2.0], [0.0]])
        self.assertEqual(dh.tolist(), [[0.0], [2.0], [1.0], [0.0]])

    def test_all_invalid(self):
        valid = torch.zeros(3, 4, dtype=torch.bool)
        lo, dl, hi, dh = stereo._nearest_axis(valid, 1)
        self.assertEqual(int(lo.max()), -1)
        self.assertEqual(int(hi.min()), 4)
        self.assertTrue(bool((dl == 4.0).all()))
        self.assertTrue(bool((dh == 4.0).all()))

    def test_single_pixel_axis(self):
        valid = torch.tensor([[True], [False]])
        lo, dl, hi, dh = stereo._nearest_axis(valid, 1)
        self.assertEqual(lo.tolist(), [[0], [-1]])
        self.assertEqual(hi.tolist(), [[0], [1]])


class HoleFillTest(unittest.TestCase):
    def test_farther_side_wins(self):
        warped = torch.zeros(3, 1, 6)
        warped[:, 0, :3] = 0.2
        warped[:, 0, 3:] = 0.8
        valid = torch.tensor([[True, True, False, True, True, True]])
        depth = torch.tensor([[0.1, 0.1, 0.0, 0.9, 0.9, 0.9]])
        out = stereo._fill_disocclusion(warped, valid, depth)
        self.assertTrue(torch.allclose(out[:, 0, 2], torch.full((3,), 0.2)))

    def test_equal_background_blends_by_distance(self):
        warped = torch.zeros(3, 1, 5)
        warped[:, 0, 4] = 1.0
        valid = torch.tensor([[True, False, False, False, True]])
        depth = torch.tensor([[0.1, 0.0, 0.0, 0.0, 0.1]])
        out = stereo._fill_disocclusion(warped, valid, depth)
        self.assertAlmostEqual(float(out[0, 0, 2]), 0.5, places=6)
        self.assertAlmostEqual(float(out[0, 0, 1]), 1.0 / 3.0, places=5)

    def test_single_side(self):
        warped = torch.zeros(3, 1, 3)
        warped[:, 0, 1:] = 0.7
        valid = torch.tensor([[False, True, True]])
        depth = torch.tensor([[0.0, 0.2, 0.2]])
        out = stereo._fill_disocclusion(warped, valid, depth)
        self.assertTrue(torch.allclose(out[:, 0, 0], torch.full((3,), 0.7)))

    def test_no_valid_row_keeps_identity(self):
        warped = torch.rand(3, 1, 4)
        valid = torch.zeros(1, 4, dtype=torch.bool)
        depth = torch.zeros(1, 4)
        out = stereo._fill_disocclusion(warped, valid, depth)
        self.assertTrue(torch.equal(out, warped))

    def test_vertical_only_fill(self):
        # The hole row has no valid pixel on either side; only the rows above
        # and below can supply the background.
        warped = torch.full((3, 3, 3), 0.1)
        warped[:, 0, :] = 0.9
        warped[:, 2, :] = 0.9
        valid = torch.tensor([[True, True, True],
                              [False, False, False],
                              [True, True, True]])
        depth = torch.full((3, 3), 0.2)
        out = stereo._fill_disocclusion(warped, valid, depth)
        self.assertTrue(torch.allclose(out[:, 1, :], torch.full((3, 3), 0.9),
                                       atol=1e-6))

    def test_quad_depth_far_wins(self):
        # The candidate above is the occluder (nearer, bright); the other three
        # are background. Only the background may be painted into the hole.
        warped = torch.full((3, 3, 3), 0.2)
        warped[:, 0, :] = 1.0
        valid = torch.tensor([[True, True, True],
                              [True, False, True],
                              [True, True, True]])
        depth = torch.tensor([[0.9, 0.9, 0.9],
                              [0.1, 0.0, 0.1],
                              [0.1, 0.1, 0.1]])
        out = stereo._fill_disocclusion(warped, valid, depth)
        self.assertTrue(torch.allclose(out[:, 1, 1], torch.full((3,), 0.2),
                                       atol=1e-6))

    def test_far_candidate_dropped(self):
        # A side five times farther than the closest one must not pull the
        # fill; the near side alone closes the band.
        warped = torch.full((3, 1, 7), 0.5)
        warped[:, 0, 0] = 0.0
        warped[:, 0, 6] = 1.0
        valid = torch.tensor([[True, False, False, False, False, False, True]])
        depth = torch.full((1, 7), 0.1)
        out = stereo._fill_disocclusion(warped, valid, depth)
        self.assertAlmostEqual(float(out[0, 0, 1]), 0.0, places=6)
        self.assertAlmostEqual(float(out[0, 0, 5]), 1.0, places=6)

    def test_structure_prefers_horizontal(self):
        # Horizontal bands: the colour only changes between rows, so the fill
        # must extend along the row. Without the guide the two vertical
        # candidates pull the result towards their average.
        rows = torch.tensor([0.0, 0.1, 0.3, 0.9, 1.0])
        guide = rows.view(1, 5, 1).expand(3, 5, 5).contiguous()
        warped = guide.clone()
        valid = torch.ones(5, 5, dtype=torch.bool)
        valid[2, 2] = False
        depth = torch.full((5, 5), 0.2)
        out = stereo._fill_disocclusion(warped, valid, depth, guide=guide)
        self.assertLess(float(out[0, 2, 2]), 0.37)

    def test_valid_pixels_untouched(self):
        warped = torch.rand(3, 4, 6)
        valid = torch.rand(4, 6) > 0.5
        valid[0, 0] = True
        depth = torch.rand(4, 6)
        out = stereo._fill_disocclusion(warped, valid, depth, guide=warped)
        self.assertTrue(torch.equal(out[:, valid], warped[:, valid]))

    def test_warp_fills_hole_with_background(self):
        h, w = 32, 256
        d = torch.zeros(h, w)
        d[:, 128:] = 1.0                    # near right half
        image = torch.zeros(3, h, w)
        image[..., :128] = 0.2               # far half is dark
        image[..., 128:] = 0.9               # near half is bright
        edgeW = stereo._edge_fade(w, d.device)
        left, _, masks = stereo._warp_eyes(
            image, d, strength=0.2, conv=0.0, edgeW=edgeW,
            edge_map=torch.zeros(h, w))
        hole = ~masks["left_valid"]
        self.assertTrue(bool(hole.any()))
        # The exposed band sits on the far side; the fill must take that dark
        # background instead of the identity-sampled bright foreground.
        self.assertTrue(bool((left[:, hole] < 0.5).all()))


class MultiscaleFillTest(unittest.TestCase):
    def _scene(self, h=64, w=300, left=100, right=200):
        warped = torch.full((3, h, w), 1.0)
        warped[..., :left] = 0.2
        warped[..., right:] = 0.2
        valid = torch.ones(h, w, dtype=torch.bool)
        valid[:, left:right] = False
        depth = torch.full((h, w), 0.1)
        return warped, valid, depth

    def test_hole_band_distance(self):
        valid = torch.ones(9, 9, dtype=torch.bool)
        valid[:, 3:6] = False
        band = stereo._hole_band(valid)
        self.assertEqual(float(band[4, 3]), 1.0)
        self.assertEqual(float(band[4, 4]), 2.0)
        self.assertEqual(float(band[0, 0]), 0.0)

    def test_wide_band_routes_to_multiscale(self):
        warped, valid, depth = self._scene()
        with mock.patch.object(stereo, "_fill_multiscale",
                               wraps=stereo._fill_multiscale) as spy:
            stereo._fill_holes(warped, valid, depth)
        self.assertTrue(spy.called)

    def test_narrow_band_stays_single_pass(self):
        warped, valid, depth = self._scene(left=140, right=160)
        with mock.patch.object(stereo, "_fill_multiscale",
                               wraps=stereo._fill_multiscale) as spy:
            stereo._fill_holes(warped, valid, depth)
        self.assertFalse(spy.called)

    def test_multiscale_fills_wide_band(self):
        warped, valid, depth = self._scene()
        out = stereo._fill_holes(warped, valid, depth, guide=warped)
        want = torch.full((3, 64, 100), 0.2)
        self.assertTrue(torch.allclose(out[:, :, 100:200], want, atol=1e-5))

    def test_multiscale_matches_single_on_ramp(self):
        # A linear ramp is reproduced by both paths; the coarse levels must not
        # shift the result.
        h, w = 64, 300
        ramp = torch.linspace(0.0, 1.0, w).view(1, 1, w).expand(3, h, w).contiguous()
        valid = torch.ones(h, w, dtype=torch.bool)
        valid[:, 100:200] = False
        depth = torch.full((h, w), 0.2)
        single = stereo._fill_disocclusion(ramp, valid, depth, guide=ramp)
        multi = stereo._fill_holes(ramp, valid, depth, guide=ramp)
        self.assertTrue(torch.allclose(single, multi, atol=0.05))


class AlphaWarpTest(unittest.TestCase):
    def _scene(self):
        h, w = 32, 64
        alpha = torch.zeros(h, w)
        alpha[:, 32:] = 1.0
        image = torch.zeros(3, h, w)
        image[0] = alpha                # red channel mirrors the alpha
        z = torch.full((h, w), 5.0)
        z[:, 32:] = 1.0
        return image, z, alpha

    def test_alpha_follows_rgb_warp(self):
        image, z, alpha = self._scene()
        left, right, meta = stereo.synthesize_stereo(
            image, z, strength=0.1, alpha=alpha, range_expand=False)
        self.assertTrue(torch.allclose(meta["alpha_left"][0], left[0], atol=1e-6))
        self.assertTrue(torch.allclose(meta["alpha_right"][0], right[0], atol=1e-6))

    def test_alpha_follows_rgb_with_holes(self):
        image, z, alpha = self._scene()
        left, _, meta = stereo.synthesize_stereo(
            image, z, strength=0.2, alpha=alpha, range_expand=False)
        self.assertTrue(torch.allclose(meta["alpha_left"][0], left[0], atol=1e-6))

    def test_alpha_moves_with_parallax(self):
        image, z, alpha = self._scene()
        _, _, meta = stereo.synthesize_stereo(
            image, z, strength=0.1, alpha=alpha, range_expand=False)
        self.assertFalse(torch.equal(meta["alpha_left"], alpha))
        self.assertFalse(torch.equal(meta["alpha_left"], meta["alpha_right"]))

    def test_no_alpha_key_without_input(self):
        image, z, _ = self._scene()
        _, _, meta = stereo.synthesize_stereo(image, z, strength=0.01)
        self.assertNotIn("alpha_left", meta)


class VirtualRouteTest(unittest.TestCase):
    def test_virtual_depth_endpoints(self):
        d = torch.tensor([0.0, 0.5, 1.0])
        z = stereo._virtual_depth(d, convergence=0.5, screen_m=1.0,
                                  near_m=0.3, far_m=10.0)
        self.assertAlmostEqual(float(z[1]), 1.0, places=5)
        self.assertAlmostEqual(float(z[2]), 0.3, places=5)
        self.assertAlmostEqual(float(z[0]), 10.0, places=5)

    def test_virtual_depth_monotonic(self):
        d = torch.linspace(0.0, 1.0, 101)
        z = stereo._virtual_depth(d, 0.6, 1.0, 0.3, 10.0)
        self.assertTrue(bool((z[1:] <= z[:-1] + 1e-6).all()))

    def test_viewer_focal_matches_default_frame(self):
        # Portrait: 1.13 m high at 1 m -> f = H / 1.13.
        self.assertAlmostEqual(stereo._viewer_default_focal(1000, 750), 1000 / 1.13, places=5)
        # 16:9 landscape: width capped at 1.6 m -> screen height 0.9 m -> f = H / 0.9.
        self.assertAlmostEqual(stereo._viewer_default_focal(900, 1600), 1000.0, places=5)

    def test_route_b_meta(self):
        torch.manual_seed(10)
        h, w = 48, 64
        z = torch.full((h, w), 5.0)
        z[:, 32:] = 1.0
        image = torch.rand(3, h, w)
        _, _, meta = stereo.synthesize_stereo(
            image, z, baseline_mm=63.5, focal_px=None,
            screen_distance_m=1.0, virtual_near_m=0.3, virtual_far_m=10.0)
        self.assertEqual(meta["parallax"]["mode"], "virtual_metric")
        self.assertIsNotNone(meta["display"])
        self.assertAlmostEqual(meta["display"]["distance_m"], 1.0)
        self.assertGreater(meta["display"]["focal_px"], 0.0)
        self.assertIsNone(meta["parallax"]["focal_px"])
        self.assertTrue(meta["parallax"]["range_expand_skipped"])
        self.assertGreater(float(meta["parallax"]["max_shift_px"]), 0.0)
        # No-focal route mirrors the viewer's default frame: 1.13 m high at 1 m.
        self.assertAlmostEqual(meta["display"]["fov_v_deg"],
                               math.degrees(2 * math.atan(1.13 / 2.0)), places=2)

    def test_route_b_manual_screen_distance(self):
        torch.manual_seed(12)
        z = 1.0 + 8.0 * torch.rand(32, 48)
        image = torch.rand(3, 32, 48)
        _, _, near = stereo.synthesize_stereo(
            image, z, baseline_mm=63.5, screen_distance_m=1.0)
        _, _, far = stereo.synthesize_stereo(
            image, z, baseline_mm=63.5, screen_distance_m=2.0)
        self.assertAlmostEqual(near["display"]["distance_m"], 1.0)
        self.assertAlmostEqual(far["display"]["distance_m"], 2.0)
        self.assertNotEqual(near["parallax"]["max_shift_px"],
                            far["parallax"]["max_shift_px"])


class JumpToleranceTest(unittest.TestCase):
    def test_floor_and_ceiling(self):
        self.assertAlmostEqual(stereo._jump_tolerance(0.0), stereo.ROOT_JUMP_MIN_PX)
        self.assertAlmostEqual(stereo._jump_tolerance(4.0), stereo.ROOT_JUMP_MIN_PX)
        self.assertAlmostEqual(stereo._jump_tolerance(20.0), 5.0)
        self.assertAlmostEqual(stereo._jump_tolerance(1000.0), stereo.ROOT_JUMP_MAX_PX)

    def test_ceiling_covers_hd_metric_shift(self):
        # 1080p at the metric shift cap must stay under the trust ceiling;
        # otherwise valid contour ramps are rejected as discontinuities.
        shift = stereo.METRIC_MAX_SHIFT_FRAC * 1080
        self.assertLess(stereo._jump_tolerance(shift), stereo.ROOT_JUMP_MAX_PX)

    def test_meta_reports_tolerance(self):
        torch.manual_seed(17)
        z = 1.0 + 8.0 * torch.rand(32, 48)
        image = torch.rand(3, 32, 48)
        _, _, meta = stereo.synthesize_stereo(image, z, strength=0.006)
        tol = meta["parallax"]["jump_tol_px"]
        self.assertGreaterEqual(tol, stereo.ROOT_JUMP_MIN_PX)
        self.assertLessEqual(tol, stereo.ROOT_JUMP_MAX_PX)
        self.assertIn("jump_tol_relaxed", meta["parallax"])

    def test_noise_budget_caps_holes(self):
        torch.manual_seed(18)
        z = 1.0 + 8.0 * torch.rand(384, 512)
        image = torch.rand(3, 384, 512)
        _, _, meta = stereo.synthesize_stereo(
            image, z, strength=0.03, depth_processing=False)
        self.assertTrue(meta["parallax"]["jump_tol_relaxed"])
        self.assertLess(meta["consistency"]["hole_pct"], 20.0)


class WarpBlockBudgetTest(unittest.TestCase):
    def test_element_budget_shrinks_rows(self):
        h, w = 512, 1024
        a = torch.zeros(h, w)
        a[:64] = 40.0
        budget = 1 << 20
        r1, reach = stereo._scan_block_rows(h, w, 0, a, h, budget)
        scan_width = 2 * reach + 1
        self.assertGreaterEqual(r1, 1)
        self.assertLessEqual(r1 * w * scan_width, budget)

    def test_small_shift_keeps_column_budget(self):
        a = torch.zeros(512, 1024)
        r1, _ = stereo._scan_block_rows(512, 1024, 0, a, 100, 1 << 20)
        self.assertEqual(r1, 100)


class ModelReleaseTest(unittest.TestCase):
    def test_release_to_cpu_moves_module(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        spec = importlib.util.spec_from_file_location(
            "imagexr_depth_base", os.path.join(root, "depth", "base.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod   # dataclasses resolve their module here
        spec.loader.exec_module(mod)
        model = torch.nn.Linear(2, 2)
        mod.release_to_cpu(model)
        self.assertEqual(next(model.parameters()).device.type, "cpu")


class RangeShapeTest(unittest.TestCase):
    def _scene(self):
        torch.manual_seed(21)
        h = w = 64
        z = torch.full((h, w), 5.0)
        z[16:48, 16:48] = 1.5
        image = torch.rand(3, h, w)
        fg = torch.zeros(h, w, dtype=torch.bool)
        fg[16:48, 16:48] = True
        return image, z, fg

    def test_subject_mean_sits_on_plane(self):
        image, z, fg = self._scene()
        _, _, meta = stereo.synthesize_stereo(
            image, z, strength=0.006, fg=fg, range_expand=True)
        delta = float(meta["final_depth"][fg].mean()) - meta["convergence"]
        self.assertAlmostEqual(delta, 0.0, delta=0.02)

    def test_range_expand_off_keeps_axis(self):
        image, z, _ = self._scene()
        _, _, meta = stereo.synthesize_stereo(
            image, z, strength=0.006, range_expand=False)
        d = meta["final_depth"]
        self.assertGreaterEqual(float(d.min()), -0.01)
        self.assertLessEqual(float(d.max()), 1.01)


class ConvergenceTest(unittest.TestCase):
    def test_auto_convergence_subject_median(self):
        torch.manual_seed(22)
        z = torch.full((64, 64), 5.0)
        z[16:48, 16:48] = 1.5
        fg = torch.zeros(64, 64, dtype=torch.bool)
        fg[16:48, 16:48] = True
        d = stereo._percentile_depth(z)
        want = min(float(stereo._safe_quantile(d[fg], 0.5)), 0.95)
        got = stereo.auto_convergence(z, stereo.auto_max_depth_m(z), fg)
        self.assertAlmostEqual(got, want, places=5)

    def test_subject_median_falls_back_to_p20(self):
        d = torch.linspace(0.0, 1.0, 64 * 64).reshape(64, 64)
        fg = torch.zeros(64, 64, dtype=torch.bool)
        fg[0, 0] = True
        got = stereo._subject_median(d, fg)
        want = float(stereo._safe_quantile(d, 0.20))
        self.assertAlmostEqual(got, want, places=5)

    def test_subject_median_cap(self):
        d = torch.full((32, 32), 0.99)
        d[0, 0] = 0.5
        fg = torch.ones(32, 32, dtype=torch.bool)
        self.assertLessEqual(stereo._subject_median(d, fg), 0.95)


class LargeFrameSmokeTest(unittest.TestCase):
    def test_720p_smoke(self):
        torch.manual_seed(23)
        h, w = 720, 1280
        z = 1.0 + 8.0 * torch.rand(h, w)
        image = torch.rand(3, h, w)
        left, right, meta = stereo.synthesize_stereo(
            image, z, strength=0.006, depth_processing=False)
        self.assertEqual(tuple(left.shape), (3, h, w))
        self.assertEqual(tuple(right.shape), (3, h, w))
        self.assertTrue(torch.isfinite(left).all())
        self.assertIn("jump_tol_px", meta["parallax"])


if __name__ == "__main__":
    unittest.main(verbosity=2)