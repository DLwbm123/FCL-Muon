import unittest
from types import SimpleNamespace

import torch

from .ssb_round2 import apply, server_step


class SecondSSBTests(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator().manual_seed(37)
        self.deltas = [torch.randn(7, 4, dtype=torch.float64, generator=self.generator) for _ in range(3)]
        self.sizes = [2, 5, 7]
        self.g = sum(d*n for d, n in zip(self.deltas, self.sizes, strict=True)) / sum(self.sizes)
        self.s = torch.linalg.svdvals(self.g)

    def step(self, mode):
        return server_step(self.deltas, self.sizes, mode)

    def test_shadow_preserves_legacy_aggregate_tensor(self):
        start = torch.zeros_like(self.g, dtype=torch.float32)
        proposal = self.g.float()
        pilot = SimpleNamespace(cfg={"server_round2": {"mode": "fedavg"}},
                                s={"sizes": self.sizes, "round": 0, "task": 0, "agg_B": [proposal],
                                   "round2_client_B": [[d.float()] for d in self.deltas]})
        apply(pilot, [start], True)
        self.assertIs(pilot.s["agg_B"][0], proposal)

    def test_top_flat_matches_fedavg_operator_norm(self):
        step, _ = self.step("ssb_top")
        torch.testing.assert_close(torch.linalg.svdvals(step), self.s[0].expand_as(self.s), rtol=1e-8, atol=0)

    def test_top_control_matches_frobenius_and_direction(self):
        step, _ = self.step("fedavg_top_norm")
        top, _ = self.step("ssb_top")
        torch.testing.assert_close(step.norm(), top.norm())
        torch.testing.assert_close(step / step.norm(), self.g / self.g.norm())

    def test_shrink_matches_old_flat_operator_norm(self):
        step, _ = self.step("fedavg_shrink")
        flat, _ = self.step("ssb_fro")
        torch.testing.assert_close(torch.linalg.matrix_norm(step, ord=2), torch.linalg.matrix_norm(flat, ord=2))
        torch.testing.assert_close(step / step.norm(), self.g / self.g.norm())

    def test_consensus_bounds(self):
        step, log = self.step("ssb_consensus")
        torch.testing.assert_close(step.norm(), self.g.norm())
        self.assertTrue(0 <= log["a_min"] <= log["a_q75"] <= 1)
        step, _ = self.step("ssb_consensus_top")
        top, _ = self.step("ssb_top")
        self.assertLessEqual(float(torch.linalg.matrix_norm(step, ord=2) - self.s[0]), 1e-12)
        self.assertLessEqual(float(step.norm() - top.norm()), 1e-12)

    def test_iid_limit(self):
        ds, sizes = [self.deltas[0]] * 3, self.sizes
        for a, b in (("ssb_consensus", "ssb_fro"), ("ssb_consensus_top", "ssb_top")):
            first, log = server_step(ds, sizes, a)
            second, _ = server_step(ds, sizes, b)
            torch.testing.assert_close(first, second)
            self.assertAlmostEqual(log["a_min"], 1, places=12)

    def test_partial_conflict(self):
        x = torch.diag(torch.tensor([3., 2.5, 0.], dtype=torch.float64))
        y = torch.diag(torch.tensor([0., 0., 1.], dtype=torch.float64))
        step, log = server_step([x+2*y, x-y], [1, 1], "ssb_consensus_top")
        torch.testing.assert_close(step.diag(), torch.tensor([3., 3., 1.], dtype=torch.float64))
        self.assertAlmostEqual(log["a_tail_med"], 1/3)

    def test_zero_update_has_finite_step_and_undefined_consensus(self):
        step, log = server_step([self.g, -self.g], [1, 1], "ssb_consensus_top")
        self.assertEqual(float(step.norm()), 0)
        self.assertIsNone(log["a_tail_med"])
