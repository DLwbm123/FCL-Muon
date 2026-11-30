import unittest

import torch

from .ssb import balanced_update, effective_rank


class ServerBalancingTests(unittest.TestCase):
    def test_default_returns_original_rounded_fedavg_tensor(self):
        start = torch.tensor([[0.11, -0.27], [0.06, 0.021]])
        proposal = torch.tensor([[0.13, -0.26], [0.059, 0.04]])
        got, state, _ = balanced_update(start, proposal, 1.0)
        self.assertIs(got, proposal)
        self.assertIsNone(state)

    def test_fedavg_step_control_preserves_direction(self):
        start = torch.tensor([[0.3, -1.4], [0.2, 0.7]])
        proposal = torch.tensor([[1.2, -2.8], [0.7, 0.5]])
        updated, state, step = balanced_update(start, proposal, 1.0, step_scale=0.6)
        expected = 0.6 * (proposal.double() - start.double())
        torch.testing.assert_close(step, expected, atol=0, rtol=0)
        torch.testing.assert_close(updated, (start.double() + expected).float(), atol=0, rtol=0)
        self.assertIsNone(state)

    def test_full_balance_on_active_support_and_same_norm(self):
        start = torch.zeros(5, 3, dtype=torch.float32)
        proposal = start.clone()
        proposal[0, 0], proposal[1, 1] = 9, 1
        got, _, step = balanced_update(start, proposal, 0.0)
        singular = torch.linalg.svdvals(step)
        torch.testing.assert_close(singular[:2], singular[0].expand(2))
        torch.testing.assert_close(singular[-1], torch.zeros_like(singular[-1]))
        torch.testing.assert_close(step.norm(), proposal.double().norm())
        torch.testing.assert_close(got.double().norm(), proposal.double().norm(), rtol=1e-6, atol=0)

    def test_zero_step_and_momentum(self):
        start = torch.eye(3)
        proposal = 2 * start
        _, state, _ = balanced_update(start, proposal, 0.5, 0.9)
        got, state2, step = balanced_update(proposal, proposal, 0.5, 0.9, state)
        self.assertIs(got, proposal)
        torch.testing.assert_close(state2, 0.9 * state)
        self.assertEqual(effective_rank(step), 0.0)
