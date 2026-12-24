import pathlib
import sys
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from library_models import residual_orthogonality_loss


class ResidualOrthogonalityTests(unittest.TestCase):
    def test_original_penalizes_only_positive_similarity(self):
        pre = torch.tensor([[1.0, 0.0, 0.0]] * 3)
        pos = torch.tensor([[0.0, 1.0, 0.0]] * 3)
        neg = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
        loss = residual_orthogonality_loss(pre, pos, neg)
        torch.testing.assert_close(loss, torch.tensor(1.0 / 3.0))

    def test_projection_removes_pre_direction(self):
        pre = torch.tensor([[1.0, 0.0, 0.0]])
        pos = torch.tensor([[5.0, 1.0, 0.0]])
        neg = torch.tensor([[-3.0, 1.0, 0.0]])
        torch.testing.assert_close(residual_orthogonality_loss(pre, pos, neg), torch.tensor(1.0))

    def test_zero_vectors_produce_finite_loss(self):
        x = torch.zeros(1, 3)
        self.assertTrue(torch.isfinite(residual_orthogonality_loss(x, x, x)).item())

    def test_squared_cosine_penalizes_both_directions(self):
        pre = torch.tensor([[1.0, 0.0, 0.0]] * 3)
        pos = torch.tensor([[0.0, 1.0, 0.0]] * 3)
        neg = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
        loss = residual_orthogonality_loss(pre, pos, neg, objective='squared_cosine')
        torch.testing.assert_close(loss, torch.tensor(2.0 / 3.0))

    def test_unknown_objective_is_rejected(self):
        x = torch.zeros(1, 3)
        with self.assertRaisesRegex(ValueError, 'Unknown residual orthogonality objective'):
            residual_orthogonality_loss(x, x, x, objective='unknown')

    def test_default_matches_original_loss_and_gradients(self):
        pre = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)
        pos = torch.tensor([[2.0, -1.0, 4.0]], requires_grad=True)
        neg = torch.tensor([[-2.0, 3.0, 1.0]], requires_grad=True)
        p = pre.detach()
        p_sq = (p * p).sum(dim=-1, keepdim=True) + 1e-8
        pos_residual = pos - (pos * p).sum(dim=-1, keepdim=True) / p_sq * p
        neg_residual = neg - (neg * p).sum(dim=-1, keepdim=True) / p_sq * p
        original = F.relu(F.cosine_similarity(pos_residual, neg_residual, dim=-1, eps=1e-8)).mean()
        actual = residual_orthogonality_loss(pre, pos, neg)
        torch.testing.assert_close(actual, original, rtol=0, atol=0)
        expected_grads = torch.autograd.grad(original, (pos, neg), retain_graph=True)
        actual_grads = torch.autograd.grad(actual, (pos, neg))
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)

    def test_squared_cosine_gradients_are_finite_and_pre_is_detached(self):
        pre = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)
        pos = torch.tensor([[2.0, -1.0, 4.0]], requires_grad=True)
        neg = torch.tensor([[-2.0, 3.0, 1.0]], requires_grad=True)
        residual_orthogonality_loss(pre, pos, neg, objective='squared_cosine').backward()
        self.assertIsNone(pre.grad)
        self.assertTrue(torch.isfinite(pos.grad).all().item())
        self.assertTrue(torch.isfinite(neg.grad).all().item())


if __name__ == "__main__":
    unittest.main()
