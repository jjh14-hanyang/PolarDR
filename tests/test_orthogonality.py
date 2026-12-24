import pathlib
import sys
import unittest

import torch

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


if __name__ == "__main__":
    unittest.main()
