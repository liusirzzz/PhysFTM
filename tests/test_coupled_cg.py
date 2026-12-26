"""CPU regression tests for sparse core CG. Run python tests/test_coupled_cg.py."""

from functools import reduce
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from physftm.rkhs.core_solvers import _cg_solve
from physftm.solvers.shared_basis import (
    solve_shared_basis_multichannel_core_2d_from_sparse_mask as solve_2d,
    solve_shared_basis_multichannel_core_3d_from_sparse_mask as solve_3d,
)


def direct_solve(factors, values, weights, ridge, beta, penalty):
    """Assemble the complete regularized normal matrix for one channel."""
    design = reduce(torch.kron, factors)
    times, rank = values.shape[0], design.shape[1]
    eye_t = torch.eye(times, dtype=values.dtype)
    eye_r = torch.eye(rank, dtype=values.dtype)
    diff = torch.diff(eye_t, dim=0)
    regularizer = ridge * eye_r
    if len(factors) == 2:
        # Include the existing 2D diagonal stabilization in the reference.
        regularizer += (1e-8 * (1 + beta)) * eye_r + penalty.diag()
    blocks, rhs = [], []
    for y, w in zip(values.flatten(1), weights.flatten(1)):
        observed = w > 0
        rows = design[observed]
        blocks.append(rows.T @ (w[observed, None] * rows) + regularizer)
        rhs.append(rows.T @ (w[observed] * y[observed]))
    normal = torch.block_diag(*blocks) + beta * torch.kron(diff.T @ diff, eye_r)
    return torch.linalg.solve(normal, torch.cat(rhs)).reshape(times, rank)


class CoreSolveTest(unittest.TestCase):
    def test_against_direct_solve(self):
        for ndim in (2, 3):
            for beta in (0.0, 0.4):
                with self.subTest(ndim=ndim, beta=beta):
                    self.check_case(ndim, beta)

    def check_case(self, ndim, beta):
        rng = torch.Generator().manual_seed(42)
        dtype = torch.float64
        shape = (3, 2, 2)[:ndim]
        factors = tuple(
            torch.randn(n, 2, generator=rng, dtype=dtype) for n in shape
        )
        scale = torch.tensor([1.0, 1e-10], dtype=dtype)
        y = torch.randn(2, 3, *shape, 2, generator=rng, dtype=dtype) * scale
        # Shared masks in 2D, channel-specific masks in 3D.
        mask = torch.ones(2, 3, *shape, ndim - 1, dtype=dtype)
        mask[0, 1] = 0  # a fully missing interior frame
        mask[1, :, 0] = 0
        mask[0, 0, 1] = 0.5
        if ndim == 3:
            mask[1, 2, ..., 1] = 0
        y = y.masked_fill(mask == 0, float("nan"))
        penalty = torch.linspace(0.01, 0.04, 4, dtype=dtype)
        ridge = 0.3
        options = dict(diag_penalty=penalty) if ndim == 2 else {}
        solver = solve_2d if ndim == 2 else solve_3d
        initial = None
        if ndim == 3:
            initial = torch.randn(2, 3, 2, 2, 2, 2, generator=rng, dtype=dtype)
            initial *= scale.view(1, 1, 2, 1, 1, 1)
        core = solver(
            basis=None,
            y=y,
            mask=mask,
            coord_uniques=tuple(torch.arange(n) for n in shape),
            rank=(2, 2, 1) if ndim == 2 else (2, 2, 2),
            lambda_ridge=ridge,
            beta_tv=beta,
            max_cg_iter=100,
            cg_tol=1e-12,
            initial_core=initial,
            precomputed_basis=factors,
            **options,
        )
        for batch in range(2):
            for channel in range(2):
                expected = direct_solve(
                    factors,
                    y[batch, ..., channel],
                    mask.expand_as(y)[batch, ..., channel],
                    ridge,
                    beta,
                    penalty,
                )
                actual = core[batch, :, channel].flatten(1)
                torch.testing.assert_close(
                    actual / scale[channel],
                    expected / scale[channel],
                    atol=1e-10,
                    rtol=1e-10,
                )

    def test_uncoupled_frames_keep_independent_steps(self):
        diagonal = torch.tensor([1.0, 3.0, 7.0], dtype=torch.float64).view(1, 3, 1)
        rhs = torch.ones_like(diagonal)
        solved = _cg_solve(lambda x: diagonal * x, rhs, max_iter=1)
        torch.testing.assert_close(solved, rhs / diagonal)


if __name__ == "__main__":
    unittest.main()
