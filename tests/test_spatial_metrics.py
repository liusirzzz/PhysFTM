"""CPU regression tests for full-field spatial training metrics."""

import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from physftm.training.evaluation import evaluate


class FixedDecoder(torch.nn.Module):
    def dense_decode(self, batch_ind, ind_input):
        return ind_input[batch_ind]


class SpatialMetricsTest(unittest.TestCase):
    def setUp(self):
        self.pred = torch.tensor([[0., 0.], [1., 0.], [0., -2.]]).view(3, 1, 1, 1, 2)
        self.stats = dict(
            norm_mode="channelwise_zscore", data_mean=[1., -2.], data_std=[2., 3.]
        )

    def score(self, indices, batch_size, distributed=False):
        target = torch.zeros_like(self.pred[indices])
        # The dense scoring domain includes positions outside the training mask.
        dataset = TensorDataset(target, torch.zeros_like(target), indices)
        model = FixedDecoder()
        if distributed:
            model = torch.nn.ModuleDict({"module": model})
        return evaluate(
            model, DataLoader(dataset, batch_size=batch_size), self.pred,
            {"distributed": distributed}, "cpu", self.stats,
        )

    def check_metrics(self, scores):
        # Physical targets are [1, -2] per row. Nonzero errors are 2 and -6.
        rmse, mae, rel_l2 = scores
        self.assertAlmostEqual(rmse, math.sqrt(40 / 6))
        self.assertAlmostEqual(mae, 8 / 6)
        self.assertAlmostEqual(rel_l2, math.sqrt(40 / 15))

    def test_unequal_batches_and_order(self):
        for batch_size in (1, 2, 3):
            for indices in (torch.arange(3), torch.tensor([2, 0, 1])):
                with self.subTest(batch_size=batch_size, indices=indices.tolist()):
                    self.check_metrics(self.score(indices, batch_size))

    def test_pool_before_roots_across_ranks(self):
        def add_last_row(totals, op):
            self.assertEqual(op, torch.distributed.ReduceOp.SUM)
            totals.add_(totals.new_tensor([36, 6, 5, 2]))

        with patch("physftm.training.evaluation.dist.all_reduce", add_last_row):
            self.check_metrics(self.score(torch.arange(2), 2, distributed=True))


if __name__ == "__main__":
    unittest.main()
