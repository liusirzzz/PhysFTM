"""Small CPU checks for LocalE. Run python tests/test_local_calibration.py."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from physftm.local_calibration import calibration_gram


class LocalCalibrationTest(unittest.TestCase):
    def example(self, spatial, channels):
        rng = np.random.default_rng(31)
        n, times = 3, 4
        data = rng.normal(size=(n, times, *spatial, channels))
        mask = np.ones((*data.shape[:-1], 1), dtype=np.uint8)
        for i in range(n):
            mask[i, :, i] = 0
        data[mask[..., 0] == 0] = np.nan
        basis = tuple(torch.from_numpy(rng.normal(size=(k, 2))) for k in spatial)
        prefix = (n, times, channels) if channels > 1 else (n, times)
        cores = rng.normal(size=(*prefix, *(2 for _ in spatial)))
        return dict(
            train_data_t=torch.from_numpy(data),
            train_mask_np=mask,
            core_train_np=cores,
            mean_core_np=cores.mean(0),
            precomputed_basis=basis,
            norm_stats=dict(norm_mode="channelwise_zscore", data_std=np.arange(1, channels + 1)),
            shared_basis_multichannel=channels > 1,
            batch_size=2,
            sensor_ratio=0.03,
            seed=77,
        )

    def test_dense_and_batch_equivalence(self):
        for grid, channels in [((7, 9), 3), ((4, 5, 6), 1)]:
            with self.subTest(grid=grid):
                args = self.example(grid, channels)
                cores = args["core_train_np"]
                estimates = cores[::-1].copy() * 0.7
                selections = []

                def solve(data, mask):
                    start = len(selections)
                    rows = slice(start, start + len(data))
                    self.assertTrue(np.all(mask == mask[:, :1]))
                    self.assertTrue(np.all(mask <= args["train_mask_np"][rows]))
                    count = max(1, round(0.03 * np.prod(grid)))
                    np.testing.assert_array_equal(mask.reshape(len(data), 4, -1).sum(2), count)
                    expected = np.where(mask, args["train_data_t"][rows].numpy(), 0)
                    np.testing.assert_array_equal(data.numpy(), expected)
                    selections.extend(mask)
                    return estimates[rows]

                actual = calibration_gram(solve=solve, **args)
                self.assertEqual(actual.dtype, np.float64)
                joint = np.concatenate(
                    [x - args["mean_core_np"] for x in (estimates, cores)], axis=1
                )
                factors = [m.numpy() for m in args["precomputed_basis"]]
                if channels > 1:
                    dense = np.einsum("xi,yj,btcij->btxyc", *factors, joint)
                else:
                    dense = np.einsum("xi,yj,zk,btijk->btxyz", *factors, joint)[..., None]
                dense *= args["norm_stats"]["data_std"]
                dense = dense.reshape(3, 8, -1)
                expected = (dense @ dense.transpose(0, 2, 1)).mean(0) / np.prod(grid)
                np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-11)

                original = np.stack(selections)
                selections.clear()
                args["batch_size"] = 1
                args["train_data_t"][torch.from_numpy(original[..., 0] == 0)] = float("nan")
                repeated = calibration_gram(solve=solve, **args)
                np.testing.assert_array_equal(selections, original)
                np.testing.assert_allclose(repeated, actual, atol=1e-11, rtol=1e-11)

    def test_invalid_training_inputs(self):
        args = self.example((4, 5), 3)
        args["solve"] = lambda *_: self.fail("invalid inputs reached solver")
        with self.assertRaisesRegex(ValueError, "channelwise_zscore"):
            calibration_gram(**dict(args, norm_stats={"norm_mode": "none"}))
        with self.assertRaisesRegex(ValueError, "training cores"):
            calibration_gram(**dict(args, mean_core_np=np.zeros((1,))))
        with self.assertRaisesRegex(ValueError, "visible sites"):
            calibration_gram(**dict(args, sensor_ratio=1))
        args["train_mask_np"][0, 1] = 0
        with self.assertRaisesRegex(ValueError, "fixed binary"):
            calibration_gram(**args)


if __name__ == "__main__":
    unittest.main()
