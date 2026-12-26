"""CPU regressions for checkpoint selection and native-grid LocalE interpolation."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from physftm.inference.temporal_config import _parse_args
from physftm.local_ode import LocalODE
from physftm.temporal import (
    TemporalResidualODERNN,
    _build_cubic_hermite_baseline_and_gate as hermite,
    _run_temporal_head_on_grid,
    _temporal_checkpoint_to_load,
    _check_calibration_source,
)


class LocalETest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(100)
        self.t = np.linspace(0, 1, 7, dtype=np.float32)
        self.keep = np.array([[1, 0, 1, 0, 0, 1, 1], [1, 0, 0, 1, 1, 0, 1]], bool)
        rng = np.random.default_rng(42)
        self.mean = rng.standard_normal((7, 2, 3)).astype("f4")
        self.x = rng.standard_normal((2, 7, 2, 3)).astype("f4")
        self.x[~self.keep] = np.nan
        self.head = self.build()
        self.args = SimpleNamespace(
            temporal_method="odernn", temporal_train_epochs=0, temporal_load_if_exists=True,
            temporal_model_path="", do_inference=True, query_time_match_tol=1e-7,
            override_anchor_times=True,
        )

    def build(self):
        return LocalODE(TemporalResidualODERNN(1, 16, 16), hermite, self.mean, self.t)

    def predict(self, method="local_ode", target=None):
        return _run_temporal_head_on_grid(
            temporal_method=method,
            temporal_model=self.head if method == "local_ode" else None,
            anchor_series_np=self.x, obs_time_mask_np=self.keep, source_times_np=self.t,
            target_times_np=self.t if target is None else target, args=self.args, device="cpu",
        )

    def test_missing_values_and_query_grid(self):
        with torch.no_grad():
            self.head.net.readout.weight.fill_(0.2)
        base, gate, residual, y, _ = self.predict()
        self.assertTrue(np.isfinite(y).all())
        self.assertGreater(np.abs(y - base).max(), 1e-7)
        np.testing.assert_array_equal(y[self.keep], self.x[self.keep])
        np.testing.assert_array_equal(gate[self.keep], 0)
        np.testing.assert_allclose(base + gate[:, :, None, None] * residual, y, atol=1e-6)
        self.x[~self.keep] = 1e6
        np.testing.assert_array_equal(self.predict()[3], y)
        subset = [4, 1, 6]
        np.testing.assert_array_equal(self.predict(target=self.t[subset])[3], y[:, subset])
        self.keep.fill(True)
        np.testing.assert_array_equal(self.predict()[3], self.x)

    def test_hermite_and_mean_centering(self):
        base, _, residual, y, _ = self.predict("hermite")
        np.testing.assert_array_equal(y, base)
        np.testing.assert_array_equal(residual, 0)
        tmp = self.x.copy()
        self.x -= self.mean
        expected = self.predict("hermite")[3] + self.mean
        self.x = tmp
        np.testing.assert_allclose(self.predict()[3], expected, atol=1e-6, rtol=1e-6)
        # A query within match tolerance must have no residual correction.
        q = self.t[2:3] + np.float32(6e-8)
        out = self.predict("hermite", q)
        self.assertEqual(out[1][0, 0], 0)
        np.testing.assert_array_equal(out[0][0, 0], self.x[0, 2])

    def test_invalid_grids_and_missing_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "native-grid"):
            self.predict(target=[0.13])
        self.keep[0, 0] = False
        with self.assertRaisesRegex(ValueError, "endpoints"):
            self.predict()
        for method in ("odernn", "local_ode"):
            self.args.temporal_method = method
            with self.assertRaises(FileNotFoundError):
                _temporal_checkpoint_to_load(self.args)
        self.args.temporal_method = "hermite"
        self.assertIsNone(_temporal_checkpoint_to_load(self.args))
        with self.assertRaisesRegex(ValueError, "without"):
            self.predict("odernn")

    def test_inference_cli(self):
        path = Path(__file__).resolve().parents[1] / "configs/ns2d/temporal_infer.yaml"
        cfg = ["--config", str(path)]
        env = {"PHYSFTM_NS_FTM_MANIFEST": "spatial", "PHYSFTM_NS_EVAL_MANIFEST": "eval"}
        with patch.dict(os.environ, env, clear=True):
            args = _parse_args(cfg + ["--temporal_method", "hermite"])
            self.assertIsNone(_temporal_checkpoint_to_load(args))
            with self.assertRaises(FileNotFoundError):
                _temporal_checkpoint_to_load(_parse_args(cfg))
            with tempfile.TemporaryDirectory() as folder:
                archive = Path(folder) / "local.npz"
                archive.touch()
                args = _parse_args(cfg + [
                    "--temporal_method", "local_ode", "--temporal_model_path", str(archive),
                    "--local_ode_replica", "3",
                ])
                self.assertEqual(_temporal_checkpoint_to_load(args), str(archive))
                self.assertEqual(args.local_ode_replica, 3)
                best = Path(folder) / "legacy_best.pth"
                best.touch()
                args = _parse_args(cfg + ["--temporal_model_path", str(best).replace("_best", "")])
                self.assertEqual(_temporal_checkpoint_to_load(args), str(best))

    def test_spatial_pairing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            data, meta, other = [path / key for key in ("data", "metadata", "other")]
            for f in (data, meta, other):
                f.write_bytes(f.name.encode())
            source = {"source_data_manifest_path": str(data)}
            with patch("physftm.temporal.resolve_split_paths", return_value=(data, meta, {})):
                _check_calibration_source(source, data, meta)
                with self.assertRaisesRegex(ValueError, "same training"):
                    _check_calibration_source(source, data, other)
            target = path / "head.npz"
            net = self.head.net
            trained = LocalODE(net, hermite, self.mean, self.t, basis_path=data)
            trained.save(target, 1)
            trained.load(target, 1)
            with self.assertRaises(FileExistsError):
                trained.save(target, 1)
            wrong = LocalODE(net, hermite, self.mean, self.t, basis_path=other)
            with self.assertRaisesRegex(ValueError, "basis mismatch"):
                wrong.load(target, 1)

    def test_train_save_reload(self):
        before = self.predict()[3]
        self.head.fit(np.eye(14), steps=3, seed=100, lr=1e-3, weight_decay=1e-6)
        after = self.predict()[3]
        self.assertGreater(np.max(np.abs(after - before)), 1e-7)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trained.npz"
            self.head.save(path, 2)
            self.head = self.build()
            self.head.load(path, 2)
            np.testing.assert_array_equal(self.predict()[3], after)
            with self.assertRaisesRegex(ValueError, "replica"):
                self.head.load(path, 1)
            self.head = self.build()
            self.head.mean = self.mean + 1
            with self.assertRaisesRegex(ValueError, "mean mismatch"):
                self.head.load(path, 2)
            self.head = self.build()
            self.head.times = self.t * 4
            with self.assertRaisesRegex(ValueError, "time grid"):
                self.head.load(path, 2)


if __name__ == "__main__":
    unittest.main()
