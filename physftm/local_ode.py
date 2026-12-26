"""LocalE: one Hermite-conditioned time operator shared by all core coordinates.

No target-trajectory values enter the operator. The two sweeps act on signed
unit impulses at the observed times. The time step is the original grid step
even if the caller only asks for a subset of that grid.
"""
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
import torch


def _sweep(z, clock, indices, cell, velocity):
    gaps = clock[indices].diff()
    dt = torch.nn.functional.pad(gaps, (1, 1))
    hidden = z.new_zeros((len(z), cell.hidden_size))
    trace = []
    for j, (start, stop) in enumerate(zip(indices, indices[1:])):
        features = torch.cat((z[:, j:j+1], dt[j:j+2].expand(len(z), -1)), 1)
        hidden = cell(features, hidden)
        for k in range(start, stop):
            state = torch.cat((hidden, clock[k].expand(len(z), 1)), 1)
            hidden = hidden + (clock[k + 1] - clock[k]) * velocity(state)
            if k + 1 < stop:
                trace.append(hidden)
    return torch.stack(trace, dim=1)


def _grid(times):
    values = np.asarray(times, dtype=np.float32)
    if (values.ndim != 1 or values.size < 2 or not np.isfinite(values).all()
            or not (np.diff(values) > 0).all()):
        raise ValueError("LocalE requires a finite, strictly increasing native time grid")
    return values


class LocalODE:
    """A scalar pulse network and a frozen, time-dependent training mean."""

    arch = "shared_impulse_odernn_v1"

    def __init__(self, net, hermite, mean, times, *, basis_path=None):
        self.net = net
        self.hermite = hermite
        self.times = _grid(times)
        self.mean = np.asarray(mean, dtype=np.float32)
        if len(self.mean) != len(self.times) or not np.isfinite(self.mean).all():
            raise ValueError("Invalid time-dependent training core mean")
        self.basis_sha256 = (
            hashlib.sha256(Path(basis_path).read_bytes()).hexdigest()
            if basis_path is not None else None
        )
        self.clock = 20.0
        self.gain = 1.0

    @property
    def device(self):
        return next(self.net.parameters()).device

    def geometry(self, keep):
        keep = np.asarray(keep, dtype=bool)
        if keep.shape != self.times.shape or not (keep[0] and keep[-1]):
            raise ValueError("LocalE is an interpolator and requires both endpoints observed")
        o, q = np.flatnonzero(keep).tolist(), np.flatnonzero(~keep).tolist()
        t = torch.as_tensor(self.times, device=self.device)
        eye = torch.eye(len(o), device=self.device)
        pulses = eye.new_zeros((1, len(t), len(o)))
        pulses[0, o] = eye
        h, gate = self.hermite(pulses, t, torch.as_tensor(keep[None], device=t.device), t)
        return o, q, h[0, q], gate[0, q]

    def weights(self, geometry):
        """Return missing-by-observed weights, and the ungated residual weights."""
        o, q, h, gate = geometry
        if not q:
            return h, torch.zeros_like(h)
        time = torch.as_tensor(self.times, device=self.device) * self.clock
        eye = torch.eye(len(o), device=self.device)
        z = torch.cat((eye, -eye))
        m = self.net
        f = _sweep(z, time, o, m.forward_anchor_update, m.forward_ode_net)
        rev = [len(time) - 1 - k for k in reversed(o)]
        b = _sweep(z.flip(1), -time.flip(0), rev, m.backward_anchor_update, m.backward_ode_net)
        base = torch.cat((h.T, -h.T)).unsqueeze(-1)
        features = m.residual_fusion(torch.cat((f, b.flip(1), base), dim=-1))
        plus, minus = (m.residual_scale() * m.readout(features)).squeeze(-1).chunk(2)
        residual = 0.5 * (plus - minus).T
        return h + gate[:, None] * residual * self.gain, residual * self.gain

    def indices(self, source, target, tol):
        source = _grid(source)
        if source.shape != self.times.shape or not np.allclose(source, self.times, rtol=0, atol=1e-7):
            raise ValueError("LocalE checkpoint and native time grid do not match")
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        match = np.abs(target[:, None] - source[None, :]) <= tol
        if not len(target) or not np.all(match.sum(1) == 1):
            raise ValueError("LocalE only supports unambiguous native-grid queries")
        return match.argmax(1)

    @torch.no_grad()
    def predict(self, anchors, keep, source, target, tol):
        jj = self.indices(source, target, tol)
        if anchors.shape[1:] != self.mean.shape or keep.shape != anchors.shape[:2]:
            raise ValueError("LocalE core or time mask shape mismatch")
        self.net.eval()
        keep = np.asarray(keep, dtype=bool)
        base = np.empty(anchors.shape, dtype=np.float32)
        final = np.empty_like(base)
        residual = np.zeros_like(base)
        gate = np.zeros(keep.shape, dtype=np.float32)
        for i, mask in enumerate(keep):
            geom = self.geometry(mask)
            o, q, h, g = geom
            # Read observed rows only. Missing entries can even be NaN.
            obs = np.asarray(anchors[i, o], dtype=np.float64)
            if not np.isfinite(obs).all():
                raise ValueError("Nonfinite observed core")
            final[i, o] = base[i, o] = obs
            if not q:
                continue
            w, r = self.weights(geom)
            centered = (obs - self.mean[o]).reshape(len(o), -1)
            def apply(matrix):
                a = matrix.cpu().numpy().astype(np.float64) @ centered
                return a.reshape(len(q), *self.mean.shape[1:])
            base[i, q] = self.mean[q] + apply(h)
            gate[i, q] = g.cpu().numpy()
            residual[i, q] = apply(r)
            final[i, q] = self.mean[q] + apply(w)
        if not np.isfinite(final).all():
            raise FloatingPointError("Nonfinite LocalE output")
        matched = int(keep[:, np.unique(jj)].any(axis=0).sum())
        return base[:, jj], gate[:, jj], residual[:, jj], final[:, jj], matched

    def load(self, path, replica):
        """Read either a trained checkpoint or the original portable LocalE archive."""
        prefix = f"LocalE_{replica}/"
        with np.load(path, allow_pickle=False) as archive:
            if prefix + "gain" not in archive:
                raise ValueError(f"No LocalE replica {replica} in {path}")
            # Historical bundles used the uniform, normalized clock implicitly.
            times = (archive["times"] if "times" in archive
                     else np.linspace(0, 1, len(self.mean), dtype=np.float32))
            self.indices(times, self.times, 1e-7)
            if not np.array_equal(self.mean, archive["mean"]):
                raise ValueError("LocalE training mean mismatch. Check the spatial artifact.")
            if "basis_sha256" in archive:
                if str(archive["basis_sha256"].item()) != self.basis_sha256:
                    raise ValueError("LocalE spatial basis mismatch")
            elif self.basis_sha256 is not None:
                print("[LocalE] legacy archive: verify the paired basis separately")
            cfg = {k[len(prefix):]: archive[k] for k in archive.files if k.startswith(prefix)}
        if not bool(cfg.pop("drift")) or float(cfg.pop("interval")) != 1.0:
            raise ValueError("Expected the LocalE drift and interval convention")
        self.clock = float(cfg.pop("clock"))
        self.gain = float(cfg.pop("gain"))
        if self.clock != 20.0 or not np.isfinite(self.gain) or self.gain < 0:
            raise ValueError("Invalid LocalE clock or gain")
        if not all(np.isfinite(x).all() for x in cfg.values()):
            raise ValueError("Nonfinite LocalE parameter")
        self.net.load_state_dict({k: torch.from_numpy(x) for k, x in cfg.items()}, strict=True)
        self.net.eval()

    def save(self, path, replica):
        state = {k: v.detach().cpu().numpy() for k, v in self.net.state_dict().items()}
        state.update(gain=self.gain, clock=self.clock, interval=1.0, drift=True)
        arrays = {f"LocalE_{replica}/{k}": v for k, v in state.items()}
        if self.basis_sha256 is not None:
            arrays["basis_sha256"] = self.basis_sha256
        path = Path(path)
        if path.suffix != ".npz":
            raise ValueError("LocalE requires a separate .npz checkpoint")
        # Publish atomically without replacing an existing multi-replica archive.
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            with tmp.open("wb") as f:
                np.savez(f, mean=self.mean, times=self.times, **arrays)
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def fit(self, gram, *, steps, seed, lr, weight_decay):
        """Minimize decoded field error via a training-only joint Gram square root."""
        n = len(self.times)
        if n < 3 or gram.shape != (2*n, 2*n) or steps < 1:
            raise ValueError("LocalE requires a joint 2T Gram, T >= 3 and positive steps")
        d, u = np.linalg.eigh(gram)
        if d[-1] <= 0 or d[0] < -1e-9 * d[-1]:
            raise ValueError("Invalid LocalE joint Gram")
        x, y = np.split(u * np.sqrt(d.clip(0)), 2, axis=0)
        masks = np.random.default_rng(seed).random((steps, n)) < 0.5
        masks[:, [0, -1]] = True
        masks[masks.all(1), n//2] = False
        reference, power = [], []
        for k in masks:
            _, _, h, _ = self.geometry(k)
            reference.append(np.square(h.cpu().numpy() @ x[k] - y[~k]).sum() / (~k).sum())
            power.append(np.square(x[k]).sum() / k.sum())
        scale = float(np.mean(reference))
        if not np.isfinite(scale) or scale <= 0 or np.mean(power) <= 0:
            raise ValueError("Degenerate calibration, use Hermite instead")
        self.gain = float(np.sqrt(scale / np.mean(power)) / 0.05)
        x, y = (torch.as_tensor(a, dtype=torch.float32, device=self.device) for a in (x, y))
        net = self.net.train()
        opt = torch.optim.AdamW([
            {"params": [p for p in net.parameters() if p is not net.residual_scale_logit]},
            {"params": [net.residual_scale_logit], "weight_decay": 0.0},
        ], lr=lr, weight_decay=weight_decay)
        for step, k in enumerate(masks, start=1):
            geom = self.geometry(k)
            o, q, _, _ = geom
            w, _ = self.weights(geom)
            loss = (w @ x[o] - y[q]).square().sum() / len(q) / scale
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite LocalE loss at step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step == 1 or step % 32 == 0 or step == steps:
                print(f"[LocalE] step {step}/{steps} relative loss={loss.item():.6g}")
        net.eval()
