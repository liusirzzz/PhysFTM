"""Training-only paired physical-field moments for LocalE."""

import math

import numpy as np
import torch

from physftm.inference.core import _decode_with_precomputed_basis


def _subsample(data, mask, count, seed, start):
    """Gather only the selected observations, with one fixed layout per row."""
    spatial = data.shape[2:-1]
    visible = data.new_zeros(data.shape)
    sampled = np.zeros((*data.shape[:-1], 1), dtype=np.uint8)
    for i, row in enumerate(mask):
        layout = row[:1, ..., :1]
        if not np.all((layout == 0) | (layout == 1)) or not np.all(row == layout):
            raise ValueError(
                "LocalE requires a fixed binary sensor mask over all times and channels"
            )
        stations = np.flatnonzero(layout)
        if len(stations) < count:
            raise ValueError(
                f"Training row {start + i} has {len(stations)} visible sites, needs {count}"
            )
        rng = np.random.default_rng([seed, start + i])
        selected = rng.choice(stations, count, replace=False)
        index = (i, slice(None), *np.unravel_index(selected, spatial))
        values = data[index]
        if not torch.isfinite(values).all():
            raise ValueError(f"Nonfinite training observations in row {start + i}")
        visible[index] = values
        sampled[index] = 1
    return visible, sampled


@torch.no_grad()
def calibration_gram(
    *,
    train_data_t,
    train_mask_np,
    core_train_np,
    mean_core_np,
    precomputed_basis,
    norm_stats,
    shared_basis_multichannel,
    solve,
    batch_size,
    sensor_ratio,
    seed,
):
    """Return the float64 (2T, 2T) mean Gram of [estimated, training] fields.

    Inputs must use the same training row order. Each row is subsampled using
    (seed, row index) from its visible sites, at a fraction of the full grid.
    The solver receives zero-filled normalized values and a distinct mask.
    Fields are centered at the supplied per-time training core mean. The
    metric averages over space and trajectories and sums over channels.
    """
    if train_data_t.ndim not in (5, 6) or min(train_data_t.shape) < 1:
        raise ValueError("Expected nonempty channel-last 2D or 3D training sequences")
    n, times, *spatial, channels = train_data_t.shape
    if not shared_basis_multichannel and channels != 1:
        raise ValueError("Multiple channels require shared-basis cores")
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not 0 < sensor_ratio <= 1:
        raise ValueError("sensor_ratio must be in (0, 1]")
    count = max(1, round(math.prod(spatial) * sensor_ratio))
    mask = np.asarray(train_mask_np)
    if mask.shape == train_data_t.shape[:-1]:
        mask = mask[..., None]
    if mask.shape[:-1] != train_data_t.shape[:-1] or mask.shape[-1] not in (1, channels):
        raise ValueError("Training mask must match the training trajectories and grid")

    if (
        norm_stats.get("norm_mode") != "channelwise_zscore"
        or norm_stats.get("map_signed")
        or norm_stats.get("map_nonnegative")
    ):
        raise ValueError("LocalE requires unmodified channelwise_zscore normalization")
    std = np.asarray(norm_stats.get("data_std"), dtype=np.float64).reshape(-1)
    if std.size != channels or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Expected a positive finite data_std for every channel")
    scale = torch.from_numpy(std.clip(min=1e-8))

    # Each thin Q preserves inner products. The reduced R factors therefore
    # compute the full spatial metric without decoding the original grid.
    if len(precomputed_basis) != len(spatial):
        raise ValueError("Expected one basis matrix per spatial dimension")
    factors = []
    for size, basis in zip(spatial, precomputed_basis):
        if basis.ndim != 2 or basis.shape[0] != size or not basis.shape[1]:
            raise ValueError("Basis matrix does not match the training grid")
        matrix = basis.detach().to(device="cpu", dtype=torch.float64)
        factors.append(torch.linalg.qr(matrix, mode="r").R / math.sqrt(size))
    ranks = tuple(b.shape[1] for b in factors)
    shape = (times, channels, *ranks) if shared_basis_multichannel else (times, *ranks)
    if core_train_np.shape != (n, *shape) or mean_core_np.shape != shape:
        raise ValueError(f"Expected training cores {(n, *shape)} and mean {shape}")
    mean = torch.as_tensor(mean_core_np, dtype=torch.float64)

    def project(cores):
        centered = torch.as_tensor(cores, dtype=torch.float64) - mean
        fields = _decode_with_precomputed_basis(
            factors, centered, shared_basis_multichannel=shared_basis_multichannel
        )
        return (fields * scale).flatten(2)

    gram = torch.zeros(2 * times, 2 * times, dtype=torch.float64)
    for start in range(0, n, batch_size):
        rows = slice(start, start + batch_size)
        estimated = solve(
            *_subsample(train_data_t[rows], mask[rows], count, seed, start)
        )
        reference = core_train_np[rows]
        if estimated.shape != reference.shape:
            raise ValueError(f"Expected solved cores {reference.shape}, got {estimated.shape}")
        joint = torch.cat((project(estimated), project(reference)), dim=1)
        gram += (joint @ joint.transpose(1, 2)).sum(0)
    if not torch.isfinite(gram).all():
        raise ValueError("Nonfinite LocalE training Gram")
    return (gram / n).numpy()
