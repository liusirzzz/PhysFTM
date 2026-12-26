"""Evaluation helpers for RKHS FTM training."""

import torch
import torch.distributed as dist
from physftm.artifacts.loading import inverse_normalize_tensor


def evaluate(model, loader, ind_input, ddp_state, device, norm_stats):
    """Score all dense physical scalars, pooling errors before taking roots."""
    model.eval()
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    squared_error, absolute_error, target_energy, count = totals.unbind()
    with torch.no_grad():
        for data, _mask, batch_ind in loader:
            data = data.to(device, non_blocking=True)
            batch_ind = batch_ind.to(device, non_blocking=True)
            output = (
                model.module.dense_decode(batch_ind, ind_input)
                if ddp_state["distributed"]
                else model.dense_decode(batch_ind, ind_input)
            )
            output_phys = inverse_normalize_tensor(output, norm_stats)
            data_phys = inverse_normalize_tensor(data, norm_stats)
            diff = output_phys - data_phys
            squared_error += diff.square().sum(dtype=totals.dtype)
            absolute_error += diff.abs().sum(dtype=totals.dtype)
            target_energy += data_phys.square().sum(dtype=totals.dtype)
            count += diff.numel()
    if ddp_state["distributed"]:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    rmse = torch.sqrt(squared_error / count)
    mae = absolute_error / count
    rel_l2 = torch.sqrt(squared_error / target_energy.clamp_min(1e-12))
    return rmse.item(), mae.item(), rel_l2.item()
