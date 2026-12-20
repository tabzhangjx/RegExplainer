"""Aggregate regression metrics over observations rather than batches."""

from math import sqrt

import torch


@torch.no_grad()
def regression_metrics(model, loader):
    squared_error = percentage_error = count = 0
    for batch in loader:
        pred = model(batch.x, batch.edge_index, batch.batch, batch.edge_mask)
        target = batch.y.reshape_as(pred)
        squared_error += (target - pred).square().sum().item()
        percentage_error += model.mape(pred, target).sum().item()
        count += target.numel()
    if not count:
        raise ValueError("Expected a non-empty regression split")
    return sqrt(squared_error / count), percentage_error / count
