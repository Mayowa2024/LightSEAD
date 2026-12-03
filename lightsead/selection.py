"""Spatially balanced selection from a LightSEAD response map."""

from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=8)
def _grid(height, width, scale, offset, image_shape, budget, device):
    image_height, image_width = image_shape
    x = np.arange(width) / scale[0] + offset[0]
    y = np.arange(height) / scale[1] + offset[1]
    cols = np.clip((x / image_width * 16).astype(int), 0, 15)
    rows = np.clip((y / image_height * 8).astype(int), 0, 7)
    cells = (rows[:, None] * 16 + cols).ravel()

    counts = np.bincount(cells, minlength=128)
    ordered = np.argsort(cells, kind="stable")
    starts = np.r_[0, np.cumsum(counts[:-1])]
    slots = np.arange(counts.max())
    valid = slots < counts[:, None]
    ids = ordered[np.where(valid, starts[:, None] + slots, 0)]

    ids = torch.as_tensor(ids, device=device)
    valid = torch.as_tensor(valid, device=device)
    grid_x = (ids % width).double()
    grid_y = (ids // width).double()
    row_ids = torch.arange(128, device=device)

    low, extra = divmod(budget, 128)
    quotas = np.full(128, low + 1)
    low_count = 128 - extra
    low_cells = ((np.arange(low_count) + 0.5) * 128 / low_count).astype(int)
    quotas[low_cells] = low
    quotas = torch.as_tensor(quotas, device=device)

    return ids, valid, grid_x, grid_y, row_ids, low, extra, quotas, int(counts.max())


def select_balanced(response, scale, offset, image_shape, budget):
    """Return peaks in cell order using a four-pixel suppression radius."""
    ids, valid, grid_x, grid_y, row_ids, low, extra, quotas, max_count = _grid(
        *response.shape, tuple(scale), tuple(offset), tuple(image_shape), budget, response.device,
    )
    values = response.flatten()[ids].masked_fill(~valid, -torch.inf)
    peaks, available = [], []
    for rank in range(min(low + bool(extra), max_count)):
        position = values.argmax(dim=1)
        peaks.append(ids[row_ids, position])
        available.append(torch.isfinite(values[row_ids, position]) & (rank < quotas))
        dx = (grid_x - grid_x[row_ids, position, None]) / scale[0]
        dy = (grid_y - grid_y[row_ids, position, None]) / scale[1]
        values.masked_fill_(dx.square() + dy.square() <= 16, -torch.inf)
    return torch.stack(peaks, dim=1)[torch.stack(available, dim=1)]
