"""Spatially balanced selection from a LightSEAD response map."""

import numpy as np
import torch


def select_balanced(response, scale, offset, image_shape, budget):
    """Return response-map indices in cell order, with a 4-pixel suppression radius."""
    height, width = response.shape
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

    device = response.device
    ids = torch.as_tensor(ids, device=device)
    valid = torch.as_tensor(valid, device=device)
    values = response.flatten()[ids].masked_fill(~valid, -torch.inf)
    grid_x = (ids % width).double()
    grid_y = (ids // width).double()
    row_ids = torch.arange(128, device=device)

    low, extra = divmod(budget, 128)
    quotas = np.full(128, low + 1)
    low_count = 128 - extra
    low_cells = ((np.arange(low_count) + 0.5) * 128 / low_count).astype(int)
    quotas[low_cells] = low
    quotas = torch.as_tensor(quotas, device=device)

    peaks, available = [], []
    for rank in range(min(low + bool(extra), int(counts.max()))):
        position = values.argmax(dim=1)
        peaks.append(ids[row_ids, position])
        available.append(torch.isfinite(values[row_ids, position]) & (rank < quotas))
        dx = (grid_x - grid_x[row_ids, position, None]) / scale[0]
        dy = (grid_y - grid_y[row_ids, position, None]) / scale[1]
        values.masked_fill_(dx.square() + dy.square() <= 16, -torch.inf)
    return torch.stack(peaks, dim=1)[torch.stack(available, dim=1)]
