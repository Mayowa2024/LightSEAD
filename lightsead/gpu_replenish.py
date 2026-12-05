"""Greedy, ordered selection of spatially separated track births on CUDA."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["count"])
def _unoccupied(candidates, tracked, allowed, count, block: tl.constexpr,
                radius_sq: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, block)
    x = tl.load(candidates + 2 * i)
    y = tl.load(candidates + 2 * i + 1)
    tx = tl.load(tracked + 2 * j, j < count, other=0)
    ty = tl.load(tracked + 2 * j + 1, j < count, other=0)
    close = ((x - tx) * (x - tx) + (y - ty) * (y - ty) <= radius_sq) & (j < count)
    tl.store(allowed + i, tl.sum(close.to(tl.int32), 0) == 0)


@triton.jit
def _choose(candidates, allowed, selected, limit, count: tl.constexpr, block: tl.constexpr,
            radius_sq: tl.constexpr):
    i = tl.arange(0, block)
    live = tl.load(allowed + i, i < count, other=0) != 0
    x = tl.load(candidates + 2 * i, i < count, other=0)
    y = tl.load(candidates + 2 * i + 1, i < count, other=0)
    pick = tl.min(tl.where(live, i, block), 0)
    used = 0
    while (pick < count) & (used < limit):
        px = tl.load(candidates + 2 * pick)
        py = tl.load(candidates + 2 * pick + 1)
        dx, dy = x - px, y - py
        live = live & (dx * dx + dy * dy > radius_sq)
        tl.store(selected + pick, True)
        pick = tl.min(tl.where(live, i, block), 0)
        used += 1


def select_births_gpu(candidates, tracked, limit, radius):
    """Return a mask in the candidate order, using the CPU selector's spacing rule."""
    count = len(candidates)
    selected = torch.zeros(count, dtype=torch.bool, device=candidates.device)
    if count and limit:
        allowed = torch.empty_like(selected)
        _unoccupied[(count,)](candidates, tracked, allowed, len(tracked),
                               triton.next_power_of_2(max(32, len(tracked))), radius**2,
                               enable_fp_fusion=False)
        _choose[(1,)](candidates, allowed, selected, limit, count,
                      triton.next_power_of_2(max(32, count)), radius**2, enable_fp_fusion=False)
    return selected
