"""Sparse forward–backward Lucas–Kanade on reusable CUDA pyramids."""
import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _pixel(image, x, y, h: tl.constexpr, w: tl.constexpr):
    x = tl.abs(x) % (2 * w - 2)
    y = tl.abs(y) % (2 * h - 2)
    x = tl.minimum(x, 2 * w - 2 - x)
    y = tl.minimum(y, 2 * h - 2 - y)
    return tl.load(image + y * w + x)


@triton.jit
def _sample(image, x, y, h: tl.constexpr, w: tl.constexpr):
    ix = tl.floor(x).to(tl.int32)
    iy = tl.floor(y).to(tl.int32)
    u, v = x - ix, y - iy
    a = _pixel(image, ix, iy, h, w)
    b = _pixel(image, ix + 1, iy, h, w)
    c = _pixel(image, ix, iy + 1, h, w)
    d = _pixel(image, ix + 1, iy + 1, h, w)
    return (a + u * (b - a)) * (1.0 - v) + (c + u * (d - c)) * v


@triton.jit
def _level(src, dst, sx, sy, dx, dy, active, h: tl.constexpr, w: tl.constexpr):
    dx, dy = tl.full((), 0, tl.float32) + dx, tl.full((), 0, tl.float32) + dy
    active = tl.full((), True, tl.int1) & active
    i = tl.arange(0, 512)
    ox = (i % 21 - 10).to(tl.float32)
    oy = (i // 21 - 10).to(tl.float32)
    valid = i < 441
    x, y = sx + ox, sy + oy
    reference = _sample(src, x, y, h, w)
    # Scharr gradients of the bilinearly sampled source patch.
    gx = (3.0 * (_sample(src, x+1, y-1, h, w) - _sample(src, x-1, y-1, h, w))
          + 10.0 * (_sample(src, x+1, y, h, w) - _sample(src, x-1, y, h, w))
          + 3.0 * (_sample(src, x+1, y+1, h, w) - _sample(src, x-1, y+1, h, w))) / 32.0
    gy = (3.0 * (_sample(src, x-1, y+1, h, w) - _sample(src, x-1, y-1, h, w))
          + 10.0 * (_sample(src, x, y+1, h, w) - _sample(src, x, y-1, h, w))
          + 3.0 * (_sample(src, x+1, y+1, h, w) - _sample(src, x+1, y-1, h, w))) / 32.0
    gx, gy = tl.where(valid, gx, 0.0), tl.where(valid, gy, 0.0)
    a = tl.sum(gx * gx, 0)
    b = tl.sum(gx * gy, 0)
    c = tl.sum(gy * gy, 0)
    det = a * c - b * b
    min_eig = (a + c - tl.sqrt((a - c) * (a - c) + 4.0 * b * b)) / 882.0
    usable = (min_eig >= 0.0001) & (det > 1e-12)
    iteration = 0
    previous_x, previous_y = 0.0, 0.0
    keep = active & usable
    in_bounds = tl.full((), True, tl.int1)
    while (iteration < 30) & keep:
        qx, qy = sx + dx, sy + dy
        in_bounds = (qx >= -10.0) & (qx < w + 10.0) & (qy >= -10.0) & (qy < h + 10.0)
        error = reference - _sample(dst, qx + ox, qy + oy, h, w)
        bx, by = tl.sum(gx * error, 0), tl.sum(gy * error, 0)
        ux, uy = (c * bx - b * by) / det, (a * by - b * bx) / det
        oscillating = (iteration > 0) & (tl.abs(ux + previous_x) < 0.01) & (tl.abs(uy + previous_y) < 0.01)
        dx += tl.where(in_bounds, tl.where(oscillating, 0.5 * ux, ux), 0.0)
        dy += tl.where(in_bounds, tl.where(oscillating, 0.5 * uy, uy), 0.0)
        keep = in_bounds & ~oscillating & (ux*ux + uy*uy > 0.0001)
        previous_x, previous_y = ux, uy
        iteration += 1
    return dx, dy, usable & in_bounds


@triton.jit
def _track(src, dst, x, y, active, heights: tl.constexpr, widths: tl.constexpr):
    dx, dy, _ = _level(src[3], dst[3], x/8, y/8, 0.0, 0.0, active, heights[3], widths[3])
    dx, dy, _ = _level(src[2], dst[2], x/4, y/4, dx*2, dy*2, active, heights[2], widths[2])
    dx, dy, _ = _level(src[1], dst[1], x/2, y/2, dx*2, dy*2, active, heights[1], widths[1])
    dx, dy, final = _level(src[0], dst[0], x, y, dx*2, dy*2, active, heights[0], widths[0])
    qx, qy = x+dx, y+dy
    final = active & final & (qx >= 0) & (qy >= 0) & (qx < widths[0]) & (qy < heights[0])
    return qx, qy, final


@triton.jit
def _finish(src, dst, output, i, x, y, qx, qy, ok, heights: tl.constexpr, widths: tl.constexpr):
    bx, by, back_ok = _track(dst, src, qx, qy, ok, heights, widths)
    valid = back_ok & ((bx-x)*(bx-x) + (by-y)*(by-y) <= 1.0)
    tl.store(output + i*5, x)
    tl.store(output + i*5+1, y)
    tl.store(output + i*5+2, qx)
    tl.store(output + i*5+3, qy)
    tl.store(output + i*5+4, valid.to(tl.float32))


@triton.jit
def _fused(src, dst, points, output, heights: tl.constexpr, widths: tl.constexpr,
           gather_stride: tl.constexpr):
    i = tl.program_id(0)
    x = tl.load(points + i*gather_stride).to(tl.float32)
    y = tl.load(points + i*gather_stride + 1).to(tl.float32)
    qx, qy, ok = _track(src, dst, x, y, True, heights, widths)
    _finish(src, dst, output, i, x, y, qx, qy, ok, heights, widths)


class Tracker:
    def __init__(self, device):
        k = torch.tensor([1, 4, 6, 4, 1], device=device, dtype=torch.float32) / 16
        self.kernel = (k[:, None] * k[None, :])[None, None]

    def prepare(self, raw):
        levels = [raw.float().div_(255).contiguous()]
        for _ in range(3):
            levels.append(F.conv2d(F.pad(levels[-1], (2, 2, 2, 2), mode="reflect"), self.kernel, stride=2))
        return tuple(levels)

    def track(self, src, dst, points):
        size = len(points)
        output = torch.empty((size, 5), device=points.device)
        heights = tuple(a.shape[-2] for a in src)
        widths = tuple(a.shape[-1] for a in src)
        assert points.stride(1) == 1
        if size:
            _fused[(size,)](src, dst, points, output, heights, widths, points.stride(0))
        return output
