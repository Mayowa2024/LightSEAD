"""Channels-last GroupNorm and ReLU with FP32 reductions."""
import torch
import triton
import triton.language as tl


@triton.jit
def _offset(i, group, channels: tl.constexpr, per_group: tl.constexpr):
    return i // per_group * channels + group * per_group + i % per_group


@triton.jit
def _stats(x, sums, n: tl.constexpr, c: tl.constexpr, cg: tl.constexpr,
           chunks: tl.constexpr, block: tl.constexpr):
    g, k = tl.program_id(0), tl.program_id(1)
    i = k * block + tl.arange(0, block)
    v = tl.load(x + _offset(i, g, c, cg), i < n, 0).to(tl.float32)
    tl.store(sums + g * 2 * chunks + k, tl.sum(v, 0))
    tl.store(sums + g * 2 * chunks + chunks + k, tl.sum(v*v, 0))


@triton.jit
def _apply(x, sums, weight, bias, y, n: tl.constexpr, c: tl.constexpr,
           cg: tl.constexpr, chunks: tl.constexpr, reduction: tl.constexpr,
           block: tl.constexpr, eps: tl.constexpr):
    g, k = tl.program_id(0), tl.program_id(1)
    r = tl.arange(0, reduction)
    ptr = sums + g * 2 * chunks + r
    mean = tl.sum(tl.load(ptr, r < chunks, 0), 0) / n
    var = tl.maximum(tl.sum(tl.load(ptr + chunks, r < chunks, 0), 0) / n - mean*mean, 0.)
    i = k * block + tl.arange(0, block)
    p = _offset(i, g, c, cg)
    v = tl.load(x + p, i < n, 0).to(tl.float32)
    channel = g * cg + i % cg
    scale = tl.load(weight + channel).to(tl.float32)
    shift = tl.load(bias + channel).to(tl.float32)
    tl.store(y + p, tl.maximum((v-mean)*tl.rsqrt(var+eps)*scale+shift, 0.), i < n)


def groupnorm_relu(x, norm):
    groups = norm.num_groups
    channels = x.shape[1]
    size = x.numel() // groups
    block = 2048
    chunks = triton.cdiv(size, block)
    sums = torch.empty((groups*2*chunks,), device=x.device, dtype=torch.float32)
    output = torch.empty_like(x, memory_format=torch.channels_last)
    grid = (groups, chunks)
    _stats[grid](x, sums, size, channels, channels//groups, chunks, block)
    _apply[grid](x, sums, norm.weight, norm.bias, output, size, channels,
                 channels//groups, chunks, triton.next_power_of_2(chunks), block, norm.eps)
    return output
