"""CUDA inference kernels for fused FP32 GroupNorm, affine, and ReLU."""
import torch
import triton
import triton.language as tl


@triton.jit
def _partial_stats(x, partial, group_size: tl.constexpr, chunks: tl.constexpr, block: tl.constexpr):
    group = tl.program_id(0)
    chunk = tl.program_id(1)
    index = chunk * block + tl.arange(0, block)
    values = tl.load(x + group * group_size + index, index < group_size, 0)
    tl.store(partial + group * 2 * chunks + chunk, tl.sum(values, 0))
    tl.store(partial + group * 2 * chunks + chunks + chunk, tl.sum(values * values, 0))


@triton.jit
def _normalize(x, partial, weight, bias, output, group_size: tl.constexpr,
               spatial: tl.constexpr, chunks: tl.constexpr, reduction: tl.constexpr,
               block: tl.constexpr, eps: tl.constexpr):
    group = tl.program_id(0)
    chunk = tl.program_id(1)
    offsets = tl.arange(0, reduction)
    stats = partial + group * 2 * chunks + offsets
    mean = tl.sum(tl.load(stats, offsets < chunks, 0), 0) / group_size
    second_moment = tl.sum(tl.load(stats + chunks, offsets < chunks, 0), 0) / group_size
    variance = tl.maximum(second_moment - mean * mean, 0.0)

    index = chunk * block + tl.arange(0, block)
    mask = index < group_size
    position = group * group_size + index
    values = tl.load(x + position, mask, 0)
    channel = position // spatial
    scale = tl.load(weight + channel, mask, 0)
    shift = tl.load(bias + channel, mask, 0)
    result = (values - mean) * tl.rsqrt(variance + eps) * scale + shift
    tl.store(output + position, tl.maximum(result, 0.0), mask)


def groupnorm_relu(x, norm):
    """Normalize a single contiguous FP32 CUDA feature map."""
    x = x.contiguous()
    spatial = x.shape[-2] * x.shape[-1]
    group_size = x.numel() // norm.num_groups
    block = 2048
    chunks = triton.cdiv(group_size, block)
    partial = torch.empty((norm.num_groups * 2 * chunks,), device=x.device, dtype=torch.float32)
    output = torch.empty_like(x)
    grid = (norm.num_groups, chunks)
    with torch.cuda.device(x.device):
        _partial_stats[grid](x, partial, group_size, chunks, block)
        _normalize[grid](x, partial, norm.weight, norm.bias, output, group_size,
                         spatial, chunks, triton.next_power_of_2(chunks), block, norm.eps)
    return output
