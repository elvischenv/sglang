"""Soft-clamped squared ReLU, relu(c * tanh(x / c))^2."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice


def clamped_relu2(x: torch.Tensor, clamp_value: float) -> torch.Tensor:
    """relu(c * tanh(x / c))^2 with the soft clamp taken in FP32."""
    if x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous():
        return _clamped_relu2_fused(x, clamp_value)
    x = (clamp_value * torch.tanh(x.float() / clamp_value)).to(x.dtype)
    return torch.square(F.relu(x))


@triton.jit
def _clamped_relu2_kernel(x_ptr, out_ptr, numel, inv_clamp, clamp, BLOCK: tl.constexpr):
    """The unfused op order and roundings: the FP32 soft clamp rounds to BF16
    before the ReLU, and the square rounds once from FP32."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    soft = (libdevice.tanh(x * inv_clamp) * clamp).to(tl.bfloat16).to(tl.float32)
    soft = tl.maximum(soft, 0.0)
    tl.store(out_ptr + offs, (soft * soft).to(tl.bfloat16), mask=mask)


def _clamped_relu2_fused(x: torch.Tensor, clamp_value: float) -> torch.Tensor:
    out = torch.empty_like(x)
    numel = x.numel()
    if numel:
        block = 1024
        # The FP32 reciprocal the unfused division by a scalar multiplies by.
        inv_clamp = (torch.tensor(1.0) / torch.tensor(clamp_value)).item()
        _clamped_relu2_kernel[(triton.cdiv(numel, block),)](
            x, out, numel, inv_clamp, clamp_value, BLOCK=block
        )
    return out
