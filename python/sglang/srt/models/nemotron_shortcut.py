# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Nemotron Shortcut: the GDP / SDSA hybrid text stack and the Pixtral vision tower.

Tensor parallel shards GDP and attention by head and the experts by intermediate
size, or by expert under --ep-size; the SDSA indexer, the MoE router and latent
projections are replicated. Under attention DP, GDP, attention and the dense MLPs
shard over the attention-TP group, and the MoE gathers every DP rank's tokens.
"""

from __future__ import annotations

import functools
import logging
from array import array
from collections.abc import Iterable
from typing import List, Optional, Union

import torch
import triton
import triton.language as tl
from torch import nn
from transformers import PretrainedConfig
from triton.language.extra import libdevice

from sglang.kernels.ops.activation.clamped_relu2 import clamped_relu2
from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm as RMSNormGated
from sglang.kernels.ops.elementwise.clamp_max_bound import clamp_max_bound
from sglang.srt.configs.nemotron_shortcut import (
    GDP_LAYER_TYPES,
    MOE_LAYER_TYPES,
    gdp_conv_dim,
    gdp_key_dim,
    gdp_value_dim,
    resolve_sdsa_indexer_dtype,
)
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.layers.attention.linear.gdp_verify_glue import gates_prep
from sglang.srt.layers.dp_attention import (
    dp_gather_replicate,
    dp_scatter,
    get_global_dp_buffer,
    get_local_dp_buffer,
    is_dp_attention_enabled,
)
from sglang.srt.layers.layer_boundary.exit import select_moe_dp_return
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import TopK
from sglang.srt.layers.moe.utils import (
    RoutingMethodType,
    current_moe_backends,
    get_moe_a2a_backend,
    get_moe_runner_backend,
)
from sglang.srt.layers.quantization import QuantizationConfig
from sglang.srt.layers.quantization.fp4_utils import get_fp4_gemm_runner_backend
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4LinearMethod,
    ModelOptFp8LinearMethod,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.layers.utils.common import add_prefix, bind_or_assign
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import (
    general_mm_embed_routine,
    pad_mm_tokens,
    require_vision_tower,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.nemotron_shortcut_residual import (
    FUSED_NUM_STREAMS,
    ReadOutput,
    WideResidualRead,
    WideResidualWrite,
    wide_residual_boundary,
)
from sglang.srt.models.nemotron_shortcut_vision import (
    NemotronShortcutMultiModalProjector,
    nemotron_shortcut_image_features,
)
from sglang.srt.models.pixtral import PixtralHFVisionModel
from sglang.srt.runtime_context import (
    get_model,
    get_parallel,
    get_stream,
    should_skip_vision_tower,
)

logger = logging.getLogger(__name__)


@triton.jit
def _rcp_approx(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _e4m3_bits(x):
    """cvt.rn.satfinite to E4M3, as the byte the scale tensor stores."""
    return tl.inline_asm_elementwise(
        """{
        .reg .b16 pair;
        .reg .f32 zero;
        mov.f32 zero, 0f00000000;
        cvt.rn.satfinite.e4m3x2.f32 pair, zero, $1;
        cvt.u32.u16 $0, pair;
        }""",
        "=r,f",
        [x],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _e2m1_code(v):
    """Round-to-nearest-even, saturating E2M1 code of v (sign in bit 3): the
    value grid is 0, 0.5, 1, 1.5, 2, 3, 4, 6 and ties go to the even code."""
    a = tl.abs(v)
    code = (
        (a > 0.25).to(tl.int32)
        + (a >= 0.75).to(tl.int32)
        + (a > 1.25).to(tl.int32)
        + (a >= 1.75).to(tl.int32)
        + (a > 2.5).to(tl.int32)
        + (a >= 3.5).to(tl.int32)
        + (a > 5.0).to(tl.int32)
    )
    sign = (v.to(tl.int32, bitcast=True) >> 31) & 1
    return code | (sign << 3)


@triton.jit
def _clamped_relu2_nvfp4_kernel(
    x_ptr,
    x_stride,
    global_scale_ptr,
    q_ptr,
    sf_ptr,
    rows,
    K,
    sf_cols,
    inv_clamp,
    clamp,
    BLOCK_K: tl.constexpr,
):
    """clamped_relu2, then the NVFP4 quantization of the linear's input: one
    E4M3 scale per 16 values in the 128x4-swizzled layout, scale and E2M1
    roundings as in FlashInfer's fast-math quantizer. The last row's programs
    also zero the scales of the 128-row tile's padding rows."""
    row = tl.program_id(0)
    NB: tl.constexpr = BLOCK_K // 16
    block = tl.program_id(1) * NB + tl.arange(0, NB)
    cols = block[:, None] * 16 + tl.arange(0, 16)[None, :]
    x = tl.load(
        x_ptr + row.to(tl.int64) * x_stride + cols, mask=cols < K, other=0.0
    ).to(tl.float32)
    soft = (libdevice.tanh(x * inv_clamp) * clamp).to(tl.bfloat16).to(tl.float32)
    soft = tl.maximum(soft, 0.0)
    y = (soft * soft).to(tl.bfloat16).to(tl.float32)

    global_scale = tl.load(global_scale_ptr)
    amax = tl.max(tl.abs(y), axis=1)
    scaled_amax = amax * _rcp_approx(tl.full([NB], 6.0, tl.float32))
    sf_bits = _e4m3_bits(global_scale * scaled_amax) & 0xFF
    sf = sf_bits.to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    out_scale = tl.where(
        sf == 0.0,
        0.0,
        _rcp_approx(sf * _rcp_approx(global_scale + tl.zeros([NB], tl.float32))),
    )
    codes = _e2m1_code(y * out_scale[:, None])
    lo, hi = tl.split(tl.reshape(codes, (NB, 8, 2)))
    packed = (lo | (hi << 4)).to(tl.uint8)
    byte_cols = block[:, None] * 8 + tl.arange(0, 8)[None, :]
    tl.store(
        q_ptr + row.to(tl.int64) * (K // 2) + byte_cols,
        packed,
        mask=byte_cols < K // 2,
    )
    tl.store(
        sf_ptr + _swizzled_sf_offset(row, block, sf_cols),
        sf_bits.to(tl.uint8),
        mask=block < sf_cols,
    )
    if row == rows - 1:
        pad = row + 1 + tl.arange(0, 128)
        tl.store(
            sf_ptr + _swizzled_sf_offset(pad[:, None], block[None, :], sf_cols),
            tl.zeros([128, NB], tl.uint8),
            mask=(pad[:, None] // 128 == row // 128) & (block[None, :] < sf_cols),
        )


@triton.jit
def _swizzled_sf_offset(row, block, sf_cols):
    """Offset of scale (row, block) in the 128x4-swizzled scale layout."""
    return (
        (row // 128) * (128 * sf_cols)
        + (block // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + block % 4
    )


def clamped_relu2_nvfp4(
    x: torch.Tensor, clamp_value: float, global_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """clamped_relu2(x) as the (E2M1 [M, K/2], swizzled E4M3 scales) pair an
    NVFP4 linear takes in place of its input quantization; K % 64 == 0."""
    rows, K = x.shape
    padded_rows = triton.cdiv(rows, 128) * 128
    sf_cols = K // 16
    q = torch.empty(rows, K // 2, dtype=torch.uint8, device=x.device)
    sf = torch.empty(padded_rows, sf_cols, dtype=torch.uint8, device=x.device)
    if rows:
        block_k = 256
        inv_clamp = (torch.tensor(1.0) / torch.tensor(clamp_value)).item()
        _clamped_relu2_nvfp4_kernel[(rows, triton.cdiv(K, block_k))](
            x,
            x.stride(0),
            global_scale,
            q,
            sf,
            rows,
            K,
            sf_cols,
            inv_clamp,
            clamp_value,
            BLOCK_K=block_k,
        )
    return q, sf


@triton.jit
def _gated_rmsnorm_nvfp4_kernel(
    x_ptr,
    z_ptr,
    weight_ptr,
    global_scale_ptr,
    q_ptr,
    sf_ptr,
    x_stride,
    z_stride,
    rows,
    K,
    sf_cols,
    eps,
    GROUP: tl.constexpr,
):
    """rmsnorm(x * silu(z)) * weight per GROUP-wide group with the gated layer
    norm kernel's FP32 math and BF16 rounding, then the NVFP4 quantization of
    _clamped_relu2_nvfp4_kernel. One program per (row, group), the gated layer
    norm's decode tile, so its sum of squares reduces in the same order."""
    row = tl.program_id(0)
    group = tl.program_id(1)
    NB: tl.constexpr = GROUP // 16
    cols = group * GROUP + tl.arange(0, GROUP)[None, :]
    x = tl.load(x_ptr + row.to(tl.int64) * x_stride + cols).to(tl.float32)
    z = tl.load(z_ptr + row.to(tl.int64) * z_stride + cols).to(tl.float32)
    x *= z * tl.sigmoid(z)
    var = tl.sum(x * x, axis=1) / GROUP
    rstd = tl.rsqrt(var + eps)
    weight = tl.load(weight_ptr + cols).to(tl.float32)
    y = (x * rstd[:, None] * weight).to(tl.bfloat16).to(tl.float32)
    y = tl.reshape(y, (NB, 16))

    block = group * NB + tl.arange(0, NB)
    global_scale = tl.load(global_scale_ptr)
    amax = tl.max(tl.abs(y), axis=1)
    scaled_amax = amax * _rcp_approx(tl.full([NB], 6.0, tl.float32))
    sf_bits = _e4m3_bits(global_scale * scaled_amax) & 0xFF
    sf = sf_bits.to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    out_scale = tl.where(
        sf == 0.0,
        0.0,
        _rcp_approx(sf * _rcp_approx(global_scale + tl.zeros([NB], tl.float32))),
    )
    codes = _e2m1_code(y * out_scale[:, None])
    lo, hi = tl.split(tl.reshape(codes, (NB, 8, 2)))
    packed = (lo | (hi << 4)).to(tl.uint8)
    byte_cols = block[:, None] * 8 + tl.arange(0, 8)[None, :]
    tl.store(q_ptr + row.to(tl.int64) * (K // 2) + byte_cols, packed)
    tl.store(sf_ptr + _swizzled_sf_offset(row, block, sf_cols), sf_bits.to(tl.uint8))
    if row == rows - 1:
        pad = row + 1 + tl.arange(0, 128)
        tl.store(
            sf_ptr + _swizzled_sf_offset(pad[:, None], block[None, :], sf_cols),
            tl.zeros([128, NB], tl.uint8),
            mask=pad[:, None] // 128 == row // 128,
        )


def gated_rmsnorm_nvfp4(
    x: torch.Tensor,
    z: torch.Tensor,
    *,
    weight: torch.Tensor,
    eps: float,
    group_size: int,
    global_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The GDP output norm, rmsnorm(x * silu(z)) * weight per group, as the
    (E2M1 [M, K/2], swizzled E4M3 scales) pair out_proj takes in place of its
    input quantization; group_size a power of two and a multiple of 16."""
    rows, K = x.shape
    padded_rows = triton.cdiv(rows, 128) * 128
    sf_cols = K // 16
    q = torch.empty(rows, K // 2, dtype=torch.uint8, device=x.device)
    sf = torch.empty(padded_rows, sf_cols, dtype=torch.uint8, device=x.device)
    if rows:
        _gated_rmsnorm_nvfp4_kernel[(rows, K // group_size)](
            x,
            z,
            weight,
            global_scale,
            q,
            sf,
            x.stride(0),
            z.stride(0),
            rows,
            K,
            sf_cols,
            eps,
            GROUP=group_size,
            num_warps=1,
        )
    return q, sf


# ---------------------------------------------------------------------------
# Wide (multi-stream) residual
# ---------------------------------------------------------------------------


def _split_streams(streams: torch.Tensor, num_streams: int) -> torch.Tensor:
    # Explicit width: an idle attention-DP rank passes zero rows.
    return streams.view(streams.shape[0], num_streams, streams.shape[1] // num_streams)


class NemotronShortcutWideResidualRead(nn.Module):
    """sum_k sigmoid(logit_k) * stream_k; the shortcut-MoE routed read and
    the final readout."""

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.num_streams = config.wide_residual_num_streams
        self.logit = nn.Parameter(torch.empty(self.num_streams, dtype=torch.float32))
        # Branches run in the model dtype also when the streams are FP32.
        self.out_dtype = torch.get_default_dtype()
        self._factors: Optional[torch.Tensor] = None

    def finalize(self) -> None:
        self._factors = bind_or_assign(
            self._factors, torch.sigmoid(self.logit.detach()).float().contiguous()
        )

    def fused_read(self, norm: RMSNorm) -> WideResidualRead:
        return WideResidualRead(
            factors=self._factors,
            norm_weight=norm.weight,
            eps=norm.variance_epsilon,
            out_dtype=self.out_dtype,
        )

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        factors = torch.sigmoid(self.logit).to(streams.dtype)
        read = torch.matmul(factors, _split_streams(streams, self.num_streams))
        return read.to(self.out_dtype)


class NemotronShortcutWideResidualConnection(nn.Module):
    """Branch read with its own coefficients; write Y_k = gamma_k X_k + 2 sigmoid(w_k) U."""

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.num_streams = config.wide_residual_num_streams
        self.max_forget = config.wide_residual_retention_max_forget
        shape = (self.num_streams,)
        self.read_logit = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        self.write_logit = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        self.retention_logit = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        self.out_dtype = torch.get_default_dtype()
        self._read: Optional[torch.Tensor] = None
        self._write: Optional[torch.Tensor] = None
        self._retention: Optional[torch.Tensor] = None

    def finalize(self) -> None:
        self._read = bind_or_assign(
            self._read, torch.sigmoid(self.read_logit.detach()).float().contiguous()
        )
        self._write = bind_or_assign(
            self._write,
            (2.0 * torch.sigmoid(self.write_logit.detach())).float().contiguous(),
        )
        self._retention = bind_or_assign(
            self._retention,
            (1.0 - self.max_forget * torch.sigmoid(-self.retention_logit.detach()))
            .float()
            .contiguous(),
        )

    def fused_read(
        self, norm: RMSNorm, fp8_linears: tuple[nn.Module, ...] = ()
    ) -> WideResidualRead:
        return WideResidualRead(
            factors=self._read,
            norm_weight=norm.weight,
            eps=norm.variance_epsilon,
            out_dtype=self.out_dtype,
            fp8_linears=fp8_linears,
        )

    def fused_write(self, update: torch.Tensor) -> WideResidualWrite:
        return WideResidualWrite(
            update=update, retention=self._retention, gain=self._write
        )

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        factors = torch.sigmoid(self.read_logit).to(streams.dtype)
        read = torch.matmul(factors, _split_streams(streams, self.num_streams))
        return read.to(self.out_dtype)

    def write(self, streams: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        split = _split_streams(streams, self.num_streams)
        write = (2.0 * torch.sigmoid(self.write_logit)).to(streams.dtype)
        retention = 1.0 - self.max_forget * torch.sigmoid(-self.retention_logit)
        split = split * retention.to(streams.dtype).view(1, -1, 1)
        out = torch.addcmul(
            split, update.to(streams.dtype).unsqueeze(1), write.view(1, -1, 1)
        )
        return out.view(streams.shape)


def finalize_wide_residual(model: nn.Module) -> None:
    """Precompute the parameter-only coefficients of every wide-residual read/write
    and GDP decay bound, once the weights are in place. A rerun after an online
    weight update writes them in place, where captured CUDA graphs read them."""
    for module in model.modules():
        if isinstance(
            module,
            (
                NemotronShortcutWideResidualRead,
                NemotronShortcutWideResidualConnection,
                NemotronShortcutGDPMixer,
            ),
        ):
            module.finalize()
    # Second pass: the block-boundary reads need every coefficient above.
    for module in model.modules():
        if isinstance(module, NemotronShortcutTextModel):
            module.finalize_reads()


# ---------------------------------------------------------------------------
# Branches
# ---------------------------------------------------------------------------


class NemotronShortcutMLP(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        intermediate_size: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        parallel_group: Optional[str] = None,
    ):
        super().__init__()
        self.clamp_value = config.activation_clamp_value
        self.up_proj = ColumnParallelLinear(
            input_size=config.hidden_size,
            output_size=intermediate_size,
            bias=False,
            quant_config=quant_config,
            parallel_group=parallel_group,
            prefix=add_prefix("up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            parallel_group=parallel_group,
            use_dp_attention_reduce=(
                parallel_group == "attn_tp" and is_dp_attention_enabled()
            ),
            prefix=add_prefix("down_proj", prefix),
        )
        # down_proj then takes the activation already NVFP4-quantized.
        self.fuse_input_quant = _takes_fused_nvfp4_input(self.down_proj)
        self.down_proj._accepts_prequantized_fp4 = self.fuse_input_quant

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.up_proj(x)
        if self.fuse_input_quant:
            x = clamped_relu2_nvfp4(x, self.clamp_value, self.down_proj.input_scale_inv)
        else:
            x = clamped_relu2(x, self.clamp_value)
        x, _ = self.down_proj(x)
        return x


def _takes_fused_nvfp4_input(linear: nn.Module) -> bool:
    """Whether the linear quantizes its input as clamped_relu2_nvfp4 does
    (NVFP4 W4A4 off Marlin, no AWQ input scale, K a multiple of 64)."""
    method = linear.quant_method
    return (
        isinstance(method, ModelOptFp4LinearMethod)
        and method.quant_mode == "w4a4"
        and not method.quant_config.is_awq
        and not get_fp4_gemm_runner_backend().is_marlin()
        and linear.input_size_per_partition % 64 == 0
    )


class _Conv1dWeight(nn.Module):
    """Holds the depthwise conv weight under the checkpoint's `conv1d.weight` name."""

    def __init__(self, conv_dim: int, kernel: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(conv_dim, 1, kernel))


class NemotronShortcutGDPMixer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        n = config.gdp_num_householder
        tp_size = get_parallel().attn_tp_size
        # This rank's heads; every per-head block of in_proj and conv1d is
        # sharded on its own (gdp_in_proj_blocks).
        self.num_heads = config.gdp_num_heads // tp_size
        self.value_dim = gdp_value_dim(config) // tp_size
        self.conv_dim = gdp_conv_dim(config) // tp_size
        self.g_clamp_value = config.gdp_g_clamp_value
        # in_proj rows: [z, V_0..V_{n-1}, K_0..K_{n-1}, Q, b_0..b_{n-1}, a].
        self.split_sizes = [
            self.value_dim,
            self.conv_dim,
            n * self.num_heads,
            self.num_heads,
        ]
        self.in_proj = ColumnParallelLinear(
            input_size=config.hidden_size,
            output_size=sum(rows for rows, _ in gdp_in_proj_blocks(config)),
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            prefix=add_prefix("in_proj", prefix),
        )
        # Keep a padded NVFP4 output as strided views instead of slicing it into a copy.
        self.in_proj.return_padded_view = True
        self.conv1d = _Conv1dWeight(self.conv_dim, config.gdp_conv_kernel)
        # FP32 so FlashInfer's decode kernel reads them in place.
        self.A_log = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32))
        # Set by finalize() once the weights are loaded.
        self._a_upper_cached: Optional[torch.Tensor] = None
        self.norm = RMSNormGated(
            self.value_dim,
            eps=config.gdp_norm_eps,
            group_size=config.gdp_head_dim,
            norm_before_gate=False,
            activation="swish",
        )
        self.out_proj = RowParallelLinear(
            input_size=gdp_value_dim(config),
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            use_dp_attention_reduce=is_dp_attention_enabled(),
            prefix=add_prefix("out_proj", prefix),
        )
        # out_proj then takes the normed output already NVFP4-quantized.
        self.fuse_out_quant = _takes_fused_nvfp4_input(self.out_proj)
        self.out_proj._accepts_prequantized_fp4 = self.fuse_out_quant
        self.attn = RadixLinearAttention(
            layer_id=layer_id,
            num_q_heads=self.num_heads,
            num_k_heads=self.num_heads,
            num_v_heads=self.num_heads,
            head_q_dim=config.gdp_key_head_dim,
            head_k_dim=config.gdp_key_head_dim,
            head_v_dim=config.gdp_head_dim,
            conv_weights=self.conv1d.weight.view(self.conv_dim, -1),
            bias=None,
            activation="silu",
            A_log=self.A_log,
            dt_bias=self.dt_bias,
        )

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        projected, _ = self.in_proj(hidden_states)
        z, mixed_vkq, b, a = projected.split(self.split_sizes, dim=-1)
        if forward_batch.forward_mode.is_target_verify():
            # The verify conv reads mixed_vkq in place and the norm reads z in place.
            a, b = gates_prep(a, b, self._a_upper())
        else:
            a = self._clamp_decay_input(a)
            mixed_vkq, z = mixed_vkq.contiguous(), z.contiguous()
        core = self.attn(forward_batch, mixed_qkv=mixed_vkq, a=a, b=b)
        core = core.reshape(-1, self.value_dim)
        if self.fuse_out_quant:
            core = gated_rmsnorm_nvfp4(
                core,
                z,
                weight=self.norm.weight,
                eps=self.norm.eps,
                group_size=self.norm.group_size,
                global_scale=self.out_proj.input_scale_inv,
            )
        else:
            core = self.norm(core, z)
        out, _ = self.out_proj(core)
        return out

    def finalize(self) -> None:
        with torch.no_grad():
            self._a_upper_cached = bind_or_assign(
                self._a_upper_cached,
                _decay_input_upper(
                    g_clamp_value=self.g_clamp_value,
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                )
                .float()
                .contiguous(),
            )

    def _a_upper(self) -> torch.Tensor:
        upper = self._a_upper_cached
        if upper is None:
            upper = _decay_input_upper(
                g_clamp_value=self.g_clamp_value, A_log=self.A_log, dt_bias=self.dt_bias
            )
        return upper

    def _clamp_decay_input(self, a: torch.Tensor) -> torch.Tensor:
        """g.clamp_min(-c) applied through a: the kernels form
        g = -exp(A_log) * softplus(a + dt_bias), so g >= -c is exactly
        a <= log(expm1(c * exp(-A_log))) - dt_bias."""
        return clamp_max_bound(a, self._a_upper())


def _decay_input_upper(
    *, g_clamp_value: float, A_log: torch.Tensor, dt_bias: torch.Tensor
) -> torch.Tensor:
    bound = torch.expm1(g_clamp_value * torch.exp(-A_log))
    upper = torch.log(bound.clamp_min(torch.finfo(torch.float32).tiny))
    return upper - dt_bias


def gdp_in_proj_blocks(config: PretrainedConfig) -> list[tuple[int, int]]:
    """in_proj's full-size row blocks as (rows, num_householder): each
    householder slot of a block is head-major and sharded on its own."""
    n = config.gdp_num_householder
    heads = config.gdp_num_heads
    return [
        (gdp_value_dim(config), 1),
        (n * gdp_value_dim(config), n),
        (n * gdp_key_dim(config), n),
        (gdp_key_dim(config), 1),
        (n * heads, n),
        (heads, 1),
    ]


def shard_gdp_rows(
    loaded_weight: torch.Tensor, blocks: list[tuple[int, int]], rank: int, size: int
) -> torch.Tensor:
    """This rank's heads from every householder slot of every block."""
    shards = []
    offset = 0
    for rows, householder in blocks:
        per_slot = rows // householder
        shard = per_slot // size
        for slot in range(householder):
            start = offset + slot * per_slot + rank * shard
            shards.append(loaded_weight[start : start + shard])
        offset += rows
    return torch.cat(shards, dim=0)


class NemotronShortcutAttention(nn.Module):
    """NoPE attention: position information only enters the model through the
    GDP mixers."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        use_sdsa: bool = True,
    ):
        super().__init__()
        tp_size = get_parallel().attn_tp_size
        self.head_dim = config.head_dim
        # This rank's query heads; the one KV head is replicated.
        self.num_heads = config.num_attention_heads // tp_size
        self.num_kv_heads = max(1, config.num_key_value_heads // tp_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            input_size=config.num_attention_heads * self.head_dim,
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            use_dp_attention_reduce=is_dp_attention_enabled(),
            prefix=add_prefix("o_proj", prefix),
        )
        # SDSA: the indexer's one-head query/key pick each query's top-k keys
        # (layers/attention/sdsa_backend.py).
        self.indexer = (
            NemotronShortcutIndexer(
                config, quant_config=quant_config, prefix=add_prefix("indexer", prefix)
            )
            if use_sdsa
            else None
        )
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            prefix=add_prefix("attn", prefix),
        )

    def fp8_input_linears(self) -> tuple[nn.Module, ...]:
        """The linears that read the attention input, in the order forward takes
        pre-quantized inputs; empty unless each takes static-scale FP8 input."""
        if self.indexer is None:
            return ()
        linears = (self.qkv_proj, self.indexer.q_proj, self.indexer.k_proj)
        if all(_takes_static_fp8_input(linear) for linear in linears):
            return linears
        return ()

    def forward(
        self,
        hidden_states: Union[torch.Tensor, tuple[torch.Tensor, ...]],
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        # A tuple holds the FP8 inputs of fp8_input_linears(), each quantized at
        # its linear's static input scale.
        if isinstance(hidden_states, tuple):
            qkv_input, index_q_input, index_k_input = hidden_states
        else:
            qkv_input = index_q_input = index_k_input = hidden_states
        qkv, _ = self.qkv_proj(qkv_input)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if self.indexer is None:
            out = self.attn(q, k, v, forward_batch)
        else:
            index_q, _ = self.indexer.q_proj(index_q_input)
            index_k, _ = self.indexer.k_proj(index_k_input)
            out = self.attn(
                q, k, v, forward_batch, sdsa_index_q=index_q, sdsa_index_k=index_k
            )
        out, _ = self.o_proj(out)
        return out


def _takes_static_fp8_input(linear: nn.Module) -> bool:
    """Whether ``linear`` runs a per-tensor static FP8 GEMM that takes an FP8
    activation quantized at ``linear.input_scale`` as is."""
    method = linear.quant_method
    return (
        isinstance(method, ModelOptFp8LinearMethod)
        and method.quant_config.is_checkpoint_fp8_serialized
        and not method.use_marlin
        and not method.use_sm120_fp8
        and linear.bias is None
    )


class NemotronShortcutIndexer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.q_proj = ReplicatedLinear(
            config.hidden_size,
            config.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("q_proj", prefix),
        )
        self.k_proj = ReplicatedLinear(
            config.hidden_size,
            config.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("k_proj", prefix),
        )
        resolve_sdsa_indexer_dtype(
            config,
            k_proj_quantized=not isinstance(
                self.k_proj.quant_method, UnquantizedLinearMethod
            ),
        )


@triton.jit
def _route_logit_space_kernel(
    logits_ptr,
    bias_ptr,
    weights_ptr,
    ids_ptr,
    num_experts,
    stride_row,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One token per program: TOPK argmax rounds over logits + bias, then the
    unbiased sigmoid weights of the picks, optionally renormalized."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < num_experts
    logits = tl.load(logits_ptr + row * stride_row + offs, mask=mask, other=0.0).to(
        tl.float32
    )
    biased = logits + tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    biased = tl.where(mask, biased, float("-inf"))
    slots = tl.arange(0, TOPK_PAD)
    ids = tl.zeros([TOPK_PAD], dtype=tl.int32)
    weights = tl.zeros([TOPK_PAD], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        best = tl.argmax(biased, axis=0)
        picked = offs == best
        w = tl.sum(tl.where(picked, tl.sigmoid(logits), 0.0), axis=0)
        ids = tl.where(slots == k, best.to(tl.int32), ids)
        weights = tl.where(slots == k, w, weights)
        biased = tl.where(picked, float("-inf"), biased)
    if RENORMALIZE:
        weights = weights / (tl.sum(weights, axis=0) + 1e-20)
    keep = slots < TOPK
    tl.store(ids_ptr + row * TOPK + slots, ids, mask=keep)
    tl.store(weights_ptr + row * TOPK + slots, weights, mask=keep)


def route_logit_space(
    *,
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select topk(logits + bias), weight by the unbiased sigmoid scores
    (routed_scaling_factor is applied by the caller)."""
    if gating_output.is_cuda and gating_output.stride(-1) == 1:
        # One fused launch instead of topk, gather, sigmoid and renormalize.
        rows, num_experts = gating_output.shape
        device = gating_output.device
        weights = torch.empty(rows, topk, dtype=torch.float32, device=device)
        ids = torch.empty(rows, topk, dtype=torch.int32, device=device)
        if rows:
            _route_logit_space_kernel[(rows,)](
                gating_output,
                bias.contiguous(),
                weights,
                ids,
                num_experts,
                gating_output.stride(0),
                TOPK=topk,
                TOPK_PAD=triton.next_power_of_2(topk),
                RENORMALIZE=renormalize,
                BLOCK=triton.next_power_of_2(num_experts),
            )
        return weights, ids
    logits = gating_output.float()
    topk_ids = torch.topk(logits + bias, k=topk, dim=-1, sorted=False)[1]
    topk_weights = logits.gather(1, topk_ids).sigmoid()
    if renormalize:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    return topk_weights, topk_ids.to(torch.int32)


def _check_clamped_relu2_backend() -> None:
    """The experts' soft-clamped squared ReLU runs on FlashInfer's CuTe-DSL
    NVFP4 / MXFP8 MoE and on Triton (BF16 experts, as in the MTP head)."""
    backend = get_moe_runner_backend()
    if backend.is_flashinfer_cutedsl() or backend.is_triton():
        return
    raise ValueError(
        "Nemotron Shortcut experts use a soft-clamped squared ReLU; launch with "
        "--moe-runner-backend flashinfer_cutedsl (triton for BF16 experts) "
        "and --speculative-moe-runner-backend triton."
    )


class NemotronShortcutMoE(nn.Module):
    """Latent MoE: route at model width, run the experts in the latent space,
    RMSNorm the latent sum, project back; the shared expert reads its own input."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.routed_scaling_factor = config.routed_scaling_factor
        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.n_routed_experts,
            bias=False,
            quant_config=None,
            prefix=add_prefix("gate", prefix),
        )
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(config.n_routed_experts, dtype=torch.float32)
        )
        _check_clamped_relu2_backend()
        self.experts = get_moe_impl_class(quant_config)(
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.moe_latent_size,
            intermediate_size=config.moe_intermediate_size,
            reduce_results=False,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
            activation="relu2",
            gemm1_clamp_limit=config.activation_clamp_value,
            layer_id=layer_id,
            is_gated=False,
            routing_method_type=RoutingMethodType.DeepSeekV3,
            routed_scaling_factor=self.routed_scaling_factor,
        )
        self.topk = TopK(
            top_k=config.num_experts_per_tok,
            layer_id=layer_id,
            renormalize=config.num_experts_per_tok > 1,
            scoring_func="sigmoid",
            custom_routing_function=functools.partial(
                route_logit_space, bias=self.gate.e_score_correction_bias
            ),
            routed_scaling_factor=self.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=(
                self.experts.should_fuse_routed_scaling_factor_in_topk
            ),
        )
        self.topk.bind_runner_backend(
            self.experts.runner_backend,
            routing_method_type=self.experts.routing_method_type,
        )
        self.fc1_latent_proj = ReplicatedLinear(
            config.hidden_size,
            config.moe_latent_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("fc1_latent_proj", prefix),
        )
        self.fc2_norm = RMSNorm(config.moe_latent_size, eps=config.rms_norm_eps)
        self.fc2_latent_proj = ReplicatedLinear(
            config.moe_latent_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("fc2_latent_proj", prefix),
        )
        # --boundary-reduction rs/rsv/rs+rsv: the shared expert runs on local rows
        # over attention TP, and the routed latent returns by reduce-scatter.
        self.boundary_reduction = current_moe_backends().boundary_reduction
        self.dp_reduce_scatter = (
            get_parallel().attn_dp_size > 1
            and self.boundary_reduction in ("rs", "rsv", "rs+rsv")
        )
        self.shared_experts = NemotronShortcutMLP(
            config,
            intermediate_size=config.moe_shared_expert_intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("shared_experts", prefix),
            parallel_group="attn_tp" if self.dp_reduce_scatter else None,
        )
        # Each rank's experts give a partial latent sum, reduced before fc2_norm.
        self.reduce_routed = get_parallel().tp_size > 1
        # The experts span the whole TP group, so under attention DP every DP
        # rank's tokens are gathered around them (only the routed input when
        # dp_reduce_scatter is set).
        self.gather_tokens = get_parallel().attn_dp_size > 1
        # The routed branch can run beside the mixer on this stream
        # (start_routed). Under the reduce-scatter return its gather, experts
        # and reduce-scatter go there; it then carries the TP group's only
        # collectives, since attention TP is 1. Without attention DP only the
        # experts go there: they issue no collectives, and the latent all-reduce
        # stays on the main stream, ordered after the mixer's.
        overlap_dp = self.dp_reduce_scatter and get_parallel().attn_tp_size == 1
        overlap_tp = not self.gather_tokens and get_moe_a2a_backend().is_none()
        self.alt_stream = (
            get_stream("alt")
            if (overlap_dp or overlap_tp) and torch.cuda.is_available()
            else None
        )

    def start_routed(
        self, routed_input: torch.Tensor, forward_batch: ForwardBatch
    ) -> Optional[torch.Tensor]:
        """Launch the routed branch on the alt stream while a captured graph's
        mixer runs; forward joins it. Under attention DP that is the gather,
        experts and reduce-scatter (this rank's latent rows), else the experts
        (this rank's partial latent). None when the branch runs inline in forward."""
        if self.alt_stream is None or not get_is_capture_mode():
            return None
        self.alt_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.alt_stream):
            if self.gather_tokens:
                return self._dp_routed_rows(routed_input, forward_batch)
            return self._routed_latent(routed_input)

    def forward(
        self,
        routed_input: torch.Tensor,
        shared_input: torch.Tensor,
        forward_batch: ForwardBatch,
        routed_rows: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``routed_rows`` is start_routed's result for this block."""
        if not self.gather_tokens:
            return self._forward(routed_input, shared_input, routed_rows)
        if self.dp_reduce_scatter:
            return self._forward_dp_reduce_scatter(
                routed_input, shared_input, forward_batch, routed_rows
            )
        same_input = shared_input is routed_input
        routed_input = _gather_dp_tokens(routed_input, forward_batch)
        shared_input = (
            routed_input
            if same_input
            else _gather_dp_tokens(shared_input, forward_batch)
        )
        out = self._forward(routed_input, shared_input)
        local = get_local_dp_buffer(get_parallel().tp_group)
        dp_scatter(local_tokens=local, global_tokens=out, forward_batch=forward_batch)
        return local

    def _forward_dp_reduce_scatter(
        self,
        routed_input: torch.Tensor,
        shared_input: torch.Tensor,
        forward_batch: ForwardBatch,
        routed_rows: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """One gather (routed input) and one reduce-scatter (latent) per block."""
        rows = routed_input.shape[0]
        started = routed_rows is not None
        if not started:
            routed_rows = self._dp_routed_rows(routed_input, forward_batch)
        # The shared expert runs while a started routed branch finishes.
        shared = self.shared_experts(shared_input) if rows else None
        if started:
            torch.cuda.current_stream().wait_stream(self.alt_stream)
        if rows == 0:  # idle DP rank: joined the collectives, nothing to compute
            return routed_input.new_empty((0, routed_input.shape[-1]))
        out, _ = self.fc2_latent_proj(self.fc2_norm(routed_rows[:rows]))
        return out + shared

    def _dp_routed_rows(
        self, routed_input: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        """This rank's rows of the routed latent, summed over the TP group."""
        global_input = _gather_dp_tokens(routed_input, forward_batch)
        partial = self._routed_latent(global_input)
        local = get_local_dp_buffer(
            get_parallel().tp_group, hidden_size=partial.shape[-1]
        )
        _return_dp_latent(local, partial, forward_batch, self.boundary_reduction)
        return local

    def _routed_latent(self, routed_input: torch.Tensor) -> torch.Tensor:
        """This rank's partial latent sum over its experts, before the TP reduce."""
        # Megatron routes in FP32; BF16 operands with FP32 accumulation match it.
        router_logits = torch.mm(
            routed_input, self.gate.weight.t(), out_dtype=torch.float32
        )
        topk_output = self.topk(routed_input, router_logits)
        latent, _ = self.fc1_latent_proj(routed_input)
        return self.experts(latent, topk_output)

    def _forward(
        self,
        routed_input: torch.Tensor,
        shared_input: torch.Tensor,
        routed: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        started = routed is not None
        if not started:
            routed = self._routed_latent(routed_input)
        # The shared expert runs while started experts finish.
        shared = self.shared_experts(shared_input)
        if started:
            torch.cuda.current_stream().wait_stream(self.alt_stream)
        if self.reduce_routed:
            routed = tensor_model_parallel_all_reduce(routed)
        out, _ = self.fc2_latent_proj(self.fc2_norm(routed))
        return out + shared


def _return_dp_latent(
    local: torch.Tensor,
    partial: torch.Tensor,
    forward_batch: ForwardBatch,
    boundary_reduction: str,
) -> None:
    """Reduce the partial latent over TP into this rank's rows; idle ranks must call it too."""
    parallel = get_parallel()
    dp_return = select_moe_dp_return(forward_batch, boundary_reduction)
    if dp_return is not None:
        dp_return(local, partial, forward_batch)
    else:
        dp_scatter(
            local_tokens=local,
            global_tokens=parallel.tp_group.all_reduce(partial),
            forward_batch=forward_batch,
        )


def _gather_dp_tokens(
    local_tokens: torch.Tensor, forward_batch: ForwardBatch
) -> torch.Tensor:
    global_tokens = get_global_dp_buffer(get_parallel().tp_group)
    dp_gather_replicate(
        global_tokens=global_tokens,
        local_tokens=local_tokens,
        forward_batch=forward_batch,
    )
    return global_tokens


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


def _build_mixer(config, layer_type, layer_id, quant_config, prefix) -> nn.Module:
    if layer_type in GDP_LAYER_TYPES:
        return NemotronShortcutGDPMixer(
            config, layer_id, quant_config, prefix=add_prefix("mixer", prefix)
        )
    return NemotronShortcutAttention(
        config, layer_id, quant_config, prefix=add_prefix("self_attn", prefix)
    )


class NemotronShortcutSingleBranchLayer(nn.Module):
    """linear_attention and mlp blocks: read, norm, branch, write."""

    def __init__(self, config, layer_type, layer_id, quant_config, prefix):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.residual_connection = NemotronShortcutWideResidualConnection(config)
        self.is_mlp = layer_type == "mlp"
        if self.is_mlp:
            # Local tokens: no DP gather, so the MLP shards over attention TP.
            self.mlp = NemotronShortcutMLP(
                config,
                intermediate_size=config.intermediate_size,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
                parallel_group="attn_tp",
            )
        else:
            self.mixer = NemotronShortcutGDPMixer(
                config, layer_id, quant_config, prefix=add_prefix("mixer", prefix)
            )

    def forward(
        self, streams: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_idle():
            return streams
        branch_input = self.input_layernorm(self.residual_connection.read(streams))
        return self.residual_connection.write(
            streams, self._branch(branch_input, forward_batch)
        )

    def _branch(
        self, branch_input: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if self.is_mlp:
            return self.mlp(branch_input)
        return self.mixer(branch_input, forward_batch)

    def fused_reads(self) -> tuple[WideResidualRead, ...]:
        """The normed reads this block takes from the previous boundary."""
        return (self.residual_connection.fused_read(self.input_layernorm),)

    def forward_fused(
        self,
        streams: torch.Tensor,
        inputs: tuple[ReadOutput, ...],
        *,
        next_reads: tuple[WideResidualRead, ...],
        store: bool,
        forward_batch: ForwardBatch,
    ) -> tuple[Optional[torch.Tensor], tuple[ReadOutput, ...]]:
        """forward, with this block's write and the next block's reads in one
        boundary kernel; ``inputs`` are the outputs of fused_reads()."""
        writes = ()
        if not forward_batch.forward_mode.is_idle():
            update = self._branch(inputs[0], forward_batch)
            writes = (self.residual_connection.fused_write(update),)
        return wide_residual_boundary(
            streams,
            num_streams=self.residual_connection.num_streams,
            writes=writes,
            reads=next_reads,
            store=store,
        )


class ShortcutMoELayer(nn.Module):
    """Mixer + latent MoE. The routed branch reads the block input (before the
    mixer); the shared branch reads the post-mixer streams."""

    def __init__(self, config, layer_type, layer_id, quant_config, prefix):
        super().__init__()
        self.shortcut_read = NemotronShortcutWideResidualRead(config)
        self.shortcut_input_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer_residual_connection = NemotronShortcutWideResidualConnection(config)
        self.pre_moe_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.moe = NemotronShortcutMoE(
            config, layer_id, quant_config, prefix=add_prefix("moe", prefix)
        )
        self.moe_residual_connection = NemotronShortcutWideResidualConnection(config)
        self.uses_gdp = layer_type == "shortcut_moe_gdp"
        # Checkpoint names: `mixer` for GDP, `self_attn` for attention.
        mixer = _build_mixer(config, layer_type, layer_id, quant_config, prefix)
        if self.uses_gdp:
            self.mixer = mixer
            self.mixer_fp8_linears = ()
        else:
            self.self_attn = mixer
            self.mixer_fp8_linears = mixer.fp8_input_linears()

    def forward(
        self, streams: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        routed_input = self.shortcut_input_layernorm(self.shortcut_read(streams))
        routed_rows = self.moe.start_routed(routed_input, forward_batch)
        mixer_input = self.input_layernorm(self.mixer_residual_connection.read(streams))
        mixer = self.mixer if self.uses_gdp else self.self_attn
        # An idle attention-DP rank has no tokens, but joins the MoE gather.
        if not forward_batch.forward_mode.is_idle():
            streams = self.mixer_residual_connection.write(
                streams, mixer(mixer_input, forward_batch)
            )
        shared_input = self.pre_moe_layernorm(
            self.moe_residual_connection.read(streams)
        )
        update = self.moe(routed_input, shared_input, forward_batch, routed_rows)
        return self.moe_residual_connection.write(streams, update)

    def fused_reads(self) -> tuple[WideResidualRead, ...]:
        """The routed read, then the mixer read; the latter is FP8 when the
        attention's input linears take static-scale FP8."""
        return (
            self.shortcut_read.fused_read(self.shortcut_input_layernorm),
            self.mixer_residual_connection.fused_read(
                self.input_layernorm, fp8_linears=self.mixer_fp8_linears
            ),
        )

    def forward_fused(
        self,
        streams: torch.Tensor,
        inputs: tuple[ReadOutput, ...],
        *,
        next_reads: tuple[WideResidualRead, ...],
        store: bool,
        forward_batch: ForwardBatch,
    ) -> tuple[Optional[torch.Tensor], tuple[ReadOutput, ...]]:
        """forward in two boundary kernels: the mixer write with the MoE read,
        whose streams are not stored, then both writes again from the block
        input with the next block's reads."""
        routed_input, mixer_input = inputs
        routed_rows = self.moe.start_routed(routed_input, forward_batch)
        num_streams = self.mixer_residual_connection.num_streams
        writes = ()
        if not forward_batch.forward_mode.is_idle():
            mixer = self.mixer if self.uses_gdp else self.self_attn
            mixer_out = mixer(mixer_input, forward_batch)
            writes = (self.mixer_residual_connection.fused_write(mixer_out),)
        _, (shared_input,) = wide_residual_boundary(
            streams,
            num_streams=num_streams,
            writes=writes,
            reads=(self.moe_residual_connection.fused_read(self.pre_moe_layernorm),),
            store=False,
        )
        update = self.moe(routed_input, shared_input, forward_batch, routed_rows)
        return wide_residual_boundary(
            streams,
            num_streams=num_streams,
            writes=writes + (self.moe_residual_connection.fused_write(update),),
            reads=next_reads,
            store=store,
        )


class NemotronShortcutMoEAttentionLayer(nn.Module):
    """Attention then latent MoE on a plain residual: the MTP block. Routed and
    shared experts both read the post-attention state; the attention is dense."""

    def __init__(self, config, layer_id, quant_config, prefix):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = NemotronShortcutAttention(
            config,
            layer_id,
            quant_config,
            prefix=add_prefix("self_attn", prefix),
            use_sdsa=False,
        )
        self.pre_moe_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.moe = NemotronShortcutMoE(
            config, layer_id, quant_config, prefix=add_prefix("moe", prefix)
        )

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if not forward_batch.forward_mode.is_idle():
            hidden_states = hidden_states + self.self_attn(
                self.input_layernorm(hidden_states), forward_batch
            )
        moe_input = self.pre_moe_layernorm(hidden_states)
        return hidden_states + self.moe(moe_input, moe_input, forward_batch)


class NemotronShortcutTextModel(nn.Module):
    _direct_weight_update_error = (
        "Nemotron Shortcut caches the wide-residual and GDP decay coefficients, "
        "which load_format='direct' does not refresh; update weights with the "
        "default load format."
    )

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.config = config
        self.num_streams = config.wide_residual_num_streams
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            use_attn_tp_group=is_dp_attention_enabled(),
            prefix=add_prefix("embed_tokens", prefix),
        )
        layers = []
        for layer_id, layer_type in enumerate(config.layer_types):
            layer_cls = (
                ShortcutMoELayer
                if layer_type in MOE_LAYER_TYPES
                else NemotronShortcutSingleBranchLayer
            )
            layers.append(
                layer_cls(
                    config,
                    layer_type,
                    layer_id,
                    quant_config,
                    prefix=add_prefix(f"layers.{layer_id}", prefix),
                )
            )
        self.layers = nn.ModuleList(layers)
        self.residual_readout = NemotronShortcutWideResidualRead(config)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # Per block: the reads it takes from the boundary before it, then the
        # final readout; None until finalize_reads (the eager path).
        self._boundary_reads: Optional[tuple[tuple[WideResidualRead, ...], ...]] = None

    def finalize_reads(self) -> None:
        # Other stream counts keep the eager path.
        if self.num_streams != FUSED_NUM_STREAMS:
            return
        self._boundary_reads = tuple(layer.fused_reads() for layer in self.layers) + (
            (self.residual_readout.fused_read(self.norm),),
        )

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if input_embeds is None:
            input_embeds = self.embed_tokens(input_ids)
        if self._boundary_reads is not None:
            return self._forward_fused(input_embeds, forward_batch)
        # The wide residual streams are carried in FP32.
        streams = input_embeds.repeat(1, self.num_streams).float()
        for layer in self.layers:
            streams = layer(streams, forward_batch)
        return self.norm(self.residual_readout(streams))

    def _forward_fused(
        self, input_embeds: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        """One boundary kernel between consecutive blocks: the block's writes,
        the stream store and the next block's normed reads."""
        reads = self._boundary_reads
        streams, inputs = wide_residual_boundary(
            input_embeds,
            num_streams=self.num_streams,
            writes=(),
            reads=reads[0],
            store=True,
            broadcast=True,
        )
        last = len(self.layers) - 1
        for i, layer in enumerate(self.layers):
            streams, inputs = layer.forward_fused(
                streams,
                inputs,
                next_reads=reads[i + 1],
                store=i < last,
                forward_batch=forward_batch,
            )
        return inputs[0]


def _load_kv_cache_scale(
    model: nn.Module, name: str, loaded_weight: torch.Tensor
) -> None:
    """The checkpoint's NVFP4 KV-cache global scales (`self_attn.k_proj.k_scale`,
    `self_attn.v_proj.v_scale`), which NVFP4KVCacheMethod reads off the
    attention layers. Other KV caches run at scale 1."""
    if get_model().kv_cache_dtype != "nvfp4":
        return
    module, _, proj_scale = name.rpartition(".self_attn.")
    attn = model.get_submodule(f"{module}.self_attn.attn")
    scale_name = proj_scale.rpartition(".")[2]
    setattr(attn, scale_name, float(loaded_weight))


def _prefill_graph_enabled() -> bool:
    return check_cuda_graph_backend(Phase.PREFILL, Backend.BREAKABLE)


class NemotronShortcutModel(nn.Module):
    """Mirrors the checkpoint's `model.{language_model,vision_tower,
    multi_modal_projector}` nesting; vision_config None builds the text stack only."""

    def __init__(self, text_config, quant_config, prefix, vision_parent_config=None):
        super().__init__()
        self.language_model = NemotronShortcutTextModel(
            text_config, quant_config, prefix=add_prefix("language_model", prefix)
        )
        if vision_parent_config is not None:
            # The vision tower and projector are unquantized in the checkpoint.
            self.vision_tower = PixtralHFVisionModel(
                vision_parent_config.vision_config,
                None,
                prefix=add_prefix("vision_tower", prefix),
            )
            self.multi_modal_projector = NemotronShortcutMultiModalProjector(
                vision_parent_config
            )

    # Breakable prefill CUDA graph (--cuda-graph-backend-prefill breakable). The
    # runner captures the module that owns `.layers` and replaces its `forward`
    # with the replay, so the text stack is exposed through this wrapper.
    @property
    def layers(self):
        if not _prefill_graph_enabled():
            raise AttributeError("layers")
        return self.language_model.layers

    @property
    def supports_hybrid_prefill_graph(self) -> bool:
        return True

    @property
    def hybrid_prefill_graph_dense_layers(self) -> frozenset[int]:
        """Plain MLP blocks: no attention or MoE handler to hand to the graph."""
        return frozenset(
            i
            for i, layer_type in enumerate(self.language_model.config.layer_types)
            if layer_type == "mlp"
        )

    def get_input_embeddings(self):
        return self.language_model.embed_tokens

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        return self.language_model(input_ids, forward_batch, input_embeds)


class NemotronShortcutForConditionalGeneration(nn.Module):
    vision_weight_prefixes = ("model.vision_tower.", "model.multi_modal_projector.")
    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    def __init__(
        self,
        *,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        text_config = config.get_text_config()
        _check_parallel_layout()
        self.config = config
        self.text_config = text_config
        self.quant_config = quant_config
        self.has_vision = not should_skip_vision_tower(config)
        self.model = NemotronShortcutModel(
            text_config,
            quant_config,
            prefix=add_prefix("model", prefix),
            vision_parent_config=config if self.has_vision else None,
        )
        self.lm_head = ParallelLMHead(
            text_config.vocab_size,
            text_config.hidden_size,
            quant_config=quant_config,
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(text_config)

    @property
    def layers(self) -> nn.ModuleList:
        # NVFP4KVCacheMethod.load_scales_from_model reads the decoder layers here;
        # self.model.layers only exists while the breakable prefill graph is on.
        return self.model.language_model.layers

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.language_model.embed_tokens

    def get_embed_and_head(self):
        return self.model.language_model.embed_tokens.weight, self.lm_head.weight

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        vision_tower = require_vision_tower(
            self.model.vision_tower, type(self).__name__
        )
        return nemotron_shortcut_image_features(
            vision_tower=vision_tower,
            projector=self.model.multi_modal_projector,
            items=items,
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if _prefill_graph_enabled():
            # The prefill graph replaces self.model.forward: go through it, not
            # language_model directly, for text and image batches alike.
            if (
                self.has_vision
                and input_embeds is None
                and forward_batch.contains_mm_inputs()
            ):
                hidden_states = general_mm_embed_routine(
                    input_ids=input_ids,
                    forward_batch=forward_batch,
                    language_model=self.model,
                    multimodal_model=self,
                    positions=positions,
                )
            else:
                if input_embeds is None:
                    input_embeds = self.model.language_model.embed_tokens(input_ids)
                hidden_states = self.model(
                    input_ids, positions, forward_batch, input_embeds=input_embeds
                )
        elif self.has_vision and input_embeds is None:
            hidden_states = general_mm_embed_routine(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self.model.language_model,
                multimodal_model=self,
            )
        else:
            hidden_states = self.model.language_model(
                input_ids, forward_batch, input_embeds
            )
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def _skip_weight(self, name: str) -> bool:
        return (
            not self.has_vision and name.startswith(self.vision_weight_prefixes)
        ) or ".mtp." in name

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        expert_params_mapping = nemotron_shortcut_expert_params_mapping(
            self.text_config.n_routed_experts
        )
        params_dict = dict(self.named_parameters())
        head_sharded = gdp_head_sharded_params(self, self.text_config)
        loaded: set[str] = set()
        vision_tower_weights = []
        for name, loaded_weight in weights:
            if self._skip_weight(name):
                continue
            if name.endswith((".k_scale", ".v_scale")):
                _load_kv_cache_scale(self, name, loaded_weight)
                continue
            if name.startswith("model.vision_tower."):
                vision_tower_weights.append(
                    (name.removeprefix("model.vision_tower."), loaded_weight)
                )
                continue
            load_nemotron_shortcut_weight(
                params_dict,
                name,
                loaded_weight,
                loaded,
                expert_params_mapping,
                head_sharded=head_sharded,
            )

        if vision_tower_weights:
            self.model.vision_tower.load_weights(vision_tower_weights)
            loaded.update(
                name for name in params_dict if name.startswith("model.vision_tower.")
            )
        warn_unloaded_params(params_dict, loaded)
        self.post_load_weights()

    def post_load_weights(self) -> None:
        # Loaders that skip load_weights (dummy, sharded state, remote) call this.
        finalize_wide_residual(self)


_STACKED_QKV = (
    ("qkv_proj", "q_proj", "q"),
    ("qkv_proj", "k_proj", "k"),
    ("qkv_proj", "v_proj", "v"),
)

# Experts stacked into one [num_experts, out, in] tensor per projection (the
# MXFP8 checkpoint, and its BF16 MTP experts): FusedMoE param and shard.
_FUSED_EXPERT_TENSORS = {
    "up_proj": ("w13_weight", "w1"),
    "up_proj_scale": ("w13_weight_scale_inv", "w1"),
    "down_proj": ("w2_weight", "w2"),
    "down_proj_scale": ("w2_weight_scale_inv", "w2"),
}


def _check_parallel_layout() -> None:
    """Attention is tensor parallel, optionally with attention DP. The experts
    shard by intermediate size and, with --ep-size, by expert, but every rank
    runs its experts on every token (gathered across attention-DP ranks): the
    routed partial sums then add up in one all-reduce over the TP group."""
    parallel = get_parallel()
    unsupported = []
    if parallel.attn_cp_size != 1:
        unsupported.append("context-parallel attention")
    if parallel.attn_dcp_size != 1:
        unsupported.append("decode context parallel")
    if parallel.moe_dp_size != 1:
        unsupported.append("MoE data parallel")
    if parallel.moe_ep_size > 1 and not get_moe_a2a_backend().is_none():
        unsupported.append("an MoE all-to-all backend")
    if unsupported:
        raise NotImplementedError(
            f"Nemotron Shortcut does not support {', '.join(unsupported)}."
        )


def nemotron_shortcut_expert_params_mapping(num_experts: int):
    # Non-gated experts: the checkpoint's up_proj is FusedMoE's w1.
    return FusedMoE.make_expert_params_mapping(
        ckpt_gate_proj_name="up_proj",
        ckpt_down_proj_name="down_proj",
        ckpt_up_proj_name="",
        num_experts=num_experts,
    )


def gdp_head_sharded_params(
    model: nn.Module, config: PretrainedConfig
) -> dict[str, list[tuple[int, int]]]:
    """GDP parameters loaded through shard_gdp_rows under TP, with their
    full-size row blocks: in_proj and the block scales that follow its rows,
    conv1d, and the per-head A_log, dt_bias and gated-norm weight."""
    if get_parallel().attn_tp_size == 1:
        return {}
    in_proj_blocks = gdp_in_proj_blocks(config)
    heads = [(config.gdp_num_heads, 1)]
    sharded = {}
    for prefix, module in model.named_modules():
        if not isinstance(module, NemotronShortcutGDPMixer):
            continue
        rows = module.in_proj.weight.shape[0]
        for name, param in module.in_proj.named_parameters():
            if param.dim() == 2 and param.shape[0] == rows:
                sharded[f"{prefix}.in_proj.{name}"] = in_proj_blocks
        sharded[f"{prefix}.conv1d.weight"] = in_proj_blocks[1:4]
        sharded[f"{prefix}.A_log"] = heads
        sharded[f"{prefix}.dt_bias"] = heads
        sharded[f"{prefix}.norm.weight"] = [(gdp_value_dim(config), 1)]
    return sharded


def _fp8_linear_scale_name(params_dict, name: str) -> str:
    """MXFP8 linear block scales: the checkpoint's weight_scale is
    Fp8LinearMethod's weight_scale_inv."""
    if name.endswith(".weight_scale") and name not in params_dict:
        return name + "_inv"
    return name


def load_nemotron_shortcut_weight(
    params_dict,
    name,
    loaded_weight,
    loaded,
    expert_params_mapping,
    head_sharded: Optional[dict[str, list[tuple[int, int]]]] = None,
) -> None:
    """Load one checkpoint tensor whose name already matches the module tree,
    stacking q/k/v into qkv_proj and routing per-expert tensors into FusedMoE."""
    if ".self_attn." in name and ".indexer." not in name:
        for param_name, weight_name, shard_id in _STACKED_QKV:
            if f".{weight_name}." in name:
                mapped = _fp8_linear_scale_name(
                    params_dict, name.replace(weight_name, param_name)
                )
                param = params_dict[mapped]
                param.weight_loader(param, loaded_weight, shard_id)
                loaded.add(mapped)
                return
    if ".moe.experts." in name:
        module, _, tensor = name.rpartition(".moe.experts.")
        if tensor in _FUSED_EXPERT_TENSORS:
            param_suffix, shard_id = _FUSED_EXPERT_TENSORS[tensor]
            mapped = f"{module}.moe.experts.{param_suffix}"
            param = params_dict[mapped]
            for expert_id in range(loaded_weight.shape[0]):
                param.weight_loader(
                    param,
                    loaded_weight[expert_id],
                    mapped,
                    shard_id=shard_id,
                    expert_id=expert_id,
                )
            loaded.add(mapped)
            return
        for param_name, weight_name, expert_id, shard_id in expert_params_mapping:
            if weight_name in name:
                mapped = name.replace(weight_name, param_name)
                param = params_dict[mapped]
                param.weight_loader(
                    param, loaded_weight, mapped, shard_id=shard_id, expert_id=expert_id
                )
                loaded.add(mapped)
                return
        raise KeyError(f"Unmapped Nemotron Shortcut expert weight: {name}")
    name = _fp8_linear_scale_name(params_dict, name)
    if name not in params_dict:
        raise KeyError(f"Unexpected Nemotron Shortcut checkpoint weight: {name}")
    param = params_dict[name]
    if head_sharded and name in head_sharded:
        param.data.copy_(
            shard_gdp_rows(
                loaded_weight,
                head_sharded[name],
                rank=get_parallel().attn_tp_rank,
                size=get_parallel().attn_tp_size,
            ).view(param.shape)
        )
        loaded.add(name)
        return
    weight_loader = getattr(param, "weight_loader", default_weight_loader)
    weight_loader(param, loaded_weight)
    loaded.add(name)


def warn_unloaded_params(params_dict, loaded) -> None:
    missing = sorted(set(params_dict) - loaded)
    if missing:
        logger.warning(
            "Nemotron Shortcut: %d parameters not loaded from the checkpoint, e.g. %s",
            len(missing),
            missing[:8],
        )


class Nemotron4ForConditionalGeneration(NemotronShortcutForConditionalGeneration):
    """The checkpoint's architecture name."""


EntryClass = [Nemotron4ForConditionalGeneration]
