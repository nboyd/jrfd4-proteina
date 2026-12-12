"""Hopper (SM90) and Blackwell (SM100) Pallas Mosaic GPU & Triton kernels with pure-JAX fallbacks."""

from jrfd4_proteina.kernels.common import LOG2E, is_blackwell, is_hopper, is_mosaic_gpu
from jrfd4_proteina.kernels.fp8 import (
    can_use_triton_layer_norm,
    can_use_triton_transpose_ln,
    fp8_matmul,
    layer_norm_bf16,
    layer_norm_fp8,
    quantize_fp8_channel,
    quantize_fp8_row,
    transpose_layer_norm_bf16,
    transpose_layer_norm_fp8,
)
from jrfd4_proteina.kernels.gated import (
    can_use_gated,
    can_use_gated_fp8,
    gated_projection,
    gated_projection_fp8,
)
from jrfd4_proteina.kernels.mlp import (
    can_use_fused_relu_mlp_bf16,
    can_use_fused_relu_mlp_fp8,
    fused_relu_mlp_bf16,
    fused_relu_mlp_fp8,
)

__all__ = [
    "LOG2E",
    "can_use_fused_relu_mlp_bf16",
    "can_use_fused_relu_mlp_fp8",
    "can_use_gated",
    "can_use_gated_fp8",
    "can_use_triton_layer_norm",
    "can_use_triton_transpose_ln",
    "fp8_matmul",
    "fused_relu_mlp_bf16",
    "fused_relu_mlp_fp8",
    "gated_projection",
    "gated_projection_fp8",
    "is_blackwell",
    "is_hopper",
    "is_mosaic_gpu",
    "layer_norm_bf16",
    "layer_norm_fp8",
    "quantize_fp8_channel",
    "quantize_fp8_row",
    "transpose_layer_norm_bf16",
    "transpose_layer_norm_fp8",
]
