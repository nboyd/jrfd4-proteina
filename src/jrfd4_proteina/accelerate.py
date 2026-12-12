"""Functional model acceleration transforms and `jrfd4_proteina.accelerate`.

Transforms a loaded `RFD4Proteina` (or submodule) via pure pytree rewrites into lean,
fused replacement modules with zero duplicate weights:
- Fused `TriangleMultiplication` (`a_p/b_p` and `a_g/b_g` merged into one `gated_projection`
  with `channel_major=True` TMA transpose, plus fused Triton LayerNorm and optional FP8)
- Fused `PairTransition` (Triton LayerNorm + Hopper SMEM-resident 2-layer BF16/FP8 MLP)
- Shared pair RMSNorm & fused `to_bias` across consecutive attention layers reading the same pair
- Fused `to_qkv` + `to_g` in `PairBiasAttention` (plus cuDNN flash attention for `N > 256`)
- Folded AdaLN conditioning projections across all trunk layers into 2 GEMMs per trunk pass
- Scanned `AcceleratedTrunk` with 16-aligned token padding and bfloat16 pair stream

`precision="fp32"` and `precision="bf16"` remain differentiable with `jax.grad`;
`precision="fp8"` is forward-only for sampling/inference.
"""

from __future__ import annotations

import dataclasses
from typing import Literal

import einops
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from jrfd4_proteina.backend import stack_modules
from jrfd4_proteina.kernels import (
    can_use_gated,
    can_use_gated_fp8,
    fp8_matmul,
    fused_relu_mlp_bf16,
    fused_relu_mlp_fp8,
    gated_projection,
    gated_projection_fp8,
    is_hopper,
    is_mosaic_gpu,
    layer_norm_bf16,
    layer_norm_fp8,
    quantize_fp8_channel,
    transpose_layer_norm_bf16,
    transpose_layer_norm_fp8,
)
from jrfd4_proteina.layers import (
    NEG_INF,
    AttnAndTransition,
    LayerNorm,
    Linear,
    LoRALinear,
    Norm,
    PairBiasAttention,
    PairReprUpdate,
    PairTransition,
    RMSNorm,
    Transition,
    TriangleMultiplication,
    masked,
    matmul_dtype,
)
from jrfd4_proteina.model import DecoderTransformer, EncoderTransformer, LocalLatentsTransformer, Trunk

_FLASH_ALIGN = 16


# ---------------------------------------------------------------------------
# Weight helpers
# ---------------------------------------------------------------------------


class FP8Weight(eqx.Module):
    """Channel-wise `float8_e4m3fn`-quantized linear weight + `float32` scale."""

    weight: Array  # [..., Out, In] float8_e4m3fn
    scale: Float[Array, "... Out"]  # float32
    bias: Float[Array, "... Out"] | None = None

    @classmethod
    def from_linear(cls, linear: Linear) -> FP8Weight:
        wq, sc = quantize_fp8_channel(linear.weight)
        return cls(weight=wq, scale=sc, bias=linear.bias)


def _fuse_linears(*linears: Linear) -> Linear:
    """Concatenate parallel `Linear` layers sharing the same input axis along output dim 0."""
    weight = jnp.concatenate([lin.weight for lin in linears], axis=0)
    if all(lin.bias is None for lin in linears):
        bias = None
    else:
        b_dtype = next(lin.bias.dtype for lin in linears if lin.bias is not None)
        bias = jnp.concatenate(
            [
                jnp.zeros((lin.weight.shape[0],), b_dtype) if lin.bias is None else lin.bias.astype(b_dtype)
                for lin in linears
            ],
            axis=0,
        )
    return Linear(weight=weight, bias=bias)


def _fold_norm_linear(norm: Norm, linear: Linear) -> Linear:
    """Fold `norm`'s affine scale/offset into `linear` so only parameter-free norm runs."""
    w = linear.weight.astype(jnp.float32)
    b = jnp.zeros((w.shape[0],), jnp.float32) if linear.bias is None else linear.bias.astype(jnp.float32)
    if isinstance(norm, LayerNorm) and norm.bias is not None:
        b = b + jnp.einsum("oi,i->o", w, norm.bias.astype(jnp.float32))
    if norm.weight is not None:
        w = w * norm.weight.astype(jnp.float32)[None, :]
    b_out = None if (linear.bias is None and not (isinstance(norm, LayerNorm) and norm.bias is not None)) else b
    return Linear(
        weight=w.astype(linear.weight.dtype),
        bias=None if b_out is None else b_out.astype(linear.bias.dtype if linear.bias is not None else jnp.float32),
    )


def _norm_kind(norm: Norm) -> Literal["rms", "layer"]:
    return "rms" if isinstance(norm, RMSNorm) else "layer"


def _parameterless_norm(x: Float[Array, "... D"], kind: Literal["rms", "layer"], eps: float) -> Float[Array, "... D"]:
    xf = x.astype(jnp.float32)
    if kind == "rms":
        return xf * jax.lax.rsqrt(jnp.mean(jnp.square(xf), axis=-1, keepdims=True) + eps)
    mean = xf.mean(-1, keepdims=True)
    return (xf - mean) * jax.lax.rsqrt(jnp.square(xf - mean).mean(-1, keepdims=True) + eps)


def _at_i(tree, i: int):
    return jax.tree.map(lambda x: x[i] if eqx.is_array(x) else x, tree)


# ---------------------------------------------------------------------------
# Accelerated pair modules (TriangleMultiplication, PairTransition, PairReprUpdate)
# ---------------------------------------------------------------------------


class AcceleratedTriangleMultiplication(eqx.Module):
    """Fused BF16/FP32 `TriangleMultiplication` using `gated_projection(..., channel_major=True)`."""

    layer_norm_in: LayerNorm
    layer_norm_out: LayerNorm
    linear_p: Linear  # fused [a_p; b_p], shape [2*C, P]
    linear_g: Linear  # fused [a_g; b_g], shape [2*C, P]
    linear_z: Linear  # [P, C]
    linear_out_g: Linear  # [P, P]
    outgoing: bool = eqx.field(static=True)
    use_mosaic_gpu: bool = eqx.field(static=True, default=True)

    @classmethod
    def from_module(cls, tm: TriangleMultiplication, *, use_mosaic_gpu: bool = True) -> AcceleratedTriangleMultiplication:
        return cls(
            layer_norm_in=tm.layer_norm_in,
            layer_norm_out=tm.layer_norm_out,
            linear_p=_fuse_linears(tm.linear_a_p, tm.linear_b_p),
            linear_g=_fuse_linears(tm.linear_a_g, tm.linear_b_g),
            linear_z=tm.linear_z,
            linear_out_g=tm.linear_g,
            outgoing=tm.outgoing,
            use_mosaic_gpu=use_mosaic_gpu,
        )

    def __call__(self, z: Float[Array, "N N P"], pair_mask: Bool[Array, "N N"]) -> Float[Array, "N N P"]:
        w_dtype = self.linear_p.weight.dtype
        if w_dtype == jnp.bfloat16:
            z_norm = layer_norm_bf16(
                z.astype(jnp.bfloat16),
                self.layer_norm_in.weight,
                self.layer_norm_in.bias,
                eps=self.layer_norm_in.eps,
                use_triton=self.use_mosaic_gpu,
            )
        else:
            z_norm = self.layer_norm_in(z)

        if self.use_mosaic_gpu and can_use_gated(
            z_norm, self.linear_p.weight, self.linear_g.weight, channel_major=True
        ):
            ab_cm = gated_projection(
                z_norm,
                self.linear_p.weight,
                self.linear_g.weight,
                ba=self.linear_p.bias,
                bb=self.linear_g.bias,
                mask=pair_mask,
                mode="sigmoid",
                channel_major=True,
                use_mosaic_gpu=True,
            )
            a_cm, b_cm = ab_cm.reshape(2, -1, *z.shape[:2])
            x_cm = jnp.einsum(
                "cik,cjk->cij" if self.outgoing else "cki,ckj->cij",
                a_cm,
                b_cm,
                preferred_element_type=jnp.float32,
            ).astype(w_dtype)
            x_norm = transpose_layer_norm_bf16(
                x_cm,
                self.layer_norm_out.weight,
                self.layer_norm_out.bias,
                eps=self.layer_norm_out.eps,
                use_triton=True,
            )
        else:
            ab = gated_projection(
                z_norm,
                self.linear_p.weight,
                self.linear_g.weight,
                ba=self.linear_p.bias,
                bb=self.linear_g.bias,
                mask=pair_mask,
                mode="sigmoid",
                use_mosaic_gpu=self.use_mosaic_gpu,
            )
            a, b = jnp.split(ab, 2, axis=-1)
            a, b = a.astype(w_dtype), b.astype(w_dtype)
            x = jnp.einsum(
                "ikc,jkc->ijc" if self.outgoing else "kic,kjc->ijc",
                a,
                b,
                preferred_element_type=jnp.float32,
            ).astype(w_dtype)
            if w_dtype == jnp.bfloat16:
                x_norm = layer_norm_bf16(
                    x,
                    self.layer_norm_out.weight,
                    self.layer_norm_out.bias,
                    eps=self.layer_norm_out.eps,
                    use_triton=self.use_mosaic_gpu,
                )
            else:
                x_norm = self.layer_norm_out(x)

        if w_dtype == jnp.bfloat16:
            z_bf16 = z.astype(jnp.bfloat16)
            if self.use_mosaic_gpu and can_use_gated(
                x_norm,
                self.linear_z.weight,
                self.linear_out_g.weight,
                xb=z_norm,
                residual=z_bf16,
            ):
                out = gated_projection(
                    x_norm,
                    self.linear_z.weight,
                    self.linear_out_g.weight,
                    xb=z_norm,
                    ba=self.linear_z.bias,
                    bb=self.linear_out_g.bias,
                    mask=pair_mask,
                    residual=z_bf16,
                    mode="sigmoid",
                    use_mosaic_gpu=True,
                )
                return out.astype(z.dtype)
        xz = self.linear_z(x_norm)
        xg = self.linear_out_g(z_norm)
        out = (xz.astype(jnp.float32) * jax.nn.sigmoid(xg.astype(jnp.float32)) * pair_mask[..., None]).astype(z.dtype)
        return z + out


class FP8TriangleMultiplication(eqx.Module):
    """Hopper/Blackwell FP8 `TriangleMultiplication` storing only `float8_e4m3fn` weights."""

    layer_norm_in: LayerNorm
    layer_norm_out: LayerNorm
    fp8_p: FP8Weight  # fused [a_p; b_p], [2*C, P] (equilibrated when outgoing=True for FP8 einsum)
    fp8_g: FP8Weight  # fused [a_g; b_g], [2*C, P]
    fp8_z: FP8Weight  # [P, C]
    fp8_out_g: FP8Weight  # [P, P]
    ein_scale: Float[Array, " C"] | None  # per-channel rescale for FP8 outgoing einsum
    outgoing: bool = eqx.field(static=True)

    @classmethod
    def from_module(cls, tm: TriangleMultiplication) -> FP8TriangleMultiplication:
        fp8_p = FP8Weight.from_linear(_fuse_linears(tm.linear_a_p, tm.linear_b_p))
        ein_scale = None
        if tm.outgoing:
            # Diagonal per-channel equilibration for direct FP8 output of gated_projection_fp8
            # and FP8 cuBLASLt TN einsum("cik,cjk->cij"): keeps a, b well-centered in E4M3
            # with zero clipping and restores exact per-channel scaling inside transpose_layer_norm_fp8.
            wa = tm.linear_a_p.weight.astype(jnp.float32)
            wb = tm.linear_b_p.weight.astype(jnp.float32)
            sa = jnp.maximum(jnp.linalg.norm(wa, axis=-1), jnp.float32(1e-6)) * jnp.float32(0.05)
            sb = jnp.maximum(jnp.linalg.norm(wb, axis=-1), jnp.float32(1e-6)) * jnp.float32(0.05)
            if tm.linear_a_p.bias is not None:
                sa = jnp.maximum(sa, jnp.abs(tm.linear_a_p.bias.astype(jnp.float32)) * jnp.float32(0.05))
            if tm.linear_b_p.bias is not None:
                sb = jnp.maximum(sb, jnp.abs(tm.linear_b_p.bias.astype(jnp.float32)) * jnp.float32(0.05))
            ab_sc = jnp.concatenate([sa, sb], axis=0)
            fp8_p = FP8Weight(
                weight=fp8_p.weight,
                scale=fp8_p.scale / ab_sc,
                bias=None if fp8_p.bias is None else (fp8_p.bias.astype(jnp.float32) / ab_sc).astype(fp8_p.bias.dtype),
            )
            ein_scale = sa * sb
        return cls(
            layer_norm_in=tm.layer_norm_in,
            layer_norm_out=tm.layer_norm_out,
            fp8_p=fp8_p,
            fp8_g=FP8Weight.from_linear(_fuse_linears(tm.linear_a_g, tm.linear_b_g)),
            fp8_z=FP8Weight.from_linear(tm.linear_z),
            fp8_out_g=FP8Weight.from_linear(tm.linear_g),
            ein_scale=ein_scale,
            outgoing=tm.outgoing,
        )

    def __call__(self, z: Float[Array, "N N P"], pair_mask: Bool[Array, "N N"]) -> Float[Array, "N N P"]:
        zq, zsc = layer_norm_fp8(
            z.astype(jnp.bfloat16),
            self.layer_norm_in.weight,
            self.layer_norm_in.bias,
            eps=self.layer_norm_in.eps,
        )
        use_fp8_ein = self.ein_scale is not None and is_hopper()
        if can_use_gated_fp8(zq, self.fp8_p.weight, self.fp8_g.weight, channel_major=True):
            ab_cm = gated_projection_fp8(
                zq,
                zsc,
                self.fp8_p.weight,
                self.fp8_p.scale,
                self.fp8_g.weight,
                self.fp8_g.scale,
                ba=self.fp8_p.bias,
                bb=self.fp8_g.bias,
                mask=pair_mask,
                mode="sigmoid",
                channel_major=True,
                out_fp8=use_fp8_ein,
            )
            a_cm, b_cm = ab_cm.reshape(2, -1, *z.shape[:2])
            if use_fp8_ein:
                x_cm = jnp.einsum(
                    "cik,cjk->cij",
                    a_cm,
                    b_cm,
                    preferred_element_type=jnp.bfloat16,
                )
            else:
                x_cm = jnp.einsum(
                    "cik,cjk->cij" if self.outgoing else "cki,ckj->cij",
                    a_cm,
                    b_cm,
                    preferred_element_type=jnp.float32,
                ).astype(jnp.bfloat16)
            xq, xsc = transpose_layer_norm_fp8(
                x_cm,
                self.layer_norm_out.weight,
                self.layer_norm_out.bias,
                pre_scale=self.ein_scale,
                eps=self.layer_norm_out.eps,
            )
        else:
            ab = gated_projection_fp8(
                zq,
                zsc,
                self.fp8_p.weight,
                self.fp8_p.scale,
                self.fp8_g.weight,
                self.fp8_g.scale,
                ba=self.fp8_p.bias,
                bb=self.fp8_g.bias,
                mask=pair_mask,
                mode="sigmoid",
            )
            a, b = jnp.split(ab, 2, axis=-1)
            x = jnp.einsum(
                "ikc,jkc->ijc" if self.outgoing else "kic,kjc->ijc",
                a,
                b,
                preferred_element_type=jnp.float32,
            )
            if self.ein_scale is not None:
                x = x * self.ein_scale
            xq, xsc = layer_norm_fp8(
                x.astype(jnp.bfloat16),
                self.layer_norm_out.weight,
                self.layer_norm_out.bias,
                eps=self.layer_norm_out.eps,
            )
        z_bf16 = z.astype(jnp.bfloat16)
        if can_use_gated_fp8(
            xq,
            self.fp8_z.weight,
            self.fp8_out_g.weight,
            xb_q=zq,
            residual=z_bf16,
        ):
            out = gated_projection_fp8(
                xq,
                xsc,
                self.fp8_z.weight,
                self.fp8_z.scale,
                self.fp8_out_g.weight,
                self.fp8_out_g.scale,
                xb_q=zq,
                xsb=zsc,
                ba=self.fp8_z.bias,
                bb=self.fp8_out_g.bias,
                mask=pair_mask,
                residual=z_bf16,
                mode="sigmoid",
            )
            return out.astype(z.dtype)
        xz = fp8_matmul(
            xq, xsc, self.fp8_z.weight, self.fp8_z.scale, self.fp8_z.bias, out_dtype=jnp.float32
        )
        xg = fp8_matmul(
            zq,
            zsc,
            self.fp8_out_g.weight,
            self.fp8_out_g.scale,
            self.fp8_out_g.bias,
            out_dtype=jnp.float32,
        )
        out = (xz * jax.nn.sigmoid(xg) * pair_mask[..., None]).astype(z.dtype)
        return z + out


class AcceleratedPairTransition(eqx.Module):
    """BF16/FP32 `PairTransition` with fused Triton LayerNorm and residual add."""

    layer_norm: LayerNorm
    linear_1: Linear
    linear_2: Linear
    use_mosaic_gpu: bool = eqx.field(static=True, default=True)

    @classmethod
    def from_module(cls, pt: PairTransition, *, use_mosaic_gpu: bool = True) -> AcceleratedPairTransition:
        return cls(pt.layer_norm, pt.linear_1, pt.linear_2, use_mosaic_gpu=use_mosaic_gpu)

    def __call__(self, z: Float[Array, "N N P"], pair_mask: Bool[Array, "N N"]) -> Float[Array, "N N P"]:
        if self.linear_1.weight.dtype == jnp.bfloat16:
            z_bf16 = z.astype(jnp.bfloat16)
            z_norm = layer_norm_bf16(
                z_bf16,
                self.layer_norm.weight,
                self.layer_norm.bias,
                eps=self.layer_norm.eps,
                use_triton=self.use_mosaic_gpu,
            )
            out = fused_relu_mlp_bf16(
                z_norm,
                self.linear_1.weight,
                self.linear_2.weight,
                b1=self.linear_1.bias,
                b2=self.linear_2.bias,
                mask=pair_mask,
                residual=z_bf16,
                use_mosaic_gpu=self.use_mosaic_gpu,
            )
            return out.astype(z.dtype)
        z_norm = self.layer_norm(z)
        out = self.linear_2(jax.nn.relu(self.linear_1(z_norm))) * pair_mask[..., None]
        return z + out.astype(z.dtype)


class FP8PairTransition(eqx.Module):
    """Hopper/Blackwell FP8 `PairTransition` storing SmoothQuant-equilibrated `float8_e4m3fn` weights."""

    layer_norm: LayerNorm
    fp8_1: FP8Weight
    fp8_2: FP8Weight

    @classmethod
    def from_module(cls, pt: PairTransition) -> FP8PairTransition:
        # Exact diagonal equilibration: relu(x @ (W1/a).T + b1/a) @ (W2*a).T == relu(x @ W1.T + b1) @ W2.T
        # keeps hidden activations well-centered inside float8_e4m3fn for the SMEM-resident Hopper MLP.
        w1 = pt.linear_1.weight.astype(jnp.float32)
        b1 = None if pt.linear_1.bias is None else pt.linear_1.bias.astype(jnp.float32)
        w2 = pt.linear_2.weight.astype(jnp.float32)
        alpha = jnp.maximum(jnp.linalg.norm(w1, axis=-1), jnp.float32(1e-6))
        if b1 is not None:
            alpha = jnp.maximum(alpha, jnp.abs(b1))
        lin1 = Linear(weight=w1 / alpha[:, None], bias=None if b1 is None else b1 / alpha)
        lin2 = Linear(weight=w2 * alpha[None, :], bias=pt.linear_2.bias)
        return cls(
            layer_norm=pt.layer_norm,
            fp8_1=FP8Weight.from_linear(lin1),
            fp8_2=FP8Weight.from_linear(lin2),
        )

    def __call__(self, z: Float[Array, "N N P"], pair_mask: Bool[Array, "N N"]) -> Float[Array, "N N P"]:
        z_bf16 = z.astype(jnp.bfloat16)
        zq, zsc = layer_norm_fp8(
            z_bf16,
            self.layer_norm.weight,
            self.layer_norm.bias,
            eps=self.layer_norm.eps,
        )
        out = fused_relu_mlp_fp8(
            zq,
            zsc,
            self.fp8_1.weight,
            self.fp8_1.scale,
            self.fp8_2.weight,
            self.fp8_2.scale,
            b1=self.fp8_1.bias,
            b2=self.fp8_2.bias,
            mask=pair_mask,
            residual=z_bf16,
        )
        return out.astype(z.dtype)


class AcceleratedPairReprUpdate(eqx.Module):
    """Fused `PairReprUpdate` (zero redundant `pair_mask` passes, fused TriMul & PairTransition)."""

    layer_norm_in: LayerNorm
    linear_x: Linear
    transition_out: AcceleratedPairTransition | FP8PairTransition
    tri_mult_out: AcceleratedTriangleMultiplication | FP8TriangleMultiplication | None
    tri_mult_in: AcceleratedTriangleMultiplication | FP8TriangleMultiplication | None
    hadamard_write: bool = eqx.field(static=True)

    @classmethod
    def from_module(
        cls, p: PairReprUpdate, *, fp8: bool = False, use_mosaic_gpu: bool = True
    ) -> AcceleratedPairReprUpdate:
        if fp8:
            tri_out = None if p.tri_mult_out is None else FP8TriangleMultiplication.from_module(p.tri_mult_out)
            tri_in = None if p.tri_mult_in is None else FP8TriangleMultiplication.from_module(p.tri_mult_in)
            trans = FP8PairTransition.from_module(p.transition_out)
        else:
            tri_out = (
                None
                if p.tri_mult_out is None
                else AcceleratedTriangleMultiplication.from_module(p.tri_mult_out, use_mosaic_gpu=use_mosaic_gpu)
            )
            tri_in = (
                None
                if p.tri_mult_in is None
                else AcceleratedTriangleMultiplication.from_module(p.tri_mult_in, use_mosaic_gpu=use_mosaic_gpu)
            )
            trans = AcceleratedPairTransition.from_module(p.transition_out, use_mosaic_gpu=use_mosaic_gpu)
        return cls(
            layer_norm_in=p.layer_norm_in,
            linear_x=p.linear_x,
            transition_out=trans,
            tri_mult_out=tri_out,
            tri_mult_in=tri_in,
            hadamard_write=p.hadamard_write,
        )

    def __call__(
        self, x: Float[Array, "N D"], z: Float[Array, "N N P"], mask: Bool[Array, " N"], pair_mask: Bool[Array, "N N"]
    ) -> Float[Array, "N N P"]:
        p_i, p_j = jnp.split(self.linear_x(self.layer_norm_in(masked(x, mask))), 2, axis=-1)
        if self.hadamard_write:
            p_i = masked(p_i, mask)
            p_j = masked(p_j, mask)
            z = z + (p_i[None, :, :] * p_j[:, None, :]).astype(z.dtype)
        else:
            z = (z + (p_i[None, :, :] + p_j[:, None, :]).astype(z.dtype)) * pair_mask[..., None]
        if self.tri_mult_out is not None:
            z = self.tri_mult_out(z, pair_mask)
            z = self.tri_mult_in(z, pair_mask)
        return self.transition_out(z, pair_mask)


# ---------------------------------------------------------------------------
# Accelerated attention, folded AdaLN modulations, shared pair bias, unrolled Trunk
# ---------------------------------------------------------------------------


class FoldedTrunkModulations(eqx.Module):
    """Precompute all 6 AdaLN modulations across all `L` trunk layers in 2 GEMMs per pass."""

    # Folded `norm_cond` -> `[L, 4*D, C]` for (gamma_a, beta_a, gamma_t, beta_t)
    w_adaln: Float[Array, "L 4D C"]
    b_adaln: Float[Array, "L 4D"] | None
    # Raw `cond` -> `[L, 2*D, C]` for (out_a, out_t)
    w_out: Float[Array, "L 2D C"]
    b_out: Float[Array, "L 2D"] | None
    cond_norm_kind: Literal["rms", "layer"] = eqx.field(static=True)
    cond_norm_eps: float = eqx.field(static=True)

    @classmethod
    def from_layers(cls, layers: list[AttnAndTransition]) -> FoldedTrunkModulations:
        kind = _norm_kind(layers[0].mhba.adaln.norm_cond)
        eps = layers[0].mhba.adaln.norm_cond.eps
        adaln_lins = []
        out_lins = []
        for lay in layers:
            a = lay.mhba.adaln
            t = lay.transition.adaln
            adaln_lins.append(
                _fuse_linears(
                    _fold_norm_linear(a.norm_cond, a.to_gamma),
                    _fold_norm_linear(a.norm_cond, a.to_beta),
                    _fold_norm_linear(t.norm_cond, t.to_gamma),
                    _fold_norm_linear(t.norm_cond, t.to_beta),
                )
            )
            out_lins.append(_fuse_linears(lay.mhba.scale_output.to_gamma, lay.transition.scale_output.to_gamma))
        w_adaln = jnp.stack([lin.weight for lin in adaln_lins], axis=0)
        b_adaln = (
            None
            if all(lin.bias is None for lin in adaln_lins)
            else jnp.stack(
                [
                    jnp.zeros((lin.weight.shape[0],), jnp.float32) if lin.bias is None else lin.bias
                    for lin in adaln_lins
                ],
                axis=0,
            )
        )
        w_out = jnp.stack([lin.weight for lin in out_lins], axis=0)
        b_out = (
            None
            if all(lin.bias is None for lin in out_lins)
            else jnp.stack(
                [
                    jnp.zeros((lin.weight.shape[0],), jnp.float32) if lin.bias is None else lin.bias
                    for lin in out_lins
                ],
                axis=0,
            )
        )
        return cls(w_adaln, b_adaln, w_out, b_out, cond_norm_kind=kind, cond_norm_eps=eps)

    def __call__(self, c: Float[Array, "N C"]) -> tuple[Float[Array, "L N 4D"], Float[Array, "L N 2D"]]:
        c_norm = _parameterless_norm(c, self.cond_norm_kind, self.cond_norm_eps)
        w_dtype = self.w_adaln.dtype
        adaln = jnp.einsum("ni,loi->lno", c_norm.astype(w_dtype), self.w_adaln, preferred_element_type=jnp.float32)
        if self.b_adaln is not None:
            adaln = adaln + self.b_adaln[:, None, :]
        out = jnp.einsum("ni,loi->lno", c.astype(self.w_out.dtype), self.w_out, preferred_element_type=jnp.float32)
        if self.b_out is not None:
            out = out + self.b_out[:, None, :]
        return adaln.astype(w_dtype), out.astype(self.w_out.dtype)


class SharedPairBias(eqx.Module):
    """Parameter-free pair norm + fused `to_bias` projecting one `z` for `K` consecutive layers."""

    linear_bias: Linear  # [K*H, P] with each layer's `pair_norm` affine folded in
    heads: int = eqx.field(static=True)
    num_consumers: int = eqx.field(static=True)
    norm_kind: Literal["rms", "layer"] = eqx.field(static=True)
    norm_eps: float = eqx.field(static=True)

    @classmethod
    def from_attns(cls, attns: list[PairBiasAttention]) -> SharedPairBias:
        folded = [_fold_norm_linear(a.pair_norm, a.to_bias) for a in attns]
        return cls(
            linear_bias=_fuse_linears(*folded),
            heads=attns[0].heads,
            num_consumers=len(attns),
            norm_kind=_norm_kind(attns[0].pair_norm),
            norm_eps=attns[0].pair_norm.eps,
        )

    def __call__(
        self, z: Float[Array, "N N P"], mask: Bool[Array, " N"], pair_mask: Bool[Array, "N N"]
    ) -> tuple[Float[Array, "H N N"], ...]:
        z_norm = _parameterless_norm(z, self.norm_kind, self.norm_eps)
        b_all = self.linear_bias(z_norm)  # [N, N, K*H]
        b_all = einops.rearrange(b_all, "i j (k h) -> k h i j", k=self.num_consumers, h=self.heads)
        b_all = jnp.where(pair_mask[None, None], b_all, NEG_INF)
        b_all = jnp.where(mask[None, None, :, None], b_all, 0.0)
        return tuple(b_all[k] for k in range(self.num_consumers))


class AcceleratedAttnAndTransition(eqx.Module):
    """Lean `AttnAndTransition` reading precomputed AdaLN modulations and optional pair bias."""

    attn_norm: Norm
    node_norm: Norm
    to_qkvg: Linear  # fused [to_qkv; to_g], shape [4*D, D]
    to_out_node: Linear
    q_layer_norm: Norm | None
    k_layer_norm: Norm | None
    trans_norm: Norm
    transition: Transition
    heads: int = eqx.field(static=True)

    @classmethod
    def from_module(cls, lay: AttnAndTransition) -> AcceleratedAttnAndTransition:
        mha = lay.mhba.mha
        return cls(
            attn_norm=lay.mhba.adaln.norm,
            node_norm=mha.node_norm,
            to_qkvg=_fuse_linears(mha.to_qkv, mha.to_g),
            to_out_node=mha.to_out_node,
            q_layer_norm=mha.q_layer_norm,
            k_layer_norm=mha.k_layer_norm,
            trans_norm=lay.transition.adaln.norm,
            transition=lay.transition.transition,
            heads=mha.heads,
        )

    def __call__(
        self,
        x: Float[Array, "N D"],
        bias: Float[Array, "H N N"] | None,
        adaln_mod: Float[Array, "N 4D"],
        out_mod: Float[Array, "N 2D"],
        mask: Bool[Array, " N"],
    ) -> Float[Array, "N D"]:
        gamma_a, beta_a, gamma_t, beta_t = jnp.split(adaln_mod, 4, axis=-1)
        out_a, out_t = jnp.split(out_mod, 2, axis=-1)

        # Attention block
        h = masked(self.attn_norm(x) * jax.nn.sigmoid(gamma_a) + beta_a, mask)
        h = self.node_norm(h)
        q, k, v, g = jnp.split(self.to_qkvg(h), 4, axis=-1)
        if self.q_layer_norm is not None:
            q, k = self.q_layer_norm(q), self.k_layer_norm(k)
        q, k, v, g = (einops.rearrange(t, "n (h d) -> n h d", h=self.heads) for t in (q, k, v, g))

        dtype = self.to_qkvg.weight.dtype
        n, _, head_dim = q.shape
        if bias is None:
            pair_mask = mask[:, None] & mask[None, :]
            b = jnp.where(pair_mask[None], jnp.zeros((self.heads, n, n), dtype), NEG_INF)
            b = jnp.where(mask[None, :, None], b, 0.0)
        else:
            b = bias.astype(dtype)

        use_cudnn = dtype == jnp.bfloat16 and n > 256 and head_dim % 8 == 0 and head_dim <= 128
        if use_cudnn:
            pad = -n % _FLASH_ALIGN
            if pad:
                qp = jnp.pad(q.astype(dtype), [(0, pad), (0, 0), (0, 0)])[None]
                kp = jnp.pad(k.astype(dtype), [(0, pad), (0, 0), (0, 0)])[None]
                vp = jnp.pad(v.astype(dtype), [(0, pad), (0, 0), (0, 0)])[None]
                bp = jnp.pad(b, [(0, 0), (0, pad), (0, 0)])
                bp = jnp.pad(bp, [(0, 0), (0, 0), (0, pad)], constant_values=jnp.bfloat16(NEG_INF))[None]
                o = jax.nn.dot_product_attention(qp, kp, vp, bias=bp, implementation="cudnn")[0, :n]
            else:
                o = jax.nn.dot_product_attention(
                    q.astype(dtype)[None], k.astype(dtype)[None], v.astype(dtype)[None], bias=b[None], implementation="cudnn"
                )[0]
        else:
            o = jax.nn.dot_product_attention(
                q.astype(dtype)[None], k.astype(dtype)[None], v.astype(dtype)[None], bias=b[None]
            )[0]

        att = self.to_out_node(einops.rearrange(jax.nn.sigmoid(g.astype(jnp.float32)) * o.astype(jnp.float32), "n h d -> n (h d)"))
        x = masked(x + att * jax.nn.sigmoid(out_a), mask)

        # Transition block
        ht = masked(self.trans_norm(x) * jax.nn.sigmoid(gamma_t) + beta_t, mask)
        ht = self.transition(ht, mask)
        return masked(x + ht * jax.nn.sigmoid(out_t), mask)


class AcceleratedTrunk(eqx.Module):
    """Scanned `Trunk` with folded AdaLN modulations, shared pair biases, 16-alignment, and bf16 pair stream."""

    modulations: FoldedTrunkModulations
    # No-pair path (decoder / encoder): all L layers stacked [L, ...]
    attn_scan: AcceleratedAttnAndTransition | None
    # Pair path: layer 0 (reads z_in), scanned middle (n_blocks - 1) blocks, and final pair + tail layers
    layer_0: AcceleratedAttnAndTransition | None
    pair_bias_0: SharedPairBias | None
    mid_pairs: AcceleratedPairReprUpdate | None  # stacked [n_blocks - 1, ...]
    mid_pair_biases: SharedPairBias | None  # stacked [n_blocks - 1, ...]
    mid_layers: AcceleratedAttnAndTransition | None  # stacked [n_blocks - 1, every, ...]
    last_pair: AcceleratedPairReprUpdate | None
    last_pair_bias: SharedPairBias | None
    tail_layers: tuple[AcceleratedAttnAndTransition, ...]
    every: int = eqx.field(static=True)
    pair_bf16: bool = eqx.field(static=True, default=True)
    pad_to_16: bool = eqx.field(static=True, default=True)

    @classmethod
    def from_trunk(
        cls,
        trunk: Trunk,
        *,
        fp8: bool = False,
        use_mosaic_gpu: bool = True,
        pair_bf16: bool = True,
    ) -> AcceleratedTrunk:
        n_blocks = trunk.attn.mhba.mha.to_qkv.weight.shape[0]
        every = trunk.every
        raw_layers = [_at_i(_at_i(trunk.attn, b), i) for b in range(n_blocks) for i in range(every)]
        modulations = FoldedTrunkModulations.from_layers(raw_layers)
        accel_layers = [AcceleratedAttnAndTransition.from_module(lay) for lay in raw_layers]

        if trunk.pair is None:
            return cls(
                modulations=modulations,
                attn_scan=stack_modules(accel_layers),
                layer_0=None,
                pair_bias_0=None,
                mid_pairs=None,
                mid_pair_biases=None,
                mid_layers=None,
                last_pair=None,
                last_pair_bias=None,
                tail_layers=(),
                every=every,
                pair_bf16=False,
                pad_to_16=False,
            )

        raw_pairs = [_at_i(trunk.pair, b) for b in range(n_blocks)]
        accel_pairs = [
            AcceleratedPairReprUpdate.from_module(p, fp8=fp8, use_mosaic_gpu=use_mosaic_gpu)
            for p in raw_pairs
        ]

        pair_bias_0 = SharedPairBias.from_attns([raw_layers[0].mhba.mha])
        n_layers = len(raw_layers)

        if n_blocks > 1:
            mid_pairs = stack_modules(accel_pairs[:-1])
            mid_bias_list = [
                SharedPairBias.from_attns(
                    [raw_layers[idx].mhba.mha for idx in range(b * every + 1, (b + 1) * every + 1)]
                )
                for b in range(n_blocks - 1)
            ]
            mid_pair_biases = stack_modules(mid_bias_list)
            mid_layers = stack_modules(
                [
                    stack_modules(accel_layers[b * every + 1 : (b + 1) * every + 1])
                    for b in range(n_blocks - 1)
                ]
            )
        else:
            mid_pairs = mid_pair_biases = mid_layers = None

        tail_start = (n_blocks - 1) * every + 1
        tail_raw = raw_layers[tail_start:n_layers]
        last_pair_bias = SharedPairBias.from_attns([lay.mhba.mha for lay in tail_raw]) if tail_raw else None
        tail_layers = tuple(accel_layers[tail_start:n_layers])

        return cls(
            modulations=modulations,
            attn_scan=None,
            layer_0=accel_layers[0],
            pair_bias_0=pair_bias_0,
            mid_pairs=mid_pairs,
            mid_pair_biases=mid_pair_biases,
            mid_layers=mid_layers,
            last_pair=accel_pairs[-1],
            last_pair_bias=last_pair_bias,
            tail_layers=tail_layers,
            every=every,
            pair_bf16=pair_bf16,
            pad_to_16=use_mosaic_gpu,
        )

    def __call__(
        self, s: Float[Array, "N D"], z: Float[Array, "N N P"] | None, c: Float[Array, "N C"], mask: Bool[Array, " N"]
    ) -> tuple[Float[Array, "N D"], Float[Array, "N N P"] | None]:
        if self.last_pair is None:
            adaln_mods, out_mods = self.modulations(c)
            s = masked(s, mask)

            @jax.checkpoint
            def _attn_step(s_cur, step_inputs):
                layer, am, om = step_inputs
                return layer(s_cur, None, am, om, mask), None

            s, _ = jax.lax.scan(_attn_step, s, (self.attn_scan, adaln_mods, out_mods))
            return s, z

        n_orig = s.shape[0]
        pad = (-n_orig % _FLASH_ALIGN) if self.pad_to_16 else 0
        if pad:
            s = jnp.pad(s, [(0, pad), (0, 0)])
            z = jnp.pad(z, [(0, pad), (0, pad), (0, 0)])
            c = jnp.pad(c, [(0, pad), (0, 0)])
            mask = jnp.pad(mask, [(0, pad)], constant_values=False)

        adaln_mods, out_mods = self.modulations(c)
        s = masked(s, mask)
        pair_mask = mask[:, None] & mask[None, :]
        z_in_dtype = z.dtype
        z_cur = (z.astype(jnp.bfloat16) if self.pair_bf16 else z) * pair_mask[..., None]

        # Layer 0 reads initial z_in
        (b0,) = self.pair_bias_0(z_cur, mask, pair_mask)
        s = self.layer_0(s, b0, adaln_mods[0], out_mods[0], mask)

        # Middle (n_blocks - 1) identical blocks via jax.lax.scan
        if self.mid_pairs is not None:
            n_mid = self.mid_pairs.linear_x.weight.shape[0]
            mid_end = 1 + n_mid * self.every
            mid_am = adaln_mods[1:mid_end].reshape(n_mid, self.every, *adaln_mods.shape[1:])
            mid_om = out_mods[1:mid_end].reshape(n_mid, self.every, *out_mods.shape[1:])

            @jax.checkpoint
            def _mid_block(carry, block_inputs):
                s_cur, z_c = carry
                pair_mod, pb_mod, blk_layers, blk_am, blk_om = block_inputs
                z_c = pair_mod(s_cur, z_c, mask, pair_mask)
                biases = pb_mod(z_c, mask, pair_mask)
                for offset in range(self.every):
                    lay = _at_i(blk_layers, offset)
                    s_cur = lay(s_cur, biases[offset], blk_am[offset], blk_om[offset], mask)
                return (s_cur, z_c), None

            (s, z_cur), _ = jax.lax.scan(
                _mid_block,
                (s, z_cur),
                (self.mid_pairs, self.mid_pair_biases, self.mid_layers, mid_am, mid_om),
            )

        # Final pair update + remaining tail layers
        z_cur = self.last_pair(s, z_cur, mask, pair_mask)
        if self.last_pair_bias is not None:
            tail_biases = self.last_pair_bias(z_cur, mask, pair_mask)
            tail_start = adaln_mods.shape[0] - len(self.tail_layers)
            for offset, lay in enumerate(self.tail_layers):
                idx = tail_start + offset
                s = lay(s, tail_biases[offset], adaln_mods[idx], out_mods[idx], mask)

        z_out = z_cur.astype(z_in_dtype)
        if pad:
            return s[:n_orig], z_out[:n_orig, :n_orig]
        return s, z_out


# ---------------------------------------------------------------------------
# Public functional API
# ---------------------------------------------------------------------------


def accelerate[M: eqx.Module](
    model: M,
    *,
    precision: Literal["fp32", "bf16", "fp8"] = "bf16",
    kernels: Literal["auto", "jax", "mosaic_gpu", "hopper", "blackwell"] = "auto",
) -> M:
    """Return an accelerated copy of `model` (`RFD4Proteina`, `LocalLatentsTransformer`,
    `DecoderTransformer`, `EncoderTransformer`, or `Trunk`) with zero duplicate weights.

    `precision="fp32"` and `"bf16"` remain differentiable with `jax.grad`;
    `precision="fp8"` is forward-only (use for sampling/inference).
    """
    if precision not in ("fp32", "bf16", "fp8"):
        raise ValueError(f"precision must be 'fp32', 'bf16', or 'fp8', got {precision!r}")
    if kernels not in ("auto", "jax", "mosaic_gpu", "hopper", "blackwell"):
        raise ValueError(
            f"kernels must be 'auto', 'jax', 'mosaic_gpu', 'hopper', or 'blackwell', got {kernels!r}"
        )
    if precision == "fp8" and kernels == "jax":
        raise ValueError("precision='fp8' requires Mosaic GPU kernels (kernels='auto' or 'mosaic_gpu')")
    if any(
        isinstance(leaf, LoRALinear)
        for leaf in jax.tree.leaves(model, is_leaf=lambda x: isinstance(x, Linear))
    ):
        raise ValueError(
            "accelerate() requires merged weights; call jrfd4_proteina.lora.merge(model) first"
        )

    use_mgpu = is_mosaic_gpu() if kernels == "auto" else (kernels != "jax")
    use_fp8 = precision == "fp8"
    use_bf16 = precision in ("bf16", "fp8")

    from jrfd4_proteina.sampling import RFD4Proteina

    def _accel_flow(flow: LocalLatentsTransformer) -> LocalLatentsTransformer:
        if use_bf16:
            heads = lambda f: (
                f.ca_linear,
                f.local_latents_linear,
                f.sequence_readout,
                f.insertion_q_proj,
                f.insertion_k_proj,
            )
            flow = eqx.tree_at(heads, matmul_dtype(flow, jnp.bfloat16), heads(flow))
        if isinstance(flow.trunk, Trunk):
            new_trunk = AcceleratedTrunk.from_trunk(
                flow.trunk, fp8=use_fp8, use_mosaic_gpu=use_mgpu, pair_bf16=use_bf16
            )
            flow = eqx.tree_at(lambda f: f.trunk, flow, new_trunk)
        return flow

    def _accel_decoder(dec: DecoderTransformer) -> DecoderTransformer:
        if use_bf16:
            heads = lambda d: (d.logit_linear, d.struct_linear, d.atom_presence_linear)
            dec = eqx.tree_at(heads, matmul_dtype(dec, jnp.bfloat16), heads(dec))
        if isinstance(dec.trunk, Trunk):
            new_trunk = AcceleratedTrunk.from_trunk(
                dec.trunk, fp8=False, use_mosaic_gpu=use_mgpu, pair_bf16=False
            )
            dec = eqx.tree_at(lambda d: d.trunk, dec, new_trunk)
        return dec

    def _accel_encoder(enc: EncoderTransformer) -> EncoderTransformer:
        if use_bf16:
            heads = lambda e: e.latent_decoder_mean_n_log_scale
            enc = eqx.tree_at(heads, matmul_dtype(enc, jnp.bfloat16), heads(enc))
        if isinstance(enc.trunk, Trunk):
            new_trunk = AcceleratedTrunk.from_trunk(
                enc.trunk, fp8=False, use_mosaic_gpu=use_mgpu, pair_bf16=False
            )
            enc = eqx.tree_at(lambda e: e.trunk, enc, new_trunk)
        return enc

    match model:
        case RFD4Proteina():
            return dataclasses.replace(
                model,
                flow=_accel_flow(model.flow),
                decoder=_accel_decoder(model.decoder),
                encoder=_accel_encoder(model.encoder),
            )
        case LocalLatentsTransformer():
            return _accel_flow(model)
        case DecoderTransformer():
            return _accel_decoder(model)
        case EncoderTransformer():
            return _accel_encoder(model)
        case Trunk():
            base = matmul_dtype(model, jnp.bfloat16) if use_bf16 else model
            return AcceleratedTrunk.from_trunk(
                base, fp8=use_fp8, use_mosaic_gpu=use_mgpu, pair_bf16=use_bf16
            )
        case _:
            raise TypeError(f"accelerate() does not support {type(model).__name__}")
