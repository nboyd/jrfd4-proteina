"""Hopper/Blackwell FP8 (`float8_e4m3fn`) quantization, cuBLASLt matmul, and fused Triton LayerNorm."""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jaxtyping import Array, Float

from jrfd4_proteina.kernels.common import E4M3_MAX, HAS_TRITON, is_mosaic_gpu, pl, pltriton


def quantize_fp8_channel(weight: Float[Array, "... O K"]) -> tuple[Array, Float[Array, "... O"]]:
    """Quantize `weight` channel-wise (along axis `-1`) into `(float8_e4m3fn, float32 scale)`."""
    wf = weight.astype(jnp.float32)
    amax = jnp.maximum(jnp.max(jnp.abs(wf), axis=-1), jnp.float32(1e-12))
    scale = amax * (1.0 / E4M3_MAX)
    return (wf / scale[..., None]).astype(jnp.float8_e4m3fn), scale


def quantize_fp8_row(x: Float[Array, "... K"]) -> tuple[Array, Float[Array, "..."]]:
    """Quantize activations row-wise (along axis `-1`) into `(float8_e4m3fn, float32 scale)`."""
    xf = x.astype(jnp.float32)
    amax = jnp.maximum(jnp.max(jnp.abs(xf), axis=-1), jnp.float32(1e-12))
    scale = amax * (1.0 / E4M3_MAX)
    return (xf / scale[..., None]).astype(jnp.float8_e4m3fn), scale


def fp8_matmul(
    x_q: Array,
    x_scale: Float[Array, "..."],
    w_q: Array,
    w_scale: Float[Array, " O"],
    bias: Float[Array, " O"] | None = None,
    *,
    out_dtype=jnp.bfloat16,
) -> Array:
    """Compute `(x_q @ w_q.T) * (x_scale * w_scale) + bias` via Hopper/Blackwell cuBLASLt FP8."""
    y = jnp.einsum("...i,oi->...o", x_q, w_q, preferred_element_type=jnp.bfloat16)
    y = y.astype(jnp.float32) * (x_scale[..., None] * w_scale)
    if bias is not None:
        y = y + bias.astype(jnp.float32)
    return y.astype(out_dtype)


def _ref_layer_norm_bf16_2d(
    x: Float[Array, "M C"],
    weight: Float[Array, " C"] | None,
    bias: Float[Array, " C"] | None,
    *,
    eps: float,
) -> Float[Array, "M C"]:
    y = jax.nn.standardize(x.astype(jnp.float32), epsilon=eps, algorithm="stable")
    if weight is not None:
        y = y * weight.astype(jnp.float32)
    if bias is not None:
        y = y + bias.astype(jnp.float32)
    return y.astype(jnp.bfloat16)


def _ref_layer_norm_fp8_2d(
    x: Float[Array, "M C"],
    weight: Float[Array, " C"] | None,
    bias: Float[Array, " C"] | None,
    *,
    eps: float,
) -> tuple[Array, Float[Array, " M"]]:
    y = jax.nn.standardize(x.astype(jnp.float32), epsilon=eps, algorithm="stable")
    if weight is not None:
        y = y * weight.astype(jnp.float32)
    if bias is not None:
        y = y + bias.astype(jnp.float32)
    amax = jnp.maximum(jnp.max(jnp.abs(y), axis=-1), jnp.float32(1e-12))
    scale = amax * (1.0 / E4M3_MAX)
    return (y / scale[:, None]).astype(jnp.float8_e4m3fn), scale


def _launch_triton_layer_norm_2d(
    x: Float[Array, "M C"],
    weight: Float[Array, " C"] | None,
    bias: Float[Array, " C"] | None,
    *,
    eps: float,
    fp8: bool,
):
    m, c = x.shape
    block_c = 1 << (c - 1).bit_length()
    is_pow2 = block_c == c
    block_m = 16 if block_c == 128 else 4
    m_pad = -m % block_m
    if m_pad:
        x = jnp.pad(x, [(0, m_pad), (0, 0)])
    m_padded = m + m_pad
    w_f32 = None if weight is None else weight.astype(jnp.float32)
    b_f32 = None if bias is None else bias.astype(jnp.float32)

    def kernel(x_ref, w_ref, b_ref, out_ref, scale_ref):
        if is_pow2:
            xv = x_ref[...].astype(jnp.float32)
            mean = jnp.sum(xv, axis=-1, keepdims=True) * (1.0 / c)
            d = xv - mean
            var = jnp.sum(d * d, axis=-1, keepdims=True) * (1.0 / c)
            y = d * lax.rsqrt(var + eps)
            if w_ref is not None:
                y = y * w_ref[...][None, :]
            if b_ref is not None:
                y = y + b_ref[...][None, :]
        else:
            valid = (jnp.arange(block_c) < c)[None, :]
            xv = jnp.where(valid, x_ref[...].astype(jnp.float32), 0.0)
            mean = jnp.sum(xv, axis=-1, keepdims=True) * (1.0 / c)
            d = jnp.where(valid, xv - mean, 0.0)
            var = jnp.sum(d * d, axis=-1, keepdims=True) * (1.0 / c)
            y = d * lax.rsqrt(var + eps)
            if w_ref is not None:
                y = y * w_ref[...][None, :]
            if b_ref is not None:
                y = y + b_ref[...][None, :]
            y = jnp.where(valid, y, 0.0)
        if fp8:
            amax = jnp.maximum(jnp.max(jnp.abs(y), axis=-1), jnp.float32(1e-12))
            sc = amax * (1.0 / E4M3_MAX)
            scale_ref[...] = sc
            out_ref[...] = (y / sc[:, None]).astype(jnp.float8_e4m3fn)
        else:
            out_ref[...] = y.astype(jnp.bfloat16)

    in_specs = [
        pl.BlockSpec((block_m, block_c), lambda i: (i, 0)),
        None if w_f32 is None else pl.BlockSpec((block_c,), lambda i: (0,)),
        None if b_f32 is None else pl.BlockSpec((block_c,), lambda i: (0,)),
    ]
    if fp8:
        yq, sc = pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((m_padded, c), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((m_padded,), jnp.float32),
            ),
            in_specs=in_specs,
            out_specs=(
                pl.BlockSpec((block_m, block_c), lambda i: (i, 0)),
                pl.BlockSpec((block_m,), lambda i: (i,)),
            ),
            grid=(m_padded // block_m,),
            compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
        )(x, w_f32, b_f32)
        return (yq[:m], sc[:m]) if m_pad else (yq, sc)

    def kernel_bf16(x_ref, w_ref, b_ref, out_ref):
        kernel(x_ref, w_ref, b_ref, out_ref, None)

    y = pl.pallas_call(
        kernel_bf16,
        out_shape=jax.ShapeDtypeStruct((m_padded, c), jnp.bfloat16),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((block_m, block_c), lambda i: (i, 0)),
        grid=(m_padded // block_m,),
        compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=2),
    )(x, w_f32, b_f32)
    return y[:m] if m_pad else y


@functools.lru_cache(maxsize=16)
def _make_triton_ln_bf16_op(eps: float):
    @jax.custom_batching.custom_vmap
    def primal(x, weight, bias):
        return _launch_triton_layer_norm_2d(x, weight, bias, eps=eps, fp8=False)

    @primal.def_vmap
    def primal_vmap(axis_size, in_batched, x, weight, bias):
        b_x, b_w, b_b = in_batched
        if not (b_w or b_b):
            x_b = x if b_x else jnp.broadcast_to(x, (axis_size, *x.shape))
            m = x_b.shape[1]
            y = primal(x_b.reshape(axis_size * m, x_b.shape[2]), weight, bias)
            return y.reshape(axis_size, m, -1), True
        in_axes = tuple(0 if b else None for b in in_batched)
        return (
            jax.vmap(functools.partial(_ref_layer_norm_bf16_2d, eps=eps), in_axes=in_axes)(
                x, weight, bias
            ),
            True,
        )

    @jax.custom_vjp
    def wrapped(x, weight, bias):
        return primal(x, weight, bias)

    def fwd(x, weight, bias):
        return primal(x, weight, bias), (x, weight, bias)

    def bwd(res, grad_out):
        _, vjp_fn = jax.vjp(functools.partial(_ref_layer_norm_bf16_2d, eps=eps), *res)
        return vjp_fn(grad_out)

    wrapped.defvjp(fwd, bwd)
    return wrapped


@functools.lru_cache(maxsize=16)
def _make_triton_ln_fp8_op(eps: float):
    @jax.custom_batching.custom_vmap
    def primal(x, weight, bias):
        return _launch_triton_layer_norm_2d(x, weight, bias, eps=eps, fp8=True)

    @primal.def_vmap
    def primal_vmap(axis_size, in_batched, x, weight, bias):
        b_x, b_w, b_b = in_batched
        if not (b_w or b_b):
            x_b = x if b_x else jnp.broadcast_to(x, (axis_size, *x.shape))
            m = x_b.shape[1]
            yq, sc = primal(x_b.reshape(axis_size * m, x_b.shape[2]), weight, bias)
            return (yq.reshape(axis_size, m, -1), sc.reshape(axis_size, m)), (True, True)
        in_axes = tuple(0 if b else None for b in in_batched)
        return (
            jax.vmap(functools.partial(_ref_layer_norm_fp8_2d, eps=eps), in_axes=in_axes)(
                x, weight, bias
            ),
            (True, True),
        )

    return primal


def can_use_triton_layer_norm(x: Array) -> bool:
    """Return True if the fused Pallas Triton LayerNorm kernel handles `x`."""
    if not (HAS_TRITON and is_mosaic_gpu()):
        return False
    if x.dtype != jnp.bfloat16 or x.ndim < 2:
        return False
    c = x.shape[-1]
    return c in (128, 256, 384, 512, 768, 1024) and (x.size // c) >= 16384


def layer_norm_bf16(
    x: Float[Array, "... C"],
    weight: Float[Array, " C"] | None,
    bias: Float[Array, " C"] | None,
    *,
    eps: float = 1e-5,
    use_triton: bool = True,
) -> Float[Array, "... C"]:
    """Compute LayerNorm returning `bfloat16` via fused Pallas Triton when eligible."""
    lead, c = x.shape[:-1], x.shape[-1]
    if use_triton and can_use_triton_layer_norm(x):
        y = _make_triton_ln_bf16_op(float(eps))(x.reshape(-1, c), weight, bias)
        return y.reshape(*lead, c)
    return _ref_layer_norm_bf16_2d(x.reshape(-1, c), weight, bias, eps=eps).reshape(*lead, c)


def layer_norm_fp8(
    x: Float[Array, "... C"],
    weight: Float[Array, " C"] | None,
    bias: Float[Array, " C"] | None,
    *,
    eps: float = 1e-5,
    use_triton: bool = True,
) -> tuple[Array, Float[Array, "..."]]:
    """Compute LayerNorm and row-wise `float8_e4m3fn` quantization in a single fused kernel."""
    lead, c = x.shape[:-1], x.shape[-1]
    if use_triton and can_use_triton_layer_norm(x):
        yq, sc = _make_triton_ln_fp8_op(float(eps))(x.reshape(-1, c), weight, bias)
        return yq.reshape(*lead, c), sc.reshape(*lead)
    yq, sc = _ref_layer_norm_fp8_2d(x.reshape(-1, c), weight, bias, eps=eps)
    return yq.reshape(*lead, c), sc.reshape(*lead)


# ---------------------------------------------------------------------------
# Fused channel-major transpose + LayerNorm (eliminates moveaxis(x_cm, 0, -1))
# ---------------------------------------------------------------------------


def _ref_transpose_ln_bf16_3d(
    x_cm: Float[Array, "B C M"],
    weight: Float[Array, " C"] | None,
    bias: Float[Array, " C"] | None,
    *,
    eps: float,
) -> Float[Array, "B M C"]:
    x = jnp.swapaxes(x_cm, 1, 2)
    b, m, c = x.shape
    return _ref_layer_norm_bf16_2d(x.reshape(b * m, c), weight, bias, eps=eps).reshape(b, m, c)


def _ref_transpose_ln_fp8_3d(
    x_cm: Float[Array, "B C M"],
    weight: Float[Array, " C"] | None,
    bias: Float[Array, " C"] | None,
    pre_scale: Float[Array, " C"] | None = None,
    *,
    eps: float,
) -> tuple[Array, Float[Array, "B M"]]:
    x = jnp.swapaxes(x_cm, 1, 2).astype(jnp.float32)
    if pre_scale is not None:
        x = x * pre_scale.astype(jnp.float32)
    b, m, c = x.shape
    yq, sc = _ref_layer_norm_fp8_2d(x.reshape(b * m, c), weight, bias, eps=eps)
    return yq.reshape(b, m, c), sc.reshape(b, m)


def _launch_triton_transpose_ln_3d(
    x_cm: Float[Array, "B C M"],
    weight: Float[Array, " C"] | None,
    bias: Float[Array, " C"] | None,
    pre_scale: Float[Array, " C"] | None = None,
    *,
    eps: float,
    fp8: bool,
):
    bsz, c, m = x_cm.shape
    block_m = 64
    m_pad = -m % block_m
    if m_pad:
        x_cm = jnp.pad(x_cm, [(0, 0), (0, 0), (0, m_pad)])
    m_padded = m + m_pad
    w_f32 = None if weight is None else weight.astype(jnp.float32)
    b_f32 = None if bias is None else bias.astype(jnp.float32)
    ps_f32 = None if pre_scale is None else pre_scale.astype(jnp.float32)

    def kernel(x_ref, w_ref, b_ref, ps_ref, out_ref, sc_ref):
        xv = x_ref[0, :, :].astype(jnp.float32).T  # [block_m, C]
        if ps_ref is not None:
            xv = xv * ps_ref[...][None, :]
        mean = jnp.sum(xv, axis=-1, keepdims=True) * (1.0 / c)
        d = xv - mean
        var = jnp.sum(d * d, axis=-1, keepdims=True) * (1.0 / c)
        y = d * lax.rsqrt(var + eps)
        if w_ref is not None:
            y = y * w_ref[...][None, :]
        if b_ref is not None:
            y = y + b_ref[...][None, :]
        if fp8:
            amax = jnp.maximum(jnp.max(jnp.abs(y), axis=-1), jnp.float32(1e-12))
            sc = amax * (1.0 / E4M3_MAX)
            sc_ref[0, :] = sc
            out_ref[0, :, :] = (y / sc[:, None]).astype(jnp.float8_e4m3fn)
        else:
            out_ref[0, :, :] = y.astype(jnp.bfloat16)

    in_specs = [
        pl.BlockSpec((1, c, block_m), lambda bi, mi: (bi, 0, mi)),
        None if w_f32 is None else pl.BlockSpec((c,), lambda bi, mi: (0,)),
        None if b_f32 is None else pl.BlockSpec((c,), lambda bi, mi: (0,)),
        None if ps_f32 is None else pl.BlockSpec((c,), lambda bi, mi: (0,)),
    ]
    if fp8:
        yq, sc = pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((bsz, m_padded, c), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((bsz, m_padded), jnp.float32),
            ),
            in_specs=in_specs,
            out_specs=(
                pl.BlockSpec((1, block_m, c), lambda bi, mi: (bi, mi, 0)),
                pl.BlockSpec((1, block_m), lambda bi, mi: (bi, mi)),
            ),
            grid=(bsz, m_padded // block_m),
            compiler_params=pltriton.CompilerParams(num_warps=8, num_stages=2),
        )(x_cm, w_f32, b_f32, ps_f32)
        return (yq[:, :m, :], sc[:, :m]) if m_pad else (yq, sc)

    def kernel_bf16(x_ref, w_ref, b_ref, ps_ref, out_ref):
        kernel(x_ref, w_ref, b_ref, ps_ref, out_ref, None)

    y = pl.pallas_call(
        kernel_bf16,
        out_shape=jax.ShapeDtypeStruct((bsz, m_padded, c), jnp.bfloat16),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((1, block_m, c), lambda bi, mi: (bi, mi, 0)),
        grid=(bsz, m_padded // block_m),
        compiler_params=pltriton.CompilerParams(num_warps=8, num_stages=2),
    )(x_cm, w_f32, b_f32, ps_f32)
    return y[:, :m, :] if m_pad else y


@functools.lru_cache(maxsize=16)
def _make_triton_tln_bf16_op(eps: float):
    @jax.custom_batching.custom_vmap
    def primal(x_cm, weight, bias):
        # x_cm: [C, M] -> [M, C]
        return _launch_triton_transpose_ln_3d(x_cm[None], weight, bias, eps=eps, fp8=False)[0]

    @primal.def_vmap
    def primal_vmap(axis_size, in_batched, x_cm, weight, bias):
        b_x, b_w, b_b = in_batched
        if not (b_w or b_b):
            x_b = x_cm if b_x else jnp.broadcast_to(x_cm, (axis_size, *x_cm.shape))
            return _launch_triton_transpose_ln_3d(x_b, weight, bias, eps=eps, fp8=False), True
        in_axes = tuple(0 if b else None for b in in_batched)
        return (
            jax.vmap(
                lambda x, w, b: _ref_transpose_ln_bf16_3d(x[None], w, b, eps=eps)[0],
                in_axes=in_axes,
            )(x_cm, weight, bias),
            True,
        )

    @jax.custom_vjp
    def wrapped(x_cm, weight, bias):
        return primal(x_cm, weight, bias)

    def fwd(x_cm, weight, bias):
        return primal(x_cm, weight, bias), (x_cm, weight, bias)

    def bwd(res, grad_out):
        _, vjp_fn = jax.vjp(
            lambda x, w, b: _ref_transpose_ln_bf16_3d(x[None], w, b, eps=eps)[0], *res
        )
        return vjp_fn(grad_out)

    wrapped.defvjp(fwd, bwd)
    return wrapped


@functools.lru_cache(maxsize=16)
def _make_triton_tln_fp8_op(eps: float):
    @jax.custom_batching.custom_vmap
    def primal(x_cm, weight, bias, pre_scale):
        yq, sc = _launch_triton_transpose_ln_3d(
            x_cm[None], weight, bias, pre_scale, eps=eps, fp8=True
        )
        return yq[0], sc[0]

    @primal.def_vmap
    def primal_vmap(axis_size, in_batched, x_cm, weight, bias, pre_scale):
        b_x, b_w, b_b, b_ps = in_batched
        if not (b_w or b_b or b_ps):
            x_b = x_cm if b_x else jnp.broadcast_to(x_cm, (axis_size, *x_cm.shape))
            return _launch_triton_transpose_ln_3d(
                x_b, weight, bias, pre_scale, eps=eps, fp8=True
            ), (True, True)
        in_axes = tuple(0 if b else None for b in in_batched)
        return (
            jax.vmap(
                lambda x, w, b, ps: tuple(
                    t[0] for t in _ref_transpose_ln_fp8_3d(x[None], w, b, ps, eps=eps)
                ),
                in_axes=in_axes,
            )(x_cm, weight, bias, pre_scale),
            (True, True),
        )

    return primal


def can_use_triton_transpose_ln(x_cm: Array) -> bool:
    """Return True if fused Triton transpose + LayerNorm handles channel-first `x_cm` (`[C, ...]`)."""
    if not (HAS_TRITON and is_mosaic_gpu()):
        return False
    if x_cm.dtype != jnp.bfloat16 or x_cm.ndim < 2:
        return False
    c = x_cm.shape[0]
    m = x_cm.size // c
    return c in (128, 256, 512) and m >= 4096


def transpose_layer_norm_bf16(
    x_cm: Float[Array, "C ..."],
    weight: Float[Array, " C"] | None,
    bias: Float[Array, " C"] | None,
    *,
    eps: float = 1e-5,
    use_triton: bool = True,
) -> Float[Array, "... C"]:
    """Fused `moveaxis(x_cm, 0, -1)` + `LayerNorm` returning `bfloat16`."""
    c, spatial = x_cm.shape[0], x_cm.shape[1:]
    if use_triton and can_use_triton_transpose_ln(x_cm):
        y = _make_triton_tln_bf16_op(float(eps))(x_cm.reshape(c, -1), weight, bias)
        return y.reshape(*spatial, c)
    return layer_norm_bf16(jnp.moveaxis(x_cm, 0, -1), weight, bias, eps=eps, use_triton=use_triton)


def transpose_layer_norm_fp8(
    x_cm: Float[Array, "C ..."],
    weight: Float[Array, " C"] | None,
    bias: Float[Array, " C"] | None,
    *,
    pre_scale: Float[Array, " C"] | None = None,
    eps: float = 1e-5,
    use_triton: bool = True,
) -> tuple[Array, Float[Array, "..."]]:
    """Fused `moveaxis(x_cm, 0, -1)` + optional `pre_scale` + `LayerNorm` + row-wise FP8 quant."""
    c, spatial = x_cm.shape[0], x_cm.shape[1:]
    if use_triton and can_use_triton_transpose_ln(x_cm):
        yq, sc = _make_triton_tln_fp8_op(float(eps))(x_cm.reshape(c, -1), weight, bias, pre_scale)
        return yq.reshape(*spatial, c), sc.reshape(*spatial)
    x = jnp.moveaxis(x_cm, 0, -1).astype(jnp.float32)
    if pre_scale is not None:
        x = x * pre_scale.astype(jnp.float32)
    yq, sc = _ref_layer_norm_fp8_2d(x.reshape(-1, c), weight, bias, eps=eps)
    return yq.reshape(*spatial, c), sc.reshape(*spatial)
