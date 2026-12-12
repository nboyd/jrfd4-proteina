"""Torch-free tests for `jrfd4_proteina.accelerate` and its Hopper/Blackwell kernels."""

import subprocess
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from jrfd4_proteina import accelerate
from jrfd4_proteina.accelerate import (
    AcceleratedPairTransition,
    AcceleratedTriangleMultiplication,
    AcceleratedTrunk,
    FP8PairTransition,
    FP8TriangleMultiplication,
)
from jrfd4_proteina.backend import stack_modules
from jrfd4_proteina.kernels import (
    fused_relu_mlp_bf16,
    fused_relu_mlp_fp8,
    gated_projection,
    gated_projection_fp8,
    is_hopper,
    is_mosaic_gpu,
    layer_norm_bf16,
    layer_norm_fp8,
    quantize_fp8_channel,
    quantize_fp8_row,
    transpose_layer_norm_bf16,
    transpose_layer_norm_fp8,
)
from jrfd4_proteina.layers import (
    AdaptiveLayerNorm,
    AdaptiveOutputScale,
    AttnAndTransition,
    LayerNorm,
    Linear,
    MultiHeadBiasedAttentionADALN,
    PairBiasAttention,
    PairReprUpdate,
    PairTransition,
    RMSNorm,
    Transition,
    TransitionADALN,
    TriangleMultiplication,
    matmul_dtype,
)
from jrfd4_proteina.model import Trunk


def _make_linear(key, d_in: int, d_out: int, *, bias: bool = True) -> Linear:
    w = jax.random.normal(key, (d_out, d_in), jnp.float32) * (d_in**-0.5)
    b = jnp.zeros((d_out,), jnp.float32) if bias else None
    return Linear(w, b)


def _make_norm(d: int, *, rms: bool = False):
    return RMSNorm(jnp.ones((d,), jnp.float32)) if rms else LayerNorm(jnp.ones((d,), jnp.float32), jnp.zeros((d,), jnp.float32))


def _make_adaln(key, d: int, c: int, *, rms: bool = True) -> AdaptiveLayerNorm:
    k1, k2 = jax.random.split(key)
    return AdaptiveLayerNorm(
        norm=_make_norm(d, rms=rms),
        norm_cond=_make_norm(c, rms=rms),
        to_gamma=_make_linear(k1, c, d, bias=False),
        to_beta=_make_linear(k2, c, d, bias=False),
    )


def _make_attn_and_transition(key, *, d: int, heads: int, c: int, p: int | None) -> AttnAndTransition:
    keys = iter(jax.random.split(key, 12))
    mha = PairBiasAttention(
        node_norm=_make_norm(d, rms=True),
        to_qkv=_make_linear(next(keys), d, 3 * d, bias=False),
        to_g=_make_linear(next(keys), d, d, bias=False),
        to_out_node=_make_linear(next(keys), d, d, bias=False),
        pair_norm=None if p is None else _make_norm(p, rms=True),
        to_bias=None if p is None else _make_linear(next(keys), p, heads, bias=False),
        q_layer_norm=_make_norm(d, rms=True),
        k_layer_norm=_make_norm(d, rms=True),
        heads=heads,
    )
    mhba = MultiHeadBiasedAttentionADALN(
        adaln=_make_adaln(next(keys), d, c, rms=True),
        mha=mha,
        scale_output=AdaptiveOutputScale(_make_linear(next(keys), c, d, bias=True)),
    )
    trans = TransitionADALN(
        adaln=_make_adaln(next(keys), d, c, rms=True),
        transition=Transition(
            linear_in=_make_linear(next(keys), d, 4 * d, bias=False),
            linear_out=_make_linear(next(keys), 2 * d, d, bias=False),
            norm=None,
        ),
        scale_output=AdaptiveOutputScale(_make_linear(next(keys), c, d, bias=True)),
    )
    return AttnAndTransition(mhba=mhba, transition=trans, use_attn_pair_bias=p is not None)


def _make_tri_mult(key, p: int, c_hidden: int, *, outgoing: bool) -> TriangleMultiplication:
    keys = iter(jax.random.split(key, 6))
    return TriangleMultiplication(
        layer_norm_in=_make_norm(p, rms=False),
        layer_norm_out=_make_norm(c_hidden, rms=False),
        linear_a_p=_make_linear(next(keys), p, c_hidden, bias=False),
        linear_a_g=_make_linear(next(keys), p, c_hidden, bias=False),
        linear_b_p=_make_linear(next(keys), p, c_hidden, bias=False),
        linear_b_g=_make_linear(next(keys), p, c_hidden, bias=False),
        linear_g=_make_linear(next(keys), p, p, bias=False),
        linear_z=_make_linear(next(keys), c_hidden, p, bias=False),
        outgoing=outgoing,
    )


def _make_pair_update(key, d: int, p: int, c_hidden: int, *, hadamard_write: bool = True) -> PairReprUpdate:
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    pt = PairTransition(
        layer_norm=_make_norm(p, rms=False),
        linear_1=_make_linear(k4, p, 2 * p, bias=False),
        linear_2=_make_linear(k5, 2 * p, p, bias=False),
    )
    return PairReprUpdate(
        layer_norm_in=_make_norm(d, rms=False),
        linear_x=_make_linear(k1, d, 2 * p, bias=False),
        transition_out=pt,
        tri_mult_out=_make_tri_mult(k2, p, c_hidden, outgoing=True),
        tri_mult_in=_make_tri_mult(k3, p, c_hidden, outgoing=False),
        hadamard_write=hadamard_write,
    )


def _make_trunk(key, *, n_blocks: int, every: int, d: int = 32, heads: int = 4, c: int = 16, p: int | None = 128, c_hidden: int = 64) -> Trunk:
    keys = iter(jax.random.split(key, n_blocks * (every + 1)))
    blocks = [
        stack_modules([_make_attn_and_transition(next(keys), d=d, heads=heads, c=c, p=p) for _ in range(every)])
        for _ in range(n_blocks)
    ]
    attn = stack_modules(blocks)
    if p is None:
        return Trunk(attn=attn, pair=None, every=every)
    pairs = stack_modules([_make_pair_update(next(keys), d=d, p=p, c_hidden=c_hidden) for _ in range(n_blocks)])
    return Trunk(attn=attn, pair=pairs, every=every)


def _leaf_bytes(module) -> int:
    return sum(x.nbytes for x in jax.tree.leaves(module) if eqx.is_array(x))


def test_accelerate_import_does_not_pull_in_torch():
    code = "import sys, jrfd4_proteina.accelerate; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


# ---------------------------------------------------------------------------
# Kernel tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("c", [128, 256, 384])
def test_layer_norm_bf16_and_fp8_parity_vmap_grad(c):
    k = jax.random.key(0)
    x = jax.random.normal(k, (2, 8192, c), jnp.bfloat16)
    w = jax.random.uniform(k, (c,), jnp.float32, 0.5, 1.5)
    b = jax.random.normal(k, (c,), jnp.float32) * 0.1

    ref = jax.vmap(lambda xi: layer_norm_bf16(xi, w, b, eps=1e-5, use_triton=False))(x)
    got = jax.vmap(lambda xi: layer_norm_bf16(xi, w, b, eps=1e-5, use_triton=True))(x)
    assert got.dtype == jnp.bfloat16
    assert float(jnp.max(jnp.abs(got.astype(jnp.float32) - ref.astype(jnp.float32)))) < 0.05

    # Gradient check on smaller input
    xs = jax.random.normal(k, (2, 16384, c), jnp.bfloat16)
    g_ref = jax.grad(lambda a: layer_norm_bf16(a, w, b, use_triton=False).astype(jnp.float32).sum())(xs)
    g_got = jax.grad(lambda a: layer_norm_bf16(a, w, b, use_triton=True).astype(jnp.float32).sum())(xs)
    assert float(jnp.max(jnp.abs(g_got.astype(jnp.float32) - g_ref.astype(jnp.float32)))) < 0.25

    # FP8 fused LayerNorm + quantize
    yq_ref, sc_ref = jax.vmap(lambda xi: layer_norm_fp8(xi, w, b, use_triton=False))(x)
    yq_got, sc_got = jax.vmap(lambda xi: layer_norm_fp8(xi, w, b, use_triton=True))(x)
    assert yq_got.dtype == jnp.float8_e4m3fn
    deq_ref = yq_ref.astype(jnp.float32) * sc_ref[..., None]
    deq_got = yq_got.astype(jnp.float32) * sc_got[..., None]
    assert float(jnp.max(jnp.abs(deq_got - deq_ref))) < 0.15


@pytest.mark.parametrize("mode", ["sigmoid", "silu"])
@pytest.mark.parametrize("channel_major", [False, True])
def test_gated_projection_bf16_and_fp8_parity_and_vmap(mode, channel_major):
    k = jax.random.key(1)
    b, m, k_dim, n_dim = 2, 4096, 128, 128
    x = jax.random.normal(k, (b, m, k_dim), jnp.bfloat16) * 0.5
    wa = jax.random.normal(jax.random.fold_in(k, 1), (n_dim, k_dim), jnp.bfloat16) * 0.1
    wb = jax.random.normal(jax.random.fold_in(k, 2), (n_dim, k_dim), jnp.bfloat16) * 0.1
    mask = jax.random.bernoulli(jax.random.fold_in(k, 3), 0.9, (b, m))

    ref = jax.vmap(lambda xi, mi: gated_projection(xi, wa, wb, mask=mi, mode=mode, channel_major=channel_major, use_mosaic_gpu=False))(x, mask)
    got = jax.vmap(lambda xi, mi: gated_projection(xi, wa, wb, mask=mi, mode=mode, channel_major=channel_major, use_mosaic_gpu=True))(x, mask)
    assert got.shape == ref.shape
    assert float(jnp.max(jnp.abs(got.astype(jnp.float32) - ref.astype(jnp.float32)))) < 0.05

    # Gradient check (BF16)
    g_ref = jax.grad(lambda a: gated_projection(a, wa, wb, mode=mode, channel_major=channel_major, use_mosaic_gpu=False).astype(jnp.float32).sum())(x[0])
    g_got = jax.grad(lambda a: gated_projection(a, wa, wb, mode=mode, channel_major=channel_major, use_mosaic_gpu=True).astype(jnp.float32).sum())(x[0])
    assert float(jnp.max(jnp.abs(g_got.astype(jnp.float32) - g_ref.astype(jnp.float32)))) < 0.5

    # FP8 check
    xq, xsc = quantize_fp8_row(x)
    waq, wasc = quantize_fp8_channel(wa)
    wbq, wbsc = quantize_fp8_channel(wb)
    ref8 = jax.vmap(lambda xi, xsi, mi: gated_projection_fp8(xi, xsi, waq, wasc, wbq, wbsc, mask=mi, mode=mode, channel_major=channel_major, use_mosaic_gpu=False))(xq, xsc, mask)
    got8 = jax.vmap(lambda xi, xsi, mi: gated_projection_fp8(xi, xsi, waq, wasc, wbq, wbsc, mask=mi, mode=mode, channel_major=channel_major, use_mosaic_gpu=True))(xq, xsc, mask)
    assert got8.shape == ref8.shape
    assert float(jnp.max(jnp.abs(got8.astype(jnp.float32) - ref8.astype(jnp.float32)))) < 0.1

    # Direct FP8 output (used by outgoing TriMul FP8 einsum; 1 E4M3 ULP at ~3.0 is 0.25)
    if channel_major:
        ref8_f8 = jax.vmap(lambda xi, xsi, mi: gated_projection_fp8(xi, xsi, waq, wasc, wbq, wbsc, mask=mi, mode=mode, channel_major=True, out_fp8=True, use_mosaic_gpu=False))(xq, xsc, mask)
        got8_f8 = jax.vmap(lambda xi, xsi, mi: gated_projection_fp8(xi, xsi, waq, wasc, wbq, wbsc, mask=mi, mode=mode, channel_major=True, out_fp8=True, use_mosaic_gpu=True))(xq, xsc, mask)
        assert got8_f8.dtype == jnp.float8_e4m3fn and got8_f8.shape == ref8_f8.shape
        diff_f8 = jnp.abs(got8_f8.astype(jnp.float32) - ref8_f8.astype(jnp.float32))
        assert float(jnp.mean(diff_f8)) < 0.01 and float(jnp.max(diff_f8)) <= 0.5


def test_gated_projection_dual_k_residual_bf16_and_fp8():
    k = jax.random.key(11)
    b, m, ka, kb, n = 2, 4096, 256, 384, 384
    xa = jax.random.normal(k, (b, m, ka), jnp.bfloat16) * 0.5
    xb = jax.random.normal(jax.random.fold_in(k, 1), (b, m, kb), jnp.bfloat16) * 0.5
    wa = jax.random.normal(jax.random.fold_in(k, 2), (n, ka), jnp.bfloat16) * 0.05
    wb = jax.random.normal(jax.random.fold_in(k, 3), (n, kb), jnp.bfloat16) * 0.05
    res = jax.random.normal(jax.random.fold_in(k, 4), (b, m, n), jnp.bfloat16)
    mask = jax.random.bernoulli(jax.random.fold_in(k, 5), 0.9, (b, m))

    ref = jax.vmap(lambda a, b_, m_, r: gated_projection(a, wa, wb, xb=b_, mask=m_, residual=r, mode="sigmoid", use_mosaic_gpu=False))(xa, xb, mask, res)
    got = jax.vmap(lambda a, b_, m_, r: gated_projection(a, wa, wb, xb=b_, mask=m_, residual=r, mode="sigmoid", use_mosaic_gpu=True))(xa, xb, mask, res)
    assert got.shape == ref.shape
    assert float(jnp.max(jnp.abs(got.astype(jnp.float32) - ref.astype(jnp.float32)))) < 0.05

    g_ref = jax.grad(lambda a: gated_projection(a, wa, wb, xb=xb[0], mask=mask[0], residual=res[0], mode="sigmoid", use_mosaic_gpu=False).astype(jnp.float32).sum())(xa[0])
    g_got = jax.grad(lambda a: gated_projection(a, wa, wb, xb=xb[0], mask=mask[0], residual=res[0], mode="sigmoid", use_mosaic_gpu=True).astype(jnp.float32).sum())(xa[0])
    assert float(jnp.max(jnp.abs(g_got.astype(jnp.float32) - g_ref.astype(jnp.float32)))) < 0.25

    xaq, xsa = quantize_fp8_row(xa)
    xbq, xsb = quantize_fp8_row(xb)
    waq, wsa = quantize_fp8_channel(wa)
    wbq, wsb = quantize_fp8_channel(wb)
    ref8 = jax.vmap(lambda a, sa, b_, sb, m_, r: gated_projection_fp8(a, sa, waq, wsa, wbq, wsb, xb_q=b_, xsb=sb, mask=m_, residual=r, mode="sigmoid", use_mosaic_gpu=False))(xaq, xsa, xbq, xsb, mask, res)
    got8 = jax.vmap(lambda a, sa, b_, sb, m_, r: gated_projection_fp8(a, sa, waq, wsa, wbq, wsb, xb_q=b_, xsb=sb, mask=m_, residual=r, mode="sigmoid", use_mosaic_gpu=True))(xaq, xsa, xbq, xsb, mask, res)
    assert got8.shape == ref8.shape
    assert float(jnp.max(jnp.abs(got8.astype(jnp.float32) - ref8.astype(jnp.float32)))) < 0.1


def test_transpose_layer_norm_bf16_and_fp8_vmap_and_grad():
    k = jax.random.key(12)
    b, c, h, w_dim = 2, 256, 64, 64
    x_cm = jax.random.normal(k, (b, c, h, w_dim), jnp.bfloat16)
    w = jax.random.uniform(k, (c,), jnp.float32, 0.5, 1.5)
    bias = jax.random.normal(k, (c,), jnp.float32) * 0.1
    pre_scale = jax.random.uniform(jax.random.fold_in(k, 1), (c,), jnp.float32, 0.2, 2.0)

    ref = jax.vmap(lambda xi: transpose_layer_norm_bf16(xi, w, bias, use_triton=False))(x_cm)
    got = jax.vmap(lambda xi: transpose_layer_norm_bf16(xi, w, bias, use_triton=True))(x_cm)
    assert got.shape == ref.shape == (b, h, w_dim, c)
    assert float(jnp.max(jnp.abs(got.astype(jnp.float32) - ref.astype(jnp.float32)))) < 0.05

    g_ref = jax.grad(lambda a: transpose_layer_norm_bf16(a, w, bias, use_triton=False).astype(jnp.float32).sum())(x_cm[0])
    g_got = jax.grad(lambda a: transpose_layer_norm_bf16(a, w, bias, use_triton=True).astype(jnp.float32).sum())(x_cm[0])
    assert float(jnp.max(jnp.abs(g_got.astype(jnp.float32) - g_ref.astype(jnp.float32)))) < 0.25

    rq, rs = jax.vmap(lambda xi: transpose_layer_norm_fp8(xi, w, bias, pre_scale=pre_scale, use_triton=False))(x_cm)
    gq, gs = jax.vmap(lambda xi: transpose_layer_norm_fp8(xi, w, bias, pre_scale=pre_scale, use_triton=True))(x_cm)
    assert gq.dtype == jnp.float8_e4m3fn and gq.shape == rq.shape
    deq_r = rq.astype(jnp.float32) * rs[..., None]
    deq_g = gq.astype(jnp.float32) * gs[..., None]
    diff_tln = jnp.abs(deq_g - deq_r)
    assert float(jnp.mean(diff_tln)) < 1e-3 and float(jnp.max(diff_tln)) < 0.5


def test_fused_relu_mlp_fp8_parity_and_vmap():
    k = jax.random.key(2)
    b, m, p, h = 2, 4096, 384, 768
    z = jax.random.normal(k, (b, m, p), jnp.bfloat16)
    lw, lb = jnp.ones((p,), jnp.float32), jnp.zeros((p,), jnp.float32)
    zq, zsc = jax.vmap(lambda zi: layer_norm_fp8(zi, lw, lb))(z)

    w1 = jax.random.normal(jax.random.fold_in(k, 1), (h, p), jnp.float32) * (p**-0.5)
    w2 = jax.random.normal(jax.random.fold_in(k, 2), (p, h), jnp.float32) * (h**-0.5)
    alpha = jnp.maximum(jnp.linalg.norm(w1, axis=-1), jnp.float32(1e-6))
    w1q, w1sc = quantize_fp8_channel(w1 / alpha[:, None])
    w2q, w2sc = quantize_fp8_channel(w2 * alpha[None, :])
    mask = jax.random.bernoulli(jax.random.fold_in(k, 3), 0.9, (b, m))

    ref = jax.vmap(
        lambda zqi, zsci, mi, zi: fused_relu_mlp_fp8(
            zqi, zsci, w1q, w1sc, w2q, w2sc, mask=mi, residual=zi, use_mosaic_gpu=False
        )
    )(zq, zsc, mask, z)
    got = jax.vmap(
        lambda zqi, zsci, mi, zi: fused_relu_mlp_fp8(
            zqi, zsci, w1q, w1sc, w2q, w2sc, mask=mi, residual=zi, use_mosaic_gpu=True
        )
    )(zq, zsc, mask, z)

    assert got.shape == ref.shape == (b, m, p)
    rel_rmse = float(jnp.sqrt(jnp.mean((got.astype(jnp.float32) - ref.astype(jnp.float32)) ** 2))) / float(
        jnp.sqrt(jnp.mean(ref.astype(jnp.float32) ** 2))
    )
    assert rel_rmse < (0.05 if is_hopper() else 1e-4)


def test_fused_relu_mlp_bf16_parity_vmap_and_grad():
    k = jax.random.key(22)
    b, m, p, h = 2, 4096, 384, 768
    x = jax.random.normal(k, (b, m, p), jnp.bfloat16) * 0.5
    res = jax.random.normal(jax.random.fold_in(k, 1), (b, m, p), jnp.bfloat16)
    w1 = jax.random.normal(jax.random.fold_in(k, 2), (h, p), jnp.bfloat16) * (p**-0.5)
    w2 = jax.random.normal(jax.random.fold_in(k, 3), (p, h), jnp.bfloat16) * (h**-0.5)
    mask = jax.random.bernoulli(jax.random.fold_in(k, 4), 0.9, (b, m))

    ref = jax.vmap(
        lambda xi, mi, ri: fused_relu_mlp_bf16(xi, w1, w2, mask=mi, residual=ri, use_mosaic_gpu=False)
    )(x, mask, res)
    got = jax.vmap(
        lambda xi, mi, ri: fused_relu_mlp_bf16(xi, w1, w2, mask=mi, residual=ri, use_mosaic_gpu=True)
    )(x, mask, res)
    assert got.shape == ref.shape == (b, m, p)
    assert float(jnp.max(jnp.abs(got.astype(jnp.float32) - ref.astype(jnp.float32)))) < 0.05

    g_ref = jax.grad(
        lambda a: fused_relu_mlp_bf16(a, w1, w2, mask=mask[0], residual=res[0], use_mosaic_gpu=False)
        .astype(jnp.float32)
        .sum()
    )(x[0])
    g_got = jax.grad(
        lambda a: fused_relu_mlp_bf16(a, w1, w2, mask=mask[0], residual=res[0], use_mosaic_gpu=True)
        .astype(jnp.float32)
        .sum()
    )(x[0])
    assert float(jnp.max(jnp.abs(g_got.astype(jnp.float32) - g_ref.astype(jnp.float32)))) < 0.25


# ---------------------------------------------------------------------------
# Module & Trunk tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("outgoing", [True, False])
def test_accelerated_triangle_multiplication_parity_and_no_duplicate_weights(outgoing):
    k = jax.random.key(3)
    tm = _make_tri_mult(k, p=128, c_hidden=64, outgoing=outgoing)
    tm_bf16 = matmul_dtype(tm, jnp.bfloat16)
    acc_bf16 = AcceleratedTriangleMultiplication.from_module(tm_bf16)
    acc_fp8 = FP8TriangleMultiplication.from_module(tm_bf16)

    # Zero duplicate weights: BF16 exact same byte count, FP8 strictly smaller
    assert _leaf_bytes(acc_bf16) == _leaf_bytes(tm_bf16)
    assert _leaf_bytes(acc_fp8) < _leaf_bytes(tm_bf16)

    z = jax.random.normal(k, (16, 16, 128), jnp.bfloat16)
    pm = jnp.ones((16, 16), jnp.bool_)
    ref = z + tm_bf16(z, pm).astype(jnp.bfloat16)
    got_bf16 = acc_bf16(z, pm)
    got_fp8 = acc_fp8(z, pm)
    assert float(jnp.max(jnp.abs(got_bf16.astype(jnp.float32) - ref.astype(jnp.float32)))) < 0.05
    assert float(jnp.max(jnp.abs(got_fp8.astype(jnp.float32) - ref.astype(jnp.float32)))) < 0.25


def test_accelerated_pair_transition_parity_and_no_duplicate_weights():
    k = jax.random.key(4)
    pt = PairTransition(
        layer_norm=_make_norm(128, rms=False),
        linear_1=_make_linear(jax.random.fold_in(k, 1), 128, 256, bias=False),
        linear_2=_make_linear(jax.random.fold_in(k, 2), 256, 128, bias=False),
    )
    pt_bf16 = matmul_dtype(pt, jnp.bfloat16)
    acc_bf16 = AcceleratedPairTransition.from_module(pt_bf16)
    acc_fp8 = FP8PairTransition.from_module(pt_bf16)

    assert _leaf_bytes(acc_bf16) == _leaf_bytes(pt_bf16)
    assert _leaf_bytes(acc_fp8) < _leaf_bytes(pt_bf16)

    z = jax.random.normal(k, (16, 16, 128), jnp.bfloat16)
    pm = jnp.ones((16, 16), jnp.bool_)
    ref = z + pt_bf16(z, pm).astype(jnp.bfloat16)
    got_bf16 = acc_bf16(z, pm)
    got_fp8 = acc_fp8(z, pm)
    assert float(jnp.max(jnp.abs(got_bf16.astype(jnp.float32) - ref.astype(jnp.float32)))) < 0.05
    assert float(jnp.max(jnp.abs(got_fp8.astype(jnp.float32) - ref.astype(jnp.float32)))) < 0.25


@pytest.mark.parametrize(
    "n_blocks,every,p,n_tokens",
    [
        (3, 2, 128, 13),  # standard every=2 with non-16-aligned N (padded to 16)
        (3, 2, 128, 32),  # standard every=2 with 16-aligned N
        (1, 2, 128, 13),  # single block edge case (no mid_pairs scan)
        (3, 1, 128, 13),  # every=1 with pairs (no tail layers)
        (3, 1, None, 13),  # no-pair trunk (decoder / encoder)
    ],
)
def test_accelerated_trunk_all_topologies_fp32_bf16_fp8_vmap_grad(n_blocks, every, p, n_tokens):
    k = jax.random.key(5)
    trunk = _make_trunk(k, n_blocks=n_blocks, every=every, d=32, heads=4, c=16, p=p, c_hidden=64)
    s = jax.random.normal(k, (n_tokens, 32), jnp.float32)
    z = None if p is None else jax.random.normal(jax.random.fold_in(k, 1), (n_tokens, n_tokens, p), jnp.float32)
    c = jax.random.normal(jax.random.fold_in(k, 2), (n_tokens, 16), jnp.float32)
    mask = jnp.arange(n_tokens) < (n_tokens - 2)

    with jax.default_matmul_precision("highest"):
        s_ref, z_ref = trunk(s, z, c, mask)

        # FP32 acceleration matches raw Trunk to IEEE fp32 precision
        acc_fp32 = accelerate(trunk, precision="fp32")
        assert isinstance(acc_fp32, AcceleratedTrunk)
        s_32, z_32 = acc_fp32(s, z, c, mask)
        assert float(jnp.max(jnp.abs(s_32 - s_ref))) < 1e-4
        if z_ref is not None:
            assert float(jnp.max(jnp.abs(z_32 - z_ref))) < 1e-4

    # BF16 acceleration + vmap + jax.grad
    acc_bf16 = accelerate(trunk, precision="bf16")
    s_16, z_16 = acc_bf16(s, z, c, mask)
    assert float(jnp.max(jnp.abs(s_16 - s_ref))) < 0.25
    if z_ref is not None:
        assert float(jnp.max(jnp.abs(z_16 - z_ref))) < 0.25

    gs_ref = jax.grad(lambda a: trunk(a, z, c, mask)[0].sum())(s)
    gs_got = jax.grad(lambda a: acc_bf16(a, z, c, mask)[0].sum())(s)
    assert gs_got.shape == gs_ref.shape
    assert jnp.all(jnp.isfinite(gs_got))

    # vmap over batch=2
    s_b = jnp.stack([s, s * 0.5])
    z_b = None if z is None else jnp.stack([z, z * 0.5])
    c_b = jnp.stack([c, c * 0.5])
    m_b = jnp.stack([mask, mask])
    sb_out, zb_out = jax.vmap(acc_bf16)(s_b, z_b, c_b, m_b)
    assert sb_out.shape == s_b.shape
    if zb_out is not None:
        assert zb_out.shape == z_b.shape

    # FP8 acceleration (when Mosaic GPU is available or via fallback on CPU/non-Hopper)
    if is_mosaic_gpu() or p is not None:
        acc_fp8 = accelerate(trunk, precision="fp8", kernels="auto")
        s_8, z_8 = jax.vmap(acc_fp8)(s_b, z_b, c_b, m_b)
        assert s_8.shape == s_b.shape and jnp.all(jnp.isfinite(s_8))
        if z_8 is not None:
            assert z_8.shape == z_b.shape and jnp.all(jnp.isfinite(z_8))


def test_accelerate_validation_errors():
    k = jax.random.key(6)
    trunk = _make_trunk(k, n_blocks=1, every=1, d=32, heads=4, c=16, p=None)
    with pytest.raises(ValueError, match="precision"):
        accelerate(trunk, precision="int4")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kernels"):
        accelerate(trunk, kernels="tpu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fp8"):
        accelerate(trunk, precision="fp8", kernels="jax")
    with pytest.raises(TypeError, match="does not support"):
        accelerate(_make_linear(k, 8, 8))

    from jrfd4_proteina import lora

    adapted = lora.attach(trunk, lora.init(trunk, k, rank=4, alpha=8.0))
    with pytest.raises(ValueError, match="lora.merge"):
        accelerate(adapted)
    merged = lora.merge(adapted)
    assert isinstance(accelerate(merged), AcceleratedTrunk)
