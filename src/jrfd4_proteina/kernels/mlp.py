"""Hopper (SM90) Mosaic GPU SMEM-resident fused 2-layer ReLU MLPs (`PairTransition`, BF16 & FP8).

Computes `residual + (relu(x @ w1.T + b1) @ w2.T + b2) * mask` without ever writing the `[M, H]`
hidden activation tensor to HBM:
- **FP8 (`fused_relu_mlp_fp8`)**: `cta_m=128` (2 compute WGs × 64 rows sharing `W1`/`W2`), loads
  `zq[128, P]` once into SMEM, keeps `H[128, H]` in FP8 SMEM via SmoothQuant diagonal equilibration
  + per-row scale `hsc = max(zsc * s, 1e-12)`, and accumulates `O = H @ W2.T` in a single WGMMA
  accumulator with TMA-prefetched residual add.
- **BF16 (`fused_relu_mlp_bf16`)**: `cta_m=64` (2 compute WGs splitting `H` and `P` in uniform
  `64×64` BF16 tiles with a 3-stage TMA weight pipeline and TMA-prefetched residual add), with
  `custom_vmap` and `custom_vjp` so `precision="bf16"` remains differentiable with `jax.grad`.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jaxtyping import Array, Bool, Float

from jrfd4_proteina.kernels.common import E4M3_MAX, is_hopper, num_sms, pl, plgpu
from jrfd4_proteina.kernels.fp8 import fp8_matmul, quantize_fp8_row

_MIN_ROWS = 4096
_TILE_M = 64
_CTA_TILE_M = _TILE_M * 2
_STAGES = 3
_MAX_SMEM_BYTES = 228 * 1024


def _ref_relu_mlp_fp8_2d(
    zq: Array,
    zsc: Float[Array, " M"],
    w1q: Array,
    w1sc: Float[Array, " H"],
    w2q: Array,
    w2sc: Float[Array, " P"],
    b1: Float[Array, " H"] | None,
    b2: Float[Array, " P"] | None,
    mask: Float[Array, " M"] | None,
    residual: Float[Array, "M P"] | None,
) -> Float[Array, "M P"]:
    h = jax.nn.relu(fp8_matmul(zq, zsc, w1q, w1sc, b1))
    hq, hsc = quantize_fp8_row(h)
    out = fp8_matmul(hq, hsc, w2q, w2sc, b2, out_dtype=jnp.float32)
    if mask is not None:
        out = out * mask[:, None].astype(jnp.float32)
    if residual is not None:
        out = residual.astype(jnp.float32) + out
    return out.astype(jnp.bfloat16)


def _launch_hopper_relu_mlp_fp8_2d(
    zq: Array,
    zsc: Float[Array, " M"],
    w1q: Array,
    w1sc: Float[Array, " H"],
    w2q: Array,
    w2sc: Float[Array, " P"],
    b1: Float[Array, " H"] | None,
    b2: Float[Array, " P"] | None,
    mask: Float[Array, " M"] | None,
    residual: Float[Array, "M P"] | None,
    *,
    h_scale_factor: float = 4.0,
) -> Float[Array, "M P"]:
    m, p = zq.shape
    h = w1q.shape[0]
    p_tiles = p // 128
    h_tiles = h // 128

    zsc_f32 = zsc.astype(jnp.float32)
    w1sc_f32 = w1sc.astype(jnp.float32)
    w2sc_f32 = w2sc.astype(jnp.float32)
    b1_f32 = None if b1 is None else b1.astype(jnp.float32)
    b2_f32 = None if b2 is None else b2.astype(jnp.float32)
    mask_f32 = None if mask is None else mask.astype(jnp.float32)
    res_bf16 = None if residual is None else residual.astype(jnp.bfloat16)

    m_pad = -m % _CTA_TILE_M
    if m_pad:
        zq = jnp.pad(zq, [(0, m_pad), (0, 0)])
        zsc_f32 = jnp.pad(zsc_f32, [(0, m_pad)])
        if mask_f32 is not None:
            mask_f32 = jnp.pad(mask_f32, [(0, m_pad)])
        if res_bf16 is not None:
            res_bf16 = jnp.pad(res_bf16, [(0, m_pad), (0, 0)])
    m_padded = m + m_pad
    m_iters = m_padded // _CTA_TILE_M

    fp8_tf = (plgpu.TilingTransform((8, 128)), plgpu.SwizzleTransform(128))
    bf16_tf = (plgpu.TilingTransform((8, 64)), plgpu.SwizzleTransform(128))
    total_w = 2 * h_tiles * p_tiles

    def kernel_body(
        zq_g, zsc_g, w1q_g, w1sc_g, w2q_g, w2sc_g, b1_g, b2_g, mask_g, res_g, out_g
    ):
        @functools.partial(
            pl.run_scoped,
            z_smem=plgpu.SMEM((p_tiles, _CTA_TILE_M, 128), jnp.float8_e4m3fn, transforms=fp8_tf),
            h_smem=plgpu.SMEM((h_tiles, _CTA_TILE_M, 128), jnp.float8_e4m3fn, transforms=fp8_tf),
            w_smem=plgpu.SMEM((_STAGES, 128, 128), jnp.float8_e4m3fn, transforms=fp8_tf),
            out_smem=plgpu.SMEM((2, 2, 64, 64), jnp.bfloat16, transforms=bf16_tf),
            z_full=plgpu.Barrier(num_barriers=p_tiles),
            z_empty=plgpu.Barrier(num_arrivals=2, num_barriers=1),
            w_full=plgpu.Barrier(num_barriers=_STAGES),
            w_empty=plgpu.Barrier(num_arrivals=2, num_barriers=_STAGES),
            r_bar=None if res_g is None else plgpu.Barrier(num_barriers=4),
            collective_axes="wg",
        )
        def _scope(z_smem, h_smem, w_smem, out_smem, z_full, z_empty, w_full, w_empty, r_bar):
            wg = lax.axis_index("wg")
            is_tma = wg == 2

            @pl.when(is_tma)
            def _tma_wg():
                plgpu.set_max_registers(40, action="decrease")

                @plgpu.nd_loop((m_iters,), collective_axes="grid")
                def _tma_loop(info):
                    (mi,) = info.index
                    li = info.local_index
                    cta_ms = pl.ds(mi * _CTA_TILE_M, _CTA_TILE_M)

                    @pl.when(li > 0)
                    def _wait_z_empty():
                        plgpu.barrier_wait(z_empty.at[0])

                    for pi in range(p_tiles):
                        plgpu.copy_gmem_to_smem(
                            zq_g.at[cta_ms, pl.ds(pi * 128, 128)],
                            z_smem.at[pi],
                            z_full.at[pi],
                        )

                    base = li * total_w
                    for hi in range(h_tiles):
                        hs = pl.ds(hi * 128, 128)
                        for pi in range(p_tiles):
                            step = base + hi * p_tiles + pi
                            slot = step % _STAGES

                            @pl.when(step >= _STAGES)
                            def _wait_we1(s=slot):
                                plgpu.barrier_wait(w_empty.at[s])

                            plgpu.copy_gmem_to_smem(
                                w1q_g.at[hs, pl.ds(pi * 128, 128)],
                                w_smem.at[slot],
                                w_full.at[slot],
                            )

                    base2 = base + h_tiles * p_tiles
                    for pi in range(p_tiles):
                        ps = pl.ds(pi * 128, 128)
                        for hi in range(h_tiles):
                            step = base2 + pi * h_tiles + hi
                            slot = step % _STAGES

                            @pl.when(step >= _STAGES)
                            def _wait_we2(s=slot):
                                plgpu.barrier_wait(w_empty.at[s])

                            plgpu.copy_gmem_to_smem(
                                w2q_g.at[ps, pl.ds(hi * 128, 128)],
                                w_smem.at[slot],
                                w_full.at[slot],
                            )

            @pl.when(~is_tma)
            def _compute_wg():
                plgpu.set_max_registers(232, action="increase")
                wg_m = pl.ds(wg * _TILE_M, _TILE_M)

                @plgpu.nd_loop((m_iters,), collective_axes="grid")
                def _mloop(info):
                    (mi,) = info.index
                    li = info.local_index
                    wg_mg = pl.ds(mi * _CTA_TILE_M + wg * _TILE_M, _TILE_M)
                    base = li * total_w

                    for pi in range(p_tiles):
                        plgpu.barrier_wait(z_full.at[pi])

                    zsc_v = plgpu.load(zsc_g.at[wg_mg], layout=plgpu.Layout.WGMMA.reduce((1,)))
                    hsc_v = jnp.maximum(zsc_v * jnp.float32(h_scale_factor), jnp.float32(1e-12))
                    inv_hsc_v = jnp.float32(1.0) / hsc_v
                    zsc_2d = lax.broadcast_in_dim(zsc_v, (_TILE_M, 128), (0,))
                    inv_hsc_2d = lax.broadcast_in_dim(inv_hsc_v, (_TILE_M, 128), (0,))
                    hsc_2d = lax.broadcast_in_dim(hsc_v, (_TILE_M, 128), (0,))
                    mask_2d = (
                        None
                        if mask_g is None
                        else lax.broadcast_in_dim(
                            plgpu.load(mask_g.at[wg_mg], layout=plgpu.Layout.WGMMA.reduce((1,))),
                            (_TILE_M, 128),
                            (0,),
                        )
                    )

                    # Step 1: H = relu(Z @ W1.T) quantized to FP8 in SMEM
                    for hi in range(h_tiles):
                        hs = pl.ds(hi * 128, 128)

                        def _step1(acc_h, hi=hi):
                            for pi in range(p_tiles):
                                step = base + hi * p_tiles + pi
                                slot = step % _STAGES
                                plgpu.barrier_wait(w_full.at[slot])
                                plgpu.wgmma(acc_h, z_smem.at[pi, wg_m, :], w_smem.at[slot].T)
                                if p_tiles > _STAGES and pi >= 1:
                                    plgpu.wgmma_wait(1)
                                    plgpu.barrier_arrive(w_empty.at[(step - 1) % _STAGES])
                            plgpu.wgmma_wait(0)
                            if p_tiles > _STAGES:
                                plgpu.barrier_arrive(
                                    w_empty.at[(base + hi * p_tiles + p_tiles - 1) % _STAGES]
                                )
                            else:
                                for pi in range(p_tiles):
                                    plgpu.barrier_arrive(
                                        w_empty.at[(base + hi * p_tiles + pi) % _STAGES]
                                    )
                            return acc_h[...]

                        val = pl.run_scoped(_step1, acc_h=plgpu.ACC((_TILE_M, 128), jnp.float32))
                        w1sc_v = plgpu.load(w1sc_g.at[hs], layout=plgpu.Layout.WGMMA.reduce((0,)))
                        val = val * zsc_2d * lax.broadcast_in_dim(w1sc_v, (_TILE_M, 128), (1,))
                        if b1_g is not None:
                            b1_v = plgpu.load(b1_g.at[hs], layout=plgpu.Layout.WGMMA.reduce((0,)))
                            val = val + lax.broadcast_in_dim(b1_v, (_TILE_M, 128), (1,))
                        val = jnp.minimum(jnp.maximum(val, 0.0) * inv_hsc_2d, jnp.float32(E4M3_MAX))
                        h_smem.at[hi, wg_m, :][...] = val.astype(jnp.float8_e4m3fn)

                    plgpu.commit_smem()
                    plgpu.barrier_arrive(z_empty.at[0])

                    # Step 2: O = residual + (H @ W2.T) * mask
                    base2 = base + h_tiles * p_tiles
                    for pi in range(p_tiles):
                        ps = pl.ds(pi * 128, 128)
                        plgpu.wait_smem_to_gmem(0, wait_read_only=True)
                        if res_g is not None:
                            for si in range(2):
                                plgpu.copy_gmem_to_smem(
                                    res_g.at[wg_mg, pl.ds(pi * 128 + si * 64, 64)],
                                    out_smem.at[wg, si],
                                    r_bar.at[wg * 2 + si],
                                )

                        def _step2(acc_o, pi=pi):
                            for hi in range(h_tiles):
                                step = base2 + pi * h_tiles + hi
                                slot = step % _STAGES
                                plgpu.barrier_wait(w_full.at[slot])
                                plgpu.wgmma(acc_o, h_smem.at[hi, wg_m, :], w_smem.at[slot].T)
                                if hi >= 1:
                                    plgpu.wgmma_wait(1)
                                    plgpu.barrier_arrive(w_empty.at[(step - 1) % _STAGES])
                            plgpu.wgmma_wait(0)
                            plgpu.barrier_arrive(
                                w_empty.at[(base2 + pi * h_tiles + h_tiles - 1) % _STAGES]
                            )
                            return acc_o[...]

                        oval = pl.run_scoped(_step2, acc_o=plgpu.ACC((_TILE_M, 128), jnp.float32))
                        w2sc_v = plgpu.load(w2sc_g.at[ps], layout=plgpu.Layout.WGMMA.reduce((0,)))
                        oval = oval * hsc_2d * lax.broadcast_in_dim(w2sc_v, (_TILE_M, 128), (1,))
                        if b2_g is not None:
                            b2_v = plgpu.load(b2_g.at[ps], layout=plgpu.Layout.WGMMA.reduce((0,)))
                            oval = oval + lax.broadcast_in_dim(b2_v, (_TILE_M, 128), (1,))
                        if mask_2d is not None:
                            oval = oval * mask_2d

                        if res_g is None:
                            oval_bf16 = oval.astype(jnp.bfloat16)
                            for si in range(2):
                                out_smem[wg, si] = oval_bf16[:, si * 64 : (si + 1) * 64]
                                plgpu.commit_smem()
                                plgpu.copy_smem_to_gmem(
                                    out_smem.at[wg, si],
                                    out_g.at[wg_mg, pl.ds(pi * 128 + si * 64, 64)],
                                )
                        else:
                            for si in range(2):
                                plgpu.barrier_wait(r_bar.at[wg * 2 + si])
                                rv = out_smem[wg, si].astype(jnp.float32)
                                out_smem[wg, si] = (
                                    rv + oval[:, si * 64 : (si + 1) * 64]
                                ).astype(jnp.bfloat16)
                                plgpu.commit_smem()
                                plgpu.copy_smem_to_gmem(
                                    out_smem.at[wg, si],
                                    out_g.at[wg_mg, pl.ds(pi * 128 + si * 64, 64)],
                                )

                plgpu.wait_smem_to_gmem(0, wait_read_only=True)

    out = plgpu.kernel(
        kernel_body,
        out_type=jax.ShapeDtypeStruct((m_padded, p), jnp.bfloat16),
        grid=(num_sms(),),
        grid_names=("grid",),
        num_threads=3,
        thread_name="wg",
        compiler_params=plgpu.CompilerParams(
            lowering_semantics=plgpu.LoweringSemantics.Warpgroup, approx_math=True
        ),
    )(zq, zsc_f32, w1q, w1sc_f32, w2q, w2sc_f32, b1_f32, b2_f32, mask_f32, res_bf16)
    return out[:m] if m_pad else out


@functools.lru_cache(maxsize=8)
def _make_relu_mlp_fp8_op(h_scale_factor: float):
    @jax.custom_batching.custom_vmap
    def primal(zq, zsc, w1q, w1sc, w2q, w2sc, b1, b2, mask, residual):
        return _launch_hopper_relu_mlp_fp8_2d(
            zq,
            zsc,
            w1q,
            w1sc,
            w2q,
            w2sc,
            b1,
            b2,
            mask,
            residual,
            h_scale_factor=h_scale_factor,
        )

    @primal.def_vmap
    def primal_vmap(axis_size, in_batched, zq, zsc, w1q, w1sc, w2q, w2sc, b1, b2, mask, residual):
        b_zq, b_zsc, b_w1q, b_w1sc, b_w2q, b_w2sc, b_b1, b_b2, b_m, b_r = in_batched
        if not (b_w1q or b_w1sc or b_w2q or b_w2sc or b_b1 or b_b2):

            def bcast(arr, batched):
                if arr is None or batched:
                    return arr
                return jnp.broadcast_to(arr, (axis_size, *arr.shape))

            zq_b = bcast(zq, b_zq)
            zsc_b = bcast(zsc, b_zsc)
            m_b = bcast(mask, b_m)
            r_b = bcast(residual, b_r)
            m = zq_b.shape[1]
            out = primal(
                zq_b.reshape(axis_size * m, zq_b.shape[2]),
                zsc_b.reshape(axis_size * m),
                w1q,
                w1sc,
                w2q,
                w2sc,
                b1,
                b2,
                None if m_b is None else m_b.reshape(axis_size * m),
                None if r_b is None else r_b.reshape(axis_size * m, r_b.shape[2]),
            )
            return out.reshape(axis_size, m, -1), True
        in_axes = tuple(0 if b else None for b in in_batched)
        return (
            jax.vmap(_ref_relu_mlp_fp8_2d, in_axes=in_axes)(
                zq, zsc, w1q, w1sc, w2q, w2sc, b1, b2, mask, residual
            ),
            True,
        )

    return primal


def can_use_fused_relu_mlp_fp8(
    zq: Array,
    w1q: Array,
    w2q: Array,
    *,
    residual: Array | None = None,
) -> bool:
    """Return True if the Hopper SM90 SMEM-resident FP8 2-layer ReLU MLP handles these shapes."""
    if not is_hopper():
        return False
    if (
        zq.dtype != jnp.float8_e4m3fn
        or w1q.dtype != jnp.float8_e4m3fn
        or w2q.dtype != jnp.float8_e4m3fn
    ):
        return False
    if zq.ndim < 2 or w1q.ndim != 2 or w2q.ndim != 2:
        return False
    h, p = w1q.shape
    if w2q.shape != (p, h) or zq.shape[-1] != p:
        return False
    if residual is not None and (residual.shape != zq.shape or residual.dtype != jnp.bfloat16):
        return False
    m = zq.size // p
    if m < _MIN_ROWS or p < 128 or h < 128 or p % 128 != 0 or h % 128 != 0:
        return False
    smem_bytes = ((p // 128) + (h // 128) + _STAGES) * 128 * 128 + 2 * 2 * 64 * 64 * 2
    return smem_bytes <= _MAX_SMEM_BYTES


def fused_relu_mlp_fp8(
    zq: Array,
    zsc: Float[Array, "..."],
    w1q: Array,
    w1sc: Float[Array, " H"],
    w2q: Array,
    w2sc: Float[Array, " P"],
    *,
    b1: Float[Array, " H"] | None = None,
    b2: Float[Array, " P"] | None = None,
    mask: Bool[Array, "..."] | Float[Array, "..."] | None = None,
    residual: Float[Array, "... P"] | None = None,
    h_scale_factor: float = 4.0,
    use_mosaic_gpu: bool = True,
) -> Float[Array, "... P"]:
    """Compute fused 2-layer FP8 ReLU MLP + optional mask & residual via Hopper SMEM kernel."""
    lead, p = zq.shape[:-1], zq.shape[-1]
    m = zq.size // p
    zq_2d = zq.reshape(m, p)
    zsc_1d = zsc.reshape(m)
    mask_1d = None if mask is None else mask.reshape(m).astype(jnp.float32)
    res_2d = None if residual is None else residual.reshape(m, p)
    if use_mosaic_gpu and can_use_fused_relu_mlp_fp8(zq, w1q, w2q, residual=residual):
        out = _make_relu_mlp_fp8_op(float(h_scale_factor))(
            zq_2d, zsc_1d, w1q, w1sc, w2q, w2sc, b1, b2, mask_1d, res_2d
        )
    else:
        out = _ref_relu_mlp_fp8_2d(zq_2d, zsc_1d, w1q, w1sc, w2q, w2sc, b1, b2, mask_1d, res_2d)
    return out.reshape(*lead, p)


# ---------------------------------------------------------------------------
# BF16 SMEM-resident 2-layer ReLU MLP (differentiable via custom_vjp)
# ---------------------------------------------------------------------------


def _ref_relu_mlp_bf16_2d(
    x: Float[Array, "M P"],
    w1: Float[Array, "H P"],
    w2: Float[Array, "P H"],
    b1: Float[Array, " H"] | None,
    b2: Float[Array, " P"] | None,
    mask: Float[Array, " M"] | None,
    residual: Float[Array, "M P"] | None,
) -> Float[Array, "M P"]:
    dtype = x.dtype
    h = jnp.einsum("mi,oi->mo", x, w1.astype(dtype), preferred_element_type=jnp.float32)
    if b1 is not None:
        h = h + b1.astype(jnp.float32)
    h = jax.nn.relu(h).astype(dtype)
    out = jnp.einsum("mi,oi->mo", h, w2.astype(dtype), preferred_element_type=jnp.float32)
    if b2 is not None:
        out = out + b2.astype(jnp.float32)
    if mask is not None:
        out = out * mask[:, None].astype(jnp.float32)
    if residual is not None:
        out = residual.astype(jnp.float32) + out
    return out.astype(dtype)


def _launch_hopper_relu_mlp_bf16_2d(
    x: Float[Array, "M P"],
    w1: Float[Array, "H P"],
    w2: Float[Array, "P H"],
    b1: Float[Array, " H"] | None,
    b2: Float[Array, " P"] | None,
    mask: Float[Array, " M"] | None,
    residual: Float[Array, "M P"] | None,
) -> Float[Array, "M P"]:
    m, p = x.shape
    h = w1.shape[0]
    cta_m = _TILE_M  # 64
    p_tiles = p // 64
    h_tiles = h // 64
    h_per_wg = h_tiles // 2
    p_per_wg = p_tiles // 2
    total_w = h_per_wg * p_tiles + p_per_wg * h_tiles

    w1_bf16 = w1.astype(jnp.bfloat16)
    w2_bf16 = w2.astype(jnp.bfloat16)
    b1_f32 = None if b1 is None else b1.astype(jnp.float32)
    b2_f32 = None if b2 is None else b2.astype(jnp.float32)
    mask_f32 = None if mask is None else mask.astype(jnp.float32)
    res_bf16 = None if residual is None else residual.astype(jnp.bfloat16)

    m_pad = -m % cta_m
    if m_pad:
        x = jnp.pad(x, [(0, m_pad), (0, 0)])
        if mask_f32 is not None:
            mask_f32 = jnp.pad(mask_f32, [(0, m_pad)])
        if res_bf16 is not None:
            res_bf16 = jnp.pad(res_bf16, [(0, m_pad), (0, 0)])
    m_padded = m + m_pad
    m_iters = m_padded // cta_m

    bf16_tf = (plgpu.TilingTransform((8, 64)), plgpu.SwizzleTransform(128))

    def kernel_body(x_g, w1_g, w2_g, b1_g, b2_g, mask_g, res_g, out_g):
        @functools.partial(
            pl.run_scoped,
            z_smem=plgpu.SMEM((p_tiles, 64, 64), jnp.bfloat16, transforms=bf16_tf),
            h_smem=plgpu.SMEM((h_tiles, 64, 64), jnp.bfloat16, transforms=bf16_tf),
            w_smem=plgpu.SMEM((_STAGES, 2, 64, 64), jnp.bfloat16, transforms=bf16_tf),
            out_smem=plgpu.SMEM((2, 64, 64), jnp.bfloat16, transforms=bf16_tf),
            z_full=plgpu.Barrier(num_barriers=p_tiles),
            z_empty=plgpu.Barrier(num_arrivals=2, num_barriers=1),
            h_ready=plgpu.Barrier(num_arrivals=2, num_barriers=1),
            h_done=plgpu.Barrier(num_arrivals=2, num_barriers=1),
            w_full=plgpu.Barrier(num_barriers=_STAGES * 2),
            w_empty=plgpu.Barrier(num_arrivals=1, num_barriers=_STAGES * 2),
            r_bar=None if res_g is None else plgpu.Barrier(num_barriers=2),
            collective_axes="wg",
        )
        def _scope(
            z_smem, h_smem, w_smem, out_smem, z_full, z_empty, h_ready, h_done, w_full, w_empty, r_bar
        ):
            wg = lax.axis_index("wg")
            is_tma = wg == 2

            @pl.when(is_tma)
            def _tma_wg():
                plgpu.set_max_registers(40, action="decrease")

                @plgpu.nd_loop((m_iters,), collective_axes="grid")
                def _tma_loop(info):
                    (mi,) = info.index
                    li = info.local_index
                    cta_ms = pl.ds(mi * cta_m, cta_m)

                    @pl.when(li > 0)
                    def _wait_ze():
                        plgpu.barrier_wait(z_empty.at[0])

                    for pi in range(p_tiles):
                        plgpu.copy_gmem_to_smem(
                            x_g.at[cta_ms, pl.ds(pi * 64, 64)],
                            z_smem.at[pi],
                            z_full.at[pi],
                        )

                    base = li * total_w
                    for hi_loc in range(h_per_wg):
                        for pi in range(p_tiles):
                            step = base + hi_loc * p_tiles + pi
                            slot = step % _STAGES
                            for wgi in range(2):
                                bidx = slot * 2 + wgi

                                @pl.when(step >= _STAGES)
                                def _wwe1(bi=bidx):
                                    plgpu.barrier_wait(w_empty.at[bi])

                                hi_glob = wgi * h_per_wg + hi_loc
                                plgpu.copy_gmem_to_smem(
                                    w1_g.at[pl.ds(hi_glob * 64, 64), pl.ds(pi * 64, 64)],
                                    w_smem.at[slot, wgi],
                                    w_full.at[bidx],
                                )

                    base2 = base + h_per_wg * p_tiles
                    for pi_loc in range(p_per_wg):
                        for hi in range(h_tiles):
                            step = base2 + pi_loc * h_tiles + hi
                            slot = step % _STAGES
                            for wgi in range(2):
                                bidx = slot * 2 + wgi

                                @pl.when(step >= _STAGES)
                                def _wwe2(bi=bidx):
                                    plgpu.barrier_wait(w_empty.at[bi])

                                pi_glob = wgi * p_per_wg + pi_loc
                                plgpu.copy_gmem_to_smem(
                                    w2_g.at[pl.ds(pi_glob * 64, 64), pl.ds(hi * 64, 64)],
                                    w_smem.at[slot, wgi],
                                    w_full.at[bidx],
                                )

            @pl.when(~is_tma)
            def _compute_wg():
                plgpu.set_max_registers(232, action="increase")

                @plgpu.nd_loop((m_iters,), collective_axes="grid")
                def _mloop(info):
                    (mi,) = info.index
                    li = info.local_index
                    cta_ms = pl.ds(mi * cta_m, cta_m)
                    base = li * total_w

                    for pi in range(p_tiles):
                        plgpu.barrier_wait(z_full.at[pi])

                    mask_2d = (
                        None
                        if mask_g is None
                        else lax.broadcast_in_dim(
                            plgpu.load(mask_g.at[cta_ms], layout=plgpu.Layout.WGMMA.reduce((1,))),
                            (64, 64),
                            (0,),
                        )
                    )

                    @pl.when(li > 0)
                    def _wait_hd():
                        plgpu.barrier_wait(h_done.at[0])

                    # Step 1: each WG computes h_per_wg tiles of (64, 64) into h_smem
                    for hi_loc in range(h_per_wg):
                        hi_glob = wg * h_per_wg + hi_loc

                        def _step1(acc_h, hi_loc=hi_loc):
                            for pi in range(p_tiles):
                                step = base + hi_loc * p_tiles + pi
                                slot = step % _STAGES
                                plgpu.barrier_wait(w_full.at[slot * 2 + wg])
                                plgpu.wgmma(acc_h, z_smem.at[pi], w_smem.at[slot, wg].T)
                                if pi >= 1:
                                    plgpu.wgmma_wait(1)
                                    plgpu.barrier_arrive(w_empty.at[((step - 1) % _STAGES) * 2 + wg])
                            plgpu.wgmma_wait(0)
                            plgpu.barrier_arrive(
                                w_empty.at[((base + hi_loc * p_tiles + p_tiles - 1) % _STAGES) * 2 + wg]
                            )
                            return acc_h[...]

                        val = pl.run_scoped(_step1, acc_h=plgpu.ACC((64, 64), jnp.float32))
                        if b1_g is not None:
                            b1_v = plgpu.load(
                                b1_g.at[pl.ds(hi_glob * 64, 64)], layout=plgpu.Layout.WGMMA.reduce((0,))
                            )
                            val = val + lax.broadcast_in_dim(b1_v, (64, 64), (1,))
                        h_smem.at[hi_glob][...] = jnp.maximum(val, 0.0).astype(jnp.bfloat16)

                    plgpu.commit_smem()
                    plgpu.barrier_arrive(z_empty.at[0])
                    plgpu.barrier_arrive(h_ready.at[0])
                    plgpu.barrier_wait(h_ready.at[0])

                    # Step 2: each WG computes p_per_wg tiles of (64, 64) + residual -> HBM
                    base2 = base + h_per_wg * p_tiles
                    for pi_loc in range(p_per_wg):
                        pi_glob = wg * p_per_wg + pi_loc
                        ps = pl.ds(pi_glob * 64, 64)
                        plgpu.wait_smem_to_gmem(0, wait_read_only=True)
                        if res_g is not None:
                            plgpu.copy_gmem_to_smem(res_g.at[cta_ms, ps], out_smem.at[wg], r_bar.at[wg])

                        def _step2(acc_o, pi_loc=pi_loc):
                            for hi in range(h_tiles):
                                step = base2 + pi_loc * h_tiles + hi
                                slot = step % _STAGES
                                plgpu.barrier_wait(w_full.at[slot * 2 + wg])
                                plgpu.wgmma(acc_o, h_smem.at[hi], w_smem.at[slot, wg].T)
                                if hi >= 1:
                                    plgpu.wgmma_wait(1)
                                    plgpu.barrier_arrive(w_empty.at[((step - 1) % _STAGES) * 2 + wg])
                            plgpu.wgmma_wait(0)
                            plgpu.barrier_arrive(
                                w_empty.at[((base2 + pi_loc * h_tiles + h_tiles - 1) % _STAGES) * 2 + wg]
                            )
                            return acc_o[...]

                        oval = pl.run_scoped(_step2, acc_o=plgpu.ACC((64, 64), jnp.float32))
                        if b2_g is not None:
                            b2_v = plgpu.load(b2_g.at[ps], layout=plgpu.Layout.WGMMA.reduce((0,)))
                            oval = oval + lax.broadcast_in_dim(b2_v, (64, 64), (1,))
                        if mask_2d is not None:
                            oval = oval * mask_2d

                        if res_g is None:
                            out_smem[wg] = oval.astype(jnp.bfloat16)
                        else:
                            plgpu.barrier_wait(r_bar.at[wg])
                            rv = out_smem[wg].astype(jnp.float32)
                            out_smem[wg] = (rv + oval).astype(jnp.bfloat16)
                        plgpu.commit_smem()
                        plgpu.copy_smem_to_gmem(out_smem.at[wg], out_g.at[cta_ms, ps])

                    plgpu.barrier_arrive(h_done.at[0])

                plgpu.wait_smem_to_gmem(0, wait_read_only=True)

    out = plgpu.kernel(
        kernel_body,
        out_type=jax.ShapeDtypeStruct((m_padded, p), jnp.bfloat16),
        grid=(num_sms(),),
        grid_names=("grid",),
        num_threads=3,
        thread_name="wg",
        compiler_params=plgpu.CompilerParams(
            lowering_semantics=plgpu.LoweringSemantics.Warpgroup, approx_math=True
        ),
    )(x, w1_bf16, w2_bf16, b1_f32, b2_f32, mask_f32, res_bf16)
    return out[:m] if m_pad else out


def _make_relu_mlp_bf16_op():
    @jax.custom_batching.custom_vmap
    def primal(x, w1, w2, b1, b2, mask, residual):
        return _launch_hopper_relu_mlp_bf16_2d(x, w1, w2, b1, b2, mask, residual)

    @primal.def_vmap
    def primal_vmap(axis_size, in_batched, x, w1, w2, b1, b2, mask, residual):
        b_x, b_w1, b_w2, b_b1, b_b2, b_m, b_r = in_batched
        if not (b_w1 or b_w2 or b_b1 or b_b2):

            def bcast(arr, batched):
                if arr is None or batched:
                    return arr
                return jnp.broadcast_to(arr, (axis_size, *arr.shape))

            x_b = bcast(x, b_x)
            m_b = bcast(mask, b_m)
            r_b = bcast(residual, b_r)
            m = x_b.shape[1]
            out = primal(
                x_b.reshape(axis_size * m, x_b.shape[2]),
                w1,
                w2,
                b1,
                b2,
                None if m_b is None else m_b.reshape(axis_size * m),
                None if r_b is None else r_b.reshape(axis_size * m, r_b.shape[2]),
            )
            return out.reshape(axis_size, m, -1), True
        in_axes = tuple(0 if b else None for b in in_batched)
        return (
            jax.vmap(_ref_relu_mlp_bf16_2d, in_axes=in_axes)(x, w1, w2, b1, b2, mask, residual),
            True,
        )

    @jax.custom_vjp
    def wrapped(x, w1, w2, b1, b2, mask, residual):
        return primal(x, w1, w2, b1, b2, mask, residual)

    def fwd(x, w1, w2, b1, b2, mask, residual):
        return primal(x, w1, w2, b1, b2, mask, residual), (x, w1, w2, b1, b2, mask, residual)

    def bwd(res, grad_out):
        _, vjp_fn = jax.vjp(_ref_relu_mlp_bf16_2d, *res)
        return vjp_fn(grad_out)

    wrapped.defvjp(fwd, bwd)
    return wrapped


_BF16_MLP_OP = _make_relu_mlp_bf16_op()


def can_use_fused_relu_mlp_bf16(
    x: Array,
    w1: Array,
    w2: Array,
    *,
    residual: Array | None = None,
) -> bool:
    """Return True if the Hopper SM90 SMEM-resident BF16 2-layer ReLU MLP handles these shapes."""
    if not is_hopper():
        return False
    if x.dtype != jnp.bfloat16 or w1.dtype != jnp.bfloat16 or w2.dtype != jnp.bfloat16:
        return False
    if x.ndim < 2 or w1.ndim != 2 or w2.ndim != 2:
        return False
    h, p = w1.shape
    if w2.shape != (p, h) or x.shape[-1] != p:
        return False
    if residual is not None and (residual.shape != x.shape or residual.dtype != jnp.bfloat16):
        return False
    m = x.size // p
    if m < _MIN_ROWS or p < 128 or h < 128 or p % 128 != 0 or h % 128 != 0:
        return False
    smem_bytes = ((p // 64) + (h // 64) + _STAGES * 2 + 2) * 64 * 64 * 2
    return smem_bytes <= _MAX_SMEM_BYTES


def fused_relu_mlp_bf16(
    x: Float[Array, "... P"],
    w1: Float[Array, "H P"],
    w2: Float[Array, "P H"],
    *,
    b1: Float[Array, " H"] | None = None,
    b2: Float[Array, " P"] | None = None,
    mask: Bool[Array, "..."] | Float[Array, "..."] | None = None,
    residual: Float[Array, "... P"] | None = None,
    use_mosaic_gpu: bool = True,
) -> Float[Array, "... P"]:
    """Compute fused 2-layer BF16 ReLU MLP + optional mask & residual via Hopper SMEM kernel."""
    lead, p = x.shape[:-1], x.shape[-1]
    m = x.size // p
    x_2d = x.reshape(m, p)
    mask_1d = None if mask is None else mask.reshape(m).astype(jnp.float32)
    res_2d = None if residual is None else residual.reshape(m, p)
    if use_mosaic_gpu and can_use_fused_relu_mlp_bf16(x, w1, w2, residual=residual):
        out = _BF16_MLP_OP(x_2d, w1, w2, b1, b2, mask_1d, res_2d)
    else:
        out = _ref_relu_mlp_bf16_2d(x_2d, w1, w2, b1, b2, mask_1d, res_2d)
    return out.reshape(*lead, p)
