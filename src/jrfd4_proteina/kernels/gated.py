"""Hopper (SM90) Mosaic GPU fused gated dual-projection kernels (BF16 and FP8).

Unifies `gated_projection` (BF16) and `gated_projection_fp8` (float8_e4m3fn) over a single
warp-specialized TMA + WGMMA kernel supporting:
- `mode="silu"`: `silu(xa @ wa.T + ba) * (xb @ wb.T + bb)`
- `mode="sigmoid"`: `(xa @ wa.T + ba) * sigmoid(xb @ wb.T + bb)`
- Optional `mask`, TMA-prefetched `residual` add, and `channel_major=True` output transpose.
"""

import functools
from typing import Literal

import jax
import jax.numpy as jnp
from jax import lax
from jaxtyping import Array, Bool, Float

from jrfd4_proteina.kernels.common import E4M3_MAX, is_blackwell, is_hopper, is_mosaic_gpu, num_sms, pl, plgpu

_MIN_ROWS = 4096  # Below this, XLA/cuBLAS beats launching persistent Hopper CTAs.
_TILE_M = 64  # Per compute warpgroup; 2 compute warpgroups -> 128 rows per CTA.
_CTA_TILE_M = _TILE_M * 2
_MIN_K = 128  # Warp-specialized pipeline requires k_iters >= 2.


def _ref_gated_2d(
    xa: Float[Array, "M K"],
    wa: Float[Array, "N K"],
    wb: Float[Array, "N K"],
    xb: Float[Array, "M K"] | None,
    ba: Float[Array, " N"] | None,
    bb: Float[Array, " N"] | None,
    mask: Float[Array, " M"] | None,
    residual: Float[Array, "M N"] | None,
    *,
    mode: Literal["silu", "sigmoid"],
    channel_major: bool = False,
) -> Float[Array, "M N"] | Float[Array, "N M"]:
    dtype = xa.dtype
    xb_eff = xa if xb is None else xb
    a = jnp.einsum("mk,nk->mn", xa, wa.astype(dtype), preferred_element_type=jnp.float32)
    b = jnp.einsum("mk,nk->mn", xb_eff, wb.astype(dtype), preferred_element_type=jnp.float32)
    if ba is not None:
        a = a + ba
    if bb is not None:
        b = b + bb
    a, b = a.astype(dtype), b.astype(dtype)
    out = jax.nn.silu(a) * b if mode == "silu" else a * jax.nn.sigmoid(b)
    if mask is not None:
        out = out * mask[:, None].astype(out.dtype)
    if residual is not None:
        out = residual + out
    return out.T if channel_major else out


def _ref_gated_fp8_2d(
    xa_q: Array,
    xsa: Float[Array, " M"],
    wa_q: Array,
    wsa: Float[Array, " N"],
    wb_q: Array,
    wsb: Float[Array, " N"],
    xb_q: Array | None,
    xsb: Float[Array, " M"] | None,
    ba: Float[Array, " N"] | None,
    bb: Float[Array, " N"] | None,
    mask: Float[Array, " M"] | None,
    residual: Float[Array, "M N"] | None,
    *,
    mode: Literal["silu", "sigmoid"],
    channel_major: bool = False,
    out_fp8: bool = False,
) -> Array:
    xb_eff = xa_q if xb_q is None else xb_q
    xsb_eff = xsa if xsb is None else xsb
    a = jnp.einsum("mk,nk->mn", xa_q, wa_q, preferred_element_type=jnp.float32) * (
        xsa[:, None] * wsa[None, :]
    )
    b = jnp.einsum("mk,nk->mn", xb_eff, wb_q, preferred_element_type=jnp.float32) * (
        xsb_eff[:, None] * wsb[None, :]
    )
    if ba is not None:
        a = a + ba.astype(jnp.float32)
    if bb is not None:
        b = b + bb.astype(jnp.float32)
    out = jax.nn.silu(a) * b if mode == "silu" else a * jax.nn.sigmoid(b)
    if mask is not None:
        out = out * mask[:, None].astype(jnp.float32)
    if residual is not None:
        out = residual.astype(jnp.float32) + out
    if out_fp8:
        out = jnp.clip(out, -E4M3_MAX, E4M3_MAX).astype(jnp.float8_e4m3fn)
    else:
        out = out.astype(jnp.bfloat16)
    return out.T if channel_major else out


def _launch_gated_2d(
    xa: Array,
    wa: Array,
    wb: Array,
    xb: Array | None,
    ba: Float[Array, " N"] | None,
    bb: Float[Array, " N"] | None,
    mask: Float[Array, " M"] | None,
    residual: Float[Array, "M N"] | None,
    *,
    xsa: Float[Array, " M"] | None = None,
    wsa: Float[Array, " N"] | None = None,
    wsb: Float[Array, " N"] | None = None,
    xsb: Float[Array, " M"] | None = None,
    mode: Literal["silu", "sigmoid"],
    channel_major: bool = False,
    batch_cm: int = 1,
    out_fp8: bool = False,
) -> Array:
    fp8 = xsa is not None
    m, k = xa.shape
    n, _ = wa.shape
    out_dtype = jnp.float8_e4m3fn if out_fp8 else (jnp.bfloat16 if fp8 else xa.dtype)
    if not fp8:
        wa = wa.astype(out_dtype)
        wb = wb.astype(out_dtype)
    xsa_f32 = None if xsa is None else xsa.astype(jnp.float32)
    xsb_f32 = None if xsb is None else xsb.astype(jnp.float32)
    wsa_f32 = None if wsa is None else wsa.astype(jnp.float32)
    wsb_f32 = None if wsb is None else wsb.astype(jnp.float32)
    ba_f32 = None if ba is None else ba.astype(jnp.float32)
    bb_f32 = None if bb is None else bb.astype(jnp.float32)
    mask_f32 = None if mask is None else mask.astype(jnp.float32)

    m_pad = -m % _CTA_TILE_M
    if m_pad:
        xa = jnp.pad(xa, [(0, m_pad), (0, 0)])
        if xsa_f32 is not None:
            xsa_f32 = jnp.pad(xsa_f32, [(0, m_pad)])
        if xb is not None:
            xb = jnp.pad(xb, [(0, m_pad), (0, 0)])
        if xsb_f32 is not None:
            xsb_f32 = jnp.pad(xsb_f32, [(0, m_pad)])
        if mask_f32 is not None:
            mask_f32 = jnp.pad(mask_f32, [(0, m_pad)])
        if residual is not None:
            residual = jnp.pad(residual, [(0, m_pad), (0, 0)])
    m_padded = m + m_pad

    tile_k = (128 if (k >= 256 and k % 128 == 0) else 64) if fp8 else 64
    tile_n = 128 if (n % 128 == 0 and n >= 512) else 64
    dual_in = xb is not None
    m_iters = m_padded // _CTA_TILE_M
    n_iters = n // tile_n
    k_iters = k // tile_k
    max_concurrent_steps = min(2 if dual_in else 3, k_iters)

    in_elem_bytes = jnp.dtype(xa.dtype).itemsize
    swizzle = plgpu.find_swizzle(tile_k * in_elem_bytes * 8)
    transforms = (
        plgpu.TilingTransform((8, swizzle // in_elem_bytes)),
        plgpu.SwizzleTransform(swizzle),
    )

    epi_tile_m = _TILE_M
    epi_tile_n = min(64, tile_n)
    num_out_slots = tile_n // epi_tile_n
    out_elem_bytes = jnp.dtype(out_dtype).itemsize
    out_minor = epi_tile_m if channel_major else epi_tile_n
    out_swizzle = plgpu.find_swizzle(out_minor * out_elem_bytes * 8)
    out_transforms = (
        plgpu.TilingTransform((8, out_swizzle // out_elem_bytes)),
        plgpu.SwizzleTransform(out_swizzle),
    )
    out_smem_shape = (
        (2, num_out_slots, epi_tile_n, epi_tile_m)
        if channel_major
        else (2, num_out_slots, epi_tile_m, epi_tile_n)
    )
    use_f16_cm_stage = out_fp8 and channel_major
    f16_swizzle = plgpu.find_swizzle(epi_tile_m * 16)
    f16_transforms = (
        plgpu.TilingTransform((8, f16_swizzle // 2)),
        plgpu.SwizzleTransform(f16_swizzle),
    )
    use_batch_cm = (
        channel_major
        and batch_cm > 1
        and m_pad == 0
        and m % batch_cm == 0
        and (m // batch_cm) % _CTA_TILE_M == 0
    )
    m_per_b = m // batch_cm if use_batch_cm else m_padded
    m_iters_per_b = m_per_b // _CTA_TILE_M
    if use_batch_cm:
        out_shape = (batch_cm, n, m_per_b)
    elif channel_major:
        out_shape = (n, m_padded)
    else:
        out_shape = (m_padded, n)

    def kernel_body(
        xa_gmem,
        wa_gmem,
        wb_gmem,
        xb_gmem,
        xsa_gmem,
        wsa_gmem,
        wsb_gmem,
        xsb_gmem,
        ba_gmem,
        bb_gmem,
        mask_gmem,
        res_gmem,
        out_gmem,
    ):
        in_specs = [
            plgpu.BlockSpec(
                (_CTA_TILE_M, tile_k), lambda ki: (0, ki), transforms=transforms, memory_space=plgpu.SMEM
            ),
            plgpu.BlockSpec(
                (tile_n, tile_k), lambda ki: (0, ki), transforms=transforms, memory_space=plgpu.SMEM
            ),
            plgpu.BlockSpec(
                (tile_n, tile_k), lambda ki: (0, ki), transforms=transforms, memory_space=plgpu.SMEM
            ),
        ]
        if dual_in:
            in_specs.append(
                plgpu.BlockSpec(
                    (_CTA_TILE_M, tile_k),
                    lambda ki: (0, ki),
                    transforms=transforms,
                    memory_space=plgpu.SMEM,
                )
            )

        def get_pipeline(pipeline_body, compute_context):
            return plgpu.emit_pipeline_warp_specialized(
                pipeline_body,
                grid=(k_iters,),
                memory_registers=40,
                in_specs=in_specs,
                wg_axis="wg",
                num_compute_wgs=2,
                max_concurrent_steps=max_concurrent_steps,
                compute_context=compute_context,
            )

        ignore = lambda *_, **__: None
        alloc_args = (xa_gmem, wa_gmem, wb_gmem, xb_gmem) if dual_in else (xa_gmem, wa_gmem, wb_gmem)

        @functools.partial(
            pl.run_scoped,
            pipeline_allocs=get_pipeline(ignore, ignore).get_allocations(*alloc_args),
            out_smem=plgpu.SMEM(out_smem_shape, out_dtype, transforms=out_transforms),
            tmp_f16_smem=(
                plgpu.SMEM((2, epi_tile_n, epi_tile_m), jnp.float16, transforms=f16_transforms)
                if use_f16_cm_stage
                else None
            ),
            res_barrier=(
                None if res_gmem is None else plgpu.Barrier(num_barriers=2 * num_out_slots)
            ),
            collective_axes="wg",
        )
        def _scope(pipeline_allocs, out_smem, tmp_f16_smem, res_barrier):
            wg_idx = lax.axis_index("wg")
            wg_m_slice = pl.ds(wg_idx * _TILE_M, _TILE_M)

            @plgpu.nd_loop((m_iters * n_iters,), collective_axes="grid")
            def _mn_loop(loop_info: plgpu.NDLoopInfo):
                (lin_idx,) = loop_info.index
                m_idx, n_idx = plgpu.planar_snake(lin_idx, (m_iters, n_iters), 1, 8)
                cta_m_slice = pl.ds(m_idx * _CTA_TILE_M, _CTA_TILE_M)
                cta_n_slice = pl.ds(n_idx * tile_n, tile_n)
                wg_m_global = pl.ds(m_idx * _CTA_TILE_M + wg_idx * _TILE_M, _TILE_M)

                def compute_context(eval_pipeline):
                    @functools.partial(
                        pl.run_scoped,
                        acc_a=plgpu.ACC((_TILE_M, tile_n), jnp.float32),
                        acc_b=plgpu.ACC((_TILE_M, tile_n), jnp.float32),
                    )
                    def _acc_scope(acc_a, acc_b):
                        eval_pipeline((acc_a, acc_b))
                        a = acc_a[...]
                        b = acc_b[...]
                        if res_gmem is not None:
                            plgpu.wait_smem_to_gmem(0, wait_read_only=True)
                            for epi_ni in range(num_out_slots):
                                epi_n_slice = slice(epi_ni * epi_tile_n, (epi_ni + 1) * epi_tile_n)
                                plgpu.copy_gmem_to_smem(
                                    res_gmem.at[cta_m_slice, cta_n_slice].at[
                                        wg_m_slice, epi_n_slice
                                    ],
                                    out_smem.at[wg_idx, epi_ni],
                                    res_barrier.at[wg_idx * num_out_slots + epi_ni],
                                )
                        if xsa_gmem is not None:
                            xsa_v = plgpu.load(
                                xsa_gmem.at[wg_m_global], layout=plgpu.Layout.WGMMA.reduce((1,))
                            )
                            wsa_v = plgpu.load(
                                wsa_gmem.at[cta_n_slice], layout=plgpu.Layout.WGMMA.reduce((0,))
                            )
                            wsb_v = plgpu.load(
                                wsb_gmem.at[cta_n_slice], layout=plgpu.Layout.WGMMA.reduce((0,))
                            )
                            a = (
                                a
                                * lax.broadcast_in_dim(xsa_v, (_TILE_M, tile_n), (0,))
                                * lax.broadcast_in_dim(wsa_v, (_TILE_M, tile_n), (1,))
                            )
                            xsb_v = (
                                plgpu.load(
                                    xsb_gmem.at[wg_m_global],
                                    layout=plgpu.Layout.WGMMA.reduce((1,)),
                                )
                                if dual_in
                                else xsa_v
                            )
                            b = (
                                b
                                * lax.broadcast_in_dim(xsb_v, (_TILE_M, tile_n), (0,))
                                * lax.broadcast_in_dim(wsb_v, (_TILE_M, tile_n), (1,))
                            )
                        if ba_gmem is not None:
                            ba_v = plgpu.load(
                                ba_gmem.at[cta_n_slice], layout=plgpu.Layout.WGMMA.reduce((0,))
                            )
                            a = a + lax.broadcast_in_dim(ba_v, (_TILE_M, tile_n), (1,))
                        if bb_gmem is not None:
                            bb_v = plgpu.load(
                                bb_gmem.at[cta_n_slice], layout=plgpu.Layout.WGMMA.reduce((0,))
                            )
                            b = b + lax.broadcast_in_dim(bb_v, (_TILE_M, tile_n), (1,))
                        out = jax.nn.silu(a) * b if mode == "silu" else a * jax.nn.sigmoid(b)
                        if mask_gmem is not None:
                            mv = plgpu.load(
                                mask_gmem.at[wg_m_global], layout=plgpu.Layout.WGMMA.reduce((1,))
                            )
                            out = out * lax.broadcast_in_dim(mv, (_TILE_M, tile_n), (0,))

                        if res_gmem is None:
                            if use_f16_cm_stage:
                                out = jnp.clip(out, -E4M3_MAX, E4M3_MAX).astype(jnp.float16)
                            elif out_fp8:
                                out = jnp.clip(out, -E4M3_MAX, E4M3_MAX).astype(jnp.float8_e4m3fn)
                            else:
                                out = out.astype(out_dtype)
                            plgpu.wait_smem_to_gmem(0, wait_read_only=True)
                            for epi_ni in range(num_out_slots):
                                epi_n_slice = slice(epi_ni * epi_tile_n, (epi_ni + 1) * epi_tile_n)
                                if channel_major:
                                    if use_f16_cm_stage:
                                        tmp_f16_smem.at[wg_idx].T[...] = out[:, epi_n_slice]
                                        plgpu.commit_smem()
                                        out_smem[wg_idx, epi_ni] = tmp_f16_smem[wg_idx].astype(
                                            jnp.float8_e4m3fn
                                        )
                                    else:
                                        out_smem.at[wg_idx, epi_ni].T[...] = out[:, epi_n_slice]
                                    plgpu.commit_smem()
                                    if use_batch_cm:
                                        b_idx = m_idx // m_iters_per_b
                                        loc_m_slice = pl.ds(
                                            (m_idx % m_iters_per_b) * _CTA_TILE_M, _CTA_TILE_M
                                        )
                                        plgpu.copy_smem_to_gmem(
                                            out_smem.at[wg_idx, epi_ni],
                                            out_gmem.at[b_idx, cta_n_slice, loc_m_slice].at[
                                                epi_n_slice, wg_m_slice
                                            ],
                                        )
                                    else:
                                        plgpu.copy_smem_to_gmem(
                                            out_smem.at[wg_idx, epi_ni],
                                            out_gmem.at[cta_n_slice, cta_m_slice].at[
                                                epi_n_slice, wg_m_slice
                                            ],
                                        )
                                else:
                                    out_smem[wg_idx, epi_ni] = out[:, epi_n_slice]
                                    plgpu.commit_smem()
                                    plgpu.copy_smem_to_gmem(
                                        out_smem.at[wg_idx, epi_ni],
                                        out_gmem.at[cta_m_slice, cta_n_slice].at[
                                            wg_m_slice, epi_n_slice
                                        ],
                                    )
                        else:
                            for epi_ni in range(num_out_slots):
                                epi_n_slice = slice(epi_ni * epi_tile_n, (epi_ni + 1) * epi_tile_n)
                                plgpu.barrier_wait(res_barrier.at[wg_idx * num_out_slots + epi_ni])
                                res_val = out_smem[wg_idx, epi_ni].astype(jnp.float32)
                                out_smem[wg_idx, epi_ni] = (res_val + out[:, epi_n_slice]).astype(
                                    out_dtype
                                )
                                plgpu.commit_smem()
                                plgpu.copy_smem_to_gmem(
                                    out_smem.at[wg_idx, epi_ni],
                                    out_gmem.at[cta_m_slice, cta_n_slice].at[
                                        wg_m_slice, epi_n_slice
                                    ],
                                )

                if dual_in:

                    def mma_body(idxs, xa_smem, wa_smem, wb_smem, xb_smem, accs):
                        acc_a, acc_b = accs
                        plgpu.wgmma(acc_a, xa_smem.at[wg_m_slice], wa_smem.T)
                        plgpu.wgmma(acc_b, xb_smem.at[wg_m_slice], wb_smem.T)
                        plgpu.wgmma_wait(0)
                        return acc_a, acc_b

                    get_pipeline(mma_body, compute_context)(
                        xa_gmem.at[cta_m_slice, :],
                        wa_gmem.at[cta_n_slice, :],
                        wb_gmem.at[cta_n_slice, :],
                        xb_gmem.at[cta_m_slice, :],
                        allocations=pipeline_allocs,
                    )
                else:

                    def mma_body(idxs, xa_smem, wa_smem, wb_smem, accs):
                        acc_a, acc_b = accs
                        plgpu.wgmma(acc_a, xa_smem.at[wg_m_slice], wa_smem.T)
                        plgpu.wgmma(acc_b, xa_smem.at[wg_m_slice], wb_smem.T)
                        plgpu.wgmma_wait(0)
                        return acc_a, acc_b

                    get_pipeline(mma_body, compute_context)(
                        xa_gmem.at[cta_m_slice, :],
                        wa_gmem.at[cta_n_slice, :],
                        wb_gmem.at[cta_n_slice, :],
                        allocations=pipeline_allocs,
                    )

        plgpu.wait_smem_to_gmem(0, wait_read_only=True)

    out = plgpu.kernel(
        kernel_body,
        out_type=jax.ShapeDtypeStruct(out_shape, out_dtype),
        grid=(num_sms(),),
        grid_names=("grid",),
        num_threads=3,
        thread_name="wg",
        compiler_params=plgpu.CompilerParams(
            lowering_semantics=plgpu.LoweringSemantics.Warpgroup, approx_math=True
        ),
    )(
        xa,
        wa,
        wb,
        xb,
        xsa_f32,
        wsa_f32,
        wsb_f32,
        xsb_f32,
        ba_f32,
        bb_f32,
        mask_f32,
        residual,
    )
    if m_pad:
        return out[:, :m] if channel_major else out[:m]
    return out


def _launch_blackwell_gated_2d(
    xa: Array,
    wa: Array,
    wb: Array,
    xb: Array | None,
    ba: Float[Array, " N"] | None,
    bb: Float[Array, " N"] | None,
    mask: Float[Array, " M"] | None,
    residual: Float[Array, "M N"] | None,
    *,
    xsa: Float[Array, " M"] | None = None,
    wsa: Float[Array, " N"] | None = None,
    wsb: Float[Array, " N"] | None = None,
    xsb: Float[Array, " M"] | None = None,
    mode: Literal["silu", "sigmoid"],
    channel_major: bool = False,
    batch_cm: int = 1,
    out_fp8: bool = False,
) -> Array:
    """Blackwell (SM100) `tcgen05_mma` + `TMEM` fused gated dual-projection (BF16 and FP8)."""
    fp8 = xsa is not None
    m, k = xa.shape
    n, _ = wa.shape
    out_dtype = jnp.float8_e4m3fn if out_fp8 else (jnp.bfloat16 if fp8 else xa.dtype)
    if not fp8:
        wa = wa.astype(out_dtype)
        wb = wb.astype(out_dtype)
    xsa_f32 = None if xsa is None else xsa.astype(jnp.float32)
    xsb_f32 = None if xsb is None else xsb.astype(jnp.float32)
    wsa_f32 = None if wsa is None else wsa.astype(jnp.float32)
    wsb_f32 = None if wsb is None else wsb.astype(jnp.float32)
    ba_f32 = None if ba is None else ba.astype(jnp.float32)
    bb_f32 = None if bb is None else bb.astype(jnp.float32)
    mask_f32 = None if mask is None else mask.astype(jnp.float32)

    tile_m = 128
    tile_n = 128 if (n % 128 == 0 and n >= 256) else 64
    tile_k = (128 if (k >= 256 and k % 128 == 0) else 64) if fp8 else 64
    epi_tile_n = 64

    m_pad = -m % tile_m
    if m_pad:
        xa = jnp.pad(xa, [(0, m_pad), (0, 0)])
        if xsa_f32 is not None:
            xsa_f32 = jnp.pad(xsa_f32, [(0, m_pad)])
        if xb is not None:
            xb = jnp.pad(xb, [(0, m_pad), (0, 0)])
        if xsb_f32 is not None:
            xsb_f32 = jnp.pad(xsb_f32, [(0, m_pad)])
        if mask_f32 is not None:
            mask_f32 = jnp.pad(mask_f32, [(0, m_pad)])
        if residual is not None:
            residual = jnp.pad(residual, [(0, m_pad), (0, 0)])
    m_padded = m + m_pad

    dual_in = xb is not None
    m_iters = m_padded // tile_m
    n_iters = n // tile_n
    k_iters = k // tile_k
    max_concurrent_steps = min(2 if dual_in else 3, k_iters)

    in_elem_bytes = jnp.dtype(xa.dtype).itemsize
    swizzle = plgpu.find_swizzle(tile_k * in_elem_bytes * 8)
    transforms = (
        plgpu.TilingTransform((8, swizzle // in_elem_bytes)),
        plgpu.SwizzleTransform(swizzle),
    )

    out_elem_bytes = jnp.dtype(out_dtype).itemsize
    out_minor = tile_m if channel_major else epi_tile_n
    out_swizzle = plgpu.find_swizzle(out_minor * out_elem_bytes * 8)
    out_transforms = (
        plgpu.TilingTransform((8, out_swizzle // out_elem_bytes)),
        plgpu.SwizzleTransform(out_swizzle),
    )
    out_smem_shape = (2, epi_tile_n, tile_m) if channel_major else (2, tile_m, epi_tile_n)
    use_batch_cm = (
        channel_major
        and batch_cm > 1
        and m_pad == 0
        and m % batch_cm == 0
        and (m // batch_cm) % tile_m == 0
    )
    m_per_b = m // batch_cm if use_batch_cm else m_padded
    m_iters_per_b = m_per_b // tile_m
    if use_batch_cm:
        out_shape = (batch_cm, n, m_per_b)
    elif channel_major:
        out_shape = (n, m_padded)
    else:
        out_shape = (m_padded, n)
    num_epi_steps = tile_n // epi_tile_n

    TMA_WARP = 0
    MMA_WARP = 1
    COMPUTE_WG = 0
    STORE_WG = 1

    def kernel_body(
        xa_gmem,
        wa_gmem,
        wb_gmem,
        xb_gmem,
        xsa_gmem,
        wsa_gmem,
        wsb_gmem,
        xsb_gmem,
        ba_gmem,
        bb_gmem,
        mask_gmem,
        res_gmem,
        out_gmem,
        xa_smem,
        wa_smem,
        wb_smem,
        xb_smem,
        acc_tmem,
        out_smem,
        ab_tma_barrier,
        store_done_barrier,
        mma_done_barrier,
        consumed_barrier,
        res_barrier,
    ):
        wg_idx = lax.axis_index("wg")

        @plgpu.dynamic_scheduling_loop(grid_names=("mn_linear",), thread_axis="wg")
        def mn_loop(loop_info: plgpu.NDLoopInfo):
            (lin_idx,) = loop_info.index
            local_index = loop_info.local_index
            m_idx, n_idx = plgpu.planar_snake(lin_idx, (m_iters, n_iters), 1, 8)
            cta_m_slice = pl.ds(m_idx * tile_m, tile_m)
            cta_n_slice = pl.ds(n_idx * tile_n, tile_n)
            acc_slot = lax.rem(local_index, jnp.int32(2))

            @pl.when(wg_idx == COMPUTE_WG)
            def _compute_wg():
                @plgpu.warp_map
                def _per_warp(warp_id):
                    @pl.when(warp_id == TMA_WARP)
                    def _memory():
                        def _k_tma(ki, _):
                            slice_k = pl.ds(ki * tile_k, tile_k)
                            slot = lax.rem(ki, max_concurrent_steps)

                            @pl.when(jnp.logical_or(ki >= max_concurrent_steps, local_index > 0))
                            def _wait_cons():
                                plgpu.barrier_wait(consumed_barrier.at[slot])

                            plgpu.copy_gmem_to_smem(
                                xa_gmem.at[cta_m_slice, slice_k],
                                xa_smem.at[slot],
                                ab_tma_barrier.at[slot],
                            )
                            plgpu.copy_gmem_to_smem(
                                wa_gmem.at[cta_n_slice, slice_k],
                                wa_smem.at[slot],
                                ab_tma_barrier.at[slot],
                            )
                            plgpu.copy_gmem_to_smem(
                                wb_gmem.at[cta_n_slice, slice_k],
                                wb_smem.at[slot],
                                ab_tma_barrier.at[slot],
                            )
                            if dual_in:
                                plgpu.copy_gmem_to_smem(
                                    xb_gmem.at[cta_m_slice, slice_k],
                                    xb_smem.at[slot],
                                    ab_tma_barrier.at[slot],
                                )

                        lax.fori_loop(0, k_iters, _k_tma, None)

                    @pl.when(jnp.logical_and(warp_id == MMA_WARP, local_index > 1))
                    def _wait_store():
                        plgpu.barrier_wait(store_done_barrier.at[acc_slot])

                    @pl.when(warp_id == MMA_WARP)
                    def _mma():
                        acc_a_slice = acc_tmem.at[:, pl.ds(acc_slot * (2 * tile_n), tile_n)]
                        acc_b_slice = acc_tmem.at[
                            :, pl.ds(acc_slot * (2 * tile_n) + tile_n, tile_n)
                        ]

                        def _k_mma(ki, _):
                            slot = lax.rem(ki, max_concurrent_steps)
                            plgpu.barrier_wait(ab_tma_barrier.at[slot])
                            plgpu.tcgen05_mma(
                                acc_a_slice,
                                xa_smem.at[slot],
                                wa_smem.at[slot].T,
                                accumulate=(ki > 0),
                            )
                            xb_src = xb_smem.at[slot] if dual_in else xa_smem.at[slot]
                            plgpu.tcgen05_mma(
                                acc_b_slice,
                                xb_src,
                                wb_smem.at[slot].T,
                                consumed_barrier.at[slot],
                                accumulate=(ki > 0),
                            )

                            @pl.when(ki >= k_iters - 1)
                            def _done():
                                plgpu.tcgen05_commit_arrive(mma_done_barrier.at[acc_slot])

                        lax.fori_loop(0, k_iters, _k_mma, None)

            @pl.when(wg_idx == STORE_WG)
            def _store_wg():
                plgpu.wait_smem_to_gmem(0, wait_read_only=True)
                plgpu.barrier_wait(mma_done_barrier.at[acc_slot])
                acc_a_slot = acc_tmem.at[:, pl.ds(acc_slot * (2 * tile_n), tile_n)]
                acc_b_slot = acc_tmem.at[:, pl.ds(acc_slot * (2 * tile_n) + tile_n, tile_n)]

                xsa_v = (
                    plgpu.load(
                        xsa_gmem.at[cta_m_slice], layout=plgpu.Layout.TCGEN05.reduce((1,))
                    )
                    if xsa_gmem is not None
                    else None
                )
                xsb_v = (
                    (
                        plgpu.load(
                            xsb_gmem.at[cta_m_slice], layout=plgpu.Layout.TCGEN05.reduce((1,))
                        )
                        if dual_in
                        else xsa_v
                    )
                    if xsa_gmem is not None
                    else None
                )
                mv = (
                    plgpu.load(
                        mask_gmem.at[cta_m_slice], layout=plgpu.Layout.TCGEN05.reduce((1,))
                    )
                    if mask_gmem is not None
                    else None
                )

                for ni in range(num_epi_steps):
                    ni_col_slice = pl.ds(ni * epi_tile_n, epi_tile_n)
                    epi_n_global = pl.ds(n_idx * tile_n + ni * epi_tile_n, epi_tile_n)
                    smem_slot = ni % 2

                    if res_gmem is not None:
                        plgpu.copy_gmem_to_smem(
                            res_gmem.at[cta_m_slice, epi_n_global],
                            out_smem.at[smem_slot],
                            res_barrier.at[smem_slot],
                        )

                    a = plgpu.async_load_tmem(
                        acc_a_slot.at[:, ni_col_slice], layout=plgpu.Layout.TCGEN05
                    )
                    b = plgpu.async_load_tmem(
                        acc_b_slot.at[:, ni_col_slice], layout=plgpu.Layout.TCGEN05
                    )

                    if xsa_gmem is not None:
                        wsa_v = plgpu.load(
                            wsa_gmem.at[epi_n_global], layout=plgpu.Layout.TCGEN05.reduce((0,))
                        )
                        wsb_v = plgpu.load(
                            wsb_gmem.at[epi_n_global], layout=plgpu.Layout.TCGEN05.reduce((0,))
                        )
                        a = (
                            a
                            * lax.broadcast_in_dim(xsa_v, (tile_m, epi_tile_n), (0,))
                            * lax.broadcast_in_dim(wsa_v, (tile_m, epi_tile_n), (1,))
                        )
                        b = (
                            b
                            * lax.broadcast_in_dim(xsb_v, (tile_m, epi_tile_n), (0,))
                            * lax.broadcast_in_dim(wsb_v, (tile_m, epi_tile_n), (1,))
                        )
                    if ba_gmem is not None:
                        ba_v = plgpu.load(
                            ba_gmem.at[epi_n_global], layout=plgpu.Layout.TCGEN05.reduce((0,))
                        )
                        a = a + lax.broadcast_in_dim(ba_v, (tile_m, epi_tile_n), (1,))
                    if bb_gmem is not None:
                        bb_v = plgpu.load(
                            bb_gmem.at[epi_n_global], layout=plgpu.Layout.TCGEN05.reduce((0,))
                        )
                        b = b + lax.broadcast_in_dim(bb_v, (tile_m, epi_tile_n), (1,))

                    out = jax.nn.silu(a) * b if mode == "silu" else a * jax.nn.sigmoid(b)
                    if mv is not None:
                        out = out * lax.broadcast_in_dim(mv, (tile_m, epi_tile_n), (0,))

                    if res_gmem is None:
                        out_cast = (
                            jnp.clip(out, -E4M3_MAX, E4M3_MAX).astype(jnp.float8_e4m3fn)
                            if out_fp8
                            else out.astype(out_dtype)
                        )
                        if channel_major:
                            out_smem.at[smem_slot].T[...] = out_cast
                            plgpu.commit_smem()
                            if use_batch_cm:
                                b_idx = m_idx // m_iters_per_b
                                loc_m_slice = pl.ds((m_idx % m_iters_per_b) * tile_m, tile_m)
                                plgpu.copy_smem_to_gmem(
                                    out_smem.at[smem_slot],
                                    out_gmem.at[b_idx, epi_n_global, loc_m_slice],
                                )
                            else:
                                plgpu.copy_smem_to_gmem(
                                    out_smem.at[smem_slot], out_gmem.at[epi_n_global, cta_m_slice]
                                )
                        else:
                            out_smem[smem_slot] = out_cast
                            plgpu.commit_smem()
                            plgpu.copy_smem_to_gmem(
                                out_smem.at[smem_slot], out_gmem.at[cta_m_slice, epi_n_global]
                            )
                    else:
                        plgpu.barrier_wait(res_barrier.at[smem_slot])
                        res_val = out_smem[smem_slot].astype(jnp.float32)
                        out_smem[smem_slot] = (res_val + out).astype(out_dtype)
                        plgpu.commit_smem()
                        plgpu.copy_smem_to_gmem(
                            out_smem.at[smem_slot], out_gmem.at[cta_m_slice, epi_n_global]
                        )

                plgpu.wait_load_tmem()
                plgpu.barrier_arrive(store_done_barrier.at[acc_slot])

        @pl.when(wg_idx == STORE_WG)
        def _final_wait():
            plgpu.wait_smem_to_gmem(0)

    scratch_types = {
        "xa_smem": plgpu.SMEM((max_concurrent_steps, tile_m, tile_k), xa.dtype, transforms=transforms),
        "wa_smem": plgpu.SMEM((max_concurrent_steps, tile_n, tile_k), wa.dtype, transforms=transforms),
        "wb_smem": plgpu.SMEM((max_concurrent_steps, tile_n, tile_k), wb.dtype, transforms=transforms),
        "xb_smem": (
            plgpu.SMEM((max_concurrent_steps, tile_m, tile_k), xb.dtype, transforms=transforms)
            if dual_in
            else None
        ),
        "acc_tmem": plgpu.TMEM((tile_m, tile_n * 4), jnp.float32),
        "out_smem": plgpu.SMEM(out_smem_shape, out_dtype, transforms=out_transforms),
        "ab_tma_barrier": plgpu.Barrier(
            num_arrivals=4 if dual_in else 3, num_barriers=max_concurrent_steps
        ),
        "store_done_barrier": plgpu.Barrier(
            num_arrivals=1, num_barriers=2, orders_tensor_core=True
        ),
        "mma_done_barrier": plgpu.Barrier(num_arrivals=1, num_barriers=2, orders_tensor_core=True),
        "consumed_barrier": plgpu.Barrier(
            num_arrivals=1, num_barriers=max_concurrent_steps, orders_tensor_core=True
        ),
        "res_barrier": None if residual is None else plgpu.Barrier(num_barriers=2),
    }

    out = plgpu.kernel(
        kernel_body,
        out_type=jax.ShapeDtypeStruct(out_shape, out_dtype),
        grid=(m_iters * n_iters,),
        grid_names=("mn_linear",),
        num_threads=2,
        thread_name="wg",
        compiler_params=plgpu.CompilerParams(
            lowering_semantics=plgpu.LoweringSemantics.Warpgroup, approx_math=True
        ),
        scratch_types=scratch_types,
    )(
        xa,
        wa,
        wb,
        xb,
        xsa_f32,
        wsa_f32,
        wsb_f32,
        xsb_f32,
        ba_f32,
        bb_f32,
        mask_f32,
        residual,
    )
    if m_pad:
        return out[:, :m] if channel_major else out[:m]
    return out


def _launch_hopper_dual_k_2d(
    xa: Array,
    wa: Array,
    wb: Array,
    xb: Array,
    ba: Float[Array, " N"] | None,
    bb: Float[Array, " N"] | None,
    mask: Float[Array, " M"] | None,
    residual: Float[Array, "M N"] | None,
    *,
    xsa: Float[Array, " M"] | None = None,
    wsa: Float[Array, " N"] | None = None,
    wsb: Float[Array, " N"] | None = None,
    xsb: Float[Array, " M"] | None = None,
    mode: Literal["silu", "sigmoid"],
) -> Array:
    """Hopper SM90 dual-input gated projection supporting `K_a != K_b` and `N % 128 == 0`."""
    fp8 = xsa is not None
    m, ka = xa.shape
    _, kb = xb.shape
    n = wa.shape[0]
    out_dtype = jnp.bfloat16 if fp8 else xa.dtype
    if not fp8:
        wa = wa.astype(out_dtype)
        wb = wb.astype(out_dtype)
    xsa_f32 = None if xsa is None else xsa.astype(jnp.float32)
    xsb_f32 = None if xsb is None else xsb.astype(jnp.float32)
    wsa_f32 = None if wsa is None else wsa.astype(jnp.float32)
    wsb_f32 = None if wsb is None else wsb.astype(jnp.float32)
    ba_f32 = None if ba is None else ba.astype(jnp.float32)
    bb_f32 = None if bb is None else bb.astype(jnp.float32)
    mask_f32 = None if mask is None else mask.astype(jnp.float32)

    m_pad = -m % _CTA_TILE_M
    if m_pad:
        xa = jnp.pad(xa, [(0, m_pad), (0, 0)])
        xb = jnp.pad(xb, [(0, m_pad), (0, 0)])
        if xsa_f32 is not None:
            xsa_f32 = jnp.pad(xsa_f32, [(0, m_pad)])
        if xsb_f32 is not None:
            xsb_f32 = jnp.pad(xsb_f32, [(0, m_pad)])
        if mask_f32 is not None:
            mask_f32 = jnp.pad(mask_f32, [(0, m_pad)])
        if residual is not None:
            residual = jnp.pad(residual, [(0, m_pad), (0, 0)])
    m_padded = m + m_pad

    tile_k = 128 if (fp8 and ka % 128 == 0 and kb % 128 == 0) else 64
    tile_n = 128 if (n % 128 == 0 and n >= 128) else 64
    m_iters = m_padded // _CTA_TILE_M
    n_iters = n // tile_n
    ka_iters = ka // tile_k
    kb_iters = kb // tile_k
    k_tot = ka_iters + kb_iters
    stages = 4 if fp8 else 3

    in_elem_bytes = jnp.dtype(xa.dtype).itemsize
    swizzle = plgpu.find_swizzle(tile_k * in_elem_bytes * 8)
    in_tf = (
        plgpu.TilingTransform((8, swizzle // in_elem_bytes)),
        plgpu.SwizzleTransform(swizzle),
    )
    epi_tile_n = min(64, tile_n)
    num_out_slots = tile_n // epi_tile_n
    out_elem_bytes = jnp.dtype(out_dtype).itemsize
    out_swizzle = plgpu.find_swizzle(epi_tile_n * out_elem_bytes * 8)
    out_tf = (
        plgpu.TilingTransform((8, out_swizzle // out_elem_bytes)),
        plgpu.SwizzleTransform(out_swizzle),
    )

    def kernel_body(
        xa_g, wa_g, wb_g, xb_g, xsa_g, wsa_g, wsb_g, xsb_g, ba_g, bb_g, mask_g, res_g, out_g
    ):
        @functools.partial(
            pl.run_scoped,
            x_smem=plgpu.SMEM((stages, _CTA_TILE_M, tile_k), xa.dtype, transforms=in_tf),
            w_smem=plgpu.SMEM((stages, tile_n, tile_k), wa.dtype, transforms=in_tf),
            out_smem=plgpu.SMEM(
                (2, num_out_slots, _TILE_M, epi_tile_n), out_dtype, transforms=out_tf
            ),
            ab_full=plgpu.Barrier(num_arrivals=2, num_barriers=stages),
            ab_empty=plgpu.Barrier(num_arrivals=2, num_barriers=stages),
            res_bar=None if res_g is None else plgpu.Barrier(num_barriers=2 * num_out_slots),
            collective_axes="wg",
        )
        def _scope(x_smem, w_smem, out_smem, ab_full, ab_empty, res_bar):
            wg = lax.axis_index("wg")
            is_tma = wg == 2

            @pl.when(is_tma)
            def _tma():
                plgpu.set_max_registers(40, action="decrease")

                @plgpu.nd_loop((m_iters * n_iters,), collective_axes="grid")
                def _loop(info):
                    (lin,) = info.index
                    li = info.local_index
                    mi, ni = plgpu.planar_snake(lin, (m_iters, n_iters), 1, 8)
                    cta_ms = pl.ds(mi * _CTA_TILE_M, _CTA_TILE_M)
                    cta_ns = pl.ds(ni * tile_n, tile_n)
                    base = li * k_tot
                    for ki in range(ka_iters):
                        step = base + ki
                        slot = step % stages

                        @pl.when(step >= stages)
                        def _wa(s=slot):
                            plgpu.barrier_wait(ab_empty.at[s])

                        plgpu.copy_gmem_to_smem(
                            xa_g.at[cta_ms, pl.ds(ki * tile_k, tile_k)],
                            x_smem.at[slot],
                            ab_full.at[slot],
                        )
                        plgpu.copy_gmem_to_smem(
                            wa_g.at[cta_ns, pl.ds(ki * tile_k, tile_k)],
                            w_smem.at[slot],
                            ab_full.at[slot],
                        )
                    for ki in range(kb_iters):
                        step = base + ka_iters + ki
                        slot = step % stages

                        @pl.when(step >= stages)
                        def _wb(s=slot):
                            plgpu.barrier_wait(ab_empty.at[s])

                        plgpu.copy_gmem_to_smem(
                            xb_g.at[cta_ms, pl.ds(ki * tile_k, tile_k)],
                            x_smem.at[slot],
                            ab_full.at[slot],
                        )
                        plgpu.copy_gmem_to_smem(
                            wb_g.at[cta_ns, pl.ds(ki * tile_k, tile_k)],
                            w_smem.at[slot],
                            ab_full.at[slot],
                        )

            @pl.when(~is_tma)
            def _comp():
                plgpu.set_max_registers(232, action="increase")
                wg_m = pl.ds(wg * _TILE_M, _TILE_M)

                @plgpu.nd_loop((m_iters * n_iters,), collective_axes="grid")
                def _loop(info):
                    (lin,) = info.index
                    li = info.local_index
                    mi, ni = plgpu.planar_snake(lin, (m_iters, n_iters), 1, 8)
                    cta_ms = pl.ds(mi * _CTA_TILE_M, _CTA_TILE_M)
                    cta_ns = pl.ds(ni * tile_n, tile_n)
                    wg_mg = pl.ds(mi * _CTA_TILE_M + wg * _TILE_M, _TILE_M)
                    base = li * k_tot

                    if res_g is not None:
                        plgpu.wait_smem_to_gmem(0, wait_read_only=True)
                        for si in range(num_out_slots):
                            sn = slice(si * epi_tile_n, (si + 1) * epi_tile_n)
                            plgpu.copy_gmem_to_smem(
                                res_g.at[cta_ms, cta_ns].at[wg_m, sn],
                                out_smem.at[wg, si],
                                res_bar.at[wg * num_out_slots + si],
                            )

                    def _run_a(acc_a):
                        for ki in range(ka_iters):
                            step = base + ki
                            slot = step % stages
                            plgpu.barrier_wait(ab_full.at[slot])
                            plgpu.wgmma(acc_a, x_smem.at[slot, wg_m, :], w_smem.at[slot].T)
                            if ki >= 1:
                                plgpu.wgmma_wait(1)
                                plgpu.barrier_arrive(ab_empty.at[(step - 1) % stages])
                        plgpu.wgmma_wait(0)
                        plgpu.barrier_arrive(ab_empty.at[(base + ka_iters - 1) % stages])
                        return acc_a[...]

                    def _run_b(acc_b):
                        for ki in range(kb_iters):
                            step = base + ka_iters + ki
                            slot = step % stages
                            plgpu.barrier_wait(ab_full.at[slot])
                            plgpu.wgmma(acc_b, x_smem.at[slot, wg_m, :], w_smem.at[slot].T)
                            if ki >= 1:
                                plgpu.wgmma_wait(1)
                                plgpu.barrier_arrive(ab_empty.at[(step - 1) % stages])
                        plgpu.wgmma_wait(0)
                        plgpu.barrier_arrive(ab_empty.at[(base + k_tot - 1) % stages])
                        return acc_b[...]

                    a = pl.run_scoped(_run_a, acc_a=plgpu.ACC((_TILE_M, tile_n), jnp.float32))
                    if xsa_g is not None:
                        xsa_v = plgpu.load(
                            xsa_g.at[wg_mg], layout=plgpu.Layout.WGMMA.reduce((1,))
                        )
                        wsa_v = plgpu.load(
                            wsa_g.at[cta_ns], layout=plgpu.Layout.WGMMA.reduce((0,))
                        )
                        a = (
                            a
                            * lax.broadcast_in_dim(xsa_v, (_TILE_M, tile_n), (0,))
                            * lax.broadcast_in_dim(wsa_v, (_TILE_M, tile_n), (1,))
                        )
                    if ba_g is not None:
                        ba_v = plgpu.load(ba_g.at[cta_ns], layout=plgpu.Layout.WGMMA.reduce((0,)))
                        a = a + lax.broadcast_in_dim(ba_v, (_TILE_M, tile_n), (1,))

                    b = pl.run_scoped(_run_b, acc_b=plgpu.ACC((_TILE_M, tile_n), jnp.float32))
                    if xsb_g is not None:
                        xsb_v = plgpu.load(
                            xsb_g.at[wg_mg], layout=plgpu.Layout.WGMMA.reduce((1,))
                        )
                        wsb_v = plgpu.load(
                            wsb_g.at[cta_ns], layout=plgpu.Layout.WGMMA.reduce((0,))
                        )
                        b = (
                            b
                            * lax.broadcast_in_dim(xsb_v, (_TILE_M, tile_n), (0,))
                            * lax.broadcast_in_dim(wsb_v, (_TILE_M, tile_n), (1,))
                        )
                    if bb_g is not None:
                        bb_v = plgpu.load(bb_g.at[cta_ns], layout=plgpu.Layout.WGMMA.reduce((0,)))
                        b = b + lax.broadcast_in_dim(bb_v, (_TILE_M, tile_n), (1,))

                    out = jax.nn.silu(a) * b if mode == "silu" else a * jax.nn.sigmoid(b)
                    if mask_g is not None:
                        mv = plgpu.load(mask_g.at[wg_mg], layout=plgpu.Layout.WGMMA.reduce((1,)))
                        out = out * lax.broadcast_in_dim(mv, (_TILE_M, tile_n), (0,))

                    if res_g is None:
                        out_cast = out.astype(out_dtype)
                        plgpu.wait_smem_to_gmem(0, wait_read_only=True)
                        for si in range(num_out_slots):
                            sn = slice(si * epi_tile_n, (si + 1) * epi_tile_n)
                            out_smem[wg, si] = out_cast[:, sn]
                            plgpu.commit_smem()
                            plgpu.copy_smem_to_gmem(
                                out_smem.at[wg, si], out_g.at[cta_ms, cta_ns].at[wg_m, sn]
                            )
                    else:
                        for si in range(num_out_slots):
                            sn = slice(si * epi_tile_n, (si + 1) * epi_tile_n)
                            plgpu.barrier_wait(res_bar.at[wg * num_out_slots + si])
                            rv = out_smem[wg, si].astype(jnp.float32)
                            out_smem[wg, si] = (rv + out[:, sn]).astype(out_dtype)
                            plgpu.commit_smem()
                            plgpu.copy_smem_to_gmem(
                                out_smem.at[wg, si], out_g.at[cta_ms, cta_ns].at[wg_m, sn]
                            )
                plgpu.wait_smem_to_gmem(0, wait_read_only=True)

    out = plgpu.kernel(
        kernel_body,
        out_type=jax.ShapeDtypeStruct((m_padded, n), out_dtype),
        grid=(num_sms(),),
        grid_names=("grid",),
        num_threads=3,
        thread_name="wg",
        compiler_params=plgpu.CompilerParams(
            lowering_semantics=plgpu.LoweringSemantics.Warpgroup, approx_math=True
        ),
    )(xa, wa, wb, xb, xsa_f32, wsa_f32, wsb_f32, xsb_f32, ba_f32, bb_f32, mask_f32, residual)
    return out[:m] if m_pad else out


def _dispatch_gated_2d(*args, **kwargs):
    if is_blackwell():
        return _launch_blackwell_gated_2d(*args, **kwargs)
    xb = args[3]
    if xb is not None and not kwargs.get("channel_major", False):
        return _launch_hopper_dual_k_2d(
            *args,
            xsa=kwargs.get("xsa"),
            wsa=kwargs.get("wsa"),
            wsb=kwargs.get("wsb"),
            xsb=kwargs.get("xsb"),
            mode=kwargs["mode"],
        )
    return _launch_gated_2d(*args, **kwargs)


def _make_bf16_op(mode: Literal["silu", "sigmoid"], channel_major: bool):
    @jax.custom_batching.custom_vmap
    def primal(xa, wa, wb, xb, ba, bb, mask, residual):
        return _dispatch_gated_2d(
            xa, wa, wb, xb, ba, bb, mask, residual, mode=mode, channel_major=channel_major
        )

    @primal.def_vmap
    def primal_vmap(axis_size, in_batched, xa, wa, wb, xb, ba, bb, mask, residual):
        b_xa, b_wa, b_wb, b_xb, b_ba, b_bb, b_mask, b_res = in_batched
        if not (b_wa or b_wb or b_ba or b_bb):
            bcast = lambda arr, batched: (
                None
                if arr is None
                else (arr if batched else jnp.broadcast_to(arr, (axis_size, *arr.shape)))
            )
            xa_b = bcast(xa, b_xa)
            xb_b = bcast(xb, b_xb)
            mask_b = bcast(mask, b_mask)
            res_b = bcast(residual, b_res)
            m = xa_b.shape[1]
            if channel_major and axis_size > 1 and m % _CTA_TILE_M == 0:
                out = _dispatch_gated_2d(
                    xa_b.reshape(axis_size * m, xa_b.shape[2]),
                    wa,
                    wb,
                    None if xb_b is None else xb_b.reshape(axis_size * m, xb_b.shape[2]),
                    ba,
                    bb,
                    None if mask_b is None else mask_b.reshape(axis_size * m),
                    None if res_b is None else res_b.reshape(axis_size * m, res_b.shape[2]),
                    mode=mode,
                    channel_major=True,
                    batch_cm=axis_size,
                )
                return out, True
            out = primal(
                xa_b.reshape(axis_size * m, xa_b.shape[2]),
                wa,
                wb,
                None if xb_b is None else xb_b.reshape(axis_size * m, xb_b.shape[2]),
                ba,
                bb,
                None if mask_b is None else mask_b.reshape(axis_size * m),
                None if res_b is None else res_b.reshape(axis_size * m, res_b.shape[2]),
            )
            if channel_major:
                return jnp.moveaxis(out.reshape(-1, axis_size, m), 1, 0), True
            return out.reshape(axis_size, m, -1), True
        in_axes = tuple(0 if b else None for b in in_batched)
        return (
            jax.vmap(
                functools.partial(_ref_gated_2d, mode=mode, channel_major=channel_major),
                in_axes=in_axes,
            )(xa, wa, wb, xb, ba, bb, mask, residual),
            True,
        )

    @jax.custom_vjp
    def wrapped(xa, wa, wb, xb, ba, bb, mask, residual):
        return primal(xa, wa, wb, xb, ba, bb, mask, residual)

    def fwd(xa, wa, wb, xb, ba, bb, mask, residual):
        return primal(xa, wa, wb, xb, ba, bb, mask, residual), (
            xa,
            wa,
            wb,
            xb,
            ba,
            bb,
            mask,
            residual,
        )

    def bwd(res, g):
        _, vjp_fn = jax.vjp(
            functools.partial(_ref_gated_2d, mode=mode, channel_major=channel_major), *res
        )
        return vjp_fn(g)

    wrapped.defvjp(fwd, bwd)
    return wrapped


def _make_fp8_op(mode: Literal["silu", "sigmoid"], channel_major: bool, out_fp8: bool = False):
    @jax.custom_batching.custom_vmap
    def primal(xa_q, xsa, wa_q, wsa, wb_q, wsb, xb_q, xsb, ba, bb, mask, residual):
        return _dispatch_gated_2d(
            xa_q,
            wa_q,
            wb_q,
            xb_q,
            ba,
            bb,
            mask,
            residual,
            xsa=xsa,
            wsa=wsa,
            wsb=wsb,
            xsb=xsb,
            mode=mode,
            channel_major=channel_major,
            out_fp8=out_fp8,
        )

    @primal.def_vmap
    def primal_vmap(
        axis_size, in_batched, xa_q, xsa, wa_q, wsa, wb_q, wsb, xb_q, xsb, ba, bb, mask, residual
    ):
        b_xa, b_xsa, b_wa, b_wsa, b_wb, b_wsb, b_xb, b_xsb, b_ba, b_bb, b_m, b_r = in_batched
        if not (b_wa or b_wsa or b_wb or b_wsb or b_ba or b_bb):
            bcast = lambda a, b: (
                None if a is None else (a if b else jnp.broadcast_to(a, (axis_size, *a.shape)))
            )
            xa_b = bcast(xa_q, b_xa)
            xsa_b = bcast(xsa, b_xsa)
            m = xa_b.shape[1]
            xb_b = bcast(xb_q, b_xb)
            xsb_b = bcast(xsb, b_xsb)
            m_b = bcast(mask, b_m)
            r_b = bcast(residual, b_r)
            if channel_major and axis_size > 1 and m % _CTA_TILE_M == 0:
                out = _dispatch_gated_2d(
                    xa_b.reshape(axis_size * m, xa_b.shape[2]),
                    wa_q,
                    wb_q,
                    None if xb_b is None else xb_b.reshape(axis_size * m, xb_b.shape[2]),
                    ba,
                    bb,
                    None if m_b is None else m_b.reshape(axis_size * m),
                    None if r_b is None else r_b.reshape(axis_size * m, r_b.shape[2]),
                    xsa=xsa_b.reshape(axis_size * m),
                    wsa=wsa,
                    wsb=wsb,
                    xsb=None if xsb_b is None else xsb_b.reshape(axis_size * m),
                    mode=mode,
                    channel_major=True,
                    batch_cm=axis_size,
                    out_fp8=out_fp8,
                )
                return out, True
            out = primal(
                xa_b.reshape(axis_size * m, xa_b.shape[2]),
                xsa_b.reshape(axis_size * m),
                wa_q,
                wsa,
                wb_q,
                wsb,
                None if xb_b is None else xb_b.reshape(axis_size * m, xb_b.shape[2]),
                None if xsb_b is None else xsb_b.reshape(axis_size * m),
                ba,
                bb,
                None if m_b is None else m_b.reshape(axis_size * m),
                None if r_b is None else r_b.reshape(axis_size * m, r_b.shape[2]),
            )
            if channel_major:
                return out.reshape(out.shape[0], axis_size, m).swapaxes(0, 1), True
            return out.reshape(axis_size, m, -1), True
        in_axes = tuple(0 if b else None for b in in_batched)
        return (
            jax.vmap(
                functools.partial(
                    _ref_gated_fp8_2d, mode=mode, channel_major=channel_major, out_fp8=out_fp8
                ),
                in_axes=in_axes,
            )(xa_q, xsa, wa_q, wsa, wb_q, wsb, xb_q, xsb, ba, bb, mask, residual),
            True,
        )

    return primal


_BF16_OPS = {(m, cm): _make_bf16_op(m, cm) for m in ("silu", "sigmoid") for cm in (False, True)}
_FP8_OPS = {
    (m, cm, of8): _make_fp8_op(m, cm, of8)
    for m in ("silu", "sigmoid")
    for cm in (False, True)
    for of8 in (False, True)
}


def can_use_gated(
    xa: Array,
    wa: Array,
    wb: Array,
    xb: Array | None = None,
    residual: Array | None = None,
    *,
    channel_major: bool = False,
) -> bool:
    """Return True if the Mosaic GPU `gated_projection` handles these shapes (Hopper/Blackwell)."""
    if not is_mosaic_gpu() or (channel_major and residual is not None):
        return False
    if xa.dtype != jnp.bfloat16 or (xb is not None and xb.dtype != jnp.bfloat16):
        return False
    ka = xa.shape[-1]
    kb = ka if xb is None else xb.shape[-1]
    if xb is not None and xb.shape[:-1] != xa.shape[:-1]:
        return False
    if ka != kb and (not is_hopper() or channel_major):
        return False
    n = wa.shape[-2]
    m = xa.size // ka
    if residual is not None and (residual.dtype != xa.dtype or residual.shape != (*xa.shape[:-1], n)):
        return False
    return (
        m >= _MIN_ROWS
        and ka >= _MIN_K
        and kb >= _MIN_K
        and ka % 64 == 0
        and kb % 64 == 0
        and n >= 64
        and n % 64 == 0
        and wa.shape == (n, ka)
        and wb.shape == (n, kb)
    )


def can_use_gated_fp8(
    xa_q: Array,
    wa_q: Array,
    wb_q: Array,
    *,
    xb_q: Array | None = None,
    residual: Array | None = None,
    channel_major: bool = False,
) -> bool:
    """Return True if the Mosaic GPU `gated_projection_fp8` handles these shapes (Hopper/Blackwell)."""
    if not is_mosaic_gpu() or (channel_major and residual is not None):
        return False
    if (
        xa_q.dtype != jnp.float8_e4m3fn
        or wa_q.dtype != jnp.float8_e4m3fn
        or wb_q.dtype != jnp.float8_e4m3fn
    ):
        return False
    if xa_q.ndim < 2 or wa_q.ndim != 2 or wb_q.ndim != 2 or wa_q.shape[0] != wb_q.shape[0]:
        return False
    n, ka = wa_q.shape
    kb = wb_q.shape[1]
    if xb_q is None:
        if kb != ka:
            return False
    else:
        if xb_q.shape[:-1] != xa_q.shape[:-1] or xb_q.shape[-1] != kb or xb_q.dtype != jnp.float8_e4m3fn:
            return False
        if ka != kb and (not is_hopper() or channel_major):
            return False
    if residual is not None and (
        residual.shape != (*xa_q.shape[:-1], n) or residual.dtype != jnp.bfloat16
    ):
        return False
    m = xa_q.size // ka
    return (
        m >= _MIN_ROWS
        and ka >= _MIN_K
        and kb >= _MIN_K
        and ka % 64 == 0
        and kb % 64 == 0
        and n % 64 == 0
        and xa_q.shape[-1] == ka
    )


def gated_projection(
    xa: Float[Array, "... K"],
    wa: Float[Array, "N K"],
    wb: Float[Array, "N K"],
    *,
    xb: Float[Array, "... K"] | None = None,
    ba: Float[Array, " N"] | None = None,
    bb: Float[Array, " N"] | None = None,
    mask: Bool[Array, " ..."] | Float[Array, " ..."] | None = None,
    residual: Float[Array, "... N"] | None = None,
    mode: Literal["silu", "sigmoid"] = "silu",
    channel_major: bool = False,
    use_mosaic_gpu: bool = True,
) -> Float[Array, "... N"] | Float[Array, "N ..."]:
    """Compute fused gated dual projection with Hopper Mosaic GPU and pure-JAX fallback."""
    lead, k = xa.shape[:-1], xa.shape[-1]
    n = wa.shape[-2]
    m = xa.size // k
    xa_2d = xa.reshape(m, k)
    xb_2d = None if xb is None else xb.reshape(m, xb.shape[-1])
    mask_1d = None if mask is None else mask.reshape(m)
    res_2d = None if residual is None else residual.reshape(m, n)
    if use_mosaic_gpu and can_use_gated(xa_2d, wa, wb, xb_2d, res_2d, channel_major=channel_major):
        out = _BF16_OPS[(mode, channel_major)](xa_2d, wa, wb, xb_2d, ba, bb, mask_1d, res_2d)
    else:
        out = _ref_gated_2d(
            xa_2d, wa, wb, xb_2d, ba, bb, mask_1d, res_2d, mode=mode, channel_major=channel_major
        )
    return out.reshape(n, *lead) if channel_major else out.reshape(*lead, n)


def gated_projection_fp8(
    xa_q: Array,
    xsa: Float[Array, "..."],
    wa_q: Array,
    wsa: Float[Array, " N"],
    wb_q: Array,
    wsb: Float[Array, " N"],
    *,
    xb_q: Array | None = None,
    xsb: Float[Array, "..."] | None = None,
    ba: Float[Array, " N"] | None = None,
    bb: Float[Array, " N"] | None = None,
    mask: Bool[Array, "..."] | Float[Array, "..."] | None = None,
    residual: Float[Array, "... N"] | None = None,
    mode: Literal["silu", "sigmoid"],
    channel_major: bool = False,
    out_fp8: bool = False,
    use_mosaic_gpu: bool = True,
) -> Array:
    """Compute fused gated dual projection from `float8_e4m3fn` inputs + row/col scales."""
    lead, k = xa_q.shape[:-1], xa_q.shape[-1]
    n = wa_q.shape[0]
    m = xa_q.size // k
    xa_2d = xa_q.reshape(m, k)
    xsa_1d = xsa.reshape(m)
    xb_2d = None if xb_q is None else xb_q.reshape(m, xb_q.shape[-1])
    xsb_1d = None if xsb is None else xsb.reshape(m)
    mask_1d = None if mask is None else mask.reshape(m).astype(jnp.float32)
    res_2d = None if residual is None else residual.reshape(m, n)

    if use_mosaic_gpu and can_use_gated_fp8(
        xa_q, wa_q, wb_q, xb_q=xb_q, residual=residual, channel_major=channel_major
    ):
        out = _FP8_OPS[(mode, channel_major, out_fp8)](
            xa_2d, xsa_1d, wa_q, wsa, wb_q, wsb, xb_2d, xsb_1d, ba, bb, mask_1d, res_2d
        )
    else:
        out = _ref_gated_fp8_2d(
            xa_2d,
            xsa_1d,
            wa_q,
            wsa,
            wb_q,
            wsb,
            xb_2d,
            xsb_1d,
            ba,
            bb,
            mask_1d,
            res_2d,
            mode=mode,
            channel_major=channel_major,
            out_fp8=out_fp8,
        )
    return out.reshape(n, *lead) if channel_major else out.reshape(*lead, n)
