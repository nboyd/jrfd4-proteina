"""Shared Hopper (SM90) and Blackwell (SM100) Pallas Mosaic GPU / Triton capability checks."""

import functools
import math

import jax
from jax.extend import backend

try:
    import jax.experimental.pallas as pl
    import jax.experimental.pallas.mosaic_gpu as plgpu

    HAS_MOSAIC_GPU = True
except ImportError:  # pragma: no cover - older JAX or CPU-only builds
    pl = None
    plgpu = None
    HAS_MOSAIC_GPU = False

try:
    import jax.experimental.pallas.triton as pltriton

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    pltriton = None
    HAS_TRITON = False

LOG2E = math.log2(math.e)
E4M3_MAX = 448.0


@functools.lru_cache(maxsize=1)
def _compute_capability() -> str | None:
    if not HAS_MOSAIC_GPU or jax.default_backend() != "gpu":
        return None
    try:
        device = backend.get_default_device()
        return getattr(device, "compute_capability", None)
    except RuntimeError:
        return None


def is_hopper() -> bool:
    """Return True if the default device is an NVIDIA Hopper (SM90) GPU with Mosaic GPU."""
    return _compute_capability() == "9.0"


def is_blackwell() -> bool:
    """Return True if the default device is an NVIDIA Blackwell datacenter (SM100/SM103) GPU."""
    return _compute_capability() in ("10.0", "10.3")


def is_mosaic_gpu() -> bool:
    """Return True if the default device supports our Mosaic GPU kernels (Hopper or Blackwell)."""
    return is_hopper() or is_blackwell()


def num_sms() -> int:
    if abstract_device := jax.sharding.get_abstract_mesh().abstract_device:
        return abstract_device.num_cores
    return backend.get_default_device().core_count
