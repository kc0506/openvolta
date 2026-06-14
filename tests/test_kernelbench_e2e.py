"""End-to-end: a real inductor-captured reduction reference vs a hand-written
multi-block CUDA candidate. Exercises the whole stack -- PTX capture, single-CTA
warp-shuffle reduction on the reference, multi-CTA atomic reduction on the
candidate -- and proves them equal over the reals.

Skipped unless torch + triton (the `kernelbench` extra) are installed:
    uv sync --extra kernelbench
"""
import pytest

from volta_mini.checker import check_pair
from volta_mini.infer import auto_config, infer_roles
from volta_mini.ptx_parser import parse_ptx
from volta_mini.simulator import LaunchConfig, ParamSpec, TensorSpec
from volta_mini.toolchain import cuda_to_ptx


def _have_kernelbench() -> bool:
    try:
        import torch  # noqa: F401
        import triton  # noqa: F401
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _have_kernelbench(), reason="torch+triton not installed (uv sync --extra kernelbench)")


def _ref_cfg_from_capture(ker, n):
    """Config a captured reduction kernel for a length-n input reduced to a
    scalar: name the inferred in/out pointers, set the u32 size param (xnumel) to
    1 and any remaining scalar (rnumel) to n."""
    roles = infer_roles(ker)
    names = {p: ("x" if r == "in" else "out") for p, r in roles.items()}
    scalars = {p.name: (1 if p.ptype.startswith("u32") else n)
               for p in ker.params if p.name not in roles}
    return auto_config(ker, ker.req_ntid or 32, size=n,
                       names=names, scalars=scalars, nctas=1)


def test_inductor_sum_reference_equals_multiblock_atomic_candidate():
    import torch
    import torch.nn as nn
    from volta_mini.kernelbench import capture_inductor_ptx

    n = 64

    class SumAll(nn.Module):
        def forward(self, x):
            return x.sum()

    captured = capture_inductor_ptx(SumAll(), [torch.randn(n)])
    assert captured, "inductor produced no Triton kernel"
    ref_ptx = captured[0][1]
    ref_cfg = _ref_cfg_from_capture(parse_ptx(ref_ptx), n)

    # candidate: multi-block atomicAdd reduction (4 blocks x 16 threads = 64).
    cand = r'''extern "C" __global__ void k(const float* x, float* out){
        int i = blockIdx.x*blockDim.x + threadIdx.x;
        atomicAdd(&out[0], x[i]);
    }'''
    cand_cfg = LaunchConfig(
        16,
        [ParamSpec("tensor", tensor=TensorSpec("x", "in", n)),
         ParamSpec("tensor", tensor=TensorSpec("out", "out", 1))],
        nctas=4,
    )

    res = check_pair(ref_ptx, cuda_to_ptx(cand), ref_cfg, cand_cfg)
    assert bool(res), str(res)
