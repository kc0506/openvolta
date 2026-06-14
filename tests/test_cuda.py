"""CUDA<->CUDA equivalence tests, parametrized over the built-in example cases
(vector-add, reduction + data-race, matmul, softmax, attention)."""
import pytest

from volta_mini.checker import check
from volta_mini.examples import CASES
from volta_mini.toolchain import cuda_to_ptx


@pytest.mark.parametrize("name,ref,opt,cfg,expect", CASES, ids=[c[0] for c in CASES])
def test_cuda_equivalence(name, ref, opt, cfg, expect):
    res = check(cuda_to_ptx(ref), cuda_to_ptx(opt), cfg())
    assert bool(res) == expect, str(res)


def test_unsupported_instruction_is_reported_cleanly():
    # __sinf lowers to sin.approx.f32, which we do not model; it must be
    # reported as an unsupported instruction rather than crashing.
    add = r'extern "C" __global__ void k(const float*a,const float*b,float*y){int i=threadIdx.x; y[i]=a[i]+b[i];}'
    sq = r'extern "C" __global__ void k(const float*a,const float*b,float*y){int i=threadIdx.x; y[i]=__sinf(a[i])+b[i];}'
    from volta_mini.simulator import LaunchConfig, ParamSpec, TensorSpec
    cfg = LaunchConfig(8, [ParamSpec("tensor", TensorSpec("a", "in", 8)),
                           ParamSpec("tensor", TensorSpec("b", "in", 8)),
                           ParamSpec("tensor", TensorSpec("y", "out", 8))])
    res = check(cuda_to_ptx(add), cuda_to_ptx(sq), cfg)
    assert not res
    assert "not supported" in res.detail
