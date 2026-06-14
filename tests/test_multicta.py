"""Multi-CTA (grid-level) equivalence tests.

The simulator enumerates a small grid one block at a time, sharing global memory.
Cross-CTA reductions built from atomic add/min/max are sound because those
reducers are commutative and associative over the reals, so the result is
independent of the block interleaving. Non-atomic cross-block writes to the same
cell are reported as a grid-level data race.
"""
import sympy as sp

from volta_mini.checker import check
from volta_mini.simulator import (GlobalMemory, LaunchConfig, ParamSpec,
                                   TensorSpec)
from volta_mini.toolchain import cuda_to_ptx

# 2 blocks x 4 threads = 8 elements reduced into a single output cell.
NT, NB, N = 4, 2, 8


def _cfg():
    return LaunchConfig(
        NT,
        [ParamSpec("tensor", TensorSpec("a", "in", N)),
         ParamSpec("tensor", TensorSpec("y", "inout", 1))],
        nctas=NB,
    )


# reference: element i = blockIdx*blockDim + threadIdx, atomically summed into y[0]
REF_SUM = r'''extern "C" __global__ void k(const float* a, float* y){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    atomicAdd(&y[0], a[i]);
}'''


def test_atomic_sum_reduction_equiv_under_transposed_mapping():
    # same set of elements, different block<->element mapping (i = tid*gridDim + block).
    # The sum is identical over the reals -> EQUIV, even though block 0 now touches
    # a different subset of the input than in the reference.
    opt = r'''extern "C" __global__ void k(const float* a, float* y){
        int i = threadIdx.x * gridDim.x + blockIdx.x;
        atomicAdd(&y[0], a[i]);
    }'''
    res = check(cuda_to_ptx(REF_SUM), cuda_to_ptx(opt), _cfg())
    assert bool(res), str(res)


def test_atomic_reduction_dropping_a_block_not_equiv():
    # only block 0 contributes -> misses a[4..7]; counterexample over the reals.
    opt = r'''extern "C" __global__ void k(const float* a, float* y){
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (blockIdx.x == 0) atomicAdd(&y[0], a[i]);
    }'''
    res = check(cuda_to_ptx(REF_SUM), cuda_to_ptx(opt), _cfg())
    assert not bool(res), str(res)


def test_cross_block_nonatomic_write_is_a_race():
    # plain (non-atomic) store of y[0] from every thread: block 1 writes a cell
    # block 0 already wrote -> grid-level data race, surfaced as NOT-EQUIV.
    racy = r'''extern "C" __global__ void k(const float* a, float* y){
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        y[0] = a[i];
    }'''
    res = check(cuda_to_ptx(REF_SUM), cuda_to_ptx(racy), _cfg())
    assert not bool(res), str(res)
    assert "global address" in res.detail


def test_atomic_rmw_min_max_are_order_independent():
    # Direct check of the reducer combine: min/max over the reals don't depend on
    # the order cells are visited (the property that makes block enumeration sound).
    a, b, c = (sp.Symbol(n, real=True) for n in "abc")
    for kind, reducer in (("min", sp.Min), ("max", sp.Max)):
        g1 = GlobalMemory([TensorSpec("y", "out", 1)])
        g2 = GlobalMemory([TensorSpec("y", "out", 1)])
        base = g1.bases["y"]
        for v in (a, b, c):              # one order
            g1.atomic_rmw(base, v, kind, ctaid=0)
        for v in (c, a, b):             # a permuted order
            g2.atomic_rmw(base, v, kind, ctaid=0)
        v1 = g1.store[("y", 0)]
        v2 = g2.store[("y", 0)]
        assert sp.simplify(v1 - v2) == 0, f"{kind}: {v1} vs {v2}"
        assert v1.func is reducer
