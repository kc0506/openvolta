"""Multi-CTA (grid-level) equivalence tests.

The simulator enumerates a small grid one block at a time, sharing global memory.
Cross-CTA reductions built from atomic add/min/max are sound because those
reducers are commutative and associative over the reals, so the result is
independent of the block interleaving. Non-atomic cross-block writes to the same
cell are reported as a grid-level data race.
"""
import symengine as sp   # the simulator's symbolic backend

from volta_mini import decision
from volta_mini.checker import check
from volta_mini.ptx_parser import parse_ptx
from volta_mini.simulator import (GlobalMemory, LaunchConfig, ParamSpec,
                                   Simulator, TensorSpec, run_pipeline)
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
        # min/max canonicalize their args, so the two visit orders build the
        # identical node — structurally equal (decision.equal also proves it).
        assert decision.equal(v1, v2), f"{kind}: {v1} vs {v2}"
        assert v1.func is reducer


# --- Tier 3a: multi-launch pipelines ---------------------------------------
# A two-pass reduction (each block sums its chunk into tmp[block] with a plain
# store; a second launch reduces tmp into out[0]) must equal the single-launch
# atomic reduction. The two kernels communicate only through global memory, with
# the launch boundary acting as the cross-block barrier.
_PARTIAL = r'''extern "C" __global__ void k(const float* x, float* tmp){
    int b = blockIdx.x;
    if (threadIdx.x == 0){
        float s = 0.f;
        for (int k=0;k<blockDim.x;k++) s += x[b*blockDim.x + k];
        tmp[b] = s;                         // disjoint per-block store (no race)
    }
}'''


def _T(name, role, n):
    return ParamSpec("tensor", tensor=TensorSpec(name, role, n))


def _two_pass(final_src):
    buffers = [TensorSpec("x", "in", N), TensorSpec("tmp", "in", NB),
               TensorSpec("out", "out", 1)]
    stages = [
        (parse_ptx(cuda_to_ptx(_PARTIAL)),
         LaunchConfig(NT, [_T("x", "in", N), _T("tmp", "in", NB)], nctas=NB)),
        (parse_ptx(cuda_to_ptx(final_src)),
         LaunchConfig(NB, [_T("tmp", "in", NB), _T("out", "out", 1)], nctas=1)),
    ]
    return run_pipeline(stages, buffers)


def _single_kernel_reduction():
    g = GlobalMemory([TensorSpec("x", "in", N), TensorSpec("out", "out", 1)])
    Simulator(parse_ptx(cuda_to_ptx(REF_SUM.replace("y", "out"))),
              LaunchConfig(NT, [_T("x", "in", N), _T("out", "out", 1)], nctas=NB),
              gmem=g).run()
    return g.output_state()


def test_two_pass_reduction_equals_single_kernel():
    final = r'''extern "C" __global__ void k(const float* tmp, float* out){
        atomicAdd(&out[0], tmp[threadIdx.x]);   // 1 block, NB threads
    }'''
    pipe = _two_pass(final)
    ref = _single_kernel_reduction()
    assert set(pipe) == set(ref)                 # intermediate tmp excluded
    assert all(decision.equal(pipe[k], ref[k]) for k in ref), f"{pipe} vs {ref}"


def test_two_pass_dropping_a_partial_not_equiv():
    # finalize only reads tmp[0], dropping block 1's partial -> not equivalent.
    final = r'''extern "C" __global__ void k(const float* tmp, float* out){
        if (threadIdx.x == 0) atomicAdd(&out[0], tmp[0]);
    }'''
    pipe = _two_pass(final)
    ref = _single_kernel_reduction()
    assert not all(decision.equal(pipe[k], ref[k]) for k in ref)


# --- cross-block RAW / WAR hazards (sequential enumeration must not hide them) ---
# These read/write the same global cell from different blocks with no atomics and
# no grid barrier -- order-dependent on hardware, so they must be reported, not
# silently resolved to one interleaving's value.
def test_cross_block_read_after_write_is_a_race():
    # block 1 reads a cell block 0 wrote (plain) -> RAW.
    k = r'''extern "C" __global__ void k(const float* a, float* g, float* y){
        int b = blockIdx.x;
        if (b == 0) g[0] = a[0];
        if (b == 1) y[0] = g[0] + a[1];
    }'''
    cfg = LaunchConfig(1, [_T("a", "in", 4), _T("g", "inout", 1), _T("y", "out", 1)], nctas=2)
    res = check(cuda_to_ptx(k), cuda_to_ptx(k), cfg)
    assert not bool(res), str(res)
    assert "global address" in res.detail


def test_cross_block_write_after_read_is_a_race():
    # block 1 overwrites a cell block 0 read (plain) -> WAR.
    k = r'''extern "C" __global__ void k(const float* a, float* g, float* y){
        int b = blockIdx.x;
        if (b == 0) y[0] = g[0];
        if (b == 1) g[0] = a[0];
    }'''
    cfg = LaunchConfig(1, [_T("a", "in", 4), _T("g", "inout", 1), _T("y", "out", 1)], nctas=2)
    res = check(cuda_to_ptx(k), cuda_to_ptx(k), cfg)
    assert not bool(res), str(res)
    assert "global address" in res.detail
