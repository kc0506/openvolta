"""End-to-end KernelBench checks: lower a real PyTorch reference (nn.Module) to
PTX via torch.compile/inductor, then verify a single CTA against candidates.

Slow (each capture runs torch.compile) and requires torch — skipped otherwise.
Run explicitly:  uv run pytest tests/test_kernelbench.py -v
"""
import os

import pytest

torch = pytest.importorskip("torch")

from volta_mini.checker import check
from volta_mini.kernelbench import (capture_inductor_ptx, check_against,
                                    load_problem, tautology)
from volta_mini.simulator import LaunchConfig, ParamSpec, TensorSpec
from volta_mini.toolchain import cuda_to_ptx

L1 = os.path.join(os.path.dirname(__file__), "..", "..",
                  "KernelBench", "KernelBench", "level1")
pytestmark = pytest.mark.skipif(
    not os.path.isdir(L1), reason="KernelBench not found at ../../KernelBench")


@pytest.fixture(scope="session")
def relu_ref():
    model, inputs = load_problem(os.path.join(L1, "19_ReLU.py"), max_dim=64)
    return capture_inductor_ptx(model, inputs)[0][1]


@pytest.fixture(scope="session")
def matmul_ref():
    model, inputs = load_problem(os.path.join(L1, "1_Square_matrix_multiplication_.py"),
                                 max_dim=16)
    ks = capture_inductor_ptx(model, inputs, max_autotune=True)
    return ([p for n, p, _ in ks if "tem_fused" in n] or [ks[0][1]])[0]


def _triton_relu(N):
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget

    @triton.jit
    def relu(x_ptr, y_ptr, N: tl.constexpr):
        offs = tl.arange(0, N)
        tl.store(y_ptr + offs, tl.maximum(tl.load(x_ptr + offs), 0.0))

    src = triton.compiler.ASTSource(
        fn=relu, signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr"},
        constexprs={"N": N})
    return triton.compile(src, target=GPUTarget("cuda", 89, 32)).asm["ptx"]


# --- 19_ReLU ---------------------------------------------------------------
def test_relu_tautology(relu_ref):
    assert tautology(relu_ref, size=8192)


def test_relu_vs_handwritten_candidate(relu_ref):
    assert check_against(relu_ref, _triton_relu(256), size=4096)


def test_relu_vs_leaky_bug(relu_ref):
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget

    @triton.jit
    def leaky(x_ptr, y_ptr, N: tl.constexpr):
        offs = tl.arange(0, N)
        x = tl.load(x_ptr + offs)
        tl.store(y_ptr + offs, tl.where(x < 0, 0.1 * x, x))

    src = triton.compiler.ASTSource(
        fn=leaky, signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr"},
        constexprs={"N": 256})
    bug = triton.compile(src, target=GPUTarget("cuda", 89, 32)).asm["ptx"]
    res = check_against(relu_ref, bug, size=4096)
    assert not res and "counterexample input" in res.detail


# --- 1_Square_matmul -------------------------------------------------------
_MM_CFG = lambda: LaunchConfig(32, [ParamSpec("tensor", TensorSpec("A", "in", 256)),
                                    ParamSpec("tensor", TensorSpec("B", "in", 256)),
                                    ParamSpec("tensor", TensorSpec("C", "out", 256))])
_MM_NAIVE = r'''extern "C" __global__ void mm(const float* A,const float* B,float* C){
  int t=threadIdx.x; for(int idx=t; idx<256; idx+=32){ int i=idx/16,j=idx%16; float acc=0.f;
    for(int k=0;k<16;k++) acc+=A[i*16+k]*B[BIDX]; C[i*16+j]=acc; } }'''


def test_matmul_tautology(matmul_ref):
    assert check(matmul_ref, matmul_ref, _MM_CFG())


def test_matmul_vs_cuda_naive(matmul_ref):
    assert check_against(matmul_ref, cuda_to_ptx(_MM_NAIVE.replace("BIDX", "k*16+j")), size=256)


def test_matmul_vs_transposed_bug(matmul_ref):
    res = check_against(matmul_ref, cuda_to_ptx(_MM_NAIVE.replace("BIDX", "j*16+k")), size=256)
    assert not res and "counterexample input" in res.detail
