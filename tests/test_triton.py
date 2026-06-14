"""CUDA<->Triton equivalence: both lower to PTX, then we check. Exercises the
warp-collective machinery — warp shuffle (reduction) and tensor cores (matmul).

Skipped entirely when Triton is not installed (uv sync --extra triton)."""
import pytest

from conftest import have_triton
from volta_mini.checker import check, check_auto
from volta_mini.simulator import LaunchConfig, ParamSpec, TensorSpec
from volta_mini.toolchain import cuda_to_ptx

pytestmark = pytest.mark.skipif(not have_triton(), reason="triton not installed")

FP = {"a_ptr": "*fp32", "b_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr"}


def test_vadd_cuda_vs_triton_equivalent(triton_ptx):
    import vadd_triton
    cuda = cuda_to_ptx(r'extern "C" __global__ void vadd(const float*a,const float*b,float*y)'
                       r'{int i=threadIdx.x; y[i]=a[i]+b[i];}')
    tri = triton_ptx(vadd_triton.vadd, FP, {"N": 8})
    assert check_auto(cuda, tri, 8)


def test_vadd_cuda_vs_triton_subtraction_not_equivalent(triton_ptx):
    import vsub_triton
    cuda = cuda_to_ptx(r'extern "C" __global__ void vadd(const float*a,const float*b,float*y)'
                       r'{int i=threadIdx.x; y[i]=a[i]+b[i];}')
    tri = triton_ptx(vsub_triton.vsub, FP, {"N": 8})
    assert not check_auto(cuda, tri, 8)


def test_reduction_cuda_vs_triton_warp_shuffle(triton_ptx):
    import reduce_triton
    cuda = cuda_to_ptx(r'''extern "C" __global__ void k(const float* x, float* y){
        int t=threadIdx.x; if(t==0){float s=0.f; for(int i=0;i<32;i++) s+=x[i]; y[0]=s;}}''')
    tri = triton_ptx(reduce_triton.reduce_sum,
                     {"x_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr"}, {"N": 32})
    assert check_auto(cuda, tri, 32)


_MM_SIG = {"a_ptr": "*fp16", "b_ptr": "*fp16", "c_ptr": "*fp32",
           "M": "constexpr", "N": "constexpr", "K": "constexpr"}
_MM_CONST = {"M": 16, "N": 16, "K": 16}
_MM_CFG = lambda: LaunchConfig(32, [
    ParamSpec("tensor", TensorSpec("A", "in", 256, elt_bytes=2)),
    ParamSpec("tensor", TensorSpec("B", "in", 256, elt_bytes=2)),
    ParamSpec("tensor", TensorSpec("C", "out", 256, elt_bytes=4))])
_MM_CUDA = r'''
#include <cuda_fp16.h>
extern "C" __global__ void mm(const __half* A, const __half* B, float* C) {
    int t = threadIdx.x;
    for (int idx = t; idx < 256; idx += 32) {
        int i = idx / 16, j = idx % 16; float acc = 0.f;
        for (int k = 0; k < 16; k++) acc += __half2float(A[i*16+k]) * __half2float(B[BIDX]);
        C[i*16+j] = acc;
    }
}'''


def test_matmul_cuda_vs_triton_tensor_core(triton_ptx):
    import matmul_triton
    tri = triton_ptx(matmul_triton.mm, _MM_SIG, _MM_CONST)
    cuda = cuda_to_ptx(_MM_CUDA.replace("BIDX", "k*16+j"))
    assert check(cuda, tri, _MM_CFG())


def test_matmul_transposed_b_not_equivalent(triton_ptx):
    import matmul_triton
    tri = triton_ptx(matmul_triton.mm, _MM_SIG, _MM_CONST)
    cuda_bug = cuda_to_ptx(_MM_CUDA.replace("BIDX", "j*16+k"))  # B transposed
    assert not check(cuda_bug, tri, _MM_CFG())
