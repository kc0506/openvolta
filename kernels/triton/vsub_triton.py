"""Buggy Triton 'vadd' that actually subtracts -- must NOT match CUDA add."""
import triton
import triton.language as tl

@triton.jit
def vsub(a_ptr, b_ptr, y_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    a = tl.load(a_ptr + offs)
    b = tl.load(b_ptr + offs)
    tl.store(y_ptr + offs, a - b)
