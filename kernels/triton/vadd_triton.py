"""Triton vector-add, single-CTA, BLOCK == N lanes (one lane per thread)."""
import triton
import triton.language as tl


@triton.jit
def vadd(a_ptr, b_ptr, y_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    a = tl.load(a_ptr + offs)
    b = tl.load(b_ptr + offs)
    tl.store(y_ptr + offs, a + b)
