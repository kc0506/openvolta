"""Triton warp-shuffle reduction: y[0] = sum(x[0:N])."""
import triton
import triton.language as tl

@triton.jit
def reduce_sum(x_ptr, y_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + offs)
    s = tl.sum(x, axis=0)
    tl.store(y_ptr, s)
