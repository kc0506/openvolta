import triton, triton.language as tl
@triton.jit
def relu(x_ptr, y_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + offs)
    tl.store(y_ptr + offs, tl.maximum(x, 0.0))
@triton.jit
def relu_bug(x_ptr, y_ptr, N: tl.constexpr):   # leaky-ish bug: keeps negatives scaled
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + offs)
    tl.store(y_ptr + offs, tl.where(x < 0, 0.1*x, x))
