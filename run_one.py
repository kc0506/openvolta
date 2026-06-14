#!/usr/bin/env python3
"""Walk through ONE equivalence-check case, step by step.

Run:  uv run run_one.py
"""
from volta_mini.toolchain import cuda_to_ptx
from volta_mini.simulator import LaunchConfig, ParamSpec, TensorSpec
from volta_mini.checker import check

# --- the two kernels we want to compare ------------------------------------
# reference: y[i] = a[i] + b[i]
REF = r'''
extern "C" __global__ void k(const float* a, const float* b, float* y) {
    int i = threadIdx.x;
    y[i] = a[i] + b[i];
}
'''
# optimized: same thing, but computed in a different (still equal) order
OPT = r'''
extern "C" __global__ void k(const float* a, const float* b, float* y) {
    int i = threadIdx.x;
    float t = b[i];
    y[i] = t + a[i];
}
'''

N = 8

# --- STEP 1: lower both kernels to PTX --------------------------------------
ref_ptx = cuda_to_ptx(REF)
opt_ptx = cuda_to_ptx(OPT)
print("STEP 1  lowered both kernels to PTX "
      f"({len(ref_ptx.splitlines())} / {len(opt_ptx.splitlines())} lines)\n")

# --- STEP 2: describe the launch -------------------------------------------
# One CTA of N threads. The 3 kernel params, in order, are: input a, input b,
# output y -- each a length-N f32 tensor.
cfg = LaunchConfig(nthreads=N, params=[
    ParamSpec("tensor", TensorSpec("a", "in",  N)),
    ParamSpec("tensor", TensorSpec("b", "in",  N)),
    ParamSpec("tensor", TensorSpec("y", "out", N)),
])
print(f"STEP 2  launch config: {N} threads, params a(in) b(in) y(out)\n")

# --- STEP 3 + 4: check (parse + simulate both, then compare) ----------------
result = check(ref_ptx, opt_ptx, cfg)
print("STEP 3+4  checked.\n")

# --- read the result --------------------------------------------------------
print("RESULT:", result)
print("\nequivalent? ->", bool(result))
