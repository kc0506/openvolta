"""Hand-written Triton reference kernels for KernelBench ops that inductor
lowers to a library call (cuDNN/cuBLAS), leaving no Triton kernel to capture.

Each reference is a direct, single-CTA-friendly implementation whose correctness
is auditable by eye and validated numerically against the PyTorch op (see
tests/test_reference_kernels.py). Its PTX becomes the reference the checker
compares a candidate against — a deliberate, documented departure from the
"reference comes entirely from PyTorch via inductor" assumption, taken only when
inductor emits no Triton kernel.

The kernels run as a single CTA whose threads (a flat tl.arange over the whole
output) each compute one output element by looping over the reduction window.
That keeps the captured PTX small and structured, exactly what the checker wants.
"""
from __future__ import annotations

import functools


def _import_triton():
    import triton
    import triton.language as tl
    return triton, tl


@functools.lru_cache(maxsize=None)
def _conv2d_jit():
    """The module-level conv2d JIT kernel (built lazily so triton is optional)."""
    triton, tl = _import_triton()

    @triton.jit
    def _conv2d(x_ptr, w_ptr, b_ptr, y_ptr,
                N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                OC: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
                SH: tl.constexpr, SW: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
                DH: tl.constexpr, DW: tl.constexpr, CG: tl.constexpr, OCG: tl.constexpr,
                OH: tl.constexpr, OW: tl.constexpr, TOTAL: tl.constexpr,
                BLOCK: tl.constexpr, HAS_B: tl.constexpr):
        n = tl.arange(0, BLOCK)
        inb = n < TOTAL                     # mask the power-of-2 tail
        # Derive every index from a clamped n so the masked tail lanes
        # (n >= TOTAL) still form in-bounds addresses; `inb` governs the output.
        ns = tl.minimum(n, TOTAL - 1)
        ow = ns % OW
        oh = (ns // OW) % OH
        oc = (ns // (OW * OH)) % OC
        nb = ns // (OW * OH * OC)
        g = oc // OCG                       # which group this out-channel is in
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for cc in range(CG):
            c = g * CG + cc                 # absolute input channel
            for kh in range(KH):
                for kw in range(KW):
                    ih = oh * SH - PH + kh * DH
                    iw = ow * SW - PW + kw * DW
                    valid = inb & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
                    # Clamp the spatial index into bounds before forming the
                    # address. Triton lowers a masked load by guarding it with the
                    # coarse tile mask and applying the fine bounds mask only to the
                    # result, so the load itself can address a padding cell; a
                    # genuinely in-range index keeps it safe. `mask=valid` still
                    # selects 0 for padding, so the clamped cell's value is unused.
                    ih_c = tl.maximum(0, tl.minimum(ih, H - 1))
                    iw_c = tl.maximum(0, tl.minimum(iw, W - 1))
                    xidx = ((nb * C + c) * H + ih_c) * W + iw_c
                    xv = tl.load(x_ptr + xidx, mask=valid, other=0.0)
                    widx = ((oc * CG + cc) * KH + kh) * KW + kw
                    wv = tl.load(w_ptr + widx, mask=inb, other=0.0)
                    acc += xv * wv
        if HAS_B:
            acc += tl.load(b_ptr + oc, mask=inb, other=0.0)
        tl.store(y_ptr + n, acc, mask=inb)

    return _conv2d


def conv2d_dims(*, N, C, H, W, OC, KH, KW, SH=1, SW=1, PH=0, PW=0, DH=1, DW=1,
                groups=1, **_):
    """Derived shape constants for a conv2d (output dims + the flat block size)."""
    OH = (H + 2 * PH - DH * (KH - 1) - 1) // SH + 1
    OW = (W + 2 * PW - DW * (KW - 1) - 1) // SW + 1
    TOTAL = N * OC * OH * OW
    BLOCK = 1 << (TOTAL - 1).bit_length()    # next power of 2 (tl.arange needs it)
    return dict(N=N, C=C, H=H, W=W, OC=OC, KH=KH, KW=KW, SH=SH, SW=SW, PH=PH,
                PW=PW, DH=DH, DW=DW, CG=C // groups, OCG=OC // groups,
                OH=OH, OW=OW, TOTAL=TOTAL, BLOCK=BLOCK)


def conv2d_ptx(*, has_bias=False, arch=89, **shape):
    """PTX for a direct NCHW conv2d. Returns (ptx, OH, OW)."""
    triton, _ = _import_triton()
    from triton.backends.compiler import GPUTarget
    consts = conv2d_dims(**shape)
    consts["HAS_B"] = int(bool(has_bias))
    sig = {"x_ptr": "*fp32", "w_ptr": "*fp32", "b_ptr": "*fp32", "y_ptr": "*fp32"}
    sig.update({k: "constexpr" for k in consts})
    src = triton.compiler.ASTSource(fn=_conv2d_jit(), signature=sig, constexprs=consts)
    ptx = triton.compile(src, target=GPUTarget("cuda", arch, 32)).asm["ptx"]
    return ptx, consts["OH"], consts["OW"]


def conv2d_config(*, has_bias=False, **shape):
    """LaunchConfig matching conv2d_ptx: one CTA of BLOCK threads."""
    from .simulator import LaunchConfig, ParamSpec, TensorSpec
    d = conv2d_dims(**shape)
    N, C, H, W, OC, OH, OW = (d["N"], d["C"], d["H"], d["W"], d["OC"], d["OH"], d["OW"])
    # Slack on each input window: Triton may vectorize a load and read one or two
    # elements past the live data; those lanes are masked out of the result but
    # still address memory, so the address window must extend past the real size.
    # Extra space is free (only written/read cells hold values).
    SLACK = 64
    b_param = (ParamSpec("tensor", tensor=TensorSpec("b", "in", OC + SLACK)) if has_bias
               else ParamSpec("scalar", value=None))
    params = [
        ParamSpec("tensor", tensor=TensorSpec("x", "in", N * C * H * W + SLACK)),
        ParamSpec("tensor", tensor=TensorSpec("w", "in", OC * d["CG"] * d["KH"] * d["KW"] + SLACK)),
        b_param,
        ParamSpec("tensor", tensor=TensorSpec("y", "out", N * OC * OH * OW + SLACK)),
    ]
    return LaunchConfig(nthreads=d["BLOCK"], params=params)


def conv2d_launch(x, w, b, *, has_bias=False, **shape):
    """Run the conv2d reference on GPU and return the output tensor (for numeric
    validation against torch.nn.functional.conv2d)."""
    import torch
    d = conv2d_dims(**shape)
    N, OC, OH, OW = d["N"], d["OC"], d["OH"], d["OW"]
    y = torch.empty(N, OC, OH, OW, device=x.device, dtype=torch.float32)
    bb = b if (has_bias and b is not None) else torch.zeros(1, device=x.device)
    consts = dict(d)
    consts["HAS_B"] = int(bool(has_bias))
    _conv2d_jit()[(1,)](x, w, bb, y, **consts, num_warps=1)
    return y
