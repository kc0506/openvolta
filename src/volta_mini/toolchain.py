"""Front-end lowering: CUDA and Triton -> PTX.

VOLTA is a black-box checker over PTX; the front end's only job is to produce
that PTX.  CUDA goes through nvcc.  Triton kernels are compiled in-process and
their generated PTX is pulled from the compiled artifact.
"""
from __future__ import annotations

import os
import subprocess
import tempfile


def cuda_to_ptx(src: str, arch: str = "sm_89", opt: str = "-O0") -> str:
    """Compile a CUDA source string to PTX text via nvcc."""
    with tempfile.TemporaryDirectory() as d:
        cu = os.path.join(d, "k.cu")
        out = os.path.join(d, "k.ptx")
        with open(cu, "w") as f:
            f.write(src)
        # -lineinfo embeds .loc/.file debug directives so the checker can map a
        # PTX instruction back to its CUDA source line (e.g. in race reports).
        cmd = ["nvcc", "-ptx", "-lineinfo", f"-arch={arch}", opt, cu, "-o", out]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"nvcc failed:\n{proc.stderr}")
        with open(out) as f:
            return f.read()


def cuda_file_to_ptx(path: str, arch: str = "sm_89", opt: str = "-O0") -> str:
    with open(path) as f:
        return cuda_to_ptx(f.read(), arch=arch, opt=opt)


def triton_to_ptx(fn, signature, constants=None, num_warps=1, arch=89) -> str:
    """Compile a @triton.jit kernel to PTX and return the PTX text.

    `fn` is the jitted function, `signature` a dict/str understood by
    triton.compile.  Lazily imports triton so the core tool has no hard dep.
    """
    import triton  # noqa: F401

    src = triton.compiler.ASTSource(
        fn=fn, signature=signature, constexprs=constants or {})
    compiled = triton.compile(src)
    return compiled.asm["ptx"]
