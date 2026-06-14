"""Shared pytest fixtures: make the example Triton kernels importable and
provide a Triton->PTX compile helper that is skipped when Triton is absent."""
import os
import sys

import pytest

ROOT = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(ROOT, "..", "kernels", "triton"))


def have_triton() -> bool:
    try:
        import triton  # noqa: F401
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def triton_ptx():
    """Compile a @triton.jit kernel to PTX text (single warp by default)."""
    import triton
    from triton.backends.compiler import GPUTarget

    def _compile(fn, signature, constexprs, num_warps=1):
        src = triton.compiler.ASTSource(fn=fn, signature=signature,
                                        constexprs=constexprs)
        return triton.compile(src, target=GPUTarget("cuda", 89, 32),
                              options={"num_warps": num_warps}).asm["ptx"]

    return _compile
