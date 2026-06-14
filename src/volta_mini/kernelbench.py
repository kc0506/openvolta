"""KernelBench adapter: lower a PyTorch reference (an nn.Module) to PTX by
intercepting the Triton kernels that torch.compile/inductor generates, then
check it against a candidate kernel with the volta-mini equivalence checker.

We verify a single CTA (blockIdx = 0), exactly as VOLTA does — for elementwise /
per-tile-independent ops this is sound for the whole grid.

Requires torch (uv pip install torch). Triton is pulled in transitively.
"""
from __future__ import annotations

import importlib.util
import os

# Must be set before torch/inductor initialize: compile Triton kernels in-process
# (so our monkeypatch can see them) and never serve them from a cache.
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
os.environ.setdefault("TORCHINDUCTOR_FORCE_DISABLE_CACHES", "1")
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "0")

from .checker import check, check_auto, check_pair
from .infer import auto_config
from .ptx_parser import parse_ptx
from .simulator import LaunchConfig, ParamSpec, TensorSpec


# --- capture PTX from torch.compile / inductor ------------------------------
def capture_inductor_ptx(model, inputs, max_autotune: bool = False):
    """Run `model` under torch.compile on GPU and return [(name, ptx)] for every
    Triton kernel inductor generates (by monkeypatching triton.compile).

    `max_autotune=True` forces inductor to emit a Triton GEMM template instead of
    calling cuBLAS — needed to get PTX for matmul references."""
    import torch
    import triton

    captured: list[tuple[str, str, object]] = []
    launch_args: dict[str, tuple] = {}
    orig = triton.compile

    def capturing(*args, **kwargs):
        res = orig(*args, **kwargs)
        try:
            ptx = res.asm.get("ptx")
            name = getattr(getattr(res, "metadata", None), "name", "kernel")
            if ptx:
                captured.append((name, ptx, None))
        except Exception:
            pass
        return res

    # The real launch path is inductor's CachingAutotuner.run — it invokes the
    # kernel with concrete positional args (pointers + scalar numel/dims), which
    # we record by kernel name. (Wrapping CompiledKernel.run misses it: inductor
    # uses a static launcher.)
    autotuner_patch = None
    try:
        from torch._inductor.runtime import triton_heuristics as _TH
        _orig_at_run = _TH.CachingAutotuner.run

        def _at_run(self, *a, **k):
            try:
                nm = (self.inductor_meta or {}).get("kernel_name")
                if nm and nm not in launch_args:
                    launch_args[nm] = a
            except Exception:
                pass
            return _orig_at_run(self, *a, **k)

        _TH.CachingAutotuner.run = _at_run
        autotuner_patch = (_TH.CachingAutotuner, "run", _orig_at_run)
    except Exception:
        pass

    # Patch every place inductor might reach triton.compile from.
    patched = []
    triton.compile = capturing
    patched.append((triton, "compile", orig))
    for modname in ("triton.compiler", "triton.compiler.compiler",
                    "torch._inductor.runtime.triton_heuristics"):
        try:
            m = importlib.import_module(modname)
            if hasattr(m, "compile") and getattr(m, "compile") is orig:
                m.compile = capturing
                patched.append((m, "compile", orig))
            if hasattr(m, "triton_compile") and getattr(m, "triton_compile") is orig:
                m.triton_compile = capturing
                patched.append((m, "triton_compile", orig))
        except Exception:
            pass
    try:
        torch._inductor.config.compile_threads = 1
        torch._inductor.config.force_disable_caches = True
        if max_autotune:
            # force a Triton GEMM template (otherwise matmul calls cuBLAS and
            # emits no Triton kernel for us to capture).
            torch._inductor.config.max_autotune = True
            torch._inductor.config.max_autotune_gemm = True
            torch._inductor.config.max_autotune_gemm_backends = "TRITON"
        cmodel = torch.compile(model.cuda())
        gpu_inputs = [x.cuda() if hasattr(x, "cuda") else x for x in inputs]
        try:
            with torch.no_grad():
                cmodel(*gpu_inputs)
            torch.cuda.synchronize()
        except Exception:
            # PTX is produced at compile time (our hook fires then); a later
            # failure building/running inductor's launch stub is irrelevant if
            # we already captured the kernel(s).
            if not captured:
                raise
    finally:
        for m, attr, val in patched:
            setattr(m, attr, val)
        if autotuner_patch:
            setattr(autotuner_patch[0], autotuner_patch[1], autotuner_patch[2])
    return [(n, p, launch_args.get(n)) for (n, p, _) in captured]


# --- load a KernelBench problem --------------------------------------------
def load_problem(path: str, max_dim: int | None = None):
    """Load a KernelBench problem .py and return (Model instance, inputs list).

    KernelBench shapes are huge (e.g. 4096x393216), which is intractable to
    simulate symbolically. `max_dim` caps every input dimension so inductor
    generates a small, structurally-identical kernel we can actually check —
    the equivalence proof is for that shape (as VOLTA also fixes a small N).

    The cap is applied at TENSOR-CREATION time (we patch torch.rand/randn/... while
    get_inputs() runs), so a 6.4 GB tensor is never materialized just to be
    sliced away. `get_init_inputs()` (model construction) runs UNPATCHED so
    weight shapes stay self-consistent; a residual slice catches anything the
    patch missed."""
    spec = importlib.util.spec_from_file_location("kb_problem", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    init_args = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
    model = mod.Model(*init_args)
    if max_dim is None:
        return model, mod.get_inputs()
    with _cap_new_tensor_dims(max_dim):
        inputs = mod.get_inputs()
    inputs = [_shrink(t, max_dim) for t in inputs]
    return model, inputs


def _shrink(t, max_dim: int):
    if not hasattr(t, "shape"):
        return t
    if all(s <= max_dim for s in t.shape):
        return t
    sl = tuple(slice(0, min(s, max_dim)) for s in t.shape)
    return t[sl].contiguous()


import contextlib


@contextlib.contextmanager
def _cap_new_tensor_dims(max_dim: int):
    """Patch torch tensor-creation factories so every dimension is capped at
    `max_dim` for the duration — the huge input is never allocated."""
    import torch

    def cap(size):
        return tuple(min(int(s), max_dim) for s in size)

    factories = ("rand", "randn", "empty", "zeros", "ones")
    orig = {n: getattr(torch, n) for n in factories}
    orig_randint = torch.randint
    orig_full = torch.full

    def wrap(fn):
        def inner(*args, **kw):
            if args and not isinstance(args[0], (int,)):   # single tuple/Size arg
                return fn(cap(args[0]), *args[1:], **kw)
            if args and all(isinstance(a, int) for a in args):  # *size ints
                return fn(*cap(args), **kw)
            return fn(*args, **kw)
        return inner

    try:
        for n in factories:
            setattr(torch, n, wrap(orig[n]))
        torch.randint = lambda *a, **k: orig_randint(
            *a[:-1], cap(a[-1]), **k) if a and not isinstance(a[-1], int) else orig_randint(*a, **k)
        torch.full = lambda size, *a, **k: orig_full(cap(size), *a, **k)
        yield
    finally:
        for n, fn in orig.items():
            setattr(torch, n, fn)
        torch.randint = orig_randint
        torch.full = orig_full


def build_config(ptx: str, *, nthreads: int | None = None, size: int = 1 << 18,
                 scalar_default: int = 16, scalars: dict | None = None,
                 launch_args=None, nctas: int = 1) -> LaunchConfig:
    """Config for a captured kernel over an `nctas`-block grid (default one CTA).
    Pointer params and their roles are inferred; sizes default generously to
    cover the tiles touched.

    Scalar params (numel bounds, dims, strides) take their REAL value when we
    captured the kernel's launch via inductor's CachingAutotuner.run — the
    positional `launch_args` align 1:1 with the kernel signature (and thus with
    `ker.params`), so every int-valued positional arg is the exact scalar the
    kernel ran with. This is what makes pooling/conv addressing land in range
    (their masks/strides depend on the concrete numel). Without launch args a
    scalar defaults to `scalar_default` (or an explicit `scalars` override)."""
    ker = parse_ptx(ptx)
    nt = nthreads or ker.req_ntid or 32
    scalars = dict(scalars or {})
    from .infer import infer_roles
    roles = infer_roles(ker)
    # Fold captured launch args into the scalar map: position i of launch_args
    # corresponds to ker.params[i]; record every int-valued one (skip tensors /
    # pointers, which carry no symbolic scalar). Explicit `scalars` win.
    if launch_args:
        for p, a in zip(ker.params, launch_args):
            if p.name in scalars or p.name in roles:
                continue
            if isinstance(a, bool):
                continue
            if isinstance(a, int):
                scalars[p.name] = a
    # A param is a pointer if it is declared ".ptr" in PTX (authoritative) OR if
    # taint saw its address loaded/stored. Taint additionally classifies in/out;
    # a ".ptr" param taint never touched (e.g. an indices output of
    # max_pool2d_with_indices, or a reshaped view buffer) defaults to "in" — a
    # safe read-only assumption that still gives it a valid base address instead
    # of being mistaken for a small scalar (which corrupts addressing -> OOB).
    params: list[ParamSpec] = []
    for i, p in enumerate(ker.params):
        role = roles.get(p.name)
        if role is None and p.is_ptr:
            role = "in"
        if role is not None:
            params.append(ParamSpec("tensor", tensor=TensorSpec(f"arg{i}", role, size)))
        else:
            params.append(ParamSpec("scalar", value=scalars.get(p.name, scalar_default)))
    return LaunchConfig(nthreads=nt, params=params, nctas=nctas)


def tautology(ptx: str, **kw) -> "object":
    """Check a kernel against itself — exercises parse + simulate end to end."""
    return check(ptx, ptx, build_config(ptx, **kw))


def check_against(ref_ptx: str, cand_ptx: str, *, size: int = 1 << 18,
                  ref_scalars=None, cand_scalars=None) -> "object":
    """Check a captured reference kernel against a candidate kernel; each runs
    under its own one-CTA config and they are compared on common output elements."""
    ref_cfg = build_config(ref_ptx, size=size, scalars=ref_scalars)
    cand_cfg = build_config(cand_ptx, size=size, scalars=cand_scalars)
    return check_pair(ref_ptx, cand_ptx, ref_cfg, cand_cfg)


def reference_ptx(path: str, pick: int = 0) -> str:
    """Return the PTX of the `pick`-th Triton kernel of a KernelBench reference."""
    model, inputs = load_problem(path)
    kernels = capture_inductor_ptx(model, inputs)
    if not kernels:
        raise RuntimeError(
            "no Triton kernel captured — inductor may have used a library call "
            "(e.g. cuBLAS for matmul). Try torch._inductor max-autotune, or "
            "supply the reference as a Triton kernel directly.")
    return kernels[pick][1]


def cached_reference_ptx(path: str, *, max_dim: int, max_autotune: bool = False,
                         pick="largest", cache_dir: str = ".volta_cache") -> str:
    """Reference PTX for a problem, captured ONCE and persisted to disk.

    The reference (a fixed PyTorch module) never changes across an agent's edit
    loop, so torch.compile should run only the first time. On a cache hit this
    function does NOT import torch at all — the hot verify loop is torch-free
    (read cached PTX + compile candidate + check)."""
    import hashlib
    key = hashlib.md5(
        f"{os.path.abspath(path)}|{max_dim}|{max_autotune}|{pick}".encode()
    ).hexdigest()[:12]
    fname = os.path.join(cache_dir, f"{os.path.basename(path)}.{key}.ptx")
    if os.path.exists(fname):
        with open(fname) as f:
            return f.read()
    model, inputs = load_problem(path, max_dim=max_dim)
    kernels = capture_inductor_ptx(model, inputs, max_autotune=max_autotune)
    if not kernels:
        raise RuntimeError("no Triton kernel captured (cuBLAS path?); try max_autotune=True")
    if pick == "largest":
        ptx = max(kernels, key=lambda kp: len(kp[1].splitlines()))[1]
    elif isinstance(pick, str):
        ptx = next((p for n, p in kernels if pick in n), kernels[0][1])
    else:
        ptx = kernels[pick][1]
    os.makedirs(cache_dir, exist_ok=True)
    with open(fname, "w") as f:
        f.write(ptx)
    return ptx
