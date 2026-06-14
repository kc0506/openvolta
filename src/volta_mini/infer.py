"""Auto-derive a LaunchConfig from a kernel via static taint analysis.

We track which registers hold an address derived from each pointer parameter,
then classify a parameter as input / output / inout by whether such addresses
are loaded from (`ld.global`) or stored to (`st.global`).  This removes the most
error-prone part of writing a config by hand -- the per-parameter in/out roles
and which params are tensors at all.

What still must be supplied by the launch (genuinely not in the PTX):
  * `nthreads` -- threads in the CTA;
  * tensor element counts -- default to `nthreads` (safe: an over-approximation,
    since unaccessed indices simply never appear in the output), override as needed;
  * any *scalar* parameter's concrete value (e.g. a runtime `int N`).
"""
from __future__ import annotations

import re

from .ptx_parser import Instr, Kernel
from .simulator import LaunchConfig, ParamSpec, TensorSpec

_MEM_REG_RE = re.compile(r"\[\s*([%\w$]+)")


class InferenceError(Exception):
    pass


def _mem_base_reg(operand: str) -> str | None:
    """Extract the base register/symbol from a memory operand like [%rd8+4]."""
    m = _MEM_REG_RE.match(operand.strip())
    return m.group(1) if m else None


def infer_roles(kernel: Kernel) -> dict[str, str]:
    """Return {param_name: role} for every parameter that is a dereferenced
    pointer.  role is one of 'in', 'out', 'inout'."""
    taint: dict[str, str] = {}          # reg -> param name it points into
    reads: set[str] = set()
    writes: set[str] = set()

    for ins in kernel.instrs:
        op, base, a = ins.opcode, ins.base, ins.operands

        if base == "ld" and ".param" in op and len(a) >= 2:
            inner = a[1].strip()[1:-1].split("+")[0].strip()
            # only pointer-width params can be addresses
            taint[a[0]] = inner
            continue

        if base in ("cvta", "mov") and len(a) >= 2:
            src = a[1].strip()
            if src in taint:
                taint[a[0]] = taint[src]
            continue

        # Address arithmetic: a pointer flows through base+offset, but also
        # through fused forms like `mad.wide.u32 d, off, stride, base`. Propagate
        # taint from whichever source carries the base pointer.
        if base in ("add", "sub", "mad", "mul", "fma", "or", "and") and len(a) >= 3:
            for s in a[1:]:
                if s.strip() in taint:
                    taint[a[0]] = taint[s.strip()]
                    break
            continue

        if base == "ld" and ".shared" not in op and ".param" not in op:
            reg = _mem_base_reg(a[-1])
            if reg in taint:
                reads.add(taint[reg])
            continue

        if base == "st" and ".shared" not in op:
            reg = _mem_base_reg(a[0])
            if reg in taint:
                writes.add(taint[reg])
            continue

    roles: dict[str, str] = {}
    for p in set(reads) | set(writes):
        if p in reads and p in writes:
            roles[p] = "inout"
        elif p in writes:
            roles[p] = "out"
        else:
            roles[p] = "in"
    return roles


def auto_config(kernel: Kernel, nthreads: int, *, size: int | None = None,
                sizes: dict[str, int] | None = None,
                names: dict[str, str] | None = None,
                scalars: dict[str, object] | None = None,
                nctas: int = 1) -> LaunchConfig:
    """Build a LaunchConfig for `kernel`.

    `size` sets a default element count for every tensor (defaults to nthreads).
    `sizes` / `names` override per parameter, keyed by the PTX param name.
    `scalars` supplies concrete values for non-pointer params, keyed by name.
    `nctas` is the grid size (blocks in x) to enumerate.
    """
    roles = infer_roles(kernel)
    default_size = size if size is not None else nthreads
    sizes = sizes or {}
    names = names or {}
    scalars = scalars or {}

    params: list[ParamSpec] = []
    for i, p in enumerate(kernel.params):
        if p.name in roles:
            spec = TensorSpec(
                name=names.get(p.name, f"arg{i}"),
                role=roles[p.name],
                n_elems=sizes.get(p.name, default_size),
            )
            params.append(ParamSpec("tensor", tensor=spec))
        elif p.name in scalars:
            params.append(ParamSpec("scalar", value=scalars[p.name]))
        else:
            # An unused / scratch param (e.g. Triton's trailing global pointer).
            # Bind it as a scalar None; it is never read by a structured kernel.
            params.append(ParamSpec("scalar", value=None))

    return LaunchConfig(nthreads=nthreads, params=params, nctas=nctas)
