"""Top-level equivalence checker.

Glue: parse two PTX modules, symbolically run each over the same launch config,
then compare the resulting output-tensor expressions element by element with the
decision procedure.  Reports equivalence, a counterexample element, or a
diagnostic (data race / deadlock / unsupported instruction).
"""
from __future__ import annotations

from dataclasses import dataclass

from . import decision
from .infer import auto_config
from .ptx_parser import parse_ptx
from .simulator import (DataRace, Deadlock, LaunchConfig, SimError, Simulator,
                        UnsupportedInstruction)


@dataclass
class CheckResult:
    equivalent: bool
    reason: str
    detail: str = ""

    def __bool__(self):
        return self.equivalent

    def __str__(self):
        head = "EQUIVALENT" if self.equivalent else "NOT EQUIVALENT"
        return f"[{head}] {self.reason}" + (f"\n  {self.detail}" if self.detail else "")


def _trunc(expr, limit: int = 240) -> str:
    s = str(expr)
    return s if len(s) <= limit else s[:limit] + f" … (+{len(s) - limit} chars)"


def _witness(ref_expr, opt_expr, name, idx) -> str:
    """Build an agent-facing explanation of WHY two outputs differ: a concrete
    input that separates them, or a note that this is a prover limitation."""
    cx = decision.counterexample(ref_expr, opt_expr)
    if cx is None:
        return ("no separating input found by sampling — the checker could not "
                "PROVE equivalence but also found no counterexample, so this is "
                "likely a decision-procedure limitation, not a real bug.")
    point, fv, gv = cx
    # regroup the witness symbols back into input tensors: "<tensor>_<index>"
    tensors: dict[str, list[tuple[int, float]]] = {}
    for sym, val in point.items():
        if "_" in sym:
            t, _, i = sym.rpartition("_")
            if i.isdigit():
                tensors.setdefault(t, []).append((int(i), val))
    parts = []
    for t in sorted(tensors):
        elems = ", ".join(f"[{i}]={v:.3g}" for i, v in sorted(tensors[t]))
        parts.append(f"{t}: {elems}")
    inp = "; ".join(parts) if parts else str(point)
    return (f"counterexample input → {inp}\n  ⇒ reference {name}[{idx}] = {fv:.6g}, "
            f"candidate {name}[{idx}] = {gv:.6g}  (differ)")


def _run(ptx_text: str, cfg: LaunchConfig):
    kernel = parse_ptx(ptx_text)
    sim = Simulator(kernel, cfg)
    return sim.run()


def check(ptx_ref: str, ptx_opt: str, cfg: LaunchConfig) -> CheckResult:
    return check_pair(ptx_ref, ptx_opt, cfg, cfg)


def check_pair(ptx_ref: str, ptx_opt: str, ref_cfg: LaunchConfig,
               opt_cfg: LaunchConfig) -> CheckResult:
    """Like check, but each kernel runs under its own launch config (needed when
    a reference and candidate tile the work with different block shapes)."""
    cfg = ref_cfg
    try:
        ref_out = _run(ptx_ref, ref_cfg)
    except (DataRace, Deadlock, UnsupportedInstruction, SimError) as e:
        return CheckResult(False, f"reference kernel failed: {type(e).__name__}", str(e))
    try:
        opt_out = _run(ptx_opt, opt_cfg)
    except DataRace as e:
        return CheckResult(False, "optimized kernel has a data race", str(e))
    except Deadlock as e:
        return CheckResult(False, "optimized kernel deadlocks", str(e))
    except (UnsupportedInstruction, SimError) as e:
        return CheckResult(False, f"optimized kernel failed: {type(e).__name__}", str(e))

    ref_keys = set(ref_out)
    opt_keys = set(opt_out)
    common = ref_keys & opt_keys
    if not common:
        return CheckResult(
            False, "kernels write no output elements in common (CTA 0 tiles disjoint)",
            f"ref wrote {sorted(ref_keys)[:6]}…; opt wrote {sorted(opt_keys)[:6]}…")

    for key in sorted(common):
        if not decision.equal(ref_out[key], opt_out[key]):
            name, idx = key
            detail = (f"ref = {_trunc(ref_out[key])}\n  opt = {_trunc(opt_out[key])}\n  "
                      + _witness(ref_out[key], opt_out[key], name, idx))
            return CheckResult(False, f"output {name}[{idx}] differs", detail)

    extra = ""
    if ref_keys != opt_keys:
        extra = (f" (compared {len(common)} common elements; "
                 f"ref-only {len(ref_keys - common)}, opt-only {len(opt_keys - common)})")
    return CheckResult(
        True, f"all {len(common)} common output elements proven equal over the reals{extra}")


def check_auto(ptx_ref: str, ptx_opt: str, nthreads: int, **kw) -> CheckResult:
    """Like `check`, but auto-derive the launch config from the reference kernel
    (tensor params and their in/out roles inferred by static analysis). Extra
    keyword args (size, sizes, names, scalars) are forwarded to `auto_config`.
    """
    cfg = auto_config(parse_ptx(ptx_ref), nthreads, **kw)
    return check(ptx_ref, ptx_opt, cfg)
