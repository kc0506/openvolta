"""Decision procedure for symbolic equality over the reals.

VOLTA builds f - g and checks whether it canonicalizes to zero. We mirror that
with a fast SymEngine path and a SymPy fallback:

- SymEngine `expand` is a COMPLETE and fast decision for polynomials, which is
  what conv / matmul / reduction kernels produce (and what SymPy's O(n^2)
  construction choked on). This is the common case and stays in SymEngine.
- Only transcendental / select forms (softmax exp-log identities, relu/clamp
  Piecewise) need the heavier canonicalizations (cancel, logcombine, simplify,
  Piecewise-as-set) that SymEngine lacks. Those expressions are small, so we
  convert them to SymPy and run the original reasoning there.

Floating point is modeled as the reals, matching the paper's `-ffast-math`-style
convention.
"""
from __future__ import annotations

import symengine as sp
import sympy as _spy

# Substrings whose presence in an expanded expression means `expand` alone is not
# a complete decision, so we fall back to SymPy. Pure polynomials (conv, matmul,
# sum/mean reductions) contain none of these and are decided entirely in
# SymEngine. A miss here only costs completeness (we may fail to prove a true
# equality and instead report a decision limitation), never soundness.
_NEEDS_SYMPY = ("exp", "log", "sqrt", "Piecewise", "min", "max", "abs", "erf")


def _to_sympy(expr):
    return _spy.sympify(expr)


def is_zero(expr) -> bool:
    e = sp.sympify(expr)
    if e == 0:
        return True
    ex = sp.expand(e)                 # complete & fast for polynomials
    if ex == 0:
        return True
    s = str(ex)
    if any(tok in s for tok in _NEEDS_SYMPY):
        return _is_zero_sympy(_to_sympy(e))
    return False


def _is_zero_sympy(expr) -> bool:
    """The heavier SymPy canonicalizations, for transcendental / select forms."""
    expr = _spy.sympify(expr)
    if expr == 0:
        return True
    e = _spy.cancel(_spy.expand(expr))
    if e == 0:
        return True
    # exp/log identities (softmax: e^a / e^b == e^(a-b), etc.). Max/Min are kept
    # opaque here so softmax/attention prove fast.
    e = _spy.powsimp(_spy.expand_power_exp(_spy.logcombine(e, force=True)), force=True)
    e = _spy.expand(e)
    if e == 0:
        return True
    # data-dependent selects (relu/clamp via selp): the difference becomes a
    # Piecewise once Max/Min are rewritten. Decide it per branch.
    if expr.has(_spy.Piecewise, _spy.Max, _spy.Min):
        if _piecewise_is_zero(expr):
            return True
    # last resort
    return _spy.simplify(expr) == 0


def _piecewise_is_zero(expr) -> bool:
    """Is `expr` identically zero, where it is a Piecewise (after rewriting any
    Max/Min)? Check each branch is zero on the region where it is active. Sound
    for the single-variable case (e.g. pointwise relu); returns False (i.e.
    'not proven') for genuinely multivariate selects we cannot decide here.
    Operates on SymPy expressions (SymEngine has no as_set/rewrite)."""
    sp = _spy
    try:
        e = sp.piecewise_fold(expr.rewrite(sp.Piecewise))
    except Exception:
        return False
    if not isinstance(e, sp.Piecewise):
        return sp.expand(e) == 0
    prior = sp.S.true
    for val, cond in e.args:
        active = sp.And(prior, cond)
        prior = sp.And(prior, sp.Not(cond))
        if active == sp.false or sp.expand(val) == 0:
            continue
        syms = active.free_symbols | val.free_symbols
        if len(syms) != 1:
            return False               # cannot decide multivariate region here
        try:
            counter = sp.And(active, sp.Ne(val, 0)).as_set()
        except Exception:
            return False
        if not counter.is_empty:
            return False               # a point where the branch is nonzero
    return True


def equal(f, g) -> bool:
    f, g = sp.sympify(f), sp.sympify(g)
    # Structural equality first: identical expressions are equal even when they
    # contain a NaN/oo (where f - g would be NaN, not 0) — e.g. a kernel checked
    # against itself, or two kernels that lower a transcendental identically.
    if f == g:
        return True
    return is_zero(f - g)


def counterexample(f, g, *, tries: int = 60):
    """Find a concrete input where f != g, returned as (point, fval, gval).

    The free symbols ARE the input tensor elements (named "<tensor>_<index>"),
    so the returned point IS a witness input. We sample because the zero set of
    a non-identically-zero analytic function has measure zero — random points
    almost surely separate f and g. Returns None if no witness is found, which
    (given `equal` already said False) signals a decision-procedure *limitation*
    rather than a genuine bug.
    """
    import itertools
    import random

    f, g = sp.sympify(f), sp.sympify(g)
    # Sample over EVERY symbol in f or g (not just the difference's): symbols
    # that cancel in f-g still need values for f and g to evaluate numerically.
    syms = sorted(f.free_symbols | g.free_symbols, key=str)
    if not syms:
        return None
    rng = random.Random(20240607)
    # a few structured probes first (catch sign-sensitive ops like relu), then
    # random reals over a widening range.
    structured = [
        {s: sp.Integer(v) for s in syms}
        for v in (1, -1, 2)
    ]
    structured.append({s: sp.Integer(2 * i - len(syms)) for i, s in enumerate(syms)})
    for trial in itertools.chain(structured, range(tries)):
        if isinstance(trial, dict):
            point = trial
        else:
            scale = 1.0 + trial % 8
            point = {s: sp.RealDouble(rng.uniform(-scale, scale)) for s in syms}
        try:
            fv = float(f.subs(point))
            gv = float(g.subs(point))
        except (TypeError, ValueError, RuntimeError):
            continue
        if abs(fv - gv) > 1e-7 * (1.0 + abs(fv) + abs(gv)):
            return {str(s): float(v) for s, v in point.items()}, fv, gv
    return None
