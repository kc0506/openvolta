"""Decision procedure for symbolic equality over the reals.

VOLTA builds f - g and checks whether it canonicalizes to zero.  We mirror that
with SymPy: try cheap canonicalizations first (expand of polynomials, then
exp/log combination for softmax-style identities), and only fall back to the
heavier `simplify` if needed.  Floating point is modeled as the reals, matching
the paper's `-ffast-math`-style convention.
"""
from __future__ import annotations

import sympy as sp


def is_zero(expr: sp.Expr) -> bool:
    expr = sp.sympify(expr)
    if expr == 0:
        return True
    # polynomial / rational canonicalization
    e = sp.expand(expr)
    if e == 0:
        return True
    e = sp.cancel(e)
    if e == 0:
        return True
    # exp/log identities (softmax: e^a / e^b == e^(a-b), etc.). Max/Min are kept
    # opaque here so softmax/attention prove fast.
    e = sp.powsimp(sp.expand_power_exp(sp.logcombine(e, force=True)), force=True)
    e = sp.expand(e)
    if e == 0:
        return True
    # data-dependent selects (relu/clamp via selp): the difference becomes a
    # Piecewise once Max/Min are rewritten. Decide it per branch.
    if expr.has(sp.Piecewise, sp.Max, sp.Min):
        if _piecewise_is_zero(expr):
            return True
    # last resort
    return sp.simplify(expr) == 0


def _piecewise_is_zero(expr: sp.Expr) -> bool:
    """Is `expr` identically zero, where it is a Piecewise (after rewriting any
    Max/Min)? Check each branch is zero on the region where it is active. Sound
    for the single-variable case (e.g. pointwise relu); returns False (i.e.
    'not proven') for genuinely multivariate selects we cannot decide here."""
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


def equal(f: sp.Expr, g: sp.Expr) -> bool:
    f, g = sp.sympify(f), sp.sympify(g)
    # Structural equality first: identical expressions are equal even when they
    # contain a NaN/oo (where f - g would be NaN, not 0) — e.g. a kernel checked
    # against itself, or two kernels that lower a transcendental identically.
    if f == g:
        return True
    return is_zero(f - g)


def counterexample(f: sp.Expr, g: sp.Expr, *, tries: int = 60):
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
            point = {s: sp.Float(rng.uniform(-scale, scale)) for s in syms}
        try:
            fv = float(f.subs(point).evalf())
            gv = float(g.subs(point).evalf())
        except (TypeError, ValueError):
            continue
        if abs(fv - gv) > 1e-7 * (1.0 + abs(fv) + abs(gv)):
            return {str(s): float(v) for s, v in point.items()}, fv, gv
    return None
