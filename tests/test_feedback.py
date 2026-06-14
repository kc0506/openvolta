"""Agent-facing diagnostics: concrete counterexample inputs when two kernels
differ, and located data-race reports. These extend VOLTA's yes/no verdict with
the *why* a kernel-generating agent needs."""
import sympy as sp

from volta_mini import decision
from volta_mini.checker import check
from volta_mini.examples import (_ADD_REF, _ADD_BUG, _vadd_cfg,
                                 _MM_NAIVE, _MM_BUG, _mm_cfg,
                                 _SM_NAIVE, _SM_BUG, _sm_cfg,
                                 _RED_TREE, _RED_RACY, _red_cfg)
from volta_mini.toolchain import cuda_to_ptx


def test_counterexample_separates_unequal_exprs():
    a0, b0 = sp.symbols("a_0 b_0", real=True)
    cx = decision.counterexample(a0 + b0, a0 - b0)
    assert cx is not None
    point, fv, gv = cx
    assert abs(fv - gv) > 1e-9                 # genuinely different outputs
    # the witness is a full assignment that makes both sides evaluable
    assert {"a_0", "b_0"} <= set(point)


def test_counterexample_none_for_equal_exprs():
    a0, b0 = sp.symbols("a_0 b_0", real=True)
    assert decision.counterexample(a0 + b0, b0 + a0) is None


def test_vadd_bug_reports_witness_input():
    res = check(cuda_to_ptx(_ADD_REF), cuda_to_ptx(_ADD_BUG), _vadd_cfg())
    assert not res
    assert "counterexample input" in res.detail
    assert "reference y[0]" in res.detail and "candidate y[0]" in res.detail


def test_matmul_bug_reports_witness_input():
    res = check(cuda_to_ptx(_MM_NAIVE), cuda_to_ptx(_MM_BUG), _mm_cfg())
    assert not res
    assert "counterexample input" in res.detail


def test_softmax_bug_reports_witness_input():
    res = check(cuda_to_ptx(_SM_NAIVE), cuda_to_ptx(_SM_BUG), _sm_cfg())
    assert not res
    assert "counterexample input" in res.detail


def test_data_race_reports_source_lines_and_fix():
    res = check(cuda_to_ptx(_RED_TREE), cuda_to_ptx(_RED_RACY), _red_cfg())
    assert not res
    assert "data race" in res.detail.lower() or "data race" in res.reason.lower()
    msg = res.detail + res.reason
    # -lineinfo lets us point at the CUDA source line (k.cu:<n>), not the PTX offset.
    assert "k.cu:" in msg and "barrier" in msg
