# volta-mini

A minimal, end-to-end **equivalence checker for ML GPU kernels**, reimplementing
the core of VOLTA (*Equivalence Checking of ML GPU Kernels*, Dubey et al.,
arXiv:2511.12638) at small scale.

Given two GPU kernels — a reference and an optimized counterpart — it proves
they compute the **same output for all inputs**, or produces a counterexample /
diagnostic (data race, deadlock, unsupported instruction). It works at the
**PTX** level, so front ends are interchangeable: you can compare a **CUDA**
kernel against a **Triton** kernel, since both lower to PTX.

```
   CUDA  --nvcc-->  PTX  \
                          >--  parse --> symbolic sim --> decision (f - g == 0?)
   Triton -triton-> PTX  /
```

## Why this is tractable (the key insight)

VOLTA assumes inputs are *structured-CTAs*: array sizes, loop bounds, branch
targets and memory addresses are all statically known. Under that assumption,
once a thread runs with a **concrete thread id**, *all control flow and all
addresses become concrete* — only the values stored in tensors are symbolic.

So this is **not** a path-exploring symbolic executor. It is an ordinary
interpreter whose registers hold:

- plain Python `int`s for addresses, offsets, indices, loop counters, predicates;
- SymPy expressions for floating-point tensor data.

That collapse is what makes a from-scratch implementation feasible.

## What it does

1. **Lower** each kernel to PTX (`nvcc` for CUDA, `triton.compile` for Triton).
2. **Parse** PTX into a flat instruction list (`ptx_parser.py`).
3. **Symbolically execute** one CTA, round-robin over N threads, parking threads
   at `bar.sync` and releasing them once all have arrived — the paper's
   SCHD / SYNC rules (`simulator.py`). Shared-memory accesses are tracked per
   epoch to detect **data races** (the paper's true-positives property).
4. **Compare** the symbolic expression for every output element with a decision
   procedure that canonicalizes `f - g` to zero over the reals
   (`decision.py`). Floating point is modeled as the reals, matching VOLTA's
   `-ffast-math`-style convention.

## Layout

```
src/volta_mini/
  ptx_parser.py   PTX text -> Kernel(params, instrs, labels, shared)
  simulator.py    single-CTA symbolic interpreter + scheduler + race detector
  decision.py     real-arithmetic equality via SymPy canonicalization
  toolchain.py    CUDA->PTX (nvcc), Triton->PTX
  checker.py      top-level: run both, compare, report
kernels/          example CUDA (.cu) and Triton (.py) kernels
tests/            per-operation tests
run_demos.py      runs the full CUDA<->CUDA demo suite with a summary table
```

## Setup & running (uv)

The project is managed with [uv](https://docs.astral.sh/uv/). One Python 3.12
environment serves both the core checker and the Triton front end (3.12 satisfies
both SymPy and Triton's `<3.14` constraint).

```bash
uv sync                       # core: sympy + the volta-mini package (editable)
uv run volta demos            # built-in CUDA<->CUDA suite (vadd, reduction, matmul)
uv run run_one.py             # one case, step by step

# check two of your own CUDA kernels:
uv run volta check ref.cu opt.cu --threads 8 \
    --tensor a:in:8 --tensor b:in:8 --tensor y:out:8

# Triton front end is an opt-in extra:
uv sync --extra triton
uv run python tests/test_cuda_vs_triton.py    # CUDA vadd  vs  Triton vadd
```

### Example output

```
vadd: ref vs subtraction bug         NOT-EQUIV   ref = a_0 + b_0  opt = a_0 - b_0
reduce: tree vs naive sequential     EQUIV       (different structure, equal over reals)
reduce: tree vs missing-barrier      NOT-EQUIV   data race on shared addr ... thread 2 write vs thread 0 read
matmul: naive vs transposed-B bug    NOT-EQUIV   ref = A0*B0+A1*B4+...  opt = A0*B0+A1*B1+...
```

## Mapping to the paper

| Paper                                   | Here |
|-----------------------------------------|------|
| Black-box over PTX (§5)                 | `toolchain.py` + `ptx_parser.py` |
| Structured-CTA, concrete per-thread (§3.2) | concrete control/addresses in `simulator.py` |
| Round-robin SCHD/SYNC (§2, §4.1)        | scheduler + barrier parking in `Simulator.run` |
| Data-race detection / true positives (Thm 1,2) | `SharedMemory` epoch tracking |
| Symbolic state over reals (§4.2)        | SymPy registers / `GlobalMemory` |
| Decide `f = g` over reals (§4.4)        | `decision.py` |

## Auto-derived launch config

You only have to supply `nthreads` (and, if non-elementwise, tensor sizes). A
static taint analysis (`infer.py`) tracks which registers hold addresses derived
from each pointer param and classifies every param as **in / out / inout** by
whether those addresses are loaded or stored. `check_auto(ref, opt, nthreads)`
and `volta check ... --threads N` use it; pass `--tensor`/`sizes=` to override.

## Softmax / exp

`exp()` is reconstructed from `ex2.approx.f32` (mapped to `2**arg`), so the core
**softmax numerical-stability identity** — naive vs max-shifted, the transform at
the heart of FlashAttention — is proven equivalent over the reals. Use CUDA's
fast intrinsic `__expf` (or `-use_fast_math`): plain `expf` at `-O0` expands to a
bit-level range-reduction that the real-number abstraction cannot model.

## Scope and honest limitations (this is a *minimal* reimplementation)

**In scope:** vector add, reductions, small matmul, **softmax (exp)**; CUDA↔CUDA
and CUDA↔Triton; shared memory, `bar.sync`, data-race detection; auto-derived
launch config; a curated but real PTX instruction subset; graceful exceptions on
unsupported input.

**Out of scope (vs. full VOLTA):**

- Tensor cores (`mma.sync`), warp-level sync (`syncwarp`) semantics, and the full
  online-softmax / FlashAttention-2 kernels (we prove the max-shift identity, not
  the running-max streaming form yet).
- `expf` via its `-O0` bit-level expansion (use `__expf`); other transcendentals
  beyond `ex2`/`lg2`/`sqrt`.
- The C++/SymEngine decision procedure and the scale of the paper's benchmarks
  (hundreds of thousands of barriers); we use SymPy and small tiles.
- The Agda confluence/soundness proofs — those are VOLTA's formal guarantee,
  not required for a working tool.
- Multi-CTA / grid-level reasoning (the paper also fixes one CTA).
