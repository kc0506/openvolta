"""Symbolic simulator for a single structured-CTA.

Key insight (from the VOLTA paper's structured-CTA assumption): with a concrete
thread id, *all* control flow and *all* addresses are concrete.  Only the values
living in tensors are symbolic.  So this is not a path-exploring symbolic
executor -- it is an ordinary interpreter whose registers happen to hold SymPy
expressions for floating-point data and plain Python ints for everything else
(addresses, offsets, loop counters, predicates).

We run N threads round-robin.  A thread advances until it blocks on a barrier
(`bar.sync`) or returns; the scheduler then moves on.  Once every live thread is
parked on the same barrier, they are all released -- exactly the paper's SCHD /
SYNC rules.  Shared-memory accesses are recorded per epoch to detect data races.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# SymEngine is the symbolic backend for the simulation hot path: a kernel builds
# huge Add/Mul trees as it runs, and SymPy's construction is O(n^2) (a 8000-term
# sum takes ~130s vs ~10ms in SymEngine). This mirrors the VOLTA paper, which
# moved its decision procedure from SymPy to a C++/SymEngine backend for exactly
# this reason. SymEngine covers almost the whole API we use (Symbol, Add, Mul,
# Min/Max/Abs, Piecewise, relationals, log/sqrt/exp, nan/oo); the few behavioral
# differences from SymPy (truthiness of a zero literal, NaN self-inequality) are
# handled by the helpers below. The decision procedure (decision.py) keeps a
# SymPy fallback for the canonicalizations SymEngine lacks (simplify/cancel).
import symengine as sp

from .ptx_parser import Instr, Kernel


class UnsupportedInstruction(Exception):
    pass


class SimError(Exception):
    pass


class DataRace(SimError):
    def __init__(self, addr, a_kind, a_tid, b_kind, b_tid, a_line=None, b_line=None,
                 space="shared"):
        loc = ""
        if a_line is not None and b_line is not None:
            loc = f" (at {a_line} and {b_line})"
        unit = "block" if space == "global" else "thread"
        fix = ("different blocks must write disjoint addresses or combine via "
               "atomics" if space == "global"
               else "add a __syncthreads()/barrier between these accesses")
        super().__init__(
            f"data race on {space} address {addr}: {unit} {a_tid} {a_kind} vs "
            f"{unit} {b_tid} {b_kind} with no synchronization between them{loc}. "
            f"{fix}")
        self.addr = addr
        self.lines = (a_line, b_line)


class Deadlock(SimError):
    pass


# ---------------------------------------------------------------------------
# Configuration describing how the kernel's parameters map onto tensors.
# ---------------------------------------------------------------------------
@dataclass
class TensorSpec:
    name: str            # symbolic name, e.g. "a"
    role: str            # "in" or "out"
    n_elems: int
    elt_bytes: int = 4   # f32


@dataclass
class ParamSpec:
    """How one PTX entry parameter is interpreted."""
    kind: str                       # "tensor" or "scalar"
    tensor: TensorSpec | None = None
    value: object | None = None     # concrete value for scalar params


@dataclass
class LaunchConfig:
    nthreads: int                       # threads in the CTA (block dim x)
    params: list[ParamSpec]             # one per kernel param, in order
    shared_bytes: int = 1 << 16
    nctas: int = 1                      # blocks in the grid (grid dim x)

    @property
    def total_threads(self) -> int:
        return self.nthreads * self.nctas


# ---------------------------------------------------------------------------
# Global memory: address-partitioned tensors.
# ---------------------------------------------------------------------------
_TENSOR_STRIDE = 1 << 40  # space tensors far apart in the address space


class GlobalMemory:
    def __init__(self, specs: list[TensorSpec]):
        self.regions: list[tuple[int, int, TensorSpec]] = []  # (base, end, spec)
        self.bases: dict[str, int] = {}
        self.store: dict[tuple[str, int], sp.Expr] = {}  # (tensor, idx) -> value
        # Grid-level race tracking within one launch (no ordering between blocks,
        # the launch boundary is the only barrier). `writer` is the block that
        # last non-atomically wrote each cell; `readers` are the blocks that
        # non-atomically read it. A cross-block write-write, write-read (RAW) or
        # read-write (WAR) on the same cell -- without atomics -- is a data race.
        self.writer: dict[tuple[str, int], tuple[int, bool]] = {}  # key -> (ctaid, atomic)
        self.readers: dict[tuple[str, int], dict[int, int | None]] = {}  # key -> {ctaid: line}
        for k, spec in enumerate(specs):
            base = (k + 1) * _TENSOR_STRIDE
            end = base + spec.n_elems * spec.elt_bytes
            self.regions.append((base, end, spec))
            self.bases[spec.name] = base

    def _locate(self, addr: int) -> tuple[TensorSpec, int]:
        for base, end, spec in self.regions:
            if base <= addr < end:
                off = addr - base
                if off % spec.elt_bytes != 0:
                    raise SimError(f"misaligned global access at {addr}")
                return spec, off // spec.elt_bytes
        raise SimError(f"out-of-bounds global access at address {addr}")

    def launch_barrier(self) -> None:
        """Reset the grid race epoch at a launch boundary: kernel k+1 is ordered
        after kernel k by the host, so accesses across that boundary don't race."""
        self.writer.clear()
        self.readers.clear()

    def load(self, addr: int, ctaid: int = 0, line: int | None = None) -> sp.Expr:
        spec, idx = self._locate(addr)
        key = (spec.name, idx)
        # RAW: reading a cell a *different* block wrote this launch (no grid sync
        # orders them, so on hardware this read may or may not see that write).
        w = self.writer.get(key)
        if w is not None and w[0] != ctaid:
            raise DataRace(addr, "write", w[0], "read", ctaid, b_line=line,
                           space="global")
        self.readers.setdefault(key, {})[ctaid] = line
        if key in self.store:
            return self.store[key]
        if spec.role in ("in", "inout"):
            sym = sp.Symbol(f"{spec.name}_{idx}", real=True)
            return sym
        raise SimError(f"read of uninitialized output {spec.name}[{idx}]")

    def store_val(self, addr: int, val: sp.Expr, ctaid: int = 0,
                  line: int | None = None) -> None:
        spec, idx = self._locate(addr)
        key = (spec.name, idx)
        prev = self.writer.get(key)
        if prev is not None and prev[0] != ctaid:
            # a non-atomic write conflicting with another block's prior write
            raise DataRace(addr, "write", prev[0], "write", ctaid,
                           b_line=line, space="global")
        # WAR: overwriting a cell a different block read this launch
        for r_ctaid, r_line in self.readers.get(key, {}).items():
            if r_ctaid != ctaid:
                raise DataRace(addr, "read", r_ctaid, "write", ctaid,
                               a_line=r_line, b_line=line, space="global")
        self.store[key] = sp.sympify(val)
        self.writer[key] = (ctaid, False)

    def atomic_rmw(self, addr: int, val: sp.Expr, kind: str, ctaid: int = 0) -> sp.Expr:
        """Read-modify-write with a commutative, associative reducer (add/min/max).
        Over the reals these are order-independent, so the result is the same for
        any block interleaving -- which is what makes sequential block enumeration
        sound for cross-CTA reductions. Returns the prior value."""
        spec, idx = self._locate(addr)
        key = (spec.name, idx)
        old = self.store.get(key)
        if old is None:
            # A pure output accumulator is conventionally zero-initialized before
            # a reduction (e.g. out = torch.zeros(...); atomicAdd into it), so its
            # prior contents are 0. An in/inout buffer instead carries its real
            # prior value symbolically (which then cancels in ref-vs-candidate).
            old = (sp.Integer(0) if spec.role == "out"
                   else sp.Symbol(f"{spec.name}_{idx}", real=True))
        if kind == "add":
            new = old + val
        elif kind == "min":
            new = sp.Min(old, val)
        elif kind == "max":
            new = sp.Max(old, val)
        else:
            raise SimError(f"unhandled atomic reducer {kind!r}")
        self.store[key] = sp.sympify(new)
        self.writer[key] = (ctaid, True)
        return old

    def output_state(self) -> dict[tuple[str, int], sp.Expr]:
        return {k: v for k, v in self.store.items()
                if any(s.name == k[0] and s.role in ("out", "inout")
                       for _, _, s in self.regions)}


# ---------------------------------------------------------------------------
# Shared memory with per-epoch race tracking.
# ---------------------------------------------------------------------------
class SharedMemory:
    def __init__(self):
        self.data: dict[int, sp.Expr] = {}
        self.width: dict[int, int] = {}   # write start addr -> byte width
        # since last sync that thread saw: who wrote / read each address, with
        # the PTX line of that access, e.g. last_writer[addr] = (tid, line)
        self.last_writer: dict[int, tuple[int, int]] = {}
        self.readers: dict[int, set[tuple[int, int]]] = {}

    def epoch_reset(self):
        self.last_writer.clear()
        self.readers.clear()

    def _containing(self, addr: int) -> int | None:
        """Start address of the stored value whose byte span contains `addr`, or
        None. Resolves a narrow read landing *inside* a wider stored value — e.g.
        a bf16 (b16) read at the high half of an f32 (b32) word. Inductor's
        tensor-core reductions store f32 partials, then ldmatrix.b16 reads them as
        bf16 (= the top 16 bits of the f32); under our real-number abstraction
        bf16(x) ≈ x, so the sub-word read returns the same real value."""
        for s, w in self.width.items():
            if s < addr < s + w:
                return s
        return None

    def read_raw(self, addr: int) -> sp.Expr:
        """Read without race tracking (used by ldmatrix's internal gathers)."""
        if addr in self.data:
            return self.data[addr]
        s = self._containing(addr)
        if s is not None:
            return self.data[s]
        raise SimError(f"read of uninitialized shared address {addr}")

    def read(self, addr: int, tid: int, line: int = None) -> sp.Expr:
        key = addr if addr in self.data else (self._containing(addr) or addr)
        w = self.last_writer.get(key)
        if w is not None and w[0] != tid:
            raise DataRace(key, "write", w[0], "read", tid, w[1], line)
        self.readers.setdefault(key, set()).add((tid, line))
        if key not in self.data:
            raise SimError(f"read of uninitialized shared address {addr}")
        return self.data[key]

    def write(self, addr: int, val: sp.Expr, tid: int, line: int = None,
              width: int = 4) -> None:
        val = sp.sympify(val)
        # Benign (idempotent) race: another thread already wrote this address the
        # SAME value since the last barrier. A reduction's final broadcast store
        # is unpredicated, so every thread writes the identical reduced result;
        # the memory state is well-defined regardless of order, so this is not a
        # real race. (Structurally-equal symbolic exprs are equal for all inputs,
        # so this is sound — we only wave through provably-identical writes.)
        benign = addr in self.data and _expr_eq(self.data[addr], val)
        w = self.last_writer.get(addr)
        if w is not None and w[0] != tid and not benign:
            raise DataRace(addr, "write", w[0], "write", tid, w[1], line)
        for r_tid, r_line in self.readers.get(addr, ()):
            if r_tid != tid and not benign:
                raise DataRace(addr, "read", r_tid, "write", tid, r_line, line)
        self.data[addr] = val
        self.width[addr] = width
        self.last_writer[addr] = (tid, line)


# ---------------------------------------------------------------------------
# Per-thread interpreter (resumable via generator).
# ---------------------------------------------------------------------------
SHARED_BASE = 1 << 20  # shared memory occupies a low, distinct address range


@dataclass
class Thread:
    tid: int
    kernel: Kernel
    ctaid: int = 0             # block index (grid dim x) this thread belongs to
    regs: dict[str, object] = field(default_factory=dict)
    pc: int = 0
    done: bool = False
    coll: dict | None = None   # park info when waiting at a warp-collective op


WARP_SIZE = 32


class Simulator:
    def __init__(self, kernel: Kernel, cfg: LaunchConfig,
                 gmem: GlobalMemory | None = None):
        self.kernel = kernel
        self.cfg = cfg
        # A shared GlobalMemory may be passed in to chain kernel launches (the
        # output of one launch is the input of the next); its name-keyed bases
        # then span the whole pipeline so a buffer keeps its address across
        # kernels. Otherwise each kernel gets its own memory built from its cfg.
        specs = [p.tensor for p in cfg.params if p.kind == "tensor"]
        self.gmem = gmem if gmem is not None else GlobalMemory(specs)
        self.smem = SharedMemory()
        self.param_values = self._bind_params()
        self.shared_vars = self._bind_shared()
        self._float_cache: dict[str, bool] = {}     # memoize _is_float per opcode
        # Fragment (2-tuple) registers only arise from ldmatrix; if the kernel has
        # none, the arithmetic path can skip the per-op fragment check entirely.
        self._has_frag = any(i.base == "ldmatrix" for i in kernel.instrs)

    def _bind_shared(self) -> dict[str, int]:
        vars_: dict[str, int] = {}
        off = 0
        for name, nbytes in self.kernel.shared.items():
            vars_[name] = SHARED_BASE + off
            off += nbytes if nbytes > 0 else self.cfg.shared_bytes
        return vars_

    def _bind_params(self) -> dict[str, object]:
        # The config lists the real tensor/scalar params in order. Front ends
        # such as Triton append extra params (e.g. a global scratch pointer)
        # that this kernel never loads; those trailing params are left unbound.
        vals: dict[str, object] = {}
        for param, spec in zip(self.kernel.params, self.cfg.params):
            if spec.kind == "tensor":
                vals[param.name] = self.gmem.bases[spec.tensor.name]
            else:
                vals[param.name] = spec.value
        return vals

    # -- value helpers -----------------------------------------------------
    def _rval(self, thread: Thread, tok: str):
        """Resolve an operand token to a value."""
        tok = tok.strip()
        if tok in thread.regs:
            return thread.regs[tok]
        if tok.startswith("%"):
            sr = self._special_reg(thread, tok)
            if sr is not None:
                return sr
            # Undefined register. In correct kernels this is a dead value on a
            # masked-off lane -- e.g. Triton's cross-warp reduction shuffles and
            # adds registers that lanes past the warp count never loaded (their
            # `@%p ld.shared` was predicated off); only active lanes' results are
            # stored. Lazily bind a per-thread symbol (consistent across re-reads)
            # so the dead computation proceeds; if such a value were ever live it
            # would appear in the output as an `undef_*` symbol and be caught.
            sym = sp.Symbol(f"undef_t{thread.tid}_{tok[1:]}", real=True)
            thread.regs[tok] = sym
            return sym
        if tok in self.param_values:  # parameter name (used by ld.param)
            return self.param_values[tok]
        if tok in self.shared_vars:   # shared variable symbol -> base address
            return self.shared_vars[tok]
        # immediate
        return _parse_imm(tok)

    def _special_reg(self, thread: Thread, tok: str):
        nt = self.cfg.nthreads
        table = {
            "%tid.x": thread.tid, "%tid.y": 0, "%tid.z": 0,
            "%ntid.x": nt, "%ntid.y": 1, "%ntid.z": 1,
            "%ctaid.x": thread.ctaid, "%ctaid.y": 0, "%ctaid.z": 0,
            "%nctaid.x": self.cfg.nctas, "%nctaid.y": 1, "%nctaid.z": 1,
            "%laneid": thread.tid % 32,
        }
        return table.get(tok)

    def _mem_addr(self, thread: Thread, tok: str) -> int:
        """Resolve a memory operand like [%rd8], [%rd8+4], [name]."""
        inner = tok.strip()[1:-1].strip()  # drop [ ]
        m = inner
        offset = 0
        if "+" in m:
            base_tok, _, off_tok = m.partition("+")
            base_tok = base_tok.strip()
            offset = _parse_imm(off_tok.strip())
        else:
            base_tok = m
        if base_tok in self.param_values:
            base = self.param_values[base_tok]
        elif base_tok in self.shared_vars:
            base = self.shared_vars[base_tok]
        else:
            base = self._rval(thread, base_tok)
        try:
            return int(base) + int(offset)
        except TypeError:
            # `base` is a SymPy expression: an address computed from tensor data
            # (a gather/scatter like out[idx[i]]). Under structured-CTA all
            # addresses must be concrete; a data-dependent one is outside the
            # class. Report it cleanly instead of crashing with a raw TypeError.
            raise UnsupportedInstruction(
                f"data-dependent address: {base_tok} holds a symbolic value "
                f"({base}) — an address derived from tensor data "
                f"(gather/scatter), outside the structured-CTA class") from None

    # -- execution ---------------------------------------------------------
    def run(self) -> dict[tuple[str, int], sp.Expr]:
        # Enumerate the grid one CTA at a time. Blocks share global memory but
        # each gets its own shared memory; cross-CTA effects therefore only flow
        # through global memory (atomics for reductions, disjoint writes
        # otherwise). Sequential order is sound because the sanctioned cross-CTA
        # combine -- atomic add/min/max -- is order-independent over the reals,
        # and any non-atomic cross-block write conflict is reported as a race.
        for ctaid in range(self.cfg.nctas):
            self._run_block(ctaid)
        return self.gmem.output_state()

    def _run_block(self, ctaid: int) -> None:
        self.smem = SharedMemory()      # per-CTA shared memory (private to block)
        threads = [Thread(tid=i, ctaid=ctaid, kernel=self.kernel)
                   for i in range(self.cfg.nthreads)]
        self._threads = threads
        barrier: set[int] = set()       # tids parked at a full-CTA bar.sync
        rr = 0
        guard = 0
        max_steps = 50_000_000
        while any(not t.done for t in threads):
            guard += 1
            if guard > max_steps:
                raise SimError("step budget exceeded (possible infinite loop)")
            runnable = [t for t in threads
                        if not t.done and t.coll is None and t.tid not in barrier]
            if runnable:
                t = runnable[rr % len(runnable)]
                rr += 1
                if self._step(t) == "barrier":
                    barrier.add(t.tid)
                continue
            # Nobody can run: first try to resolve a ready warp collective
            # (shfl / mma / syncwarp); then release a full-CTA barrier; else deadlock.
            if self._fire_collective(threads):
                continue
            nondone = [t for t in threads if not t.done]
            if nondone and all(t.tid in barrier for t in nondone):
                self.smem.epoch_reset()
                barrier.clear()
                continue
            if not nondone:
                break
            raise Deadlock(
                "threads stuck — a warp collective or barrier can never complete "
                f"(waiting: {sorted(t.tid for t in nondone)})")

    # -- warp collectives (shfl / syncwarp / mma) --------------------------
    def _participants(self, threads, warp: int, info: dict) -> list[Thread]:
        """Non-done lanes of `warp` selected by the collective's member mask."""
        mask = info.get("mask", -1)
        base = warp * WARP_SIZE
        parts = []
        for lane in range(WARP_SIZE):
            tid = base + lane
            if tid >= self.cfg.nthreads or threads[tid].done:
                continue
            if mask != -1 and not ((mask >> lane) & 1):
                continue
            parts.append(threads[tid])
        return parts

    def _fire_collective(self, threads) -> bool:
        parked = [t for t in threads if t.coll is not None]
        if not parked:
            return False
        by_warp: dict[int, list[Thread]] = {}
        for t in parked:
            by_warp.setdefault(t.tid // WARP_SIZE, []).append(t)
        for warp, members in by_warp.items():
            pcs = {t.coll["pc"] for t in members}
            if len(pcs) != 1:
                continue
            expected = self._participants(threads, warp, members[0].coll)
            if any(t.coll is None for t in expected):
                continue  # some participant hasn't reached the collective yet
            self._resolve_collective(members[0].coll["kind"], members)
            return True
        return False

    def _resolve_collective(self, kind: str, members: list[Thread]) -> None:
        if kind == "warpbar":
            # A warp barrier orders shared-memory accesses within the warp, so
            # it ends the current race-detection epoch (exact for a single warp;
            # an approximation across multiple warps, which we do not target).
            self.smem.epoch_reset()
            for t in members:
                t.pc = t.coll["pc"] + 1
                t.coll = None
            return
        if kind == "shfl":
            vals = {t.tid % WARP_SIZE: t.coll["a_val"] for t in members}
            for t in members:
                info = t.coll
                lane = t.tid % WARP_SIZE
                src = _shfl_src(lane, info["mode"], info["b"], info["c"])
                t.regs[info["dst"]] = vals.get(src, info["a_val"])
                t.pc = info["pc"] + 1
                t.coll = None
            return
        if kind == "ldmatrix":
            self._resolve_ldmatrix(members)
            return
        if kind == "mma":
            self._resolve_mma(members)
            return
        raise SimError(f"unknown collective kind {kind!r}")

    def _step(self, t: Thread) -> str:
        if t.pc >= len(t.kernel.instrs):
            t.done = True
            return "done"
        ins = t.kernel.instrs[t.pc]

        if ins.pred is not None:
            neg = ins.pred.startswith("!")
            pname = ins.pred[1:] if neg else ins.pred
            raw = t.regs.get(pname, False)
            try:
                concrete = _pred_true(raw)  # bool/int/number are decidable
            except TypeError:               # a symbolic relational is not
                raise UnsupportedInstruction(
                    f"line {ins.line}: data-dependent branch on symbolic predicate "
                    f"{pname} ({raw}) — outside the structured-CTA class") from None
            pval = (not concrete) if neg else concrete
            if not pval:
                t.pc += 1
                return "continue"

        return self._exec(t, ins)

    def _exec(self, t: Thread, ins: Instr) -> str:
        op = ins.opcode
        base = ins.base
        a = ins.operands

        # control flow
        if base == "ret":
            t.done = True
            return "done"
        if base == "bra":
            target = a[-1]
            t.pc = t.kernel.labels[target]
            return "continue"
        if base in ("createpolicy", "applypriority", "discard", "prefetch", "fence",
                    "membar", "elect"):
            # cache-policy / memory-ordering hints — no effect on the values we
            # model. createpolicy yields a descriptor consumed by .L2::cache_hint
            # loads/stores, whose extra policy operand our ld/st already ignore.
            if base == "createpolicy" and a:
                t.regs[a[0]] = 0
            t.pc += 1
            return "continue"
        if base == "bar":
            if ".warp" in op:                       # bar.warp.sync / syncwarp
                mask = int(self._rval(t, a[0])) if a else -1
                t.coll = {"kind": "warpbar", "pc": t.pc, "mask": mask}
                return "collective"
            t.pc += 1                               # full-CTA bar.sync
            return "barrier"
        if base == "cp":                            # cp.async.* (async global->shared copy)
            if "commit" in op or "wait" in op:
                t.pc += 1                           # ordering handled by bar.sync
                return "continue"
            # cp.async.cg.shared.global [shared], [global], size
            dst = self._mem_addr(t, a[0])
            src = self._mem_addr(t, a[1])
            nbytes = int(self._rval(t, a[2])) if len(a) > 2 else 4
            for off in range(0, max(nbytes, 4), 4):
                self.smem.write(dst + off, self.gmem.load(src + off), t.tid, _loc(ins))
            t.pc += 1
            return "continue"
        if base == "shfl":                          # shfl.sync.MODE.b32 d|p, a, b, c, mask
            return self._park_shfl(t, op, a)
        if base in ("mma", "ldmatrix"):
            return self._park_mma(t, op, a, ins)

        # data movement
        if base == "ld":
            self._do_load(t, op, a, _loc(ins))
        elif base == "st":
            self._do_store(t, op, a, _loc(ins))
        elif base in ("atom", "red"):
            self._do_atomic(t, op, a, _loc(ins))
        elif base == "mov":
            t.regs[a[0]] = self._mov_src(t, a[1])
        elif base == "cvta":
            t.regs[a[0]] = self._rval(t, a[1])     # address-space cast = identity
        elif base == "cvt":
            t.regs[a[0]] = self._do_cvt(t, op, a)
        # integer / float arithmetic
        elif base in ("add", "sub", "mul", "div", "rem", "fma", "mad",
                      "min", "max", "neg", "rcp", "abs"):
            t.regs[a[0]] = self._do_arith(t, op, a)
        elif base == "ex2":   # 2^x  (ex2.approx is how __expf etc. reach exp)
            t.regs[a[0]] = sp.Integer(2) ** self._coerce(self._rval(t, a[1]), True)
        elif base == "lg2":   # log2(x)
            v = self._coerce(self._rval(t, a[1]), True)
            t.regs[a[0]] = sp.log(v) / sp.log(2)
        elif base == "sqrt":
            t.regs[a[0]] = sp.sqrt(self._coerce(self._rval(t, a[1]), True))
        elif base == "rsqrt":
            t.regs[a[0]] = 1 / sp.sqrt(self._coerce(self._rval(t, a[1]), True))
        elif base == "setp":
            t.regs[a[0]] = self._do_setp(t, op, a)
        elif base == "selp":
            cond = self._rval(t, a[3])           # selp d, a, b, c => d = a if c else b
            tv, fv = self._rval(t, a[1]), self._rval(t, a[2])
            try:
                concrete = _pred_true(cond)       # bool/int/SymEngine number?
            except TypeError:
                concrete = None                   # symbolic relational
            if concrete is not None:
                t.regs[a[0]] = tv if concrete else fv
            else:                                 # data-dependent select -> Piecewise
                # SymEngine needs its own Boolean for the catch-all (Python True
                # would be coerced to the integer One, not a condition).
                t.regs[a[0]] = sp.Piecewise((sp.sympify(tv), cond), (sp.sympify(fv), sp.true))
        elif base in ("and", "or", "xor", "not", "shl", "shr"):
            t.regs[a[0]] = self._do_bitwise(t, op, a)
        elif base == "bfi":   # bit-field insert: d = b with len bits of a at pos
            ins_val = int(self._rval(t, a[1]))
            base_val = int(self._rval(t, a[2]))
            pos = int(self._rval(t, a[3]))
            length = int(self._rval(t, a[4]))
            mask = ((1 << length) - 1) << pos
            t.regs[a[0]] = (base_val & ~mask) | ((ins_val << pos) & mask)
        elif base == "bfe":   # bit-field extract
            val = int(self._rval(t, a[1]))
            pos = int(self._rval(t, a[2]))
            length = int(self._rval(t, a[3]))
            if length == 0:
                t.regs[a[0]] = 0
            else:
                field = (val >> pos) & ((1 << length) - 1)
                # .s variants sign-extend from the high bit of the field
                if ".s" in op and (field >> (length - 1)) & 1:
                    field -= (1 << length)
                t.regs[a[0]] = field
        else:
            raise UnsupportedInstruction(
                f"line {ins.line}: opcode {op!r} not supported yet")
        t.pc += 1
        return "continue"

    # -- opcode groups -----------------------------------------------------
    def _is_float(self, op: str) -> bool:
        c = self._float_cache
        r = c.get(op)
        if r is None:
            r = ".f32" in op or ".f64" in op or ".f16" in op
            c[op] = r
        return r

    def _do_load(self, t: Thread, op: str, a: list[str], line: int = None):
        dst, mem = a[0], a[1]
        if ".param" in op:
            inner = mem.strip()[1:-1].strip().split("+")[0].strip()
            t.regs[dst] = self.param_values[inner]
            return
        addr = self._mem_addr(t, mem)
        dregs = _unbrace(dst)            # vector dest: { %r1, %r2, ... }
        esz = _elt_bytes(op)
        for k, reg in enumerate(dregs):
            a_k = addr + k * esz
            if ".shared" in op:
                t.regs[reg] = self.smem.read(a_k, t.tid, line)
            else:  # global / generic
                t.regs[reg] = self.gmem.load(a_k, t.ctaid, line)

    def _do_store(self, t: Thread, op: str, a: list[str], line: int = None):
        mem, src = a[0], a[1]
        addr = self._mem_addr(t, mem)
        sregs = _unbrace(src)            # vector source: { %r1, %r2, ... }
        esz = _elt_bytes(op)
        for k, reg in enumerate(sregs):
            a_k = addr + k * esz
            val = self._rval(t, reg)
            if ".shared" in op:
                self.smem.write(a_k, val, t.tid, line, width=esz)
            else:
                self.gmem.store_val(a_k, val, t.ctaid, line)

    _ATOMIC_REDUCERS = ("add", "min", "max")

    def _do_atomic(self, t: Thread, op: str, a: list[str], line: int = None):
        """atom.<space>.<op>.<type>  d, [addr], v   (returns old in d)
        red.<space>.<op>.<type>      [addr], v       (no destination)

        Only add/min/max are modeled: they are commutative and associative over
        the reals, so a cross-CTA reduction built from them is independent of the
        block interleaving -- exactly the property that lets us enumerate blocks
        sequentially and still be sound. exch/cas/and/or/xor are not."""
        quals = op.split(".")
        kind = next((q for q in quals if q in self._ATOMIC_REDUCERS), None)
        if kind is None:
            raise UnsupportedInstruction(
                f"line {line}: atomic '{op}' — only add/min/max are modeled "
                "(commutative & associative over the reals, hence block-order "
                "independent); exch/cas/and/or/xor are not")
        is_red = quals[0] == "red"
        mem, src = (a[0], a[1]) if is_red else (a[1], a[2])
        addr = self._mem_addr(t, mem)
        val = self._coerce(self._rval(t, src), self._is_float(op))
        if ".shared" in op:
            old = self.smem.data.get(addr, sp.Integer(0))
            self.smem.data[addr] = sp.sympify(self._atomic_combine(kind, old, val))
        else:
            old = self.gmem.atomic_rmw(addr, val, kind, t.ctaid)
        if not is_red:
            t.regs[a[0]] = old

    @staticmethod
    def _atomic_combine(kind: str, old, val):
        o = sp.sympify(old)
        if kind == "add":
            return o + val
        if kind == "min":
            return sp.Min(o, val)
        return sp.Max(o, val)

    def _park_shfl(self, t: Thread, op: str, a: list[str]) -> str:
        # shfl.sync.MODE.b32  d|p, a, b, c, membermask
        mode = op.split(".")[2]
        dst = a[0].split("|")[0].strip()       # ignore optional predicate dest
        t.coll = {
            "kind": "shfl", "pc": t.pc, "dst": dst, "mode": mode,
            "a_val": self._rval(t, a[1]),
            "b": int(self._rval(t, a[2])),
            "c": int(self._rval(t, a[3])),
            "mask": int(self._rval(t, a[4])) if len(a) > 4 else -1,
        }
        return "collective"

    def _park_mma(self, t: Thread, op: str, a: list[str], ins) -> str:
        if ins.base == "ldmatrix":
            num = 4 if ".x4" in op else (2 if ".x2" in op else 1)
            t.coll = {"kind": "ldmatrix", "pc": t.pc, "num": num,
                      "trans": ".trans" in op, "mask": -1,
                      "dsts": _unbrace(a[0]), "addr": self._mem_addr(t, a[1])}
            return "collective"
        if ins.base == "mma":
            t.coll = {"kind": "mma", "pc": t.pc, "mask": -1,
                      "d": _unbrace(a[0]), "a": _unbrace(a[1]),
                      "b": _unbrace(a[2]), "c": _unbrace(a[3])}
            return "collective"
        raise UnsupportedInstruction(f"line {ins.line}: {op!r} not handled")

    def _resolve_ldmatrix(self, members: list[Thread]) -> None:
        addr = {m.tid % WARP_SIZE: m.coll["addr"] for m in members}
        for m in members:
            t = m.tid % WARP_SIZE
            info = m.coll
            for k, dst in enumerate(info["dsts"]):
                vals = []
                for h in (0, 1):
                    if info["trans"]:           # transposed (B): walk down a column
                        owner = 8 * k + (2 * (t % 4) + h)
                        col_off = t // 4
                    else:                       # normal (A): walk across a row
                        owner = 8 * k + (t // 4)
                        col_off = 2 * (t % 4) + h
                    vals.append(self.smem.read_raw(addr[owner] + col_off * 2))
                m.regs[dst] = (vals[0], vals[1])
            m.pc = info["pc"] + 1
            m.coll = None

    def _resolve_mma(self, members: list[Thread]) -> None:
        A: dict = {}
        B: dict = {}
        C: dict = {}
        for m in members:
            t = m.tid % WARP_SIZE
            info = m.coll
            for k, rname in enumerate(info["a"]):
                lo, hi = _as_pair(m.regs[rname])
                for h, val in ((0, lo), (1, hi)):
                    A[_mma_a_rc(t, k, h)] = val
            for k, rname in enumerate(info["b"]):
                lo, hi = _as_pair(m.regs[rname])
                for h, val in ((0, lo), (1, hi)):
                    B[_mma_b_rc(t, k, h)] = val
            for k, rname in enumerate(info["c"]):
                C[_mma_cd_rc(t, k)] = sp.sympify(m.regs.get(rname, 0))
        # D = A (16x16) @ B (16x8) + C (16x8), over the reals
        D: dict = {}
        for i in range(16):
            for j in range(8):
                acc = C.get((i, j), sp.Integer(0))
                for kk in range(16):
                    acc = acc + A[(i, kk)] * B[(kk, j)]
                D[(i, j)] = acc
        for m in members:
            t = m.tid % WARP_SIZE
            info = m.coll
            for k, rname in enumerate(info["d"]):
                m.regs[rname] = D[_mma_cd_rc(t, k)]
            m.pc = info["pc"] + 1
            m.coll = None

    def _mov_src(self, t: Thread, tok: str):
        sr = self._special_reg(t, tok) if tok.startswith("%") else None
        if sr is not None:
            return sr
        return self._rval(t, tok)

    def _do_arith(self, t: Thread, op: str, a: list[str]):
        base = op.split(".", 1)[0]
        flt = self._is_float(op)
        raw = [self._rval(t, x) for x in a[1:]]
        # Fragment-aware: ldmatrix loads a register as a 2-tuple of f16 halves. A
        # scalar op on a fragment (e.g. inductor scaling a loaded tile by 1/N
        # before a tensor-core mean reduction) distributes over both halves and
        # stays a fragment, so a later mma/store still sees a pair. Only kernels
        # that use ldmatrix can produce fragments, so skip the check otherwise.
        if self._has_frag and any(type(v) is tuple for v in raw):
            return tuple(
                self._arith_scalar(base, op, flt,
                                   [self._coerce(v[h] if isinstance(v, tuple) else v, flt)
                                    for v in raw])
                for h in range(2))
        return self._arith_scalar(base, op, flt, [self._coerce(v, flt) for v in raw])

    def _arith_scalar(self, base: str, op: str, flt: bool, vals: list):
        if base == "add":
            return vals[0] + vals[1]
        if base == "sub":
            return vals[0] - vals[1]
        if base == "mul":
            r = vals[0] * vals[1]
            if flt or ".wide" in op:
                return r
            # Integer multiply: PTX requires .lo / .hi / .wide. .wide keeps the
            # full 2N-bit product (above); .hi keeps the HIGH N bits (used by the
            # magic-number division idiom, e.g. x/3 via mul.hi.s32 x,0x55555556);
            # .lo (the default) keeps the low N bits. Treating .hi as the full
            # product makes any divide-by-constant explode into a huge address.
            r = int(r)
            width = 64 if (".s64" in op or ".u64" in op) else 32
            if ".hi" in op:
                return r >> width  # signed product -> arithmetic shift
            m = (1 << width) - 1
            lo = r & m
            if ".u" not in op and lo >= (1 << (width - 1)):
                lo -= 1 << width   # low N bits, sign-extended for signed types
            return lo
        if base in ("fma", "mad"):
            return vals[0] * vals[1] + vals[2]
        if base == "div":
            if flt:
                return vals[0] / vals[1]
            return int(_trunc_div(vals[0], vals[1]))
        if base == "rem":
            x, y = int(vals[0]), int(vals[1])
            return x - _trunc_div(x, y) * y
        if base == "min":
            return sp.Min(*vals) if flt else min(vals)
        if base == "max":
            return sp.Max(*vals) if flt else max(vals)
        if base == "neg":
            return -vals[0]
        if base == "abs":
            return sp.Abs(vals[0]) if flt else abs(vals[0])
        if base == "rcp":
            return 1 / vals[0]
        raise UnsupportedInstruction(f"arith {op}")

    def _coerce(self, v, flt: bool):
        if flt:
            return sp.sympify(v)
        return v

    def _do_cvt(self, t: Thread, op: str, a: list[str]):
        v = self._rval(t, a[1])
        # cvt between int widths / int<->float. Treat float casts as identity
        # over the reals, int casts as Python int.
        if self._is_float(op.split(".", 1)[1] if "." in op else op):
            return sp.sympify(v)
        try:
            return int(v)
        except TypeError:
            return v

    def _do_setp(self, t: Thread, op: str, a: list[str]):
        # setp.<cmp>.<type> %p, x, y -- returns a Python bool when decidable,
        # else a symbolic SymPy relational (e.g. for data-dependent selects).
        cmp = op.split(".")[1]
        flt = self._is_float(op)
        x = self._coerce(self._rval(t, a[1]), flt)
        y = self._coerce(self._rval(t, a[2]), flt)
        # NaN-aware ordered/unordered comparisons (used by online-softmax init).
        if cmp in ("nan", "num"):
            either_nan = _is_nan(x) or _is_nan(y)
            return either_nan if cmp == "nan" else (not either_nan)
        rel = {
            "eq": sp.Eq, "ne": sp.Ne, "equ": sp.Eq, "neu": sp.Ne,
            "lt": sp.Lt, "le": sp.Le, "gt": sp.Gt, "ge": sp.Ge,
            "ltu": sp.Lt, "leu": sp.Le, "gtu": sp.Gt, "geu": sp.Ge,
            "lo": sp.Lt, "ls": sp.Le, "hi": sp.Gt, "hs": sp.Ge,
        }.get(cmp)
        if rel is None:
            raise UnsupportedInstruction(f"setp cmp {cmp}")
        # A NaN sentinel makes ordered comparisons false (unordered true).
        if _is_nan(x) or _is_nan(y):
            return cmp.endswith("u") or cmp in ("ne", "neu")
        val = rel(sp.sympify(x), sp.sympify(y))
        if val in (sp.true, sp.false):
            return bool(val)
        return val

    def _do_bitwise(self, t: Thread, op: str, a: list[str]):
        base = op.split(".")[0]

        def as_int(tok):
            v = self._rval(t, tok)
            try:
                return int(v)
            except (TypeError, RuntimeError):   # SymEngine raises RuntimeError
                                                # ("Symbol cannot be evaluated")
                raise UnsupportedInstruction(
                    f"{op}: bitwise op on a symbolic floating-point value — this is "
                    f"bit-level float manipulation (e.g. the exp2 exponent trick "
                    f"'2^k via shl 23'), which the real-number model cannot "
                    f"represent. Use a clean ex2/__expf-based kernel.") from None

        if base == "not":
            return ~as_int(a[1])
        x = as_int(a[1])
        y = as_int(a[2])
        if base == "and":
            return x & y
        if base == "or":
            return x | y
        if base == "xor":
            return x ^ y
        if base == "shl":
            return x << y
        if base == "shr":
            # PTX shifts are defined modulo the operand width; clamp the count.
            return x >> min(y, 63)
        raise UnsupportedInstruction(f"bitwise {op}")


# ---------------------------------------------------------------------------
# Multi-launch pipelines: chain kernels through shared global memory.
# ---------------------------------------------------------------------------
def run_pipeline(stages: list[tuple[Kernel, LaunchConfig]],
                 buffers: list[TensorSpec]) -> dict[tuple[str, int], sp.Expr]:
    """Run a sequence of kernel launches that communicate through global memory.

    `buffers` declares the pipeline's global address space (one TensorSpec per
    logical buffer, keyed by name) so a buffer keeps the same address in every
    stage -- this is what lets stage k+1 read what stage k wrote. Mark true
    inputs and scratch intermediates "in" and the final result(s) "out"/"inout";
    only out/inout buffers are returned, so an intermediate (even though it is
    written) stays "in" to keep it out of the compared result. Each stage's cfg
    refers to these buffers by name (its own per-param roles/sizes are ignored
    once memory is shared).

    The launch boundary is a full global barrier: stage k completes entirely
    before stage k+1 begins, so the value store carries over but the cross-block
    race epoch is reset between stages (a write in stage k+1 to a cell stage k
    wrote is ordered by the barrier, not a race)."""
    gmem = GlobalMemory(buffers)
    for kernel, cfg in stages:
        Simulator(kernel, cfg, gmem=gmem).run()
        gmem.launch_barrier()    # launch boundary -> fresh grid-race epoch
    return gmem.output_state()


# --- mma.m16n8k16 .f16 fragment layouts (PTX ISA 9.3 §9.7.15.5.8) -----------
# g = laneid>>2, tg = laneid%4.  A/B element index i = 2*reg + half.
def _mma_a_rc(lane: int, reg: int, half: int) -> tuple[int, int]:
    g, tg = lane >> 2, lane & 3
    i = 2 * reg + half
    row = g if i in (0, 1, 4, 5) else g + 8
    col = tg * 2 + (i & 1) + (8 if i >= 4 else 0)
    return row, col


def _mma_b_rc(lane: int, reg: int, half: int) -> tuple[int, int]:
    g, tg = lane >> 2, lane & 3
    i = 2 * reg + half
    row = tg * 2 + (i & 1) + (8 if i >= 2 else 0)
    col = g
    return row, col


def _mma_cd_rc(lane: int, reg: int) -> tuple[int, int]:
    g, tg = lane >> 2, lane & 3
    row = g if reg < 2 else g + 8
    col = tg * 2 + (reg & 1)
    return row, col


def _shfl_src(lane: int, mode: str, b: int, c: int) -> int:
    """Source lane for a shuffle. `c` packs the segment mask in its low 5 bits
    (0x1f = full warp)."""
    segmask = c & 0x1f
    seg_base = lane & ~segmask
    seg_top = seg_base | segmask
    if mode == "bfly":
        src = lane ^ b
    elif mode == "idx":
        src = seg_base | (b & segmask)
    elif mode == "up":
        src = lane - b
    elif mode == "down":
        src = lane + b
    else:
        src = lane
    if src < seg_base or src > seg_top or src < 0 or src > 31:
        return lane                 # out of segment -> read own value
    return src


def _as_pair(v):
    """A fragment register holds two f16 (from ldmatrix); a plain register holds
    one value (e.g. a zero-initialized accumulator). Normalize to (lo, hi)."""
    if isinstance(v, (tuple, list)):
        return v[0], v[1]
    return v, v


def _unbrace(tok: str) -> list[str]:
    """A load/store data operand may be a scalar `%r1` or a vector `{ %r1, %r2 }`.
    Return the list of element registers."""
    tok = tok.strip()
    if tok.startswith("{") and tok.endswith("}"):
        inner = tok[1:-1]
        return [r.strip() for r in inner.split(",") if r.strip()]
    return [tok]


def _elt_bytes(op: str) -> int:
    if any(q in op for q in (".b64", ".f64", ".u64", ".s64")):
        return 8
    if any(q in op for q in (".b16", ".f16", ".u16", ".s16")):
        return 2
    if ".b8" in op or ".u8" in op or ".s8" in op:
        return 1
    return 4


def _special_float(f: float):
    import math
    if math.isnan(f):
        return sp.nan
    if math.isinf(f):
        return sp.oo if f > 0 else -sp.oo
    return sp.RealDouble(f)


def _is_nan(v) -> bool:
    # SymEngine's nan compares EQUAL to itself (unlike SymPy/IEEE), so the
    # `v != v` trick does not work; match the singleton / its printed form.
    if v is sp.nan:
        return True
    try:
        return str(v) == "nan"
    except Exception:
        return False


def _pred_true(raw) -> bool:
    """Concrete truth of a predicate register. Raises TypeError if the predicate
    is a symbolic relational (data-dependent), which the caller turns into an
    'outside the structured-CTA class' error. Needed because every SymEngine
    object is truthy under bool() — even Integer(0) — so a zero predicate must be
    compared to 0 explicitly rather than via bool()."""
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return raw != 0
    if raw is sp.true:
        return True
    if raw is sp.false:
        return False
    if getattr(raw, "is_number", False):   # SymEngine number: bool() is always True
        return bool(raw != 0)
    return bool(raw)                        # symbolic relational -> TypeError, caught upstream


def _loc(ins) -> str:
    """A human location for `ins`: the source file:line recovered from PTX debug
    info (.loc/.file) when present, else the raw PTX line. Used in race reports so
    a hazard points at the CUDA/Triton source, not just the PTX offset."""
    return ins.loc or f"PTX:{ins.line}"


def _expr_eq(a, b) -> bool:
    """True if two stored values are provably the same expression (structural
    equality after SymPy canonicalization). Used to wave through benign
    same-value concurrent writes; conservative (a False never hides a real race)."""
    if a is b:
        return True
    try:
        return bool(sp.sympify(a) == sp.sympify(b))
    except Exception:
        return False


def _trunc_div(a, b):
    """C/PTX integer division truncates toward zero (Python // floors)."""
    a, b = int(a), int(b)
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def _parse_imm(tok: str):
    tok = tok.strip()
    if tok.startswith("0f") or tok.startswith("0F"):  # f32 hex literal
        import struct
        bits = int(tok[2:], 16)
        return _special_float(struct.unpack(">f", struct.pack(">I", bits))[0])
    if tok.startswith("0d") or tok.startswith("0D"):  # f64 hex literal
        import struct
        bits = int(tok[2:], 16)
        return _special_float(struct.unpack(">d", struct.pack(">Q", bits))[0])
    try:
        return int(tok, 0)
    except ValueError:
        pass
    try:
        return sp.Float(float(tok))
    except ValueError:
        raise SimError(f"cannot parse immediate {tok!r}")
