"""Minimal PTX parser.

Parses a PTX module into the small subset of structure we need: the entry
kernel's parameter list and a flat list of instructions (with labels resolved
to indices).  We deliberately keep the IR dumb -- a record per instruction with
opcode, destination/operands as raw strings -- and push all semantics into the
simulator.  Anything we do not understand is preserved verbatim so the
simulator can raise a precise "unsupported instruction" error instead of the
parser guessing.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field


class PtxParseError(Exception):
    pass


@dataclass
class Param:
    name: str
    ptype: str  # e.g. "u64", "f32"
    is_ptr: bool = False  # declared ".ptr" (a global pointer), e.g. ".param .u64 .ptr .global"


@dataclass
class Instr:
    pred: str | None        # predicate guard like "%p1" or "!%p1", or None
    opcode: str             # full dotted opcode, e.g. "ld.global.f32"
    operands: list[str]     # raw operand strings, in source order
    line: int               # PTX line number (for diagnostics)
    loc: str | None = None  # source location "file:line" from .loc/.file, if any

    def __post_init__(self):
        # Precompute opcode-derived facts once: an instruction is executed many
        # times (loops, all threads), so re-splitting the opcode string per
        # execution dominated the interpreter loop.
        self.base = self.opcode.split(".", 1)[0]   # 'ld' for 'ld.global.f32'
        self.is_float = (".f32" in self.opcode or ".f64" in self.opcode
                         or ".f16" in self.opcode)


@dataclass
class Kernel:
    name: str
    params: list[Param]
    instrs: list[Instr]
    labels: dict[str, int]  # label name -> index into instrs
    regs: dict[str, str] = field(default_factory=dict)  # reg name -> type
    shared: dict[str, int] = field(default_factory=dict)  # shared var -> bytes
    req_ntid: int | None = None  # from .reqntid / .maxntid, if present


_ENTRY_RE = re.compile(r"\.(?:visible\s+)?\.?entry\s+(\w+)\s*\(", re.S)


def _strip_comments(text: str) -> str:
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return text


def _find_entry(text: str) -> tuple[str, int]:
    m = re.search(r"\.entry\s+(\w+)", text)
    if not m:
        raise PtxParseError("no .entry kernel found in PTX module")
    return m.group(1), m.start()


def _split_balanced(text: str, start: int, open_ch: str, close_ch: str) -> tuple[str, int]:
    """Return (inner, index_after_close) for the balanced block starting at the
    first `open_ch` at or after `start`."""
    i = text.index(open_ch, start)
    depth = 0
    j = i
    while j < len(text):
        if text[j] == open_ch:
            depth += 1
        elif text[j] == close_ch:
            depth -= 1
            if depth == 0:
                return text[i + 1:j], j + 1
        j += 1
    raise PtxParseError(f"unbalanced '{open_ch}{close_ch}'")


def _parse_params(param_blob: str) -> list[Param]:
    params: list[Param] = []
    for raw in param_blob.split(","):
        raw = raw.strip()
        if not raw:
            continue
        # e.g. ".param .u64 vadd_param_0"  or  ".param .align 4 .b8 foo[16]"
        toks = raw.split()
        ptype = "u64"
        for t in toks:
            if t.startswith(".") and re.fullmatch(r"\.[subf]\d+", t):
                ptype = t[1:]
        is_ptr = ".ptr" in toks
        name = toks[-1]
        name = re.sub(r"\[.*\]$", "", name)
        params.append(Param(name=name, ptype=ptype, is_ptr=is_ptr))
    return params


def parse_ptx(text: str) -> Kernel:
    text = _strip_comments(text)
    name, entry_pos = _find_entry(text)

    # Parameter list: balanced (...) right after the entry name.
    param_blob, after_params = _split_balanced(text, entry_pos, "(", ")")
    params = _parse_params(param_blob)

    # Body: balanced {...} after the params.
    body, _ = _split_balanced(text, after_params, "{", "}")

    regs: dict[str, str] = {}
    instrs: list[Instr] = []
    labels: dict[str, int] = {}
    shared: dict[str, int] = {}
    req_ntid: int | None = None

    # Debug info: ".file <idx> "path"" + ".loc <idx> <line> <col>" let us map
    # each instruction back to its source line. nvcc emits these with -lineinfo;
    # Triton emits them by default (pointing at its generated .py).
    files: dict[int, str] = {}
    for fm in re.finditer(r'\.file\s+(\d+)\s+"([^"]*)"', text):
        files[int(fm.group(1))] = os.path.basename(fm.group(2))
    current_loc: str | None = None

    # Statements are ';'-terminated; labels end with ':'.
    # Tokenize line by line, but handle multiple statements per line.
    lineno = text[:after_params].count("\n") + 1
    for rawline in body.split("\n"):
        lineno += 1
        line = rawline.strip()
        if not line:
            continue
        # A line may contain a label then statements: "$L: instr;"
        while line:
            if line.startswith("$") and ":" in line.split(";")[0]:
                lbl, _, rest = line.partition(":")
                labels[lbl.strip()] = len(instrs)
                line = rest.strip()
                continue
            stmt, sep, rest = line.partition(";")
            stmt = stmt.strip()
            line = rest.strip()
            # nvcc wraps single ops in instruction blocks: "{ cvt ...; }".
            # Strip a leading block-open brace and skip lone close braces.
            # (Operand vectors like "mov.b32 %r, {%rs1,%rs2}" are untouched, as
            # they neither start with '{' nor are a bare '}'.)
            if stmt.startswith("{"):
                stmt = stmt[1:].strip()
            if not stmt or stmt == "}":
                continue
            if stmt.startswith(".reg"):
                _parse_reg_decl(stmt, regs)
                continue
            if stmt.startswith(".shared") or stmt.startswith(".extern .shared"):
                _parse_shared_decl(stmt, shared)
                continue
            if stmt.startswith(".loc"):
                # ".loc <file_idx> <line> <col>" — remember it for the next instrs
                m = re.match(r"\.loc\s+(\d+)\s+(\d+)", stmt)
                if m:
                    fname = files.get(int(m.group(1)))
                    current_loc = f"{fname}:{m.group(2)}" if fname else f":{m.group(2)}"
                continue
            if stmt.startswith((".local", ".param", ".pragma",
                                ".maxntid", ".reqntid", ".minnctapersm")):
                # declarations / directives we ignore at parse time
                continue
            instr = _parse_instr(stmt, lineno, current_loc)
            if instr is not None:
                instrs.append(instr)

    # Shared variables may be declared at module scope (e.g. Triton's
    # ".extern .shared .align 16 .b8 global_smem[];"), not just in the body.
    for sm in re.finditer(r"(?:\.extern\s+)?\.shared\b[^;]*;", text):
        _parse_shared_decl(sm.group(0), shared)

    req_ntid = None
    m = re.search(r"\.(?:reqntid|maxntid)\s+(\d+)", text)
    if m:
        req_ntid = int(m.group(1))

    return Kernel(name=name, params=params, instrs=instrs, labels=labels,
                  regs=regs, shared=shared, req_ntid=req_ntid)


def _parse_shared_decl(stmt: str, shared: dict[str, int]) -> None:
    # ".shared .align 4 .b8 NAME[32];"  or  ".extern .shared .align 4 .b8 NAME[];"
    m = re.search(r"\.(?:align\s+\d+\s+)?b(\d+)\s+([\w$]+)\s*(?:\[(\d*)\])?", stmt)
    if not m:
        return
    bits, name, count = m.group(1), m.group(2), m.group(3)
    nbytes = (int(bits) // 8) * (int(count) if count else 0)
    shared[name] = nbytes


def _parse_reg_decl(stmt: str, regs: dict[str, str]) -> None:
    # ".reg .f32 %f<4>;"  declares %f1..%f3
    m = re.match(r"\.reg\s+\.(\w+)\s+%(\w+?)<(\d+)>", stmt)
    if m:
        rtype, prefix, count = m.group(1), m.group(2), int(m.group(3))
        for k in range(count):
            regs[f"%{prefix}{k}"] = rtype
        return
    m = re.match(r"\.reg\s+\.(\w+)\s+%(\w+)", stmt)
    if m:
        regs[f"%{m.group(2)}"] = m.group(1)


def _parse_instr(stmt: str, lineno: int, loc: str | None = None) -> Instr | None:
    pred = None
    if stmt.startswith("@"):
        m = re.match(r"@(!?%\w+)\s+(.*)", stmt, re.S)
        if not m:
            raise PtxParseError(f"line {lineno}: bad predicate in {stmt!r}")
        pred, stmt = m.group(1), m.group(2).strip()

    parts = stmt.split(None, 1)
    opcode = parts[0]
    operand_str = parts[1] if len(parts) > 1 else ""
    operands = _split_operands(operand_str)
    return Instr(pred=pred, opcode=opcode, operands=operands, line=lineno, loc=loc)


def _split_operands(s: str) -> list[str]:
    """Split operands on commas at bracket depth 0 (so [a+b] stays whole)."""
    ops: list[str] = []
    depth = 0
    cur = ""
    for ch in s:
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        if ch == "," and depth == 0:
            ops.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        ops.append(cur.strip())
    return ops
