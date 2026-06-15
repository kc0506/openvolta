import sys, os, glob, signal, time
from collections import Counter
from volta_mini.kernelbench import load_problem, capture_inductor_ptx, tautology
LEVEL=os.environ.get("KB_LEVEL","1")
L1=f"/tmp2/b10401006/pdp/KernelBench/KernelBench/level{LEVEL}"
class TO(Exception): pass
signal.signal(signal.SIGALRM, lambda s,f:(_ for _ in ()).throw(TO()))

# Problems already measured as intractable to *simulate* — re-running them each
# sweep just burns minutes on the same TIMEOUT. When inductor is forced to emit a
# Triton conv it produces an implicit-GEMM kernel whose per-instruction tensor-core
# bookkeeping (ldmatrix/mma resolved in Python, thousands of times) dominates;
# this is not a symbolic-construction cost, so SymEngine does not help it. We skip
# these and record the known verdict instead of recomputing it.
SKIP = ({n: ("TIMEOUT", "implicit-GEMM conv: per-instruction mma/ldmatrix cost")
         for n in (50, 54, 59, 60, 63, 66, 83)} if LEVEL == "1" else {})

def find(n):
    g=glob.glob(f"{L1}/{n}_*.py"); return g[0] if g else None

def categorize(res):
    if res: return "OK", ""
    r, d = res.reason, res.detail
    if "UnsupportedInstruction" in r:
        if "data-dependent branch" in d: return "DATA_BRANCH", ""
        if "bit-level float" in d: return "BIT_FLOAT(exp)", ""
        op = d.split("opcode")[-1].split("not supported")[0].strip(" ':")[:18] if "opcode" in d else d[:24]
        return "UNSUPPORTED", op
    if "race" in (r + d).lower(): return "DATA_RACE", ""
    if "SimError" in r: return "SIM_ERR", d[:36]
    return "NOT_EQUIV", ""

def sweep_one(n, max_dim=16):
    p=find(n)
    if not p: return "NO_FILE",""
    name=os.path.basename(p)[3:][:30]
    if n in SKIP:
        cat, note = SKIP[n]
        return cat, f"{name} (skipped: {note})"
    try: model, inputs = load_problem(p, max_dim=max_dim)
    except Exception as e: return "LOAD_ERR", type(e).__name__
    ks=None
    for at in (False, True):
        try: signal.alarm(60); ks=capture_inductor_ptx(model, inputs, max_autotune=at); signal.alarm(0)
        except Exception: signal.alarm(0); ks=None
        if ks: break
    if not ks: return "NO_KERNEL", name
    name_, ptx, largs = max(ks,key=lambda kp:len(kp[1].splitlines()))
    try:
        signal.alarm(40); res=tautology(ptx, launch_args=largs); signal.alarm(0)
        cat, det = categorize(res); return cat, f"{name} {det}".strip()
    except TO: signal.alarm(0); return "TIMEOUT", name
    except Exception as e: signal.alarm(0); return "EXC", f"{name}: {type(e).__name__}"

nums=[]
for part in sys.argv[1].split(","):
    if "-" in part: a,b=part.split("-"); nums+=list(range(int(a),int(b)+1))
    else: nums.append(int(part))
c=Counter()
for n in nums:
    t=time.time(); out,det=sweep_one(n); c[out]+=1
    print(f"{n:3d} [{out:14s}] {det}  ({time.time()-t:.0f}s)", flush=True)
print("=== SUMMARY ===", dict(c), flush=True)
