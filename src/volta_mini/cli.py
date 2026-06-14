"""`volta` command-line entry point."""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="volta",
        description="Minimal equivalence checker for ML GPU kernels (CUDA/Triton -> PTX).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("demos", help="run the built-in CUDA<->CUDA example suite")

    p_check = sub.add_parser("check", help="check two CUDA kernel files for equivalence")
    p_check.add_argument("ref", help="reference .cu file")
    p_check.add_argument("opt", help="optimized .cu file")
    p_check.add_argument("--threads", type=int, required=True, help="threads in the CTA")
    p_check.add_argument("--size", type=int, default=None,
                         help="tensor element count (default: --threads)")
    p_check.add_argument(
        "--tensor", action="append", default=[], metavar="NAME:ROLE:N",
        help="optional manual override; one per kernel param in order, e.g. a:in:8")

    args = parser.parse_args(argv)

    if args.cmd == "demos":
        from .examples import run_demos
        return run_demos()

    if args.cmd == "check":
        return _cmd_check(args)
    return 1


def _cmd_check(args) -> int:
    from .checker import check, check_auto
    from .simulator import LaunchConfig, ParamSpec, TensorSpec
    from .toolchain import cuda_file_to_ptx

    ref_ptx = cuda_file_to_ptx(args.ref)
    opt_ptx = cuda_file_to_ptx(args.opt)

    if args.tensor:                       # explicit manual override
        params = []
        for spec in args.tensor:
            name, role, n = spec.split(":")
            params.append(ParamSpec("tensor", TensorSpec(name, role, int(n))))
        res = check(ref_ptx, opt_ptx, LaunchConfig(args.threads, params))
    else:                                 # auto-derive roles from the reference
        res = check_auto(ref_ptx, opt_ptx, args.threads, size=args.size)

    print(res)
    return 0 if res else 1


if __name__ == "__main__":
    sys.exit(main())
