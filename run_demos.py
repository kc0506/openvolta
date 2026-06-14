#!/usr/bin/env python3
"""Run the built-in CUDA<->CUDA demo suite.  Equivalent to `volta demos`.

    uv run run_demos.py
"""
import sys

from volta_mini.examples import run_demos

if __name__ == "__main__":
    sys.exit(run_demos())
