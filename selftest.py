#!/usr/bin/env python3
"""Head-less verification of every calculation used by the viewer.

Usage::

    python selftest.py                 # full suite
    python selftest.py file1.cbf ...   # suite + per-file checks on real data

Exit code 0 = all checks passed.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.checks import run_all  # noqa: E402


def main() -> int:
    extra = [p for p in sys.argv[1:] if os.path.isfile(p)]
    print("Crystal Image Viewer - maths verification suite")
    print("=" * 60)
    results = run_all(extra_files=extra, verbose=False)
    width = max(len(r.name) for r in results)
    for r in results:
        print(f"{r.name:<{width}s}  {'PASS' if r.ok else 'FAIL'}" + (f"   [{r.detail}]" if r.detail and not r.ok else ""))
    n_ok = sum(1 for r in results if r.ok)
    print("=" * 60)
    print(f"{n_ok}/{len(results)} checks passed")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
