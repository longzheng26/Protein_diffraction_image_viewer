"""Command-line entry point.

    python -m app [FILE ...]        GUI viewer (opens FILE or a folder)
    python -m app --info FILE       text report: detector parameters, angles,
                                    geometry maths and per-file checks
    python -m app --selftest        run the full maths verification suite
    python -m app --demo [DIR]      write a synthetic swung-out .sfrm dataset
"""

from __future__ import annotations

import argparse
import os
import sys


def _info(paths):
    from .readers import load_image, supported_extensions
    from .checks import check_file

    failed = 0
    for path in paths:
        try:
            meta, data = load_image(path)
        except Exception as exc:  # noqa: BLE001
            print(f"== {path}: ERROR {exc}")
            failed += 1
            continue
        print("=" * 78)
        print(f"FILE      : {path}")
        print("-" * 78)
        print("DETECTOR PARAMETERS")
        for label, value in meta.detector_rows():
            print(f"  {label:<38s}: {value}")
        print("-" * 78)
        print("ANGLES / SCAN")
        for label, value in meta.angle_rows():
            print(f"  {label:<38s}: {value}")
        print("-" * 78)
        print("GEOMETRY MATHS (formulae shown with numbers)")
        for label, value in meta.geometry_rows():
            print(f"  {label:<38s}: {value}" if label else f"  {value}")
        print("-" * 78)
        print("PER-FILE CHECKS")
        for r in check_file(meta, data):
            print(f"  {r}")
            if not r.ok:
                failed += 1
    return 1 if failed else 0


def _selftest(extra_files):
    from .checks import run_all

    results = run_all(extra_files=extra_files)
    return 0 if all(r.ok for r in results) else 1


def _demo(outdir):
    from .demo import make_demo_dataset

    # 1024 x 1024 @ 0.1 mm = a 102 mm panel; with 2theta = 12 deg and
    # D = 200 mm the swung beam strike sits at col ~681, well on-panel.
    truth = make_demo_dataset(
        outdir, nrows=1024, ncols=1024, beam_col_px=256.0, beam_row_px=256.0
    )
    print(f"wrote {len(truth['files'])} frames to {outdir}")
    print(f"  cell            : {truth['cell']}")
    print(f"  wavelength      : {truth['wavelength']} A")
    print(f"  distance        : {truth['distance_mm']} mm (perpendicular)")
    print(f"  two theta       : {truth['two_theta_deg']} deg (swung out)")
    print(f"  observations    : {truth['n_observations']} spot observations")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="crystal-viewer", description=__doc__)
    ap.add_argument("paths", nargs="*", help="image file(s) or folder to open in the GUI")
    ap.add_argument("--info", nargs="*", metavar="FILE", help="text report mode")
    ap.add_argument("--selftest", action="store_true", help="run the maths verification suite")
    ap.add_argument("--demo", nargs="?", const="demo_data", metavar="DIR", help="generate a synthetic dataset")
    ap.add_argument("--files", nargs="*", default=[], help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest(args.files + [p for p in args.paths if os.path.isfile(p)])
    if args.info is not None:
        paths = args.info or args.paths
        if not paths:
            ap.error("--info needs at least one file")
        return _info(paths)
    if args.demo is not None:
        return _demo(args.demo)

    # GUI
    from .gui import run_gui

    return run_gui(args.paths)


if __name__ == "__main__":
    sys.exit(main())
