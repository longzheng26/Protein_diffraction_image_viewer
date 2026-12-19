"""Synthetic swung-out Bruker dataset generator (for demos and testing).

Port of the core of ``dxtbx-theta/dxtbx_theta/simulate.py``: spot positions
are computed with the *Bruker* frame forward model (beam along +z_b, omega
and 2theta right-handed about (0,-1,0)), so the frames exercise exactly the
geometry this viewer displays.  Without dxtbx, these are pure numpy + the
ported writers.
"""

from __future__ import annotations

import math
import os
import random

import numpy as np

from . import geometry as gm
from .readers import sfrm

__all__ = ["make_demo_dataset"]

DEFAULT_CELL = (40.0, 55.0, 70.0, 71.0, 82.0, 95.0)


def _gaussian_blob(img: np.ndarray, col: float, row: float, sigma: float,
                   amplitude: float) -> None:
    r = int(math.ceil(4 * sigma))
    c0, c1 = int(math.floor(col)) - r, int(math.floor(col)) + r + 1
    r0, r1 = int(math.floor(row)) - r, int(math.floor(row)) + r + 1
    c0c, c1c = max(0, c0), min(img.shape[1], c1)
    r0r, r1r = max(0, r0), min(img.shape[0], r1)
    if c0c >= c1c or r0r >= r1r:
        return
    rr, cc = np.mgrid[r0r:r1r, c0c:c1c]
    g = np.exp(-(((cc - col) ** 2 + (rr - row) ** 2) / (2 * sigma**2)))
    img[r0r:r1r, c0c:c1c] += amplitude * g


def make_demo_dataset(
    outdir: str,
    *,
    cell=DEFAULT_CELL,
    wavelength: float = 0.9796,
    distance_mm: float = 200.0,
    pixel_size_mm: float = 0.1,
    nrows: int = 512,
    ncols: int = 512,
    beam_col_px: float = 256.0,
    beam_row_px: float = 256.0,
    two_theta_deg: float = 12.0,
    n_images: int = 12,
    osc_start: float = 0.0,
    osc_width: float = 1.0,
    exposure_time: float = 0.05,
    d_min: float = 2.0,
    spot_sigma_px: float = 1.6,
    background: float = 20.0,
    noise: float = 4.0,
    intensity_scale: float = 20000.0,
    b_factor: float = 20.0,
    seed: int = 20261219,
    prefix: str = "sim",
    baseline: int = 0,
) -> dict:
    """Write ``n_images`` synthetic .sfrm frames; return the ground truth."""
    os.makedirs(outdir, exist_ok=True)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # random orientation (proper rotation) in the Bruker lab frame
    q, _ = np.linalg.qr(np_rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    ub = q @ gm.reciprocal_basis(cell)

    # random Miller indices within the resolution limit
    hmax = int(math.ceil(max(cell[:3]) / d_min)) + 2
    hkls, seen = [], set()
    tries = 0
    while len(hkls) < 4000 and tries < 400000:
        tries += 1
        h = (rng.randint(-hmax, hmax), rng.randint(-hmax, hmax), rng.randint(-hmax, hmax))
        if h in seen or h == (0, 0, 0):
            continue
        d = gm.d_spacing(cell, h)
        if d < d_min or d > 60.0:
            continue
        seen.add(h)
        hkls.append(h)

    # pre-compute every (omega, col, row, amplitude) observation
    observations = []  # (omega, col, row, amp)
    w_lo, w_hi = osc_start - 1.0, osc_start + n_images * osc_width + 1.0
    for h in hkls:
        d = gm.d_spacing(cell, h)
        s = 1.0 / (2.0 * d)  # sin(theta)/lambda
        amp = intensity_scale * math.exp(-2.0 * b_factor * s * s)
        for w in gm.bragg_omegas(cell, ub, h, wavelength):
            for shift in (-360.0, 0.0, 360.0):
                ww = w + shift
                if w_lo <= ww <= w_hi:
                    pix = gm.pixel_at_omega(wavelength, distance_mm, pixel_size_mm,
                                            beam_col_px, beam_row_px, ub, h, ww,
                                            two_theta_deg)
                    if pix is None:
                        continue
                    col, row = pix
                    if 4 <= col < ncols - 4 and 4 <= row < nrows - 4:
                        observations.append((ww, col, row, amp))

    written = []
    for i in range(n_images):
        omega = osc_start + i * osc_width
        img = np.full((nrows, ncols), background, dtype=np.float64)
        img += np_rng.normal(0.0, noise, size=(nrows, ncols))
        n_spots = 0
        for (ww, col, row, amp) in observations:
            if omega - 0.5 * osc_width <= ww < omega + 0.5 * osc_width:
                # partial polarisation/overlap factor for spots mid-exposure
                _gaussian_blob(img, col, row, spot_sigma_px, amp)
                n_spots += 1
        pixels = np.clip(np.rint(img), 0, None).astype(np.int64)
        name = f"{prefix}_{i + 1:04d}.sfrm"
        path = os.path.join(outdir, name)
        sfrm.write_frame_full(
            path,
            pixels,
            baseline=baseline,
            wavelength=wavelength,
            distance_mm=distance_mm,
            pixel_size_mm=pixel_size_mm,
            beam_col_px=beam_col_px,
            beam_row_px=beam_row_px,
            two_theta_deg=two_theta_deg,
            omega_deg=omega,
            axis_id=2,
            scan_start=osc_start,
            scan_increme=osc_width,
            exposure_time=exposure_time,
            number=i + 1,
            run=1,
        )
        written.append(path)

    return {
        "outdir": outdir,
        "files": written,
        "cell": list(cell),
        "ub": [list(map(float, r)) for r in ub],
        "wavelength": wavelength,
        "distance_mm": distance_mm,
        "two_theta_deg": two_theta_deg,
        "osc_start": osc_start,
        "osc_width": osc_width,
        "n_observations": len(observations),
    }
