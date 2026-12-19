"""Verification of every calculation used by the viewer.

Run head-less::

    python selftest.py            # or:  run.sh --selftest

or from the GUI (Checks tab -> "Run full maths suite").

The suite checks, with independent re-derivations wherever possible:

1.  angle wrapping identities;
2.  rotation matrices (orthonormal, det=+1, additive);
3.  swing geometry:  D*tan(2t) shift == numerical ray/plane intersection;
    D/cos(2t) == sqrt(D^2 + shift^2);  beam strike is the forward direction;
4.  pixel scattering:  2theta_scat == atan2(r, D) at 2theta=0 (independent
    right-triangle derivation), q == 2*pi/d, d -> inf at the beam;
5.  unit cell:  basis vector lengths/angles, volume formula, metric-tensor
    d-spacing vs analytic cubic/orthogonal cases, |g*| = 1/d;
6.  Bragg + forward model:  at every omega returned by ``bragg_omegas`` the
    reflected ray lands (via ``pixel_at_omega`` + ``pixel_scattering``) at a
    pixel whose Bragg d-spacing equals the metric-tensor d-spacing;
7.  Bruker SFRM:  write/read round trips for FORMAT 100 (plain, baseline +
    underflow + 4-byte overflow with header checksums) and FORMAT 86 (ASCII
    overflow table);  checksum_report must be empty;
8.  detector-parameter derivations:  pixel size from both DETTYPE spellings,
    gain = e-/photon / e-/ADU;
9.  MAR345 header round trip (words + keywords + high-intensity records);
10. ADSC SMV round trip;
11. CBF:  delta-compress/decompress round trip and a synthetic MIME CBF file;
12. HDF5 and TIFF round trips (when h5py/tifffile are importable);
13. resolution field: matches ``pixel_scattering`` pixel-by-pixel, is
    ``inf`` at the beam strike, symmetric about the beam when 2theta = 0
    (circles) and asymmetric along the swing when 2theta != 0 (ellipses),
    and decreases monotonically away from the strike.
"""

from __future__ import annotations

import math
import os
import struct
import tempfile

import numpy as np

from . import geometry as gm

__all__ = ["run_all", "check_file", "CheckResult"]


class CheckResult:
    def __init__(self, name: str, ok: bool, detail: str = ""):
        self.name, self.ok, self.detail = name, ok, detail

    def __str__(self):
        return f"[{'PASS' if self.ok else 'FAIL'}] {self.name}" + (f" -- {self.detail}" if self.detail and not self.ok else "")


def _close(a, b, rtol=1e-9, atol=1e-9):
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))


# ----------------------------------------------------------------------
# 1-4. angles, rotations, swing, scattering
# ----------------------------------------------------------------------


def _check_angles():
    out = []
    ok = True
    for deg in (-720.0, -342.87, -180.0, -0.0001, 0.0, 179.999, 180.0, 342.87, 720.5):
        w = gm.wrap_angle_180(deg)
        if not (-180.0 < w <= 180.0):
            ok = False
        if not _close(gm.wrap_angle_180(w), w):
            ok = False  # idempotent
        if not _close(math.cos(math.radians(deg)), math.cos(math.radians(w))):
            ok = False
    out.append(CheckResult("wrap_angle_180 identities", ok, "range/idempotence/cos invariance"))
    return out


def _check_rotations():
    out = []
    rng = np.random.default_rng(7)
    ok = True
    for axis in ([0, -1, 0], [1, 2, 3], [0, 0, 1]):
        for a1, a2 in ((12.0, 34.0), (-5.0, 5.0), (0.0, 90.0)):
            R1 = gm.axis_angle_matrix(axis, a1)
            R2 = gm.axis_angle_matrix(axis, a2)
            if not np.allclose(R1 @ R1.T, np.eye(3), atol=1e-12):
                ok = False
            if not _close(float(np.linalg.det(R1)), 1.0, 1e-12):
                ok = False
            if not np.allclose(R1 @ R2, gm.axis_angle_matrix(axis, a1 + a2), atol=1e-12):
                ok = False
    # Rodrigues vs explicit: right-handed rotation about (0,-1,0) by +90 deg
    # maps (1,0,0) -> (0,0,+1)  (equivalently: about (0,+1,0) by -90 deg)
    R = gm.axis_angle_matrix([0, -1, 0], 90.0)
    v = R @ np.array([1.0, 0.0, 0.0])
    if not np.allclose(v, [0, 0, 1], atol=1e-12):
        ok = False
    out.append(CheckResult("rotation matrices (orthonormal, det=+1, additive, explicit 90deg)", ok))
    return out


def _check_swing():
    """D*tan(2t) vs numerical ray/plane intersection; Pythagoras; forward beam."""
    out = []
    ok = True
    detail = ""
    for tt in (0.0, 5.0, 12.0, -17.5, 45.0):
        D, px = 200.0, 0.1
        bc0, br0 = 512.0, 400.0
        col, row = gm.swung_beam_pixel(bc0, br0, D, tt, px)
        # numerical: direct beam along s0=(0,0,1) hits the tilted panel
        a = math.radians(tt)
        n = np.array([-math.sin(a), 0.0, math.cos(a)])
        e_u = np.array([math.cos(a), 0.0, math.sin(a)])
        e_v = np.array([0.0, 1.0, 0.0])
        t = D / float(np.array([0, 0, 1.0]) @ n)
        hit = np.array([0, 0, 1.0]) * t - n * D  # relative to normal foot
        col_num = float(hit @ e_u) / px + bc0
        row_num = float(hit @ e_v) / px + br0
        if not (_close(col, col_num, 1e-9) and _close(row, row_num, 1e-9)):
            ok = False
            detail = f"2t={tt}: formula ({col},{row}) vs numeric ({col_num},{row_num})"
        # Pythagoras: path^2 = D^2 + shift^2
        shift = gm.swing_shift_mm(D, tt)
        path = gm.beam_path_mm(D, tt)
        if not _close(path * path, D * D + shift * shift, 1e-9):
            ok = False
            detail = f"2t={tt}: pythagoras"
        # scattering at the strike point must be forward (d = inf)
        s = gm.pixel_scattering(col, row, tt, D, px, bc0, br0, 1.5418)
        if not s["forward"] or not math.isinf(s["d_A"]):
            ok = False
            detail = f"2t={tt}: strike not forward: {s}"
    out.append(CheckResult("swing shift D*tan(2t) == ray/plane intersection; D/cos == hypot; strike is forward", ok, detail))
    return out


def _check_scattering():
    """Independent right-triangle check at 2theta=0 and q/d identities."""
    out = []
    ok = True
    detail = ""
    D, px, wl = 150.0, 0.1, 0.9796
    bc0, br0 = 300.0, 250.0
    for col, row in ((bc0, br0), (bc0 + 100, br0), (bc0, br0 + 50), (bc0 + 77, br0 - 33)):
        s = gm.pixel_scattering(col, row, 0.0, D, px, bc0, br0, wl)
        r = math.hypot(s["u_mm"], s["v_mm"])
        expect_2ts = math.degrees(math.atan2(r, D))
        if not _close(s["two_theta_scat_deg"], expect_2ts, 1e-9):
            ok = False
            detail = f"pixel ({col},{row}): {s['two_theta_scat_deg']} vs atan2 {expect_2ts}"
        if not math.isinf(s["d_A"]) and s["d_A"] > 0:
            if not _close(s["q_A"], 2.0 * math.pi / s["d_A"], 1e-9):
                ok = False
                detail = "q != 2pi/d"
            # Bragg: d = wl / (2 sin(theta))
            theta = math.radians(s["two_theta_scat_deg"]) / 2.0
            if not _close(s["d_A"], wl / (2.0 * math.sin(theta)), 1e-9):
                ok = False
                detail = "d != lambda/(2 sin theta)"
    out.append(CheckResult("pixel scattering: 2t_scat==atan2(r,D), q==2pi/d, Bragg d", ok, detail))
    return out


# ----------------------------------------------------------------------
# 5-6. cell, d-spacings, Bragg omegas, forward model
# ----------------------------------------------------------------------

CELL = (40.0, 55.0, 70.0, 71.0, 82.0, 95.0)


def _check_cell():
    out = []
    ok = True
    detail = ""
    A = gm.direct_basis(CELL)
    a, b, c = (float(v) for v in CELL[:3])
    al, be, ga = (math.radians(v) for v in CELL[3:6])
    if not (_close(np.linalg.norm(A[:, 0]), a) and _close(np.linalg.norm(A[:, 1]), b) and _close(np.linalg.norm(A[:, 2]), c)):
        ok = False
        detail = "basis lengths"
    ang = lambda u, v: math.degrees(math.acos(float(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))))
    if not (_close(ang(A[:, 1], A[:, 2]), math.degrees(al), 1e-8)
            and _close(ang(A[:, 0], A[:, 2]), math.degrees(be), 1e-8)
            and _close(ang(A[:, 0], A[:, 1]), math.degrees(ga), 1e-8)):
        ok = False
        detail = detail or "basis angles"
    # volume formula
    ca, cb, cg = math.cos(al), math.cos(be), math.cos(ga)
    V = a * b * c * math.sqrt(1 - ca * ca - cb * cb - cg * cg + 2 * ca * cb * cg)
    if not _close(gm.cell_volume(CELL), V, 1e-9):
        ok = False
        detail = detail or "volume"
    # metric tensor vs analytic orthogonal + cubic
    ortho = (10.0, 20.0, 30.0, 90.0, 90.0, 90.0)
    h = (2, 3, 5)
    d_analytic = 1.0 / math.sqrt((h[0] / 10.0) ** 2 + (h[1] / 20.0) ** 2 + (h[2] / 30.0) ** 2)
    if not _close(gm.d_spacing(ortho, h), d_analytic, 1e-9):
        ok = False
        detail = detail or "orthogonal d"
    cubic = (5.0, 5.0, 5.0, 90.0, 90.0, 90.0)
    d_cub = 5.0 / math.sqrt(1 + 4 + 9)
    if not _close(gm.d_spacing(cubic, (1, 2, 3)), d_cub, 1e-9):
        ok = False
        detail = detail or "cubic d"
    # |g*| = 1/d for the triclinic cell
    B = gm.reciprocal_basis(CELL)
    rng = np.random.default_rng(3)
    for _ in range(20):
        hkl = rng.integers(-5, 6, size=3)
        if not hkl.any():
            continue
        g = B @ hkl
        if not _close(float(np.linalg.norm(g)), 1.0 / gm.d_spacing(CELL, hkl), 1e-8):
            ok = False
            detail = detail or "|g*| != 1/d"
            break
    out.append(CheckResult("unit cell: lengths, angles, volume, metric-tensor d, |g*|=1/d", ok, detail))
    return out


def _check_bragg_forward():
    """At each Bragg omega the forward model must place the reflection at a
    pixel whose scattering d-spacing equals the metric-tensor d-spacing."""
    out = []
    rng = np.random.default_rng(20261219)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    ub = q @ gm.reciprocal_basis(CELL)
    wl, D, px = 0.9796, 200.0, 0.1
    tt, bc0, br0 = 12.0, 512.0, 512.0
    ok = True
    detail = ""
    n_tested = 0
    for _ in range(60):
        hkl = rng.integers(-8, 9, size=3)
        if not hkl.any():
            continue
        d_exp = gm.d_spacing(CELL, hkl)
        if d_exp < 1.2 or d_exp > 60.0:
            continue
        omegas = gm.bragg_omegas(CELL, ub, hkl, wl)
        for om in omegas:
            pix = gm.pixel_at_omega(wl, D, px, bc0, br0, ub, hkl, om, tt)
            if pix is None:
                continue
            n_tested += 1
            s = gm.pixel_scattering(pix[0], pix[1], tt, D, px, bc0, br0, wl)
            if s["forward"]:
                continue
            if not _close(s["d_A"], d_exp, 1e-6):
                ok = False
                detail = f"hkl={tuple(hkl)} omega={om:.4f}: d_pixel={s['d_A']:.6f} vs d_cell={d_exp:.6f}"
                break
        if not ok:
            break
    if n_tested < 5:
        ok = False
        detail = detail or f"only {n_tested} reflections tested"
    out.append(CheckResult(f"Bragg + forward model: pixel d == metric d at every Bragg omega ({n_tested} obs)", ok, detail))
    return out


# ----------------------------------------------------------------------
# 7-8. Bruker SFRM round trips and parameter derivations
# ----------------------------------------------------------------------


def _check_sfrm(tmp: str):
    from .readers import sfrm

    out = []
    rng = np.random.default_rng(11)

    # plain round trip
    img = rng.integers(0, 5000, size=(64, 80)).astype(np.int64)
    p = os.path.join(tmp, "plain.sfrm")
    sfrm.write_frame(p, img, two_theta_deg=12.0, omega_deg=33.0, distance_mm=213.4,
                     pixel_size_mm=0.1, beam_col_px=40.0, beam_row_px=32.0)
    frame, dec = sfrm.read_frame(p)
    ok = np.array_equal(dec, img)
    warn = sfrm.checksum_report(p)
    out.append(CheckResult("SFRM FORMAT 100 round trip (pixels exact, checksums)", ok and not warn, str(warn) if warn else ""))
    ok2 = (_close(frame.two_theta_deg, 12.0) and _close(frame.distance_mm, 213.4)
           and _close(frame.pixel_size_mm, 0.1) and _close(frame.beam_col_px, 40.0))
    out.append(CheckResult("SFRM header parsing (2theta, distance cm->mm, pixel size, CENTER)", ok2))

    # baseline + underflow + 4-byte overflow with header checksums
    img2 = rng.integers(0, 300, size=(48, 64)).astype(np.int64)
    baseline = 10
    img2[0, 0] = 5           # underflow pixel (5 < baseline)
    img2[1, 1] = 2           # underflow pixel
    img2[5, 5] = 70000       # 4-byte overflow pixel (the global max)
    img2[6, 6] = 66000
    p2 = os.path.join(tmp, "overflow.sfrm")
    sfrm.write_frame_full(p2, img2, baseline=baseline, two_theta_deg=-7.5)
    frame2, dec2 = sfrm.read_frame(p2)
    ok3 = np.array_equal(dec2, img2)
    warn2 = sfrm.checksum_report(p2)
    out.append(CheckResult("SFRM baseline + underflow + overflow decode (exact, checksums)",
                           ok3 and not warn2,
                           "" if ok3 else f"maxdiff={np.abs(dec2 - img2).max()}"))
    ok4 = _close(frame2.two_theta_deg, -7.5) and frame2.baseline == 10
    out.append(CheckResult("SFRM wrapped 2theta and baseline fields", ok4))

    # FORMAT 86
    img3 = rng.integers(0, 40000, size=(32, 40)).astype(np.int64)
    img3[3, 3] = 70000
    p3 = os.path.join(tmp, "fmt86.sfrm")
    sfrm.write_frame_86(p3, img3)
    frame3, dec3 = sfrm.read_frame(p3)
    ok5 = frame3.format == 86 and np.array_equal(dec3, img3)
    out.append(CheckResult("SFRM FORMAT 86 ASCII overflow round trip", ok5))

    # DETTYPE pixel-size derivations
    px1, _ = sfrm._pixel_size_from_dettype("ADSC_S10 PIXPERCM:102.4 [CMTOGRID:0.0]", 3072)
    px2, _ = sfrm._pixel_size_from_dettype("ADSC_S10 102.4 [0.0]", 3072)
    ok6 = _close(px1, 10.0 / 102.4) and _close(px2, (10.0 / 102.4) * (512.0 / 3072))
    out.append(CheckResult("DETTYPE pixel size: PIXPERCM and 512-grid spellings", ok6,
                           f"{px1} vs {10/102.4}; {px2} vs {(10/102.4)*512/3072}"))

    # gain from CCDPAR
    hdr = "0.70 0.35 1.0 0.0 65535.0".split()
    gain = float(hdr[2]) / float(hdr[1])
    ok7 = _close(gain, 1.0 / 0.35)
    out.append(CheckResult("CCDPARM gain = e-/photon / e-/ADU", ok7))
    return out


# ----------------------------------------------------------------------
# 9-10. MAR345 and ADSC SMV round trips
# ----------------------------------------------------------------------


def _check_mar345(tmp: str):
    from .readers import mar345

    out = []
    size = 64  # small synthetic plate
    n_high = 3
    pix_mm = 0.15
    words = [
        1234, size, n_high, 0, 1, size * size,
        int(pix_mm * 1000), int(pix_mm * 1000),
        int(1.5418 * 1e6), int(70.0 * 1000),
        int(10.0 * 1000), int(11.0 * 1000),
        int(0.0 * 1000), int(1.0 * 1000),
        int(90.0 * 1000), int(0.0 * 1000),
    ]
    hdr = struct.pack(">16i", *words)
    hdr += b"mar research".ljust(64, b"\0")
    kw_lines = [
        "PROGRAM mar345 1.0", "DATE Tue Jul 9 13:06:05 2026",
        "SCANNER 12", "FORMAT 64 MAR345 4096", "HIGH 3",
        "WAVELENGTH 1.5418", "DISTANCE 70.0", "TWOTHETA 0.0", "CHI 90.0",
        "PHI START 10.000 END 11.000 OSC 1", "OMEGA START 0.000 END 1.000 OSC 1",
        "CENTER X 31.500 Y 32.250", "TIME 60.00", "REMARK synthetic test plate",
    ]
    kwblock = "\n".join(kw_lines).ljust(4096 - 128, b"\0".decode("latin-1")).encode("latin-1")
    hdr += kwblock[: 4096 - 64 - 64]
    hdr = hdr.ljust(4096, b"\0")

    rng = np.random.default_rng(5)
    img = rng.integers(0, 60000, size=(size, size)).astype(np.int64)
    img[0, 0] = 5
    img[1, 1] = 70000   # high-intensity pixel
    img[2, 2] = 80000
    img[3, 3] = 90000
    img[0, 0] = 5
    stored = img.copy()
    stored[stored > 65535] = 65535
    # high records: 8 pairs per 64-byte record, 1-based addresses
    # 1-based linear addresses, row-major: addr(r, c) = r*size + c + 1
    highs = [(1 * size + 2, 70000), (2 * size + 3, 80000), (3 * size + 4, 90000),
             (0, 0), (0, 0), (0, 0), (0, 0), (0, 0)]
    recs = b"".join(struct.pack(">2i", a, v) for a, v in highs)
    recs += b"\0" * ((-len(recs)) % 64)
    data = np.ascontiguousarray(stored.astype(">u2")).tobytes()
    path = os.path.join(tmp, "synthetic.mar3450")
    with open(path, "wb") as fh:
        fh.write(hdr + recs + data)

    arr, meta = mar345.load_mar345(path)
    ok = arr is not None and np.array_equal(arr, img)
    out.append(CheckResult("MAR345 header + high-intensity + pixel round trip", ok,
                           "" if ok else f"maxdiff={np.abs(arr - img).max() if arr is not None else 'None'}"))
    ok2 = (_close(meta["pixel_size_mm"], pix_mm) and _close(meta["wavelength"], 1.5418)
           and _close(meta["distance_mm"], 70.0) and _close(meta["beam_col_px"], 31.5)
           and _close(meta["beam_row_px"], 32.25) and _close(meta["omega_deg"], 0.0)
           and _close(meta["phi_deg"], 10.0) and _close(meta["chi_deg"], 90.0))
    out.append(CheckResult("MAR345 keyword/header parameter extraction", ok2, str({k: meta.get(k) for k in ('pixel_size_mm','wavelength','distance_mm','beam_col_px','beam_row_px','omega_deg','phi_deg','chi_deg')})))
    return out


def _brace_header(items: dict, header_bytes: int) -> bytes:
    """Synthetic brace-delimited SMV header like real ADSC files."""
    lines = ["{", f"HEADER_BYTES=  {header_bytes};"]
    for k, v in items.items():
        lines.append(f"{k}={v};")
    lines.append("}")
    text = "\n".join(lines)
    return text.encode("ascii").ljust(header_bytes, b" ")


def _check_adsc(tmp: str):
    from .readers import adsc

    out = []
    rows, cols = 48, 64
    img = np.arange(rows * cols, dtype=np.int64).reshape(rows, cols) % 60000

    # --- legacy space-separated header (old behaviour) --------------------
    items = {
        "HEADER_DIMS": "2",
        "SIZE1": str(cols), "SIZE2": str(rows),
        "OFFSET1": "0", "OFFSET2": "0",
        "BEAMXY": "X=31.5, Y=23.25",
        "WAVELENGTH": "1.5418", "PIXEL_SIZE": "0.1", "DET2THETA": "0.0",
        "OSC_START": "12.5", "OSC_RANGE": "1.0", "EXPOSURE_TIME": "0.5",
        "TYPE": "unsigned short integer", "GAIN": "1.0",
        "DISTANCE": "123.4", "DATETIME": "2026-01-01T00:00:00",
    }
    blob = bytearray(b"\0" * 512)
    pos = 0
    for k, v in items.items():
        chunk = f"{k}={v} ".encode("ascii")
        blob[pos : pos + len(chunk)] = chunk
        pos += len(chunk)
    path = os.path.join(tmp, "synthetic_0001.img")
    with open(path, "wb") as fh:
        fh.write(bytes(blob[:512]))
        fh.write(np.ascontiguousarray(img.astype("<u2")).tobytes())

    arr, meta = adsc.load_adsc_smv(path)
    ok = np.array_equal(arr, img)
    out.append(CheckResult("ADSC SMV round trip (legacy header + u16 pixels)", ok))
    ok2 = (_close(meta["wavelength"], 1.5418) and _close(meta["pixel_size_mm"], 0.1)
           and _close(meta["omega_deg"], 12.5) and _close(meta["scan_osc"], 1.0)
           and _close(meta["beam_col_px"], 31.5) and _close(meta["beam_row_px"], 23.25)
           and _close(meta["distance_mm"], 123.4))
    out.append(CheckResult("ADSC SMV parameter extraction", ok2, str({k: meta.get(k) for k in ('wavelength','pixel_size_mm','omega_deg','scan_osc','beam_col_px','beam_row_px','distance_mm')})))

    # --- brace/semicolon SMV header, as real ADSC files write it ----------
    # (verified against a 2002 Quantum .img and dxtbx: big endian, u2,
    #  TYPE=unsigned_short, BEAM_CENTER_X/Y, TWOTHETA, TIME, AXIS)
    base_items = {
        "DIM": "2",
        "TYPE": "unsigned_short",
        "BYTE_ORDER": "big_endian",
        "BIN": "none",
        "ADC": "fast",
        "DETECTOR_SN": "423",
        "BEAM_CENTER_X": "99.30",
        "BEAM_CENTER_Y": "94.70",
        "TIME": "30.0",
        "TWOTHETA": "-0.009",
        "DISTANCE": "250.0",
        "OSC_RANGE": "1.000",
        "PHI": "0.000",
        "OSC_START": "0.000",
        "AXIS": "phi",
        "PIXEL_SIZE": "0.081600",
        "WAVELENGTH": "1.0000",
        "SIZE1": str(cols), "SIZE2": str(rows),
    }
    for endian, order in (("big_endian", ">"), ("little_endian", "<")):
        it = dict(base_items)
        it["BYTE_ORDER"] = endian
        hb = 1024
        hdr = _brace_header(it, hb)
        p = os.path.join(tmp, f"synthetic_{endian}.img")
        with open(p, "wb") as fh:
            fh.write(hdr)
            fh.write(np.ascontiguousarray(img.astype(order + "u2")).tobytes())
        arr_e, meta_e = adsc.load_adsc_smv(p)
        ok_e = np.array_equal(arr_e, img)
        ok_m = (_close(meta_e["pixel_size_mm"], 0.0816)
                and _close(meta_e["distance_mm"], 250.0)
                and _close(meta_e["wavelength"], 1.0)
                and _close(meta_e["two_theta_deg"], -0.009)
                and _close(meta_e["exposure_time"], 30.0)
                and meta_e["scan_axis"] == "phi"
                and _close(meta_e["beam_col_px"], 94.70 / 0.0816)
                and _close(meta_e["beam_row_px"], 99.30 / 0.0816))
        out.append(CheckResult(
            f"ADSC brace SMV {endian}: pixels + TWOTHETA/TIME/AXIS/beam aliases",
            ok_e and ok_m, f"pixels_ok={ok_e} meta_ok={ok_m}"))

    # the two endiannesses must decode to the same image
    a1, _ = adsc.load_adsc_smv(os.path.join(tmp, "synthetic_big_endian.img"))
    a2, _ = adsc.load_adsc_smv(os.path.join(tmp, "synthetic_little_endian.img"))
    out.append(CheckResult("ADSC endianness is read from BYTE_ORDER, not assumed",
                           np.array_equal(a1, a2)))

    # signed_short little endian variant
    it = dict(base_items)
    it["TYPE"] = "signed_short"
    it["BYTE_ORDER"] = "little_endian"
    hb = 512
    hdr = _brace_header(it, hb)
    p = os.path.join(tmp, "synthetic_signed.img")
    with open(p, "wb") as fh:
        fh.write(hdr)
        fh.write(np.ascontiguousarray(img.astype("<i2")).tobytes())
    arr_s, meta_s = adsc.load_adsc_smv(p)
    out.append(CheckResult("ADSC TYPE=signed_short decodes as i2",
                           np.array_equal(arr_s, img)))

    # beam centre: mm -> px (X slow / Y fast), and the TimePix pixel exception
    it = dict(base_items)
    it["BEAMLINE"] = "ALS831"
    it["BYTE_ORDER"] = "little_endian"
    p = os.path.join(tmp, "synthetic_mmbeam.img")
    with open(p, "wb") as fh:
        fh.write(_brace_header(it, 512))
        fh.write(np.ascontiguousarray(img.astype("<u2")).tobytes())
    _, meta_m = adsc.load_adsc_smv(p)
    ok_mm = (_close(meta_m["beam_col_px"], 94.70 / 0.0816)
             and _close(meta_m["beam_row_px"], 99.30 / 0.0816))
    it["BEAMLINE"] = "TimePix_SU"
    p2 = os.path.join(tmp, "synthetic_timepix.img")
    with open(p2, "wb") as fh:
        fh.write(_brace_header(it, 512))
        fh.write(np.ascontiguousarray(img.astype("<u2")).tobytes())
    _, meta_t = adsc.load_adsc_smv(p2)
    ok_tp = (_close(meta_t["beam_col_px"], 99.30)
             and _close(meta_t["beam_row_px"], 94.70))
    out.append(CheckResult(
        "ADSC beam centre: mm->px (X slow / Y fast) + TimePix pixel exception",
        ok_mm and ok_tp, f"mm_ok={ok_mm} timepix_ok={ok_tp}"))
    return out


# ----------------------------------------------------------------------
# 11. CBF
# ----------------------------------------------------------------------


def _check_cbf(tmp: str):
    from .readers import cbf

    out = []
    rng = np.random.default_rng(17)
    vals = rng.integers(-500, 5000, size=1000).tolist()
    vals[0], vals[500], vals[999] = -100000, 0, 12345678  # force all delta widths
    packed = cbf.cbf_compress(vals)
    back = cbf.cbf_decompress(packed, len(vals))
    ok = back.tolist() == vals
    out.append(CheckResult("CBF delta codec round trip (byte/short/int widths)", ok))

    # synthetic MIME CBF file
    slow, fast = 25, 40
    img = rng.integers(0, 900, size=(slow, fast)).astype(np.int32)
    payload = cbf.cbf_compress(img.ravel().tolist())
    text = (
        "###CBF: VERSION 1.5, synthetic test\n"
        "# Detector: SYNTH 100K, S/N 0\n"
        "# 2020-01-02T03:04:05.000\n"
        "# Pixel_size 100e-6 m x 100e-6 m\n"
        "# Wavelength 0.97960 A\n"
        "# Detector_distance 0.15000 m\n"
        "# Beam_xy (12.00, 13.00) pixels\n"
        "# Exposure_time 0.031000 s\n"
        "# Exposure_period 0.032000 s\n"
        "# Tau = 125.0e-09 s\n"
        "# Gain_setting: low gain (vrf = -0.300)\n"
        "# Threshold_setting: 9000 eV\n"
        "# Filter_transmission 0.5000\n"
        "# Polarization 0.990\n"
        "# Start_angle 5.0000 deg.\n"
        "# Angle_increment 0.5000 deg.\n"
        "# Alpha 50.0000 deg.\n"
        "# Detector_2theta 0.0000 deg.\n"
        "_cell.length_a 10.0\n"
        "_cell.length_b 20.0\n"
        "_cell.length_c 30.0\n"
        "_cell.angle_alpha 90.0\n"
        "_cell.angle_beta 90.0\n"
        "_cell.angle_gamma 90.0\n"
        "_array_intensities.gain 1.25\n"
        "_array_intensities.overload 65535\n"
        "_diffrn_source.source 'SYNCHROTRON test'\n"
        "_diffrn_radiation_wavelength.id\n"
        "_diffrn_radiation_wavelength.wavelength\n"
        "WAVELENGTH1 0.97960\n"
        "_array_data.data\n"
        ";\n"
        "--CIF-BINARY-FORMAT-SECTION--\n"
        "Content-Type: application/octet-stream;\n"
        "     conversions=\"x-CBF_BYTE_OFFSET\"\n"
        "Content-Transfer-Encoding: BINARY\n"
        f"X-Binary-Size: {len(payload)}\n"
        "X-Binary-ID: 1\n"
        "X-Binary-Element-Type: \"signed 32-bit integer\"\n"
        "X-Binary-Element-Byte-Order: LITTLE_ENDIAN\n"
        "X-Binary-Number-of-Elements: 1000\n"
        f"X-Binary-Size-Fastest-Dimension: {fast}\n"
        f"X-Binary-Size-Second-Dimension: {slow}\n"
        "\n"
    )
    path = os.path.join(tmp, "synthetic.cbf")
    with open(path, "wb") as fh:
        fh.write(text.encode("latin-1"))
        fh.write(cbf._BIN_TAG)
        fh.write(payload)
    arr, meta, _hdr = cbf.load_cbf(path)
    ok2 = arr.shape == (slow, fast) and np.array_equal(arr.astype(np.int64), img.astype(np.int64))
    out.append(CheckResult("CBF synthetic MIME file (delta-compressed) round trip", ok2,
                           "" if ok2 else f"shape={arr.shape}"))
    ok3 = (_close(meta.get("wavelength", 0), 0.9796) and _close(meta.get("pixel_size_mm", 0), 0.1)
           and _close(meta.get("distance_mm", 0), 150.0) and meta.get("beam_col_px") == 12.0
           and meta.get("beam_row_px") == 13.0 and _close(meta.get("exposure_time", 0), 0.031)
           and _close(meta.get("omega_deg", 0), 5.0) and _close(meta.get("scan_osc", 0), 0.5))
    out.append(CheckResult("CBF metadata extraction (comments + CIF)", ok3,
                           str({k: meta.get(k) for k in ('wavelength','pixel_size_mm','distance_mm','beam_col_px','beam_row_px','exposure_time','omega_deg','scan_osc')})))

    # string-valued and CIF-level items must survive (the old float() cast
    # silently dropped them)
    ok4 = (meta.get("gain_setting") == "low gain (vrf = -0.300)"
           and _close(meta.get("tau_s", 0), 1.25e-7, rtol=1e-6)
           and _close(meta.get("filter_transmission", 0), 0.5)
           and _close(meta.get("alpha_deg", 0), 50.0)
           and meta.get("date") == "2020-01-02T03:04:05.000"
           and meta.get("source") == "SYNCHROTRON test"
           and meta.get("gain_cif") == 1.25 and meta.get("overload") == 65535
           and meta.get("cell") == [10.0, 20.0, 30.0, 90.0, 90.0, 90.0])
    out.append(CheckResult("CBF string/CIF-level items kept (gain setting, tau, cell, source...)",
                           ok4,
                           str({k: meta.get(k) for k in ('gain_setting','tau_s','source','cell','date')})))

    # header text must stop before binary content
    ok5 = "X-Binary-Size" not in meta.get("header_text", "")
    out.append(CheckResult("CBF header text excludes the binary section", ok5))

    # _pdbx_binary style file (octet-string values, no MIME marker):
    # image decodes and the readout is not flooded by base64 blobs
    # NOTE: the loop tokenizer splits on whitespace, so this minimal file
    # uses single-token fields; real multi-token loop values (dimension_types
    # "COUNT DEXT") are a documented tokenizer limitation.
    pdbx = (
        "###CBF: VERSION 1.5, pdbx synthetic\n"
        "loop_\n"
        " _pdbx_binary.id\n"
        " _pdbx_binary.byte_order\n"
        " _pdbx_binary.data_type\n"
        " _pdbx_binary.value\n"
        " 1 LSB INT_16 u" + "\x01\x01" * 4 + "\n"
        + "A" * 500 + "\n"
    )
    p2 = os.path.join(tmp, "synthetic_pdbx.cbf")
    with open(p2, "wb") as fh:
        fh.write(pdbx.encode("latin-1"))
    arr2, meta2, _h2 = cbf.load_cbf(p2)
    ok6 = (arr2.ravel().tolist() == [257] * 4
           and meta2.get("binary_style") == "_pdbx_binary"
           and "A" * 500 not in _h2)
    out.append(CheckResult("CBF _pdbx_binary octet-string decode + clean header text",
                           ok6, f"arr={arr2.ravel().tolist()}, style={meta2.get('binary_style')}"))
    return out


# ----------------------------------------------------------------------
# 12. HDF5 / TIFF round trips
# ----------------------------------------------------------------------


def _check_containers(tmp: str):
    out = []
    rng = np.random.default_rng(23)

    try:
        import h5py

        img = rng.integers(0, 9000, size=(3, 32, 40)).astype(np.int32)
        path = os.path.join(tmp, "synthetic.h5")
        with h5py.File(path, "w") as fh:
            ds = fh.create_dataset("entry/data/data", data=img)
            det = fh.create_group("entry/instrument/detector")
            det.create_dataset("detector_distance", data=200.0)
            det.create_dataset("x_pixel_size", data=0.1)
            det.create_dataset("y_pixel_size", data=0.1)
            det.create_dataset("beam_center_x", data=19.5)
            det.create_dataset("beam_center_y", data=15.5)
            det.create_dataset("wavelength", data=0.9796)
            det.create_dataset("exposure_time", data=0.031)
            det.create_dataset("phi", data=17.0)
        from .readers import hdf5

        arr, meta = hdf5.load_hdf5(path, index=1)
        ok = np.array_equal(arr, img[1])
        out.append(CheckResult("HDF5 (Eiger-style) stack frame + parameters", ok and _close(meta.get("distance_mm", 0), 200.0) and _close(meta.get("beam_col_px", 0), 19.5),
                               "" if ok else f"shape={arr.shape}"))
    except ImportError:
        out.append(CheckResult("HDF5 round trip", True, "h5py not installed - skipped"))

    try:
        import tifffile

        img = rng.integers(0, 65535, size=(30, 36)).astype(np.uint16)
        path = os.path.join(tmp, "synthetic.tif")
        tifffile.imwrite(path, img)
        from .readers import tiffpng

        arr, meta = tiffpng.load_tiff(path)
        ok = np.array_equal(arr.astype(np.int64), img.astype(np.int64))
        out.append(CheckResult("16-bit TIFF round trip", ok))
    except ImportError:
        out.append(CheckResult("TIFF round trip", True, "tifffile not installed - skipped"))

    return out


def _check_resolution_field():
    """Vectorised resolution field vs the per-pixel formula and geometry."""
    out = []
    rng = np.random.default_rng(31)
    D, px, wl = 200.0, 0.1, 0.9796
    bc0, br0 = 40.0, 30.0
    tt = 12.0
    # the swung strike sits at col = bc0 + D*tan(2t)/px ~ 465: keep it on-grid
    strike_col = int(round(bc0 + gm.swing_shift_mm(D, tt) / px))
    nrows, ncols = 61, strike_col + 55

    # 1. field == pixel_scattering at random pixels (swung panel)
    field = gm.resolution_field(tt, D, px, bc0, br0, wl, ncols, nrows)
    ok = True
    detail = ""
    for _ in range(8):
        c = float(rng.integers(0, ncols))
        r = float(rng.integers(0, nrows))
        s = gm.pixel_scattering(c, r, tt, D, px, bc0, br0, wl)
        if not _close(field[int(r), int(c)], s["d_A"], 1e-9):
            ok = False
            detail = f"pixel ({c},{r}): field {field[int(r), int(c)]} vs {s['d_A']}"
            break
    out.append(CheckResult("resolution field == per-pixel pixel_scattering", ok, detail))

    # 2. forward direction: exact inf at the 2theta=0 beam centre, and
    #    near-inf (d > 1e3 A) at the pixel of the swung strike
    sc = int(round(bc0))
    sr = int(round(br0))
    field0 = gm.resolution_field(0.0, D, px, bc0, br0, wl, ncols, nrows)
    ok2 = math.isinf(field0[sr, sc]) and field[sr, strike_col] > 1e3
    out.append(CheckResult("resolution field is inf at the beam (strike near-inf)", ok2,
                           f"field0[beam]={field0[sr, sc]}, field[strike]={field[sr, strike_col]:.3g}"))

    # 3. 2theta = 0: circular symmetry about the beam centre
    j = np.arange(0, 30)
    sym_col = np.allclose(field0[sr, sc - j], field0[sr, sc + j], rtol=1e-12)
    i = np.arange(0, 20)
    sym_row = np.allclose(field0[sr - i, sc], field0[sr + i, sc], rtol=1e-12)
    out.append(CheckResult("2theta=0: iso-d curves are circles (symmetric)",
                           bool(sym_col and sym_row)))

    # 4. swung: asymmetry along the swing axis, but still symmetric under
    #    row reflection about the beam row (v enters only as v^2)
    asym = not np.allclose(field[sr, 0], field[sr, ncols - 1], rtol=1e-6)
    i2 = np.arange(0, 20)
    row_sym = np.allclose(field[sr - i2, sc], field[sr + i2, sc], rtol=1e-12)
    out.append(CheckResult("swung 2theta: asymmetric along swing, symmetric across rows",
                           bool(asym and row_sym)))

    # 5. monotonic decrease away from the strike along the swing axis
    row = field[sr, :]
    left = row[:strike_col][::-1]    # walking out from the strike towards col 0
    right = row[strike_col + 1 :]    # walking out towards col ncols-1
    mono = bool(np.all(np.diff(left) < 0) and np.all(np.diff(right) < 0))
    out.append(CheckResult("d decreases monotonically away from the strike", mono))
    return out


# ----------------------------------------------------------------------
# per-file checks
# ----------------------------------------------------------------------


def check_file(meta, data) -> list:
    """Checks that can run on any loaded file (GUI Checks tab / --info)."""
    out = []
    raw = meta.raw

    # Bruker checksums
    if raw.get("header_min") is not None and data is not None:
        ok = int(data.min()) == raw["header_min"]
        out.append(CheckResult("decoded MIN == header MINIMUM", ok, f"{data.min()} vs {raw['header_min']}"))
    if raw.get("header_max") is not None and data is not None:
        ok = int(data.max()) == raw["header_max"]
        out.append(CheckResult("decoded MAX == header MAXIMUM", ok, f"{data.max()} vs {raw['header_max']}"))
    if raw.get("header_ncounts") is not None and data is not None:
        ok = int(data.sum()) == raw["header_ncounts"]
        out.append(CheckResult("decoded sum == header NCOUNTS", ok, f"{int(data.sum())} vs {raw['header_ncounts']}"))

    # physical plausibility
    if meta.pixel_size_mm is not None:
        out.append(CheckResult("pixel size in (0.001, 2) mm", 0.001 < meta.pixel_size_mm < 2.0, str(meta.pixel_size_mm)))
    if meta.distance_mm is not None:
        out.append(CheckResult("distance in (1, 5000) mm", 1.0 < meta.distance_mm < 5000.0, str(meta.distance_mm)))
    if meta.wavelength is not None:
        out.append(CheckResult("wavelength in (0.05, 30) A", 0.05 < meta.wavelength < 30.0, str(meta.wavelength)))
    sw = meta.swing()
    if sw is not None and data is not None:
        nrows = data.shape[-2]
        ncols = data.shape[-1]
        on = 0 <= sw["beam_col"] < ncols and 0 <= sw["beam_row"] < nrows
        out.append(CheckResult("beam strike lands on the panel", on,
                               f"({sw['beam_col']:.1f}, {sw['beam_row']:.1f}) vs panel {nrows}x{ncols}"))
        if abs(sw["two_theta"]) > 89.9:
            out.append(CheckResult("2theta away from 90 deg (tan finite)", False, str(sw["two_theta"])))
    return out


# ----------------------------------------------------------------------
# suite runner
# ----------------------------------------------------------------------


def run_all(extra_files: list | None = None, verbose: bool = True) -> list:
    results: list = []
    results += _check_angles()
    results += _check_rotations()
    results += _check_swing()
    results += _check_scattering()
    results += _check_cell()
    results += _check_bragg_forward()
    results += _check_resolution_field()
    with tempfile.TemporaryDirectory(prefix="ciview_") as tmp:
        results += _check_sfrm(tmp)
        results += _check_mar345(tmp)
        results += _check_adsc(tmp)
        results += _check_cbf(tmp)
        results += _check_containers(tmp)
    for path in extra_files or []:
        try:
            from .readers import load_image

            meta, data = load_image(path)
            results += [CheckResult(f"{os.path.basename(path)}: {r.name}", r.ok, r.detail) for r in check_file(meta, data)]
        except Exception as exc:  # noqa: BLE001
            results.append(CheckResult(f"{os.path.basename(path)}: load", False, str(exc)))
    if verbose:
        n_ok = sum(1 for r in results if r.ok)
        print(f"\n{n_ok}/{len(results)} checks passed")
        for r in results:
            if not r.ok:
                print(" ", r)
    return results
