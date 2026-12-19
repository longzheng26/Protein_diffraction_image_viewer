"""ADSC SMV / IMG reader (Quantum-315/350M era and successors).

The SMV header is a block (512 bytes in the classic layout, sometimes more)
of ``KEY=value`` pairs separated by spaces; some values contain spaces
(e.g. ``BEAMXY X=..., Y=...``).  Items are located by scanning for
``NAME=`` tokens and taking everything up to the next token as the value --
the same robust approach dxtbx uses for its SMV formats.

Data follows the header as a flat array; the element type comes from the
``TYPE`` item ("unsigned short integer", "signed short integer", "signed
8-bit integer", "unsigned 8-bit integer", "signed 32-bit integer", float).

Note on conventions: dxtbx maps SMV beam coordinates through the Mosflm
frame (``beam_centre = (BEAM_CENTER_Y, BEAM_CENTER_X)`` with fast axis +x).
This viewer displays the raw header values as (col, row) = (X, Y) and marks
the Mosflm-frame mapping in the notes, exactly as the header states them.
"""

from __future__ import annotations

import os
import re

import numpy as np

__all__ = ["is_adsc_smv", "load_adsc_smv"]

# Keys are >= 2 characters so that "X=..., Y=..." inside a BEAMXY value is
# not mistaken for a header item.
_KEY_RE = re.compile(rb"[A-Z][A-Z0-9_]{1,}=")

_TYPE_MAP = {
    "unsigned short integer": "<u2",
    "unsigned short": "<u2",
    "unsigned 16-bit integer": "<u2",
    "signed short integer": "<i2",
    "signed 16-bit integer": "<i2",
    "signed 8-bit integer": "<i1",
    "unsigned 8-bit integer": "<u1",
    "signed 32-bit integer": "<i4",
    "unsigned 32-bit integer": "<u4",
    "single precision floating-point": "<f4",
    "single precision floating point": "<f4",
    "real*4": "<f4",
    "float": "<f4",
    "double precision floating-point": "<f8",
}


def _parse_smv_header(blob: bytes) -> dict:
    """Parse KEY=value pairs from a header blob (latin-1 safe)."""
    out: dict = {}
    positions = [(m.start(), m.end(), m.group()[:-1].decode("ascii")) for m in _KEY_RE.finditer(blob)]
    for i, (start, vstart, key) in enumerate(positions):
        end = positions[i + 1][0] if i + 1 < len(positions) else len(blob)
        val = blob[vstart:end].decode("latin-1").strip().strip(",").strip()
        out.setdefault(key, val)
    return out


def is_adsc_smv(path) -> bool:
    try:
        with open(path, "rb") as fh:
            blob = fh.read(1024)
        if b"SIZE1=" in blob and b"SIZE2=" in blob:
            return True
        return b"SIZE1=" in blob[:2048] and (b"OSC_START" in blob or b"BEAMXY" in blob)
    except OSError:
        return False


def load_adsc_smv(path, index: int = 0):
    path = os.fspath(path)
    with open(path, "rb") as fh:
        raw = fh.read()

    hdr = None
    data_off = None
    for off in (512, 1024, 2048, 4096):
        cand = _parse_smv_header(raw[:off])
        if "SIZE1" in cand and "SIZE2" in cand:
            hdr, data_off = cand, off
            break
    if hdr is None:
        raise ValueError(f"{path}: no ADSC SMV header (SIZE1/SIZE2) found")

    meta: dict = {"format_name": "ADSC SMV", "header": hdr}

    def _f(key, default=None):
        try:
            return float(hdr[key])
        except (KeyError, ValueError):
            return default

    size1 = int(_f("SIZE1", 0))
    size2 = int(_f("SIZE2", 0))
    if size1 <= 0 or size2 <= 0:
        raise ValueError(f"{path}: bad SIZE1/SIZE2 in SMV header")

    type_name = hdr.get("TYPE", "unsigned short integer").strip().lower()
    dt = np.dtype(_TYPE_MAP.get(type_name, "<u2"))
    if type_name not in _TYPE_MAP:
        meta["notes"] = [f"unknown TYPE {type_name!r}; assumed unsigned 16-bit"]

    big_endian = hdr.get("BYTE_ORDER", "").lower() == "big_endian"
    if big_endian:
        dt = dt.newbyteorder(">")

    npix = size1 * size2
    need = npix * dt.itemsize
    data = raw[data_off : data_off + need]
    if len(data) < need:
        # some writers pad the header; try the next candidate offsets
        for off in (512, 1024, 2048, 4096, 8192):
            data = raw[off : off + need]
            if len(data) >= need:
                data_off = off
                break
    if len(data) < need:
        meta["notes"] = meta.get("notes", []) + [
            f"truncated data ({len(data)} of {need} bytes)"
        ]
        data = data + b"\0" * (need - len(data))

    arr = np.frombuffer(data[:need], dtype=dt).astype(np.int64)
    # SMV stores SIZE1 along the fast axis; dxtbx images are (rows, cols)
    # with cols = SIZE1 ... actually dxtbx uses image_size=(SIZE1, SIZE2)
    # as (width, height): shape = (SIZE2, SIZE1).
    arr = arr.reshape(size2, size1)

    meta.update(
        nrows=size2,
        ncols=size1,
        detector=hdr.get("DETENA", hdr.get("DETSIZE", "ADSC CCD")),
        pixel_size_mm=_f("PIXEL_SIZE"),
        wavelength=_f("WAVELENGTH"),
        two_theta_deg=_f("DET2THETA"),
        omega_deg=_f("OSC_START"),
        scan_osc=_f("OSC_RANGE"),
        exposure_time=_f("EXPOSURE_TIME"),
        gain_adu=_f("GAIN"),
        frame_number=int(_f("FRAME_NUMBER", 0)),
        date=hdr.get("DATETIME"),
    )

    # beam centre: BEAMXY "X=..., Y=..." or BEAM_CENTER_X/Y (mosflm frame)
    bx = by = None
    bxym = re.search(r"X\s*=\s*([-0-9.eE+]+)\s*,?\s*Y\s*=\s*([-0-9.eE+]+)", hdr.get("BEAMXY", ""))
    if bxym:
        bx, by = float(bxym.group(1)), float(bxym.group(2))
    else:
        bx, by = _f("BEAM_CENTER_X"), _f("BEAM_CENTER_Y")
        if bx is not None and by is not None:
            # mosflm frame: dxtbx maps (beam_y -> fast, beam_x -> slow)
            bx, by = by, bx
    if bx is not None:
        meta["beam_col_px"], meta["beam_row_px"] = bx, by
        meta.setdefault(
            "notes",
            [],
        ).append(
            "beam centre taken from BEAMXY/BEAM_CENTER_X,Y (displayed as col=X, row=Y;"
            " dxtbx maps the mosflm frame as fast=BEAM_CENTER_Y)"
        )
    if _f("DISTANCE") is not None:
        meta["distance_mm"] = _f("DISTANCE")
    if "OFFSET1" in hdr or "OFFSET2" in hdr:
        meta["offset1"], meta["offset2"] = hdr.get("OFFSET1"), hdr.get("OFFSET2")
    return arr, meta
