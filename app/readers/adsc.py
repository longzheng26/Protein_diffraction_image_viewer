"""ADSC SMV / IMG reader (Quantum-315/350M era and successors).

The SMV header is a block (512 bytes in the classic layout, sometimes more)
of ``KEY=value`` pairs separated by spaces; some values contain spaces
(e.g. ``BEAMXY X=..., Y=...``).  Items are located by scanning for
``NAME=`` tokens and taking everything up to the next token as the value --
the same robust approach dxtbx uses for its SMV formats.

Data follows the header as a flat array; the element type comes from the
``TYPE`` item ("unsigned short integer", "signed short integer", "signed
8-bit integer", "unsigned 8-bit integer", "signed 32-bit integer", float).

Header layout
-------------
Real ADSC ``.img``/``.smv`` files (verified against a 2002 Quantum file and
against dxtbx/iotbx) start with::

    {\nHEADER_BYTES=  512;\nDIM=2;\nTYPE=unsigned_short;\n...

i.e. a brace-delimited block of ``KEY=value;`` lines (values may contain
spaces; ``HEADER_BYTES`` gives the exact header length).  Older/odd writers
sometimes emit a space-separated KEY=value block without the braces; both are
handled.  ``TYPE`` appears as ``unsigned_short`` / ``signed_short`` /
``unsigned_byte`` ... (underscores), and ``BYTE_ORDER`` as ``big_endian`` /
``little_endian`` -- a big-endian file read as little-endian gives a
byte-swapped image, so this is parsed, never assumed.

Note on conventions: dxtbx maps SMV beam coordinates through the Mosflm
frame (``beam_centre = (BEAM_CENTER_Y, BEAM_CENTER_X)`` with fast axis +x,
i.e. columns = BEAM_CENTER_Y); this viewer follows that mapping and says so
in the notes.  Image shape is ``(SIZE2, SIZE1)`` = (rows, cols), matching
dxtbx's ``image_size = (SIZE1, SIZE2)`` as (width, height).
"""

from __future__ import annotations

import os
import re

import numpy as np

__all__ = ["is_adsc_smv", "load_adsc_smv"]

# Keys are >= 2 characters so that "X=..., Y=..." inside a BEAMXY value is
# not mistaken for a header item.
_KEY_RE = re.compile(rb"[A-Z][A-Z0-9_]{1,}=")

# ----------------------------------------------------------------------
# header parsing
# ----------------------------------------------------------------------

# TYPE spellings seen in the wild, normalised: lower-case, '_'/'-' -> ' ',
# redundant words dropped.
_TYPE_ALIASES = {
    "unsigned short": "<u2",
    "unsigned 16 bit": "<u2",
    "unsigned int16": "<u2",
    "signed short": "<i2",
    "signed 16 bit": "<i2",
    "int16": "<i2",
    "unsigned byte": "<u1",
    "unsigned 8 bit": "<u1",
    "uint8": "<u1",
    "signed byte": "<i1",
    "signed 8 bit": "<i1",
    "int8": "<i1",
    "unsigned int": "<u4",
    "unsigned 32 bit": "<u4",
    "uint32": "<u4",
    "signed int": "<i4",
    "signed 32 bit": "<i4",
    "int32": "<i4",
    "single precision floating point": "<f4",
    "float": "<f4",
    "real 4": "<f4",
    "double precision floating point": "<f8",
    "double": "<f8",
    "real 8": "<f8",
}


def _norm_type(name: str) -> str:
    s = re.sub(r"[_\-]+", " ", str(name).strip().lower())
    s = re.sub(r"\s+", " ", s)
    return s.replace(" integer", "").replace(" precision", "")


def _dtype_for(name: str) -> str | None:
    s = _norm_type(name)
    if s in _TYPE_ALIASES:
        return _TYPE_ALIASES[s]
    words = set(s.split())
    if "short" in words or "16" in s:
        return "<i2" if "signed" in words else "<u2"
    if "byte" in words or "8" in s:
        return "<i1" if "signed" in words else "<u1"
    if "float" in words or "real" in words:
        return "<f8" if "double" in words else "<f4"
    if "int" in words or "32" in s:
        return "<i4" if "signed" in words else "<u4"
    return None


def _clean_value(val: str) -> str:
    return val.strip().strip(";").strip().strip(",").strip()


def _parse_smv_header(blob: bytes) -> dict:
    """Parse a brace/semicolon SMV header, else a space-separated block."""
    out: dict = {}
    text = blob.decode("latin-1")
    if text.lstrip().startswith("{"):
        for line in text.splitlines():
            line = line.strip()
            if not line or line == "}" or line.startswith("{"):
                continue
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            out.setdefault(key.strip(), _clean_value(val))
        return out
    # legacy: KEY=value tokens anywhere in the block; values run to the next
    # token (keys are >= 2 chars so BEAMXY's inner "X="/"Y=" are not keys)
    positions = [(m.start(), m.end(), m.group()[:-1].decode("ascii"))
                 for m in _KEY_RE.finditer(blob)]
    for i, (start, vstart, key) in enumerate(positions):
        end = positions[i + 1][0] if i + 1 < len(positions) else len(blob)
        out.setdefault(key, _clean_value(blob[vstart:end].decode("latin-1")))
    return out


def is_adsc_smv(path) -> bool:
    try:
        with open(path, "rb") as fh:
            head = fh.read(64)
        if head.lstrip().startswith(b"{") and b"HEADER_BYTES" in head:
            return True
        return b"SIZE1=" in head or b"SIZE2=" in head
    except OSError:
        return False


# ----------------------------------------------------------------------
# loader
# ----------------------------------------------------------------------


def load_adsc_smv(path, index: int = 0):
    path = os.fspath(path)
    with open(path, "rb") as fh:
        raw = fh.read()

    meta: dict = {"format_name": "ADSC SMV/IMG", "notes": []}

    # --- header: prefer the declared HEADER_BYTES, else probe offsets ------
    hdr, data_off = None, None
    probe = _parse_smv_header(raw[:min(len(raw), 65536)])
    declared = probe.get("HEADER_BYTES")
    candidates = []
    if declared:
        try:
            candidates.append(int(float(declared)))
        except ValueError:
            pass
    candidates += [512, 1024, 2048, 4096, 8192, 16384]
    for off in candidates:
        if off > len(raw):
            continue
        cand = _parse_smv_header(raw[:off])
        if "SIZE1" in cand and "SIZE2" in cand:
            hdr, data_off = cand, off
            break
    if hdr is None:
        raise ValueError(f"{path}: no ADSC SMV header (SIZE1/SIZE2) found")
    meta["header"] = hdr

    def _f(key, *aliases, default=None):
        for k in (key,) + aliases:
            try:
                return float(hdr[k])
            except (KeyError, ValueError):
                continue
        return default

    size1 = int(_f("SIZE1", default=0))
    size2 = int(_f("SIZE2", default=0))
    if size1 <= 0 or size2 <= 0:
        raise ValueError(f"{path}: bad SIZE1/SIZE2 in SMV header")

    type_name = hdr.get("TYPE", "")
    code = _dtype_for(type_name)
    dt = np.dtype(code or "<u2")
    if code is None:
        meta["notes"].append(
            f"unknown TYPE {type_name!r}; assumed unsigned 16-bit"
        )
    if str(hdr.get("BYTE_ORDER", "")).lower().startswith("big"):
        dt = dt.newbyteorder(">")
        meta["notes"].append("byte order: big endian (from BYTE_ORDER)")

    npix = size1 * size2
    need = npix * dt.itemsize
    data = raw[data_off : data_off + need]
    if len(data) < need:
        for off in candidates:
            data = raw[off : off + need]
            if len(data) >= need:
                data_off = off
                break
    if len(data) < need:
        meta["notes"].append(f"truncated data ({len(data)} of {need} bytes)")
        data = data + b"\0" * (need - len(data))

    arr = np.frombuffer(data[:need], dtype=dt).astype(np.int64)
    # dxtbx: image_size = (SIZE1, SIZE2) as (width, height) -> (rows, cols)
    arr = arr.reshape(size2, size1)

    meta.update(
        nrows=size2,
        ncols=size1,
        detector=hdr.get("DETECTOR_SN",
                         hdr.get("DETENA", hdr.get("DETSIZE", "ADSC CCD"))),
        pixel_size_mm=_f("PIXEL_SIZE"),
        wavelength=_f("WAVELENGTH"),
        two_theta_deg=_f("DET2THETA", "TWOTHETA"),
        omega_deg=_f("OSC_START"),
        scan_osc=_f("OSC_RANGE"),
        exposure_time=_f("EXPOSURE_TIME", "TIME", "EXPOSURE"),
        gain_adu=_f("GAIN"),
        distance_mm=_f("DISTANCE"),
        phi_deg=_f("PHI"),
        scan_axis=hdr.get("AXIS"),
        frame_number=int(_f("FRAME_NUMBER", default=0)),
        date=hdr.get("DATETIME", hdr.get("DATE")),
        detector_sn=hdr.get("DETECTOR_SN"),
    )

    px = meta.get("pixel_size_mm")

    # --- beam centre ------------------------------------------------------
    # ADSC convention (CCP4 wiki + OpenReadout provenance, checked against a
    # real Quantum file and dxtbx): BEAM_CENTER_X/Y are in MILLIMETRES, with
    # X along the slow axis and Y along the fast axis, so
    #     col_px = BEAM_CENTER_Y / PIXEL_SIZE ,  row_px = BEAM_CENTER_X / PIXEL_SIZE
    # dxtbx passes them straight into DetectorFactory.simple() because that
    # API wants millimetres on the panel - which is exactly why they are mm.
    # Exceptions: BEAMLINE=TimePix(_SU) files store pixels as-is; some ESRF
    # files are in pixels too (undetectable - see the note).
    bx = by = None
    m = re.search(r"X\s*=\s*([-0-9.eE+]+)\s*,?\s*Y\s*=\s*([-0-9.eE+]+)",
                  hdr.get("BEAMXY", ""))
    if m:
        bx, by = float(m.group(1)), float(m.group(2))
        meta["notes"].append(
            "beam from BEAMXY taken as stored pixels (col=X, row=Y); "
            "units are undocumented for this key"
        )
    elif hdr.get("BEAM_CENTER_X") is not None and hdr.get("BEAM_CENTER_Y") is not None:
        cxv, cyv = _f("BEAM_CENTER_X"), _f("BEAM_CENTER_Y")
        beamline = str(hdr.get("BEAMLINE", "")).lower()
        if "timepix" in beamline:
            bx, by = cxv, cyv
            meta["notes"].append(
                "BEAMLINE=TimePix: BEAM_CENTER_X/Y are pixels as stored "
                "(col=X, row=Y)"
            )
        elif px:
            bx, by = cyv / px, cxv / px
            meta["notes"].append(
                f"BEAM_CENTER_X/Y in mm ({cxv}, {cyv}), X slow / Y fast: "
                f"col = Y/{px:g} = {bx:.2f} px, row = X/{px:g} = {by:.2f} px"
            )
        else:
            bx, by = cxv, cyv
            meta["notes"].append(
                "BEAM_CENTER_* present but no PIXEL_SIZE: units unresolved, "
                "taken as stored"
            )
    if bx is not None:
        meta["beam_col_px"], meta["beam_row_px"] = bx, by

    if hdr.get("OFFSET1") or hdr.get("OFFSET2"):
        meta["offset1"], meta["offset2"] = hdr.get("OFFSET1"), hdr.get("OFFSET2")
    return arr, meta


