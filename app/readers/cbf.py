"""Pure-Python CBF (imgCIF) reader for protein crystallography images.

Handles the two binary encodings that occur in the wild:

1. **MIME binary section** (``--CIF-BINARY-FORMAT-SECTION--`` with
   ``X-Binary-*`` headers), including the ``x-CBF_BYTE_OFFSET`` delta
   compression used by Pilatus/Eiger/APS writers.  The decompressor is a
   faithful port of ``dxtbx::boost_python::cbf_decompress`` from
   ``dxtbx/boost_python/compression.cc`` and reproduces dxtbx output
   bit-for-bit (verified in ``app/checks.py`` against real files).

2. **``_pdbx_binary`` loops** with octet-string values (octet codes ``u``
   uncompressed, ``r`` run-length; ``packed:`` base64 payloads), as written
   by newer CBFlib-based software.

Detector parameters are extracted best-effort from the PILATUS comment
header and from the CIF loops (``_diffrn_scan_axis``,
``_diffrn_radiation_wavelength``, ``_diffrn_measurement`` ...).

Delta-compression format (CBF_BYTE_OFFSET), per value ``v`` with running
``current`` and ``delta = v - current``::

    -128 <= delta < 128      -> one signed byte
    marker 0x80, -32768 <= delta < 32768 -> signed short follows
    marker 0x80, short -32768, signed int32 follows
"""

from __future__ import annotations

import base64
import os
import re
import struct
from typing import Sequence

import numpy as np

__all__ = [
    "is_cbf",
    "load_cbf",
    "cbf_decompress",
    "cbf_compress",
]

# MIME binary payload starts after the 4-byte tag 0c 1a 04 d5
_BIN_TAG = b"\x0c\x1a\x04\xd5"

_ELEMENT_TYPES = {
    "signed 8-bit integer": "i1",
    "unsigned 8-bit integer": "u1",
    "signed 16-bit integer": "i2",
    "unsigned 16-bit integer": "u2",
    "unsigned short integer": "u2",
    "signed short integer": "i2",
    "signed 32-bit integer": "i4",
    "unsigned 32-bit integer": "u4",
    "unsigned long integer": "u4",
    "signed long integer": "i4",
    "single precision floating-point": "f4",
    "single precision floating point": "f4",
    "double precision floating-point": "f8",
    "double precision floating point": "f8",
    # _pdbx_binary.data_type spellings
    "INT_8": "i1",
    "UINT_8": "u1",
    "INT_16": "i2",
    "UINT_16": "u2",
    "INT_32": "i4",
    "UINT_32": "u4",
    "REAL_32": "f4",
    "REAL_64": "f8",
}


def _dtype(name: str, little: bool = True) -> np.dtype:
    code = _ELEMENT_TYPES.get(str(name).strip().lower().replace("_", " ").replace("  ", " "))
    if code is None:
        # try a direct lookup on the raw name too
        code = _ELEMENT_TYPES.get(str(name).strip())
    if code is None:
        raise ValueError(f"unknown CBF element type: {name!r}")
    return np.dtype(("<" if little else ">") + code)


def is_cbf(path) -> bool:
    try:
        with open(path, "rb") as fh:
            head = fh.read(16)
        return head.startswith(b"###CBF") or head.startswith(b"#IBIR") or b"CIF" in head[:8]
    except OSError:
        return False


# ----------------------------------------------------------------------
# CBF_BYTE_OFFSET delta compression (port of dxtbx compression.cc)
# ----------------------------------------------------------------------


def cbf_decompress(packed: bytes, count: int, little: bool = True) -> np.ndarray:
    """Delta-decompress ``packed`` into ``count`` int64 values."""
    out = np.empty(count, dtype=np.int64)
    cur = 0
    j = 0
    n = len(packed)
    k = 0
    short_fmt = "<H" if little else ">H"
    int_fmt = "<i" if little else ">i"
    while j < n and k < count:
        c = packed[j]
        j += 1
        cs = c - 256 if c > 127 else c
        if cs != -128:
            cur += cs
            out[k] = cur
            k += 1
            continue
        if j + 2 > n:
            break
        (s,) = struct.unpack_from(short_fmt, packed, j)
        j += 2
        ss = s - 65536 if s > 32767 else s
        if ss != -32768:
            cur += ss
            out[k] = cur
            k += 1
            continue
        if j + 4 > n:
            break
        (i4,) = struct.unpack_from(int_fmt, packed, j)
        j += 4
        cur += i4
        out[k] = cur
        k += 1
    return out[:k]


def cbf_compress(values: Sequence[int]) -> bytes:
    """Delta-compress int values (port of dxtbx cbf_compress, little-endian)."""
    out = bytearray()
    cur = 0
    for v in values:
        delta = int(v) - cur
        if -0x7F <= delta < 0x80:
            out.append(delta & 0xFF)
            cur += delta
            continue
        out.append(0x80)
        if -0x7FFF <= delta < 0x8000:
            out += struct.pack("<h", delta)
            cur += delta
            continue
        out += struct.pack("<h", -0x8000)
        out += struct.pack("<i", delta)
        cur += delta
    return bytes(out)


# ----------------------------------------------------------------------
# octet strings (_pdbx_binary style)
# ----------------------------------------------------------------------


def _decode_octet_string(text: str, little: bool, dtype: np.dtype) -> np.ndarray:
    """Decode a CBF octet string: optional 'packed:' base64, then octet code."""
    s = "".join(str(text).split())
    if s.startswith("packed:"):
        buf = base64.b64decode(s[7:])
    else:
        buf = s.encode("latin-1")
    if not buf:
        return np.empty(0, dtype=dtype)
    code = chr(buf[0])
    body = buf[1:]
    if code == "u":  # uncompressed
        need = len(body) - (len(body) % dtype.itemsize)
        return np.frombuffer(body[:need], dtype=dtype).copy()
    if code == "r":  # run-length: (count, offset) uint32 pairs
        vals = []
        pos = 0
        pair_fmt = "<I" if little else ">I"
        while pos + 8 <= len(body):
            cnt, off = struct.unpack_from(pair_fmt, body, pos)
            pos += 8
            if cnt == 0:
                continue
            if off != 0:
                vals.append(np.full(cnt, off & 0xFFFFFFFF, dtype=np.uint64))
            else:
                need = cnt * dtype.itemsize
                chunk = body[pos : pos + need]
                pos += need
                vals.append(np.frombuffer(chunk, dtype=dtype).astype(np.uint64))
        if not vals:
            return np.empty(0, dtype=dtype)
        return np.concatenate(vals).astype(dtype)
    raise NotImplementedError(
        f"CBF octet code {code!r} (bit-packed/other) is not supported by this viewer"
    )


# ----------------------------------------------------------------------
# minimal CIF scanning
# ----------------------------------------------------------------------


def _strip_comments(text: str) -> str:
    """Remove '#' comment lines but keep everything else verbatim."""
    return "\n".join(
        ln for ln in text.splitlines() if not ln.lstrip().startswith("#")
    )


def _cif_tokens(text: str):
    """Yield (key, value) simple items and (loop, fields, rows)."""
    lines = text.splitlines()
    i = 0
    n = len(lines)

    def _unquote(tok: str) -> str:
        tok = tok.strip()
        if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in "'\"":
            return tok[1:-1]
        return tok

    while i < n:
        line = lines[i]
        stripped = line.strip()
        i += 1
        if not stripped or stripped.startswith("#"):
            continue
        if stripped == "loop_":
            fields = []
            while i < n and lines[i].strip().startswith("_"):
                fields.append(lines[i].strip())
                i += 1
            rows = []
            while i < n:
                ln = lines[i]
                s2 = ln.strip()
                if (
                    not s2
                    or s2.startswith("#")
                    or s2.startswith("_")
                    or s2 == "loop_"
                    or s2.startswith("data_")
                    or s2.startswith("save_")
                ):
                    break
                toks = s2.split()
                # octet strings / quoted values may span lines: keep reading
                while len(toks) < len(fields) and i + 1 < n:
                    nxt = lines[i + 1].strip()
                    if nxt.startswith("_") or nxt == "loop_" or not nxt:
                        break
                    i += 1
                    toks.extend(lines[i].strip().split())
                rows.append([_unquote(t) for t in toks[: len(fields)]])
                i += 1
            yield ("loop", fields, rows)
            continue
        if stripped.startswith("_"):
            key = stripped.split()[0]
            rest = stripped[len(key) :].strip()
            if rest.startswith(";"):
                # multiline string
                buf = [rest[1:]]
                while i < n and not lines[i].strip().startswith(";"):
                    buf.append(lines[i])
                    i += 1
                i += 1  # closing ';'
                yield ("item", key, "\n".join(buf))
            else:
                yield ("item", key, _unquote(rest))


def _extract_scan_axes(text: str) -> dict:
    """_diffrn_scan_axis loop -> {axis_id: {angle_start, angle_range, angle_increment}}."""
    out = {}
    for kind, fields, rows in _cif_tokens(_strip_comments(text)):
        if kind != "loop" or not any(f.startswith("_diffrn_scan_axis") for f in fields):
            continue
        cols = {f.split(".", 1)[1]: k for k, f in enumerate(fields)}
        need = ("axis_id", "angle_start", "angle_range", "angle_increment")
        if not all(c in cols for c in need):
            continue
        for row in rows:
            if len(row) <= max(cols[c] for c in need):
                continue
            ax = row[cols["axis_id"]].upper()
            try:
                out[ax] = {
                    "angle_start": float(row[cols["angle_start"]]),
                    "angle_range": float(row[cols["angle_range"]]),
                    "angle_increment": float(row[cols["angle_increment"]]),
                }
            except ValueError:
                pass
    return out


def _extract_meta(text: str) -> dict:
    """Best-effort detector/experiment metadata from CBF text."""
    meta: dict = {}

    def _f(pattern, group=1, cast=float):
        m = re.search(pattern, text)
        if m:
            try:
                return cast(m.group(group))
            except ValueError:
                return None
        return None

    m = re.search(r"#\s*Detector:\s*(.+)", text)
    if m:
        meta["detector"] = m.group(1).strip()
    pix = _f(r"#\s*Pixel_size\s+([0-9.eE+-]+)\s*m")
    if pix is not None:
        meta["pixel_size_mm"] = pix * 1000.0
    wl = _f(r"#\s*Wavelength\s+([0-9.eE+-]+)\s*A")
    if wl is not None:
        meta["wavelength"] = wl
    dist = _f(r"#\s*Detector_distance\s+([0-9.eE+-]+)\s*m")
    if dist is not None:
        meta["distance_mm"] = dist * 1000.0
    bx = _f(r"#\s*Beam_xy\s*\(\s*([0-9.eE+-]+)\s*,\s*([0-9.eE+-]+)\s*\)", 1)
    by = _f(r"#\s*Beam_xy\s*\(\s*([0-9.eE+-]+)\s*,\s*([0-9.eE+-]+)\s*\)", 2)
    if bx is not None and by is not None:
        meta["beam_col_px"], meta["beam_row_px"] = bx, by
    meta.setdefault("exposure_time", _f(r"#\s*Exposure_time\s+([0-9.eE+-]+)\s*s"))
    meta.setdefault("two_theta_deg", _f(r"#\s*Detector_2theta\s+([0-9.eE+-]+)"))
    meta.setdefault("omega_deg", _f(r"#\s*Start_angle\s+([0-9.eE+-]+)"))
    meta.setdefault("scan_osc", _f(r"#\s*Angle_increment\s+([0-9.eE+-]+)"))
    meta.setdefault("phi_deg", _f(r"#\s*Phi\s+([-0-9.eE+-]+)"))
    meta.setdefault("chi_deg", _f(r"#\s*Chi\s+([-0-9.eE+-]+)"))
    meta.setdefault("kappa_deg", _f(r"#\s*Kappa\s+([-0-9.eE+-]+)"))
    meta.setdefault("polarization", _f(r"#\s*Polarization\s+([0-9.eE+-]+)"))
    meta.setdefault("gain_setting", _f(r"#\s*Gain_setting:\s*(.+)"))
    meta.setdefault("threshold_energy_ev", _f(r"#\s*Threshold_setting:\s*([0-9.eE+-]+)"))
    meta.setdefault("count_cutoff", _f(r"#\s*Count_cutoff\s+([0-9.eE+-]+)"))

    # structured CIF items (fill gaps)
    for kind, key, val in _cif_tokens(_strip_comments(text)):
        if kind != "item":
            continue
        k = key.lower()
        try:
            if k.endswith(".wavelength") and "wavelength" not in meta:
                meta["wavelength"] = float(val)
            elif k == "_diffrn_measurement.sample_detector_distance" and "distance_mm" not in meta:
                meta["distance_mm"] = float(val)
        except ValueError:
            pass
    axes = _extract_scan_axes(text)
    if axes:
        meta["scan_axes"] = axes
        if "GONIOMETER_OMEGA" in axes:
            meta.setdefault("scan_axis", "OMEGA")
        elif "GONIOMETER_PHI" in axes:
            meta.setdefault("scan_axis", "PHI")
        om = axes.get("GONIOMETER_OMEGA")
        if om and "omega_deg" not in meta:
            meta["omega_deg"] = om["angle_start"]
        if om and "scan_osc" not in meta:
            meta["scan_osc"] = om["angle_increment"]
        tt = axes.get("DETECTOR_2THETA")
        if tt and "two_theta_deg" not in meta:
            meta["two_theta_deg"] = tt["angle_start"]
        ph = axes.get("GONIOMETER_PHI")
        if ph and "phi_deg" not in meta:
            meta["phi_deg"] = ph["angle_start"]
    return {k: v for k, v in meta.items() if v is not None}


# ----------------------------------------------------------------------
# binary payload extraction
# ----------------------------------------------------------------------


def _parse_mime_blocks(raw: bytes, text: str):
    """All MIME binary blocks: list of (headers dict, payload bytes, start)."""
    blocks = []
    pos = 0
    while True:
        i = text.find("Content-Type: application/octet-stream", pos)
        if i < 0:
            break
        j = text.find("\x0c", i)
        if j < 0:
            break
        hdr_text = text[i:j]
        headers = {}
        for line in hdr_text.splitlines():
            m = re.match(r"\s*(X-Binary-[\w-]+|Content-Transfer-Encoding)\s*:\s*(.*)", line)
            if m:
                headers[m.group(1)] = m.group(2).strip().strip('"')
            m2 = re.search(r'conversions\s*=\s*"([^"]+)"', line)
            if m2:
                headers["conversions"] = m2.group(1)
        if "X-Binary-Size" not in headers:
            pos = j + 1
            continue
        # payload start: the 4-byte tag 0c 1a 04 d5, else right after \x0c
        tag = raw.find(_BIN_TAG, j)
        start = tag + 4 if 0 <= tag <= j + 8 else j + 1
        blocks.append((headers, raw, start))
        pos = start
    return blocks


def _mime_to_array(headers: dict, raw: bytes, start: int):
    size = int(headers.get("X-Binary-Size", 0))
    nelem = int(headers.get("X-Binary-Number-of-Elements", 0))
    elem = headers.get("X-Binary-Element-Type", "")
    order = headers.get("X-Binary-Element-Byte-Order", "LITTLE_ENDIAN")
    conv = headers.get("Content-Type", "") + " " + headers.get("conversions", "")
    little = "BIG" not in order.upper()
    dt = _dtype(elem or "signed 32-bit integer", little)
    payload = raw[start : start + size] if size else raw[start :]
    if "BYTE_OFFSET" in conv.upper():
        vals = cbf_decompress(payload, nelem or size, little=little)
        arr = vals.astype(dt)
    else:
        need = nelem * dt.itemsize if nelem else len(payload)
        arr = np.frombuffer(payload[:need], dtype=dt).astype(np.int64 if dt.kind in "iu" else dt)
    fast = headers.get("X-Binary-Size-Fastest-Dimension")
    slow = headers.get("X-Binary-Size-Second-Dimension")
    shape = None
    if fast and slow:
        shape = (int(slow), int(fast))
    return arr, shape, elem, order


def _pdbx_images(text: str):
    """Decode _pdbx_binary loop style images -> list of (array, meta)."""
    out = []
    for kind, fields, rows in _cif_tokens(_strip_comments(text)):
        if kind != "loop" or not any(f.startswith("_pdbx_binary.") for f in fields):
            continue
        cols = {f.split(".", 1)[1]: k for k, f in enumerate(fields)}
        for row in rows:
            if len(row) < len(fields):
                continue
            def _g(name, default=""):
                k = cols.get(name)
                return row[k] if k is not None and k < len(row) else default

            byte_order = _g("byte_order", "LSB").upper()
            little = "MSB" not in byte_order
            dt_name = _g("data_type", "INT_16")
            dt = _dtype(dt_name, little)
            dim_sizes = _g("dimension_sizes", "").split()
            value = _g("value")
            hdr_contents = _g("header_contents")
            try:
                arr = _decode_octet_string(value, little, dt)
            except Exception:
                continue
            shape = None
            m = re.search(r"nx\s+(\d+)", hdr_contents)
            m2 = re.search(r"ny\s+(\d+)", hdr_contents)
            if m and m2:
                shape = (int(m2.group(1)), int(m.group(1)))
            elif len(dim_sizes) >= 2:
                try:
                    extent = int(dim_sizes[-1])
                    if shape is None and extent == arr.size:
                        pass
                except ValueError:
                    pass
            out.append((arr, shape, {"byte_order": byte_order, "data_type": dt_name}))
    return out


# ----------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------


def load_cbf(path, index: int = 0):
    """Load one image from a CBF file.

    Returns ``(array, meta, header_text)`` where ``array`` is 2-D when the
    dimensions are known and 1-D otherwise, ``meta`` holds the extracted
    detector/experiment parameters and ``header_text`` the CIF head.
    """
    path = os.fspath(path)
    with open(path, "rb") as fh:
        raw = fh.read()
    text = raw.decode("latin-1")

    array = None
    shape = None
    bin_meta = {}

    blocks = _parse_mime_blocks(raw, text)
    if blocks:
        headers, rawb, start = blocks[0]
        array, shape, elem, order = _mime_to_array(headers, rawb, start)
        bin_meta = {
            "binary_style": "MIME",
            "element_type": elem,
            "byte_order": order,
            "headers": headers,
        }
    else:
        imgs = _pdbx_images(text)
        if imgs:
            array, shape, bm = imgs[min(index, len(imgs) - 1)]
            bin_meta = {"binary_style": "_pdbx_binary", **bm, "n_images": len(imgs)}
    if array is None:
        raise ValueError(f"{path}: no decodable CBF binary section found")

    if shape is not None and array.size == shape[0] * shape[1]:
        array = array.reshape(shape)

    # header text = everything before the binary section
    cut = len(text)
    for marker in ("--CIF-BINARY-FORMAT-SECTION--",):
        k = text.find(marker)
        if k >= 0:
            cut = min(cut, k)
    header_text = text[:cut]

    meta = _extract_meta(header_text)
    meta.update(bin_meta)
    if array.ndim == 2:
        meta.setdefault("nrows", array.shape[0])
        meta.setdefault("ncols", array.shape[1])
    else:
        meta.setdefault("n_elements", array.size)
    return array, meta, header_text
