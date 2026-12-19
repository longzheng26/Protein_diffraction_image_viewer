"""MAR Research MAR345 image-plate reader (uncompressed .mar images).

Header layout per the marXperts ``mar345_formats`` manual:

* first line: 16 x 32-bit integers.  The very first value is 1234 (a marker
  that also tells you the byte order: if it does not read as 1234 in one
  endianness, the following 15 integers must be byte-swapped);
* then a 64-byte identifier line ("mar research" at bytes 65-76);
* then 64-byte keyword lines (PROGRAM, DATE, CENTER X/Y, WAVELENGTH,
  DISTANCE, OMEGA/PHI START/END/OSC, CHI, TWOTHETA, TIME, ...) up to
  "END OF HEADER";  total header record = 4096 bytes;
* optional high-intensity records: pixels > 65535 stored as (address, value)
  int32 pairs, 8 per 64-byte record, addressing the linear 1-based array;
* image data: SIZE*SIZE 16-bit pixels (uncompressed .mar files).  The
  compressed (.pck) and SPIRAL variants use legacy codecs that are not
  reproduced here - their header parameters are still reported.
"""

from __future__ import annotations

import os
import re
import struct

import numpy as np

__all__ = ["is_mar345", "load_mar345"]

_MAGIC = 1234
_OLD_SIZES = {1200, 1600, 1800, 2000, 2300, 2400, 3000, 3450}


def _read_header_words(raw: bytes):
    """Return (words, little_endian) or raise."""
    for little in (False, True):  # files are big-endian by convention
        fmt = "<16i" if little else ">16i"
        words = struct.unpack_from(fmt, raw, 0)
        if words[0] == _MAGIC:
            return words, little
    return None, None


def is_mar345(path) -> bool:
    try:
        with open(path, "rb") as fh:
            raw = fh.read(16)
        if len(raw) < 16:
            return False
        be = struct.unpack(">16i", raw[:64] if len(raw) >= 64 else raw + b"\0" * (64 - len(raw)))[0]
        le = struct.unpack("<16i", raw[:64] if len(raw) >= 64 else raw + b"\0" * (64 - len(raw)))[0]
        return be == _MAGIC or le == _MAGIC or be in _OLD_SIZES or le in _OLD_SIZES
    except OSError:
        return False


def _parse_keywords(text: str) -> dict:
    """Parse 64-byte keyword lines into a dict of raw strings."""
    kw = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.upper().startswith("END OF HEADER"):
            if line.upper().startswith("END OF HEADER"):
                break
            continue
        parts = line.split()
        if len(parts) >= 2:
            kw[" ".join(parts[:-1]).upper()] = parts[-1]
            kw[parts[0].upper()] = " ".join(parts[1:])
    return kw


def load_mar345(path, index: int = 0):
    """Load a MAR345 image -> (array or None, meta dict)."""
    path = os.fspath(path)
    with open(path, "rb") as fh:
        raw = fh.read()

    meta: dict = {"format_name": "MAR345", "notes": []}
    words, little = _read_header_words(raw)

    if words is None or words[0] != _MAGIC:
        # legacy "old image format": first word is the image size
        size = None
        for cand in (struct.unpack_from(">i", raw, 0)[0], struct.unpack_from("<i", raw, 0)[0]):
            if cand in _OLD_SIZES:
                size = cand
                little = struct.unpack_from(">i", raw, 0)[0] == cand
                break
        if size is None:
            raise ValueError(f"{path}: not a MAR345 file (bad magic)")
        meta["notes"].append(
            f"legacy MAR image format (size {size}); only header keywords parsed"
        )
        # keyword block still starts at byte 128 in the old format family
        kw = _parse_keywords(raw[128:4096].decode("latin-1", "replace"))
        _fill_meta_from_keywords(meta, kw)
        meta["nrows"] = meta["ncols"] = size
        return None, meta

    # --- new MAR345 header ---
    (marker, size, n_high, img_format, mode, n_pixels,
     pix_w_um, pix_h_um, wl_uA, dist_um, phi0_mdeg, phi1_mdeg,
     om0_mdeg, om1_mdeg, chi_mdeg, tt_mdeg) = words

    meta.update(
        detector="MAR345 imaging plate",
        pixel_size_mm=pix_w_um / 1000.0,
        pixel_size_y_mm=pix_h_um / 1000.0,
        wavelength=wl_uA / 1e6,
        distance_mm=dist_um / 1000.0,
        phi_deg=phi0_mdeg / 1000.0,
        phi_end_deg=phi1_mdeg / 1000.0,
        omega_deg=om0_mdeg / 1000.0,
        omega_end_deg=om1_mdeg / 1000.0,
        chi_deg=chi_mdeg / 1000.0,
        two_theta_deg=tt_mdeg / 1000.0,
        scan_axis="PHI" if (phi1_mdeg != phi0_mdeg) else ("OMEGA" if (om1_mdeg != om0_mdeg) else "NONE"),
        exposure_mode={0: "DOSE", 1: "TIME"}.get(mode, str(mode)),
        n_high_pixels=n_high,
        image_format_code=img_format,
        byte_order="little" if little else "big",
        nrows=size,
        ncols=size,
    )
    meta["scan_osc"] = (phi1_mdeg - phi0_mdeg) / 1000.0 if img_format != 2 else None

    kw = _parse_keywords(raw[128:4096].decode("latin-1", "replace"))
    _fill_meta_from_keywords(meta, kw)

    if img_format == 1:
        meta["notes"].append(
            "compressed (.pck) MAR345 image: legacy Abrahams codec not bundled;"
            " header parameters shown, pixels not decoded"
        )
        return None, meta
    if img_format == 2:
        meta["notes"].append("SPIRAL raw scan: needs the mar345 spiral transform; pixels not decoded")
        return None, meta

    pos = 4096
    fmt_i = "<i" if little else ">i"
    # high-intensity records
    if n_high > 0:
        n_records = int(n_high / 8.0 + 0.875)
        rec = raw[pos : pos + n_records * 64]
        pos += n_records * 64
        pairs = np.frombuffer(rec, dtype=fmt_i).reshape(-1, 2)
        meta["n_high_applied"] = 0
    else:
        pairs = np.empty((0, 2), dtype=np.int32)

    fmt_u = "<u2" if little else ">u2"
    need = size * size * 2
    data = raw[pos : pos + need]
    if len(data) < need:
        meta["notes"].append(f"truncated data block ({len(data)} of {need} bytes)")
    arr = np.frombuffer(data, dtype=fmt_u).astype(np.int64)
    if len(pairs):
        addr = pairs[:, 0].astype(np.int64) - 1  # 1-based in the manual
        val = pairs[:, 1].astype(np.int64)
        ok = (addr >= 0) & (addr < arr.size)
        arr[addr[ok]] = val[ok]
        meta["n_high_applied"] = int(ok.sum())
    arr = arr[: size * size].reshape(size, size)
    return arr, meta


def _fill_meta_from_keywords(meta: dict, kw: dict) -> None:
    def _f(key, cast=float):
        v = kw.get(key)
        if v is None:
            return None
        try:
            return cast(v)
        except ValueError:
            return None

    if "PROGRAM" in kw:
        meta.setdefault("program", kw["PROGRAM"])
    if "REMARK" in kw:
        meta.setdefault("remark", kw["REMARK"])
    if "GENERATOR" in kw:
        meta.setdefault("generator", kw["GENERATOR"])
    # "CENTER X <xcen> Y <ycen>" -> kw['CENTER'] == 'X <xcen> Y <ycen>'
    m = re.search(r"X\s+([-0-9.eE+]+)\s+Y\s+([-0-9.eE+]+)", kw.get("CENTER", ""))
    if m:
        meta.setdefault("beam_col_px", float(m.group(1)))
        meta.setdefault("beam_row_px", float(m.group(2)))
    v = _f("WAVELENGTH")
    if v is not None:
        meta.setdefault("wavelength", v)
    v = _f("DISTANCE")
    if v is not None:
        meta.setdefault("distance_mm", v)
    v = _f("TWOTHETA")
    if v is not None:
        meta.setdefault("two_theta_deg", v)
    v = _f("CHI")
    if v is not None:
        meta.setdefault("chi_deg", v)
    v = _f("TIME")
    if v is not None:
        meta.setdefault("exposure_time", v)
    for key, dst in (("OMEGA", "omega_deg"), ("PHI", "phi_deg")):
        m = re.search(r"START\s+([-0-9.eE+]+)\s+END\s+([-0-9.eE+]+)(?:\s+OSC\s+([-0-9.eE+]+))?", kw.get(key, ""))
        if m:
            meta.setdefault(dst, float(m.group(1)))
            if m.group(3):
                meta.setdefault("n_oscillations", float(m.group(3)))
    v = _f("GAIN")
    if v is not None:
        meta.setdefault("gain_photons_per_adu", v)
    v = _f("RESOLUTION")
    if v is not None:
        meta.setdefault("resolution_edge_A", v)
    if "DATE" in kw:
        meta.setdefault("date", kw["DATE"])
    if "SCANNER" in kw:
        meta.setdefault("scanner_serial", kw["SCANNER"])
