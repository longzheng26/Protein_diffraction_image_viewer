"""Reader dispatch: sniff the format and load image + metadata.

Supported (all pure-Python except h5py/tifffile/Pillow for containers):

* Bruker ``.sfrm`` (SIMX, FORMAT 100 & 86)  - app.readers.sfrm
* CBF / imgCIF (MIME + _pdbx_binary, delta-compressed) - app.readers.cbf
* MAR345 / MAR image plate                  - app.readers.mar345
* ADSC SMV / IMG                            - app.readers.adsc
* HDF5 (Eiger, Pilatus, NXmx, ADSC)         - app.readers.hdf5
* TIFF (incl. 16/32-bit, LZW)               - app.readers.tiffpng
* PNG / JPEG / other Pillow formats
"""

from __future__ import annotations

import os

import numpy as np

from . import adsc, cbf, hdf5, mar345, sfrm, tiffpng

__all__ = ["load_image", "supported_extensions", "detect_format"]

SUPPORTED_EXTS = (
    ".sfrm", ".cbf", ".img", ".smv", ".mar", ".mar345", ".mar1200", ".mar1600",
    ".mar1800", ".mar2000", ".mar2300", ".mar2400", ".mar3000", ".mar3450",
    ".h5", ".hdf5", ".hdf", ".nx", ".tif", ".tiff", ".png", ".jpg", ".jpeg",
    ".bmp", ".mib",
)


def supported_extensions():
    return SUPPORTED_EXTS


def _sniff(path: str) -> str:
    """Return a format key from the file content (not the extension)."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(64)
    except OSError:
        return "unknown"
    if head.lstrip().startswith(b"FORMAT") and b":" in head[:24]:
        return "sfrm"
    if head.lstrip().startswith(b"{") and b"HEADER_BYTES" in head[:64]:
        return "adsc"  # brace-delimited ADSC SMV/IMG header
    if head.startswith(b"###CBF") or head.startswith(b"#IBIR"):
        return "cbf"
    if head[:8] == b"\x89HDF\r\n\x1a\n":
        return "hdf5"
    try:
        import struct

        w0_be = struct.unpack_from(">i", head, 0)[0]
        w0_le = struct.unpack_from("<i", head, 0)[0]
        if w0_be == 1234 or w0_le == 1234 or w0_be in mar345._OLD_SIZES or w0_le in mar345._OLD_SIZES:
            if len(head) >= 16:
                return "mar345"
    except Exception:
        pass
    if b"SIZE1=" in head or b"SIZE1 =" in head:
        return "adsc"
    return "unknown"


def detect_format(path: str) -> str:
    fmt = _sniff(path)
    if fmt != "unknown":
        return fmt
    ext = os.path.splitext(path)[1].lower()
    if ext in (".tif", ".tiff"):
        return "tiff"
    if ext in (".png", ".jpg", ".jpeg", ".bmp", ".gif"):
        return "pil"
    if ext == ".cbf":
        return "cbf"
    if ext in (".h5", ".hdf5", ".hdf", ".nx"):
        return "hdf5"
    if ext == ".sfrm":
        return "sfrm"
    if ext in (".img", ".smv"):
        return "adsc"
    if ext.startswith(".mar"):
        return "mar345"
    return "unknown"


def load_image(path, index: int = 0):
    """Load one image -> ``(FrameMeta, ndarray)``.

    ``index`` selects the frame inside multi-frame containers (HDF5 stacks,
    CBF series).  Raises ``ValueError`` for unsupported files.
    """
    from ..frame import FrameMeta

    path = os.fspath(path)
    fmt = detect_format(path)

    if fmt == "sfrm":
        frame = sfrm.parse_frame(path)
        arr = sfrm.decode_frame(path, frame)
        meta = _sfrm_meta(frame)
        return FrameMeta(path=path, format_name="Bruker SFRM (SIMX)", raw=meta, data=arr), arr

    if fmt == "cbf":
        arr, meta, header_text = cbf.load_cbf(path, index)
        meta["header_text"] = header_text
        return FrameMeta(path=path, format_name="CBF (imgCIF)", raw=meta, data=arr), arr

    if fmt == "mar345":
        arr, meta = mar345.load_mar345(path, index)
        if arr is None:
            return FrameMeta(path=path, format_name="MAR345 (header only)", raw=meta, data=None), None
        return FrameMeta(path=path, format_name="MAR345", raw=meta, data=arr), arr

    if fmt == "hdf5":
        arr, meta = hdf5.load_hdf5(path, index)
        return FrameMeta(path=path, format_name="HDF5", raw=meta, data=arr), arr

    if fmt == "adsc":
        arr, meta = adsc.load_adsc_smv(path, index)
        return FrameMeta(path=path, format_name="ADSC SMV/IMG", raw=meta, data=arr), arr

    if fmt == "tiff":
        arr, meta = tiffpng.load_tiff(path, index)
        return FrameMeta(path=path, format_name="TIFF", raw=meta, data=arr), arr

    if fmt == "pil":
        arr, meta = tiffpng.load_pil(path, index)
        return FrameMeta(path=path, format_name=meta.get("format_name", "raster"), raw=meta, data=arr), arr

    raise ValueError(f"{path}: unsupported image format")


def _sfrm_meta(frame) -> dict:
    """Adapt an SfrmFrame into the common metadata dict."""
    m = {
        "detector": frame.det_name or frame.dettype,
        "detector_full": frame.dettype,
        "model": frame.model,
        "program": frame.program,
        "target": frame.target,
        "nrows": frame.nrows,
        "ncols": frame.ncols,
        "bpp": frame.bpp,
        "sfrm_format": frame.format,
        "sfrm_version": frame.version,
        "pixel_size_mm": frame.pixel_size_mm,
        "distance_mm": frame.distance_mm,
        "distance_cm_raw": frame.distance_cm_raw,
        "distance_delta_cm": frame.distance_delta_cm,
        "beam_col_px": frame.beam_col_px,
        "beam_row_px": frame.beam_row_px,
        "wavelength": frame.wavelength,
        "wavelength_ka1": frame.wavelength_ka1,
        "wavelength_ka2": frame.wavelength_ka2,
        "two_theta_deg": frame.two_theta_deg,
        "two_theta_raw": frame.two_theta_raw,
        "omega_deg": frame.omega_deg,
        "phi_deg": frame.phi_deg,
        "chi_deg": frame.chi_deg,
        "scan_axis": frame.axis_name,
        "axis_id": frame.axis_id,
        "scan_start": frame.scan_start,
        "scan_increme": frame.scan_increme,
        "scan_range": frame.scan_range,
        "exposure_time": frame.exposure_time,
        "gain": frame.gain,
        "full_scale": frame.full_scale,
        "readnoise_e": frame.readnoise_e,
        "baseline": frame.baseline,
        "linear_scale": frame.linear_scale,
        "linear_offset": frame.linear_offset,
        "detpar": list(frame.detpar),
        "n_underflow": frame.n_underflow,
        "n_over_2b": frame.n_over_2b,
        "n_over_4b": frame.n_over_4b,
        "header_min": frame.header_min,
        "header_max": frame.header_max,
        "header_ncounts": frame.header_ncounts,
        "frame_number": frame.number,
        "run": frame.run,
        "header": dict(frame.header),
    }
    return m
