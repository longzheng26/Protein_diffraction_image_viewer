"""Reader/writer for Bruker ``.sfrm`` frames (the "SIMX" frame format).

The pixel decoding is a port of ``sfrm2imosflm.py:decode_sfrm_pixels`` -- the
reference implementation that has been validated against real APEX output and
used to drive a working MOSFLM/iMosflm reduction.  Both the FORMAT 100
(underflow table + 2-byte/4-byte overflow tables + baseline) and the FORMAT 86
(ASCII overflow table) layouts are handled, together with the ``LINEAR``
multiplier/offset that Bruker sometimes applies on the fly.

Header layout
-------------
The header is a sequence of 80-byte cards ``KEYNAME: value...`` (key occupies
columns 0-6, colon in column 7, value from column 8) and is ``HDRBLKS * 512``
bytes long.  The pixel payload starts at that offset.

Geometry fields that matter for a swung-out detector
----------------------------------------------------
``CENTER``
    Direct beam position **at 2theta = 0** (this is the convention documented
    in ``iotbx/detectors/beam_center_convention.py``: "The beam center is
    defined as the position of the beam when the twotheta setting is 0.0
    degrees").  For VERSION >= 11 the card carries
    ``(X_raw, Y_raw, X_unwrapped, Y_unwrapped)``; the unwrapped pair is used.
``DISTANC``
    ``<distance in cm> <delta>``.  The distance is the *perpendicular*
    sample-to-detector distance, i.e. the distance measured along the detector
    normal, not the slant path of the direct beam (that is D/cos(2theta)).
``ANGLES`` / ``ENDING``
    ``(2theta, omega, phi, chi)`` in degrees for the first/last frame.
``AXIS``
    1 = 2THETA, 2 = OMEGA, 3 = PHI, 4 = CHI (FORTRAN counting).
``START`` / ``INCREME`` / ``RANGE``
    Scan start, per-frame oscillation and total scan range.
``CCDPARM``
    ``<readnoise e->, e-/ADU, e-/photon, bias, full scale>``; the gain in
    ADU/photon is ``e_per_photon / e_per_ADU``.
``NEXP``
    ``<n_exposures, per_exp_bias, baseline>``; ``baseline`` is subtracted from
    the stored pixel values and must be added back.
``NOVERFL``
    FORMAT 100: ``<n_underflow, n_2byte_overflow, n_4byte_overflow>``.
    ``n_underflow == -1`` means no baseline was subtracted.
``NPIXELB``
    ``<bytes_per_pixel, bytes_per_underflow>``.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

__all__ = [
    "SfrmFrame",
    "read_header",
    "decode_frame",
    "read_frame",
    "write_frame",
    "wrap_angle_180",
    "pad16",
]

# Which entry of DISTANC holds the sample-detector distance in cm.  Bruker
# writes ``<distance> <delta>``; iotbx uses ``distance_cm + distance_delta``
# while dxtbx's FormatBrukerModern uses index 1 (the delta) -- we follow the
# convention validated in sfrm2imosflm.py and expose the choice for other
# instruments.
DISTANCE_FIELD = 0


def wrap_angle_180(deg: float) -> float:
    """Wrap an angle into (-180, 180]; 342.87 -> -17.13."""
    val = ((deg + 180.0) % 360.0) - 180.0
    if val <= -180.0:
        val += 360.0
    return val


def pad16(nbytes: int) -> int:
    """Round a byte length up to the next multiple of 16 (Bruker rule)."""
    return ((nbytes + 15) // 16) * 16


def _floats(text: str, default: Sequence[float]) -> list[float]:
    out: list[float] = []
    for tok in str(text).split():
        try:
            out.append(float(tok))
        except ValueError:
            pass
    if len(out) < len(default):
        out.extend(default[len(out) :])
    return out


def _ints(text: str, default: Sequence[int]) -> list[int]:
    out: list[int] = []
    for tok in str(text).split():
        try:
            out.append(int(float(tok)))
        except ValueError:
            pass
    if len(out) < len(default):
        out.extend(default[len(out) :])
    return out


@dataclass
class SfrmFrame:
    """Everything needed to model one ``.sfrm`` frame."""

    path: str = ""
    header: dict[str, str] = field(default_factory=dict)
    header_bytes: int = 0

    # --- image geometry ---
    nrows: int = 0
    ncols: int = 0
    bpp: int = 2
    underflow_bpp: int = 1
    n_underflow: int = 0
    n_over_2b: int = 0
    n_over_4b: int = 0
    baseline: float = 0.0
    linear_scale: float = 1.0
    linear_offset: float = 0.0
    format: int = 100
    version: int = 0

    # --- physics / geometry ---
    wavelength: float = 1.5418
    wavelength_ka1: float = 0.0
    wavelength_ka2: float = 0.0
    wavelength_kb: float = 0.0
    distance_mm: float = 0.0
    distance_cm_raw: float = 0.0
    distance_delta_cm: float = 0.0
    pixel_size_mm: float = 0.1
    beam_col_px: float = 0.0  # direct beam at 2theta = 0, columns
    beam_row_px: float = 0.0  # direct beam at 2theta = 0, rows
    two_theta_deg: float = 0.0  # wrapped goniometer 2theta
    two_theta_raw: float = 0.0
    omega_deg: float = 0.0
    phi_deg: float = 0.0
    chi_deg: float = 0.0
    detpar: tuple[float, ...] = (0.0,) * 6  # dX, dY, dDist, pitch, roll, yaw

    # --- scan ---
    axis_id: int = 2
    scan_start: float = 0.0
    scan_increme: float = 0.0
    scan_range: float = 0.0
    exposure_time: float = 1.0

    # --- detector specifics ---
    dettype: str = ""
    det_name: str = ""
    gain: float | None = None
    full_scale: float | None = None
    readnoise_e: float | None = None
    model: str = ""
    program: str = ""
    target: str = ""
    number: int = 0
    run: int = 1

    # --- checksums written by Bruker ---
    header_min: int | None = None
    header_max: int | None = None
    header_ncounts: int | None = None

    # ------------------------------------------------------------------
    @property
    def axis_name(self) -> str:
        return {1: "2THETA", 2: "OMEGA", 3: "PHI", 4: "CHI"}.get(
            self.axis_id, f"AXIS_{self.axis_id}"
        )

    @property
    def npixels(self) -> int:
        return self.nrows * self.ncols

    def wavelength_dispersion(self) -> float:
        if self.wavelength > 0 and self.wavelength_ka1 > 0 and self.wavelength_ka2 > self.wavelength_ka1:
            return (self.wavelength_ka2 - self.wavelength_ka1) / self.wavelength
        return 0.0


# ----------------------------------------------------------------------
# header
# ----------------------------------------------------------------------


def _cards_to_dict(raw_hdr: str) -> dict[str, str]:
    hdr: dict[str, str] = {}
    joined: set[str] = set()
    for offset in range(0, len(raw_hdr), 80):
        card = raw_hdr[offset : offset + 80]
        if not card or card.startswith("\x1a") or card.startswith("..."):
            break
        if ":" in card[:8]:
            key = card[:7].strip()
            val = card[8:].rstrip("\x1a\x04\x00 ")
            if key in hdr and key in ("TITLE", "CELL", "MATRIX", "DETPAR",
                                      "OCTMASK", "ESDCELL"):
                hdr[key] = f"{hdr[key]} {val}".strip()
            else:
                hdr[key] = val.strip()
            joined.add(key)
    return hdr


def _find_hdrblks(text: str) -> int | None:
    """Locate the HDRBLKS card wherever it sits in the header.

    ``sfrm2imosflm.py`` reads it from the fixed offset 168 (i.e. the third
    card, value at +8).  Real Bruker files agree, but rather than depend on
    the card order we search for it and only fall back to that offset.
    """
    n_cards = min(len(text), 65536) // 80
    for i in range(n_cards):
        card = text[i * 80 : i * 80 + 80]
        if card[:7].strip() == "HDRBLKS":
            try:
                return int(card[8:].replace("\x00", " ").split()[0])
            except (ValueError, IndexError):
                return None
    try:
        return int(text[168:240].replace("\x00", " ").strip().split()[0])
    except (ValueError, IndexError):
        return None


def read_header(path: str | os.PathLike) -> tuple[dict[str, str], int]:
    """Parse the ASCII header of a ``.sfrm`` file.

    Returns ``(header_dict, header_bytes)``.
    """
    path = os.fspath(path)
    with open(path, "rb") as fh:
        head = fh.read(65536).decode("ascii", errors="replace")
        if not head.lstrip().startswith("FORMAT"):
            raise ValueError(
                f"{path}: missing 'FORMAT :' signature -- not a Bruker .sfrm file"
            )
        hdrblks = _find_hdrblks(head)
        if hdrblks is None:
            raise ValueError(f"{path}: cannot find HDRBLKS in the header")
        header_bytes = hdrblks * 512
        fh.seek(0)
        raw = fh.read(header_bytes).decode("ascii", errors="replace")
    return _cards_to_dict(raw), header_bytes


def _pixel_size_from_dettype(dettype: str, ncols: int) -> tuple[float | None, float]:
    """Detector type string -> (pixel size in mm, cm_to_grid).

    Two spellings occur in the wild::

        DETTYPE : ADSC_S10 PIXPERCM:102.4 [CMTOGRID:0.0]   (value attached)
        DETTYPE : ADSC_S10 PIXPERCM: 102.4 [CMTOGRID: 0.0] (value separate)
        DETTYPE : ADSC_S10 102.4 [0.0]        (512-pixel reference grid)

    The reference implementations (sfrm2imosflm.py, dxtbx_theta.sfrm) expect
    the value as a separate token; this port also accepts the attached
    spelling so real APEX headers of either vintage parse.
    """
    toks = [t.strip("[]") for t in dettype.split()]
    cm_to_grid = 0.0

    def _value_after(prefix: str) -> float | None:
        for i, t in enumerate(toks):
            if t == prefix.rstrip(":") or t.startswith(prefix.rstrip(":")):
                rest = t.split(":", 1)[1] if ":" in t else ""
                try:
                    return float(rest)
                except ValueError:
                    if i + 1 < len(toks):
                        try:
                            return float(toks[i + 1])
                        except ValueError:
                            pass
        return None

    pix_per_cm = _value_after("PIXPERCM:")
    if pix_per_cm is not None and pix_per_cm > 0:
        g = _value_after("CMTOGRID:")
        if g is not None:
            cm_to_grid = g
        return 10.0 / pix_per_cm, cm_to_grid
    if len(toks) >= 2:
        try:
            pix512_per_cm = float(toks[1])
        except ValueError:
            return None, cm_to_grid
        if "CMTOGRID" in dettype:
            g = _value_after("CMTOGRID")
            if g is not None:
                cm_to_grid = g
        if pix512_per_cm > 0:
            return (10.0 / pix512_per_cm) * (512.0 / ncols), cm_to_grid
    return None, cm_to_grid


def parse_frame(path: str | os.PathLike) -> SfrmFrame:
    """Read the header of a ``.sfrm`` file into an :class:`SfrmFrame`."""
    path = os.fspath(path)
    hdr, header_bytes = read_header(path)
    f = SfrmFrame(path=path, header=hdr, header_bytes=header_bytes)

    f.format = int(hdr.get("FORMAT", "100").split()[0])
    f.version = int(hdr.get("VERSION", "0").split()[0])
    f.nrows = int(hdr["NROWS"].split()[0])
    f.ncols = int(hdr["NCOLS"].split()[0])
    f.bpp, f.underflow_bpp = _ints(hdr.get("NPIXELB", "2 1"), [2, 1])

    noverfl = _ints(hdr.get("NOVERFL", "0 0 0"), [0, 0, 0])
    if f.format == 100:
        f.n_underflow, f.n_over_2b, f.n_over_4b = noverfl[0], noverfl[1], noverfl[2]
    else:
        f.n_underflow, f.n_over_2b, f.n_over_4b = -1, noverfl[0], 0

    nexp = _ints(hdr.get("NEXP", "1 0 0"), [1, 0, 0])
    f.baseline = float(nexp[2])

    linear = _floats(hdr.get("LINEAR", "1.0 0.0"), [1.0, 0.0])
    f.linear_scale, f.linear_offset = linear[0], linear[1]

    wl = _floats(hdr.get("WAVELEN", "1.5418 0 0 0"), [1.5418, 0.0, 0.0, 0.0])
    f.wavelength, f.wavelength_ka1, f.wavelength_ka2, f.wavelength_kb = wl[:4]

    dist = _floats(hdr.get("DISTANC", "0.0 0.0"), [0.0, 0.0])
    f.distance_cm_raw = dist[0]
    f.distance_delta_cm = dist[1] if len(dist) > 1 else 0.0
    f.distance_mm = 10.0 * dist[DISTANCE_FIELD]

    # CENTER: (X_raw, Y_raw[, X_unwrapped, Y_unwrapped]) -- beam at 2theta = 0
    center = _floats(hdr.get("CENTER", "0 0 0 0"), [0.0, 0.0, 0.0, 0.0])
    if len(center) >= 4 and (center[2] != 0.0 or center[3] != 0.0):
        f.beam_col_px, f.beam_row_px = center[2], center[3]
    else:
        f.beam_col_px, f.beam_row_px = center[0], center[1]

    f.dettype = hdr.get("DETTYPE", "UNKNOWN")
    f.det_name = f.dettype.split()[0] if f.dettype else ""
    px, _ = _pixel_size_from_dettype(f.dettype, f.ncols)
    f.pixel_size_mm = px if px else 0.1

    angles = _floats(hdr.get("ANGLES", "0 0 0 0"), [0.0, 0.0, 0.0, 0.0])[:4]
    f.two_theta_raw = angles[0]
    f.two_theta_deg = wrap_angle_180(angles[0])
    f.omega_deg, f.phi_deg, f.chi_deg = angles[1], angles[2], angles[3]

    f.axis_id = int(hdr.get("AXIS", "2").split()[0])
    f.scan_start = float(hdr.get("START", "0").split()[0])
    f.scan_increme = float(hdr.get("INCREME", "0").split()[0])
    f.scan_range = float(hdr.get("RANGE", str(abs(f.scan_increme))).split()[0])
    f.exposure_time = float(hdr.get("CUMULAT", hdr.get("ELAPSDA", "1.0")).split()[0])

    ccd = _floats(hdr.get("CCDPARM", ""), [0.0, 0.0, 0.0, 0.0, 0.0])[:5]
    f.readnoise_e = ccd[0] if ccd[0] > 0 else None
    if ccd[1] > 0 and ccd[2] > 0:
        f.gain = ccd[2] / ccd[1]
    f.full_scale = ccd[4] if ccd[4] > 0 else None

    f.detpar = tuple(_floats(hdr.get("DETPAR", "0 0 0 0 0 0"), [0.0] * 6)[:6])
    f.model = hdr.get("MODEL", "")
    f.program = hdr.get("PROGRAM", "")
    f.target = hdr.get("TARGET", "")
    f.number = int(float(hdr.get("NUMBER", "0").split()[0])) if hdr.get("NUMBER") else 0
    f.run = int(float(hdr.get("RUN", "1").split()[0])) if hdr.get("RUN") else 1

    f.header_min = int(float(hdr["MINIMUM"].split()[0])) if hdr.get("MINIMUM") else None
    f.header_max = int(float(hdr["MAXIMUM"].split()[0])) if hdr.get("MAXIMUM") else None
    f.header_ncounts = (
        int(float(hdr["NCOUNTS"].split()[0])) if hdr.get("NCOUNTS") else None
    )
    return f


# ----------------------------------------------------------------------
# pixels
# ----------------------------------------------------------------------

_DTYPE = {1: "<u1", 2: "<u2", 4: "<u4"}


def decode_frame(path: str | os.PathLike, frame: SfrmFrame | None = None) -> np.ndarray:
    """Decode the pixel payload of a ``.sfrm`` file into an int64 ndarray.

    The array is shaped ``(nrows, ncols)`` (row-major, i.e. Bruker's
    "row = slow axis" ordering) and has the baseline added back, overflow
    tables expanded and the ``LINEAR`` factor applied -- exactly the
    reconstruction performed by ``sfrm2imosflm.py``.
    """
    path = os.fspath(path)
    if frame is None or frame.path != path:
        frame = parse_frame(path)

    nrows, ncols, bpp = frame.nrows, frame.ncols, frame.bpp
    npix = nrows * ncols

    with open(path, "rb") as fh:
        fh.seek(frame.header_bytes)
        raw_img = fh.read(npix * bpp)
        if len(raw_img) != npix * bpp:
            raise IOError(
                f"{path}: truncated image block ({len(raw_img)} != {npix * bpp} bytes)"
            )

        def _take(nbytes: int) -> bytes:
            if nbytes <= 0:
                return b""
            return fh.read(pad16(nbytes))[:nbytes]

        if frame.format == 100:
            raw_u = _take(frame.n_underflow * frame.underflow_bpp)
            raw_o2 = _take(frame.n_over_2b * 2)
            raw_o4 = _take(frame.n_over_4b * 4)
        else:
            raw_o86 = _take(((frame.n_over_2b * 16 + 511) // 512) * 512)[: frame.n_over_2b * 16]

    raw_raw = np.frombuffer(raw_img, dtype=_DTYPE[bpp])
    img = raw_raw.astype(np.int64)

    if frame.format == 100:
        zero_mask = img == 0

        if bpp == 1 and frame.n_over_2b > 0:
            over2 = np.frombuffer(raw_o2, dtype="<u2").astype(np.int64)
            marker = img == 255
            if int(marker.sum()) != len(over2):
                raise ValueError(
                    f"{path}: 2-byte overflow mismatch ({int(marker.sum())} vs {len(over2)})"
                )
            img[marker] = over2

        if bpp in (1, 2) and frame.n_over_4b > 0:
            over4 = np.frombuffer(raw_o4, dtype="<u4").astype(np.int64)
            marker = img == 65535
            if int(marker.sum()) != len(over4):
                raise ValueError(
                    f"{path}: 4-byte overflow mismatch ({int(marker.sum())} vs {len(over4)})"
                )
            img[marker] = over4

        if frame.n_underflow >= 0:
            # Bruker subtracted the baseline before storing.  Add it back to
            # every pixel, *except* to overflow pixels when the overflow table
            # already holds the complete value (decided with the header MAX).
            baseline = int(round(frame.baseline))
            over_mask = raw_raw == (255 if bpp == 1 else 65535)
            img_plus_b = img + baseline
            if frame.header_max is not None and over_mask.any():
                if int(img_plus_b.max()) != frame.header_max and int(
                    img[over_mask].max()
                ) == frame.header_max:
                    img_plus_b[over_mask] = img[over_mask]
            img = img_plus_b

            if frame.n_underflow > 0 and frame.underflow_bpp > 0:
                if int(zero_mask.sum()) != frame.n_underflow:
                    raise ValueError(
                        f"{path}: underflow mismatch "
                        f"({int(zero_mask.sum())} zeros vs {frame.n_underflow})"
                    )
                udt = {1: "<u1", 2: "<u2"}[frame.underflow_bpp]
                sdt = {1: "<i1", 2: "<i2"}[frame.underflow_bpp]
                u_unsigned = np.frombuffer(raw_u, dtype=udt).astype(np.int64)
                u_signed = np.frombuffer(raw_u, dtype=sdt).astype(np.int64) + baseline
                # The underflow table is stored either unsigned or as a
                # baseline-shifted signed value.  Pick whichever reproduces the
                # header checksums (this disambiguation is taken verbatim from
                # sfrm2imosflm.py, which is validated against real APEX data).
                cand1 = img.copy()
                cand1[zero_mask] = u_unsigned
                cand2 = img.copy()
                cand2[zero_mask] = u_signed
                if (
                    frame.header_ncounts is not None
                    and int(cand2.sum()) == frame.header_ncounts
                    and int(cand1.sum()) != frame.header_ncounts
                ) or (
                    frame.header_min is not None
                    and int(cand2.min()) == frame.header_min
                    and int(cand1.min()) != frame.header_min
                ):
                    img = cand2
                else:
                    img = cand1
    else:
        # FORMAT 86: ASCII table of 16-byte records: 9-char value + 7-char index
        if frame.n_over_2b > 0:
            txt = raw_o86.decode("ascii", errors="replace")
            for i in range(0, len(txt), 16):
                img[int(txt[i + 9 : i + 16])] = int(txt[i : i + 9])

    if frame.linear_scale != 1.0 or frame.linear_offset != 0.0:
        img = np.rint(img * frame.linear_scale + frame.linear_offset).astype(np.int64)

    return img.reshape(nrows, ncols)


def read_frame(path: str | os.PathLike) -> tuple[SfrmFrame, np.ndarray]:
    """Convenience: parse the header and decode the pixels."""
    frame = parse_frame(path)
    return frame, decode_frame(path, frame)


def checksum_report(path: str | os.PathLike) -> list[str]:
    """Compare decoded pixels against the Bruker MINIMUM/MAXIMUM/NCOUNTS."""
    frame, img = read_frame(path)
    warn: list[str] = []
    if frame.header_min is not None and int(img.min()) != frame.header_min:
        warn.append(f"MIN mismatch: decoded={img.min()} header={frame.header_min}")
    if frame.header_max is not None and int(img.max()) != frame.header_max:
        warn.append(f"MAX mismatch: decoded={img.max()} header={frame.header_max}")
    if frame.header_ncounts is not None and int(img.sum()) != frame.header_ncounts:
        warn.append(f"NCOUNTS mismatch: decoded={img.sum()} header={frame.header_ncounts}")
    return warn


# ----------------------------------------------------------------------
# writer (used by the simulator / tests -- not for production data)
# ----------------------------------------------------------------------


def _card(key: str, value: str) -> bytes:
    # padded with spaces (not NULs) so that the reference parser in
    # sfrm2imosflm.py -- which reads HDRBLKS from a fixed offset with .strip()
    # -- understands files written here too.
    text = f"{key:<7s}:{value}"
    return text.encode("ascii").ljust(80, b" ")[:80]


def write_frame(
    path: str | os.PathLike,
    pixels: np.ndarray,
    *,
    wavelength: float = 1.5418,
    distance_mm: float = 200.0,
    pixel_size_mm: float = 0.1,
    beam_col_px: float = 1024.0,
    beam_row_px: float = 1024.0,
    two_theta_deg: float = 0.0,
    omega_deg: float = 0.0,
    phi_deg: float = 0.0,
    chi_deg: float = 0.0,
    axis_id: int = 2,
    scan_start: float = 0.0,
    scan_increme: float = 1.0,
    exposure_time: float = 1.0,
    dettype: str = "ADSC_S10",
    baseline: int = 0,
    gain: float = 1.0,
    number: int = 1,
    run: int = 1,
    hdrblks: int = 15,
    model: str = "D8 GONIOMETER",
) -> None:
    """Write a minimal but valid Bruker FORMAT 100 (SIMX) frame.

    Only used to synthesise test data: the pixel payload is written as plain
    2-byte values with no underflow/overflow tables and no baseline.
    """
    path = os.fspath(path)
    img = np.asarray(pixels)
    if img.ndim != 2:
        raise ValueError("pixels must be 2D (nrows, ncols)")
    nrows, ncols = img.shape

    cards = [
        ("FORMAT", "100"),
        ("VERSION", "20"),
        ("HDRBLKS", str(hdrblks)),
        ("TYPE", "SIMX"),
        ("MODEL", model),
        ("PROGRAM", "SAINT"),
        ("TARGET", "CU"),
        ("FILNAM", os.path.basename(path)),
        ("NROWS", str(nrows)),
        ("NCOLS", str(ncols)),
        ("NPIXELB", "2 1"),
        ("NOVERFL", "0 0 0"),
        ("NEXP", f"1 0 {baseline}"),
        ("LINEAR", "1.0 0.0"),
        ("WAVELEN", f"{wavelength:.6f} 0.0 0.0 0.0"),
        ("DISTANC", f"{distance_mm / 10.0:.6f} 0.0"),
        ("CENTER", f"{beam_col_px:.4f} {beam_row_px:.4f} {beam_col_px:.4f} {beam_row_px:.4f}"),
        (
            "DETTYPE",
            dettype
            if "PIXPERCM:" in dettype
            else f"{dettype} PIXPERCM:{10.0 / pixel_size_mm:.6f}",
        ),
        ("CCDPARM", f"0.70 {1.0 / gain:.6f} 1.0 0.0 65535.0"),
        ("DETPAR", "0.0 0.0 0.0 0.0 0.0 0.0"),
        (
            "ANGLES",
            f"{two_theta_deg:.6f} {omega_deg:.6f} {phi_deg:.6f} {chi_deg:.6f}",
        ),
        (
            "ENDING",
            f"{two_theta_deg:.6f} {omega_deg:.6f} {phi_deg:.6f} {chi_deg:.6f}",
        ),
        ("AXIS", str(axis_id)),
        ("START", f"{scan_start:.6f}"),
        ("INCREME", f"{scan_increme:.6f}"),
        ("RANGE", f"{scan_increme:.6f}"),
        ("CUMULAT", f"{exposure_time:.6f}"),
        ("MINIMUM", str(int(img.min()))),
        ("MAXIMUM", str(int(img.max()))),
        ("NCOUNTS", str(int(img.sum()))),
        ("NFRAMES", "1"),
        ("NUMBER", str(number)),
        ("RUN", str(run)),
    ]

    header = b"".join(_card(k, v) for k, v in cards)
    header += b"\x1a" + b" " * (80 - 1)
    header = header.ljust(hdrblks * 512, b" ")

    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(np.ascontiguousarray(img.astype("<u2")).tobytes())


# ----------------------------------------------------------------------
# format sniffing + test-grade writers (used by checks.py / demo.py)
# ----------------------------------------------------------------------


def is_sfrm(path: str | os.PathLike) -> bool:
    """True if the file starts with the Bruker 'FORMAT :' signature."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(16)
        return head.lstrip().startswith(b"FORMAT") and b":" in head
    except OSError:
        return False


def _cards_bytes(cards: list[tuple[str, str]], hdrblks: int) -> bytes:
    header = b"".join(_card(k, v) for k, v in cards)
    header += b"\x1a" + b" " * (80 - 1)
    return header.ljust(hdrblks * 512, b" ")


def write_frame_full(
    path: str | os.PathLike,
    pixels,
    *,
    baseline: int = 0,
    wavelength: float = 1.5418,
    distance_mm: float = 200.0,
    pixel_size_mm: float = 0.1,
    beam_col_px: float = 256.0,
    beam_row_px: float = 256.0,
    two_theta_deg: float = 0.0,
    omega_deg: float = 0.0,
    phi_deg: float = 0.0,
    chi_deg: float = 0.0,
    axis_id: int = 2,
    scan_start: float = 0.0,
    scan_increme: float = 1.0,
    exposure_time: float = 1.0,
    dettype: str = "ADSC_S10 PIXPERCM:100.0",
    number: int = 1,
    run: int = 1,
    hdrblks: int = 15,
    model: str = "D8 GONIOMETER",
    gain: float = 1.0,
    linear_scale: float = 1.0,
    linear_offset: float = 0.0,
) -> None:
    """Write a FORMAT 100 frame *exercising every decode branch*.

    Given the final (baseline-added-back) ``pixels``, synthesises the stored
    payload the way Bruker APEX does:

    * ``stored = pixels - baseline``;
    * ``stored < 0``          -> underflow table (stored as 0 in the image);
    * ``stored >= 65535``     -> 4-byte overflow table (marker 65535 in the
      image; the table carries the complete baseline-added value);
    * header MINIMUM/MAXIMUM/NCOUNTS are written from the final pixels so the
      decoder's checksum disambiguation can be verified.

    The reader must reproduce ``pixels`` exactly (verified in checks.py).
    """
    img = np.rint(np.asarray(pixels, dtype=np.int64))
    if img.ndim != 2:
        raise ValueError("pixels must be 2D (nrows, ncols)")
    nrows, ncols = img.shape
    if img.min() < 0:
        raise ValueError("test frames must have non-negative final pixels")

    stored = img - int(baseline)
    # stored <= 0 (not < 0): the decoder identifies underflow pixels as the
    # zeros of the stored image, so a stored value of exactly 0 must also go
    # into the underflow table (its final value is >= baseline).
    under = stored <= 0
    over4 = stored >= 65535
    if over4.any() and int(img.max()) != int(img[over4].max()):
        # the decoder decides overflow-table semantics from the header MAX;
        # make sure the global max is an overflow pixel (as in real files)
        raise ValueError("write_frame_full: ensure max(pixels) is an overflow pixel")

    stored_stored = stored.copy()
    stored_stored[under] = 0
    stored_stored[over4] = 65535

    cards = [
        ("FORMAT", "100"),
        ("VERSION", "20"),
        ("HDRBLKS", str(hdrblks)),
        ("TYPE", "SIMX"),
        ("MODEL", model),
        ("PROGRAM", "SAINT"),
        ("TARGET", "CU"),
        ("NROWS", str(nrows)),
        ("NCOLS", str(ncols)),
        ("NPIXELB", "2 1"),
        ("NOVERFL", f"{int(under.sum())} 0 {int(over4.sum())}"),
        ("NEXP", f"1 0 {int(baseline)}"),
        ("LINEAR", f"{linear_scale} {linear_offset}"),
        ("WAVELEN", f"{wavelength:.6f} 0.0 0.0 0.0"),
        ("DISTANC", f"{distance_mm / 10.0:.6f} 0.0"),
        (
            "CENTER",
            f"{beam_col_px:.4f} {beam_row_px:.4f} {beam_col_px:.4f} {beam_row_px:.4f}",
        ),
        ("DETTYPE", dettype),
        ("CCDPARM", f"0.70 {1.0 / gain:.6f} 1.0 0.0 65535.0"),
        ("DETPAR", "0.0 0.0 0.0 0.0 0.0 0.0"),
        (
            "ANGLES",
            f"{two_theta_deg:.6f} {omega_deg:.6f} {phi_deg:.6f} {chi_deg:.6f}",
        ),
        (
            "ENDING",
            f"{two_theta_deg:.6f} {omega_deg:.6f} {phi_deg:.6f} {chi_deg:.6f}",
        ),
        ("AXIS", str(axis_id)),
        ("START", f"{scan_start:.6f}"),
        ("INCREME", f"{scan_increme:.6f}"),
        ("RANGE", f"{scan_increme:.6f}"),
        ("CUMULAT", f"{exposure_time:.6f}"),
        ("MINIMUM", str(int(img.min()))),
        ("MAXIMUM", str(int(img.max()))),
        ("NCOUNTS", str(int(img.sum()))),
        ("NFRAMES", "1"),
        ("NUMBER", str(number)),
        ("RUN", str(run)),
    ]

    # underflow table dtype follows NPIXELB[1] (bytes per underflow entry);
    # real APEX files use 1 byte, so prefer u1 when the values fit
    under_vals = img[under]
    u_bpp = 2 if (under.any() and int(under_vals.max()) > 255) else 1
    cards = [(k, ("2 1" if u_bpp == 1 else "2 2") if k == "NPIXELB" else v) for k, v in cards]

    with open(path, "wb") as fh:
        fh.write(_cards_bytes(cards, hdrblks))
        fh.write(np.ascontiguousarray(stored_stored.astype("<u2")).tobytes())
        # underflow table: pad16-ed, holding the final pixel values
        if under.any():
            vals = np.ascontiguousarray(under_vals.astype("<u1" if u_bpp == 1 else "<u2"))
            fh.write(vals.tobytes())
            pad = pad16(len(vals)) - len(vals)
            fh.write(b"\x00" * pad)
        # 4-byte overflow table: complete (baseline-added) values
        if over4.any():
            vals = np.ascontiguousarray(img[over4].astype("<u4"))
            fh.write(vals.tobytes())
            pad = pad16(len(vals)) - len(vals)
            fh.write(b"\x00" * pad)


def write_frame_86(
    path: str | os.PathLike,
    pixels,
    *,
    baseline: int = 0,
    wavelength: float = 1.5418,
    distance_mm: float = 200.0,
    pixel_size_mm: float = 0.1,
    beam_col_px: float = 256.0,
    beam_row_px: float = 256.0,
    two_theta_deg: float = 0.0,
    omega_deg: float = 0.0,
    hdrblks: int = 15,
    model: str = "D8 GONIOMETER",
) -> None:
    """Write a FORMAT 86 frame (ASCII 16-byte overflow records, 2-byte image).

    Records are ``%9d%7d`` = value + flat pixel index, per the reader.
    """
    img = np.rint(np.asarray(pixels, dtype=np.int64))
    nrows, ncols = img.shape
    stored = img - int(baseline)
    over = stored >= 65535
    stored_stored = stored.copy()
    stored_stored[over] = 65535

    cards = [
        ("FORMAT", "86"),
        ("VERSION", "3"),
        ("HDRBLKS", str(hdrblks)),
        ("TYPE", "SIMX"),
        ("MODEL", model),
        ("PROGRAM", "SAINT"),
        ("NROWS", str(nrows)),
        ("NCOLS", str(ncols)),
        ("NPIXELB", "2 1"),
        ("NOVERFL", f"{int(over.sum())} 0 0"),
        ("NEXP", f"1 0 {int(baseline)}"),
        ("LINEAR", "1.0 0.0"),
        ("WAVELEN", f"{wavelength:.6f} 0.0 0.0 0.0"),
        ("DISTANC", f"{distance_mm / 10.0:.6f} 0.0"),
        (
            "CENTER",
            f"{beam_col_px:.4f} {beam_row_px:.4f} {beam_col_px:.4f} {beam_row_px:.4f}",
        ),
        ("DETTYPE", "ADSC_S10 PIXPERCM:100.0"),
        ("DETPAR", "0.0 0.0 0.0 0.0 0.0 0.0"),
        (
            "ANGLES",
            f"{two_theta_deg:.6f} {omega_deg:.6f} 0.0 0.0",
        ),
        ("AXIS", "2"),
        ("START", "0.0"),
        ("INCREME", "1.0"),
        ("RANGE", "1.0"),
        ("CUMULAT", "1.0"),
        ("MINIMUM", str(int(img.min()))),
        ("MAXIMUM", str(int(img.max()))),
        ("NCOUNTS", str(int(img.sum()))),
    ]

    with open(path, "wb") as fh:
        fh.write(_cards_bytes(cards, hdrblks))
        fh.write(np.ascontiguousarray(stored_stored.astype("<u2")).tobytes())
        if over.any():
            recs = []
            vals = np.asarray(img)[over].ravel()
            idxs = np.flatnonzero(np.asarray(over).ravel())
            order = np.argsort(idxs)
            for k in order:
                recs.append(f"{int(vals[k]):9d}{int(idxs[k]):7d}")
            blob = "".join(recs).encode("ascii")
            fh.write(blob)
            pad = pad16(len(blob))
            fh.write(b" " * (pad - len(blob)))
