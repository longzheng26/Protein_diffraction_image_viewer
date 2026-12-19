"""Unified frame model: metadata normalisation + human-readable reports.

Every reader returns its own metadata dict; :class:`FrameMeta` normalises the
fields the viewer displays (detector parameters, angles, geometry) and can
render them as rows for the GUI tabs or as text for the ``--info`` CLI.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import geometry as gm

__all__ = ["FrameMeta", "fmt"]


def fmt(v, spec="", default="—") -> str:
    """Format a value for display; None/NaN -> default."""
    if v is None:
        return default
    try:
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return default if math.isnan(v) else ("inf" if v > 0 else "-inf")
    except TypeError:
        pass
    if isinstance(v, float):
        if spec.endswith(("d", "i")):
            return format(int(v), spec)
        return format(v, spec) if spec else f"{v:.6g}"
    return str(v)


@dataclass
class FrameMeta:
    path: str
    format_name: str
    raw: dict
    data: np.ndarray | None = None

    # ------------------------------------------------------------------
    # normalised accessors
    # ------------------------------------------------------------------
    def _g(self, *keys, default=None):
        for k in keys:
            if k in self.raw and self.raw[k] is not None:
                return self.raw[k]
        return default

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    @property
    def nrows(self):
        return self._g("nrows", default=self.data.shape[0] if self.data is not None and self.data.ndim >= 1 else None)

    @property
    def ncols(self):
        return self._g("ncols", default=self.data.shape[-1] if self.data is not None and self.data.ndim >= 2 else None)

    @property
    def detector(self):
        return self._g("detector", "detector_full", "model", default="unknown")

    @property
    def pixel_size_mm(self):
        return self._g("pixel_size_mm")

    @property
    def distance_mm(self):
        return self._g("distance_mm")

    @property
    def beam_col(self):
        return self._g("beam_col_px")

    @property
    def beam_row(self):
        return self._g("beam_row_px")

    @property
    def wavelength(self):
        return self._g("wavelength")

    @property
    def two_theta(self):
        return self._g("two_theta_deg", default=0.0)

    @property
    def effective_two_theta(self) -> float:
        """Goniometer 2theta plus DETPAR yaw (the sfrm2imosflm convention)."""
        tt = float(self.two_theta or 0.0)
        detpar = self._g("detpar")
        if detpar is not None and len(detpar) >= 6:
            tt += float(detpar[5])
        return tt

    @property
    def omega(self):
        return self._g("omega_deg")

    @property
    def phi(self):
        return self._g("phi_deg")

    @property
    def chi(self):
        return self._g("chi_deg")

    @property
    def scan_axis(self):
        return self._g("scan_axis", default="?")

    @property
    def scan_osc(self):
        return self._g("scan_increme", "scan_osc", "scan_axis_osc")

    @property
    def scan_start(self):
        return self._g("scan_start", "omega_deg")

    @property
    def exposure(self):
        return self._g("exposure_time")

    @property
    def notes(self) -> list:
        n = list(self._g("notes", default=[]) or [])
        return n

    # ------------------------------------------------------------------
    # derived geometry (the maths, checked in app/checks.py)
    # ------------------------------------------------------------------
    def swing(self) -> dict | None:
        """Swung-out beam geometry, or None when it cannot be computed."""
        px, D = self.pixel_size_mm, self.distance_mm
        if not px or not D:
            return None
        tt = self.effective_two_theta
        bc, br = gm.swung_beam_pixel(self.beam_col or 0.0, self.beam_row or 0.0,
                                     D, tt, px)
        return {
            "two_theta": tt,
            "shift_mm": gm.swing_shift_mm(D, tt),
            "shift_px": gm.swing_shift_mm(D, tt) / px,
            "beam_path_mm": gm.beam_path_mm(D, tt),
            "beam_col": bc,
            "beam_row": br,
            "beam_col_mm": bc * px,
            "beam_row_mm": br * px,
        }

    def resolution_report(self) -> list | None:
        px, D = self.pixel_size_mm, self.distance_mm
        if not px or not D or self.data is None:
            return None
        return gm.panel_resolution_report(
            self.effective_two_theta, D, px,
            self.beam_col or 0.0, self.beam_row or 0.0,
            self.data.shape[-2], self.data.shape[-1],
            self.wavelength or 1.5418,
        )

    # ------------------------------------------------------------------
    # display rows
    # ------------------------------------------------------------------
    def detector_rows(self) -> list:
        r = self.raw
        rows = [
            ("File", self.name),
            ("Format", self.format_name),
            ("Detector", fmt(self.detector)),
        ]
        for label, key, spec in (
            ("Model", "model", ""),
            ("Program", "program", ""),
            ("Target", "target", ""),
            ("Image (rows x cols)", None, ""),
            ("Pixel size (mm)", "pixel_size_mm", ".5f"),
            ("Distance, perpendicular (mm)", "distance_mm", ".3f"),
            ("Wavelength (A)", "wavelength", ".5f"),
            ("Gain (ADU/photon or e-/ADU as stored)", "gain", ".3f"),
            ("Baseline / pedestal", "baseline", ".4g"),
            ("Full scale", "full_scale", ".4g"),
            ("Read noise (e-)", "readnoise_e", ".3f"),
            ("Gain setting", "gain_setting", ""),
            ("Threshold (eV)", "threshold_energy_ev", ".6g"),
            ("Count cutoff", "count_cutoff", ".6g"),
            ("Polarization", "polarization", ".4f"),
            ("Flux", "flux", ".6g"),
            ("Filter transmission", "filter_transmission", ".4f"),
            ("Tau (s)", "tau_s", ".6g"),
            ("Exposure period (s)", "exposure_period", ".6g"),
            ("Sensor thickness (mm)", "sensor_thickness_mm", ".6g"),
            ("N excluded pixels", "n_excluded_pixels", "d"),
            ("Excluded / flat / trim", None, ""),
            ("Source", "source", ""),
            ("Source type", "source_type", ""),
            ("Date", "date", ""),
            ("Header convention", "header_convention", ""),
            ("CIF gain / overload / undefined", None, ""),
            ("Cell (a,b,c,alpha,beta,gamma)", "cell", ""),
            ("Compression / encoding", None, ""),
            ("Beam centre, stored (col, row) px", None, ""),
            ("Frame number", "frame_number", "d"),
            ("Exposure time (s)", "exposure_time", ".4g"),
        ):
            if label.startswith("Image"):
                rows.append((label, f"{fmt(self.nrows)} x {fmt(self.ncols)}"))
            elif label.startswith("Beam centre"):
                rows.append((label, f"{fmt(self.beam_col, '.3f')}, {fmt(self.beam_row, '.3f')}"))
            elif label == "Cell (a,b,c,alpha,beta,gamma)":
                cell = self._g("cell")
                rows.append((label, ", ".join(f"{v:.6g}" for v in cell) if cell else "—"))
            elif key is None:
                groups = {
                    "Excluded / flat / trim": (("n_excluded_pixels", "d"), ("excluded_pixels", ""),
                                               ("flat_field", ""), ("trim_file", "")),
                    "CIF gain / overload / undefined": (("gain_cif", ".4g"), ("overload", ".6g"),
                                                        ("undefined_value", ".6g")),
                    "Compression / encoding": (("compression_type", ""), ("encoding_type", "")),
                }
                parts = [fmt(self._g(k), s) for k, s in groups.get(label, ())]
                parts = [p for p in parts if p != "—"]
                rows.append((label, " / ".join(parts) if parts else "—"))
            else:
                rows.append((label, fmt(self._g(key), spec)))
        if self.data is not None:
            d = self.data
            finite = d[np.isfinite(d)] if d.dtype.kind == "f" else d
            rows.append(("Data min / max / mean",
                         f"{finite.min():.6g} / {finite.max():.6g} / {finite.mean():.6g}"))
            rows.append(("Data dtype", str(d.dtype)))
        for note in self.notes:
            rows.append(("Note", str(note)))
        return rows

    def angle_rows(self) -> list:
        rows = [
            ("Scan axis", fmt(self.scan_axis)),
            ("2theta (deg)", fmt(self._g("two_theta_deg"), ".4f")),
            ("2theta raw (deg)", fmt(self._g("two_theta_raw"), ".4f")),
            ("Effective 2theta incl. DETPAR yaw (deg)", fmt(self.effective_two_theta, ".4f")),
            ("Omega (deg)", fmt(self.omega, ".4f")),
            ("Phi (deg)", fmt(self.phi, ".4f")),
            ("Chi (deg)", fmt(self.chi, ".4f")),
            ("Kappa (deg)", fmt(self._g("kappa_deg"), ".4f")),
            ("Alpha (deg)", fmt(self._g("alpha_deg"), ".4f")),
            ("Phi increment (deg)", fmt(self._g("phi_increment"), ".4f")),
            ("Chi increment (deg)", fmt(self._g("chi_increment"), ".4f")),
            ("Scan start (deg)", fmt(self.scan_start, ".4f")),
            ("Oscillation / step (deg)", fmt(self.scan_osc, ".4f")),
            ("Scan range (deg)", fmt(self._g("scan_range"), ".4f")),
            ("Exposure (s)", fmt(self.exposure, ".4g")),
        ]
        detpar = self._g("detpar")
        if detpar:
            rows.append(("DETPAR (dX,dY,dDist cm; pitch,roll,yaw deg)",
                         ", ".join(f"{float(v):+.4f}" for v in detpar)))
        for label, key in (("Omega end (deg)", "omega_end_deg"), ("Phi end (deg)", "phi_end_deg")):
            if self._g(key) is not None:
                rows.append((label, fmt(self._g(key), ".4f")))
        return rows

    def geometry_rows(self) -> list:
        """Detector geometry with the formulae spelled out (the maths tab)."""
        px, D = self.pixel_size_mm, self.distance_mm
        rows = []
        sw = self.swing()
        tt = self.effective_two_theta
        if sw is None:
            rows.append(("Swing geometry", "needs pixel size AND detector distance in header"))
            return rows
        rows += [
            ("Perpendicular distance D", f"{D:.4f} mm   (Bruker DISTANC is the perpendicular distance, not the slant path)"),
            ("Effective 2theta", f"{tt:+.4f} deg"),
            ("Swing shift  D*tan(2t)",
             f"= {D:.3f} * tan({tt:+.4f}) = {sw['shift_mm']:+.4f} mm  ({sw['shift_px']:+.3f} px along columns)"),
            ("Beam strike (2t=0 centre + swing)",
             f"col = {fmt(self.beam_col, '.3f')} + {sw['shift_px']:+.3f} = {sw['beam_col']:.3f} px,"
             f"  row = {fmt(self.beam_row, '.3f')} px"),
            ("Beam strike (mm)", f"({sw['beam_col_mm']:.3f}, {sw['beam_row_mm']:.3f})"),
            ("Slant beam path  D/cos(2t)",
             f"= {D:.3f} / cos({tt:+.4f}) = {sw['beam_path_mm']:.4f} mm   (beam path only - NOT the detector distance)"),
            ("Pythagoras check", f"sqrt(D^2 + shift^2) = {math.hypot(D, sw['shift_mm']):.6f} mm"),
        ]
        if px and D and self.wavelength and self.data is not None:
            import numpy as _np

            field = gm.resolution_field(
                tt, D, px, self.beam_col or 0.0, self.beam_row or 0.0,
                self.wavelength, self.data.shape[-1], self.data.shape[-2],
            )
            fin = field[_np.isfinite(field)]
            if fin.size:
                i, j = _np.unravel_index(_np.argmin(field), field.shape)
                rows.append(
                    ("Resolution range on panel",
                     f"best d = {fin.min():.3f} A at (row {i}, col {j})  ->  "
                     f"d = inf at the beam strike")
                )
                rows.append(
                    ("Iso-d curves",
                     "conic sections: circles when 2theta = 0, ellipses "
                     "elongated along the swing direction otherwise "
                     "(tick 'd-rings' in the toolbar to overlay them)")
                )
        rep = self.resolution_report()
        if rep and self.wavelength:
            rows.append(("", ""))
            rows.append(("Resolution map", f"lambda = {self.wavelength:.5f} A;  d = lambda / (2 sin(theta)),  q = 4 pi sin(theta) / lambda"))
            for label, c, r, d_A, q, t2s in rep:
                rows.append(
                    (f"  {label}",
                     f"(col {c:.1f}, row {r:.1f})  2theta_scat = {t2s:8.4f} deg  "
                     f"d = {'inf' if math.isinf(d_A) else f'{d_A:.3f}'} A  q = {q:.4f} 1/A")
                )
        return rows

    def header_text(self) -> str:
        if isinstance(self.raw.get("header"), dict):
            return "\n".join(f"{k:<10s}: {v}" for k, v in self.raw["header"].items())
        if "header_text" in self.raw:
            return str(self.raw["header_text"])[:20000]
        if "header" in self.raw:
            return "\n".join(f"{k}={v}" for k, v in self.raw["header"].items())
        if "h5_structure" in self.raw:
            return str(self.raw["h5_structure"])
        out = []
        for k, v in sorted(self.raw.items()):
            if k in ("notes", "param_sources"):
                continue
            out.append(f"{k} = {v}")
        return "\n".join(out)[:20000]
