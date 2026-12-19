"""Pure-Python crystallographic geometry and detector maths.

Ported (dependency-free: numpy only) from the validated scripts in this
project:

* ``dxtbx-theta/dxtbx_theta/geometry.py``  - the swung-out detector model
  cross-validated against DIALS/dxtbx to ~1e-13 deg;
* ``sfrm2imosflm.py``                      - the working MOSFLM/iMosflm
  recipe (beam strike, perpendicular vs slant distance, DETPAR handling,
  resolution at a pixel).

Frame conventions (Bruker lab frame, as encoded in sfrm2imosflm.py):

* incident beam ``s0 = (0, 0, +1)``;
* detector panel perpendicular distance ``D`` along the beam at 2theta = 0,
  i.e. the panel normal foot is at ``(0, 0, D)``;
* columns (fast) ``+X_b``, rows (slow) ``+Y_b``;
* omega and 2theta rotate right-handed about ``(0, -1, 0)``.

Key formulae (all re-derived and re-checked in ``app/checks.py``):

* swung beam strike:      ``col = col0 + D*tan(2theta)/px``   (rows unchanged)
* slant beam path:        ``D/cos(2theta)``  -- NOT the detector distance
* scattering at pixel:    ``rel = u*e_u + v*e_v + D*n``,  ``cos(2ts) = rel_z/|rel|``
* Bragg:                  ``d = lambda / (2*sin(theta))``,  ``q = 4*pi*sin(theta)/lambda``
* d-spacing:              ``1/d^2 = h^T G* h``  (metric tensor of the cell)
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

__all__ = [
    "wrap_angle_180",
    "pad16",
    "axis_angle_matrix",
    "swing_shift_mm",
    "beam_path_mm",
    "swung_beam_pixel",
    "direct_basis",
    "reciprocal_basis",
    "cell_volume",
    "d_spacing",
    "bragg_omegas",
    "pixel_at_omega",
    "pixel_scattering",
    "panel_resolution_report",
]

# ----------------------------------------------------------------------
# angles
# ----------------------------------------------------------------------


def wrap_angle_180(deg: float) -> float:
    """Wrap an angle into (-180, 180]; 342.87 -> -17.13."""
    val = ((deg + 180.0) % 360.0) - 180.0
    if val <= -180.0:
        val += 360.0
    return val


def pad16(nbytes: int) -> int:
    """Round a byte length up to the next multiple of 16 (Bruker rule)."""
    return ((nbytes + 15) // 16) * 16


def axis_angle_matrix(axis: Sequence[float], angle_deg: float) -> np.ndarray:
    """Right-handed rotation matrix about ``axis`` (Rodrigues' formula).

    Replaces scitbx ``matrix.col(axis).axis_and_angle_as_r3_rotation_matrix``
    from the original geometry module.
    """
    a = np.asarray(axis, dtype=float)
    n = float(np.linalg.norm(a))
    if n < 1e-15:
        raise ValueError("rotation axis must be non-zero")
    a = a / n
    t = math.radians(angle_deg)
    c, s = math.cos(t), math.sin(t)
    K = np.array(
        [[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]]
    )
    return np.eye(3) + math.sin(t) * K + (1.0 - c) * (K @ K)


# Bruker omega / 2theta axis (right-handed positive) in the Bruker lab frame.
OMEGA_AXIS_BRUKER = np.array([0.0, -1.0, 0.0])
# Proper rotation Bruker -> dxtbx lab frame: X_b -> +x, Y_b -> -y, Z_b -> -z.
Q_BRUKER_TO_DXTBX = np.diag([1.0, -1.0, -1.0])


# ----------------------------------------------------------------------
# the two-theta swing
# ----------------------------------------------------------------------


def swing_shift_mm(distance_mm: float, two_theta_deg: float) -> float:
    """Displacement of the direct beam along the fast (column) axis, in mm.

    ``Delta = D * tan(2theta)`` with D the *perpendicular* distance.
    """
    return distance_mm * math.tan(math.radians(two_theta_deg))


def beam_path_mm(distance_mm: float, two_theta_deg: float) -> float:
    """Slant path length of the direct beam (do NOT use as detector distance)."""
    c = math.cos(math.radians(two_theta_deg))
    if abs(c) < 1e-12:
        return float("inf")
    return distance_mm / c


def swung_beam_pixel(
    beam_col_px: float,
    beam_row_px: float,
    distance_mm: float,
    two_theta_deg: float,
    pixel_size_mm: float,
) -> tuple[float, float]:
    """Where the direct beam actually strikes the panel, in pixel coordinates.

    Bruker stores ``CENTER`` as the beam position at 2theta = 0, so the swing
    shifts the strike point along columns only::

        col = col0 + D*tan(2theta)/px,   row = row0
    """
    return (
        beam_col_px + swing_shift_mm(distance_mm, two_theta_deg) / pixel_size_mm,
        beam_row_px,
    )


# ----------------------------------------------------------------------
# unit cell and reciprocal space
# ----------------------------------------------------------------------


def direct_basis(cell_params: Sequence[float]) -> np.ndarray:
    """Direct basis as matrix *columns* (a, b, c), crystallographic setting.

    a along x, b in the xy plane (same construction as dxtbx_theta.geometry).
    """
    a, b, c = (float(v) for v in cell_params[:3])
    alpha, beta, gamma = (math.radians(v) for v in cell_params[3:6])
    ca, cb, cg = math.cos(alpha), math.cos(beta), math.cos(gamma)
    sg = math.sin(gamma)
    A = np.zeros((3, 3))
    A[0, 0] = a
    A[0, 1] = b * cg
    A[1, 1] = b * sg
    A[0, 2] = c * cb
    A[1, 2] = c * (ca - cb * cg) / sg
    A[2, 2] = math.sqrt(max(1e-12, c * c - A[0, 2] ** 2 - A[1, 2] ** 2))
    return A


def reciprocal_basis(cell_params: Sequence[float]) -> np.ndarray:
    """Direct basis (columns a,b,c) -> reciprocal basis (columns a*,b*,c*)."""
    return np.linalg.inv(direct_basis(cell_params)).T


def cell_volume(cell_params: Sequence[float]) -> float:
    """V = a . (b x c) of the direct basis."""
    A = direct_basis(cell_params)
    return float(abs(np.linalg.det(A)))


_GSTAR_CACHE: dict = {}


def _g_star(cell_params: Sequence[float]) -> np.ndarray:
    """Metric tensor of the reciprocal basis: G* = (A^T A)^-1, so that
    1/d^2 = h^T G* h  (crystallographic convention, |g*| = 1/d, no 2*pi)."""
    key = tuple(round(float(v), 12) for v in cell_params[:6])
    if key not in _GSTAR_CACHE:
        A = direct_basis(cell_params)
        _GSTAR_CACHE[key] = np.linalg.inv(A.T @ A)
    return _GSTAR_CACHE[key]


def d_spacing(cell_params: Sequence[float], hkl: Sequence[int]) -> float:
    """d-spacing from the metric tensor (independent of the basis code)."""
    h = np.asarray(hkl, dtype=float)
    s2 = float(h @ (_g_star(cell_params) @ h))
    return 1.0 / math.sqrt(s2) if s2 > 0 else float("inf")


# ----------------------------------------------------------------------
# forward model: where a reflection lands
# ----------------------------------------------------------------------


def bragg_omegas(
    cell_params: Sequence[float],
    ub_bruker: Sequence[Sequence[float]],
    hkl: Sequence[int],
    wavelength: float,
) -> list[float]:
    """All omega values (deg, in [0, 360)) at which ``hkl`` satisfies Bragg.

    With ``s0`` the unit incident-beam vector and ``m`` the rotation axis,
    ``s0`` is perpendicular to ``m``, so splitting ``g* = g_par + g_perp``
    gives the scalar Bragg condition

        |g_perp| cos(omega - phi0) = -(wavelength / 2) |g*|^2

    which has (generally) two solutions per revolution.
    """
    g0 = np.asarray(ub_bruker, dtype=float) @ np.asarray(hkl, dtype=float)
    gsq = float(g0 @ g0)
    if gsq <= 0:
        return []
    m = OMEGA_AXIS_BRUKER
    g_par = float(g0 @ m) * m
    g_perp = g0 - g_par
    gperp_n = float(np.linalg.norm(g_perp))
    if gperp_n < 1e-9:
        return []  # reflection on the rotation axis: never moves with omega

    e1 = g_perp / gperp_n
    e2 = np.cross(m, e1)
    s0 = np.array([0.0, 0.0, 1.0])
    phi0 = math.atan2(float(s0 @ e2), float(s0 @ e1))
    cosv = -(wavelength * gsq) / (2.0 * gperp_n)
    if abs(cosv) > 1.0:
        return []
    d = math.degrees(math.acos(cosv))
    phi0_deg = math.degrees(phi0)
    return [((phi0_deg - d) % 360.0), ((phi0_deg + d) % 360.0)]


def pixel_at_omega(
    wavelength: float,
    distance_mm: float,
    pixel_size_mm: float,
    beam_col_px: float,
    beam_row_px: float,
    ub_bruker: Sequence[Sequence[float]],
    hkl: Sequence[int],
    omega_deg: float,
    two_theta_deg: float = 0.0,
) -> tuple[float, float] | None:
    """Pixel (col, row) of ``hkl`` at a known omega, or None if off-panel.

    The scattered direction follows from ``s = s0 + wavelength * g*(omega)``
    (already normalised because Bragg's law holds), which is then intersected
    with the *tilted* panel at perpendicular distance D.  The panel basis in
    the Bruker frame is

        n = (-sin 2t, 0, cos 2t),  e_u = (cos 2t, 0, sin 2t),  e_v = (0, 1, 0)

    and the beam does NOT pass through pixel (0,0): the panel origin sits
    beam_col_px / beam_row_px away from the beam axis (exactly what
    DetectorFactory does with (0,0,-D) - fast*bx - slow*by).
    """
    g0 = np.asarray(ub_bruker, dtype=float) @ np.asarray(hkl, dtype=float)
    R = axis_angle_matrix(OMEGA_AXIS_BRUKER, omega_deg)
    g_rot = R @ g0

    s0 = np.array([0.0, 0.0, 1.0])
    s_out = s0 + float(wavelength) * g_rot
    norm = float(np.linalg.norm(s_out))
    if norm <= 0:
        return None
    s_out = s_out / norm

    a = math.radians(two_theta_deg)
    n_b = np.array([-math.sin(a), 0.0, math.cos(a)])
    e_u = np.array([math.cos(a), 0.0, math.sin(a)])
    e_v = np.array([0.0, 1.0, 0.0])
    D = float(distance_mm)

    denom = float(s_out @ n_b)
    if abs(denom) < 1e-12:
        return None
    t = D / denom
    if t <= 0:
        return None
    hit = s_out * t
    rel = hit - n_b * D  # position relative to the foot of the panel normal
    return float(rel @ e_u) / pixel_size_mm + beam_col_px, float(
        rel @ e_v
    ) / pixel_size_mm + beam_row_px


# ----------------------------------------------------------------------
# inverse model: what does a pixel see?
# ----------------------------------------------------------------------


def pixel_scattering(
    col: float,
    row: float,
    two_theta_deg: float,
    distance_mm: float,
    pixel_size_mm: float,
    beam_col_px: float,
    beam_row_px: float,
    wavelength: float,
) -> dict:
    """Scattering geometry seen by pixel (col, row) of a swung-out panel.

    Mirrors ``sfrm2imosflm.py::_res_at_bruker_px``: the hit point on the
    tilted panel gives the scattering angle from the direct beam, hence the
    resolution ``d = lambda / (2 sin(theta))`` and ``q = 4 pi sin(theta)/lambda``.

    Returns a dict with u_mm, v_mm, r_mm, two_theta_scat_deg, d_A, q_A, and
    ``forward`` (True at the unscattered beam strike, where d -> inf).
    """
    tt = math.radians(two_theta_deg)
    sin_t, cos_t = math.sin(tt), math.cos(tt)
    u = (float(col) - float(beam_col_px)) * float(pixel_size_mm)
    v = (float(row) - float(beam_row_px)) * float(pixel_size_mm)
    n_b = np.array([-sin_t, 0.0, cos_t])
    e_u = np.array([cos_t, 0.0, sin_t])
    e_v = np.array([0.0, 1.0, 0.0])
    rel = u * e_u + v * e_v + float(distance_mm) * n_b
    r = float(np.linalg.norm(rel))
    if r <= 0:
        return dict(u_mm=u, v_mm=v, r_mm=0.0, two_theta_scat_deg=90.0,
                    d_A=float("inf"), q_A=0.0, forward=False)
    cos2ts = float(np.clip(rel[2] / r, -1.0, 1.0))  # rel . s0 with s0=(0,0,1)
    two_theta_scat = math.degrees(math.acos(cos2ts))
    sin_half = math.sin(math.radians(two_theta_scat) / 2.0)
    forward = sin_half < 1e-9
    d_A = wavelength / (2.0 * sin_half) if not forward else float("inf")
    q_A = 4.0 * math.pi * sin_half / wavelength if not forward else 0.0
    return dict(
        u_mm=u,
        v_mm=v,
        r_mm=r,
        two_theta_scat_deg=two_theta_scat,
        d_A=d_A,
        q_A=q_A,
        forward=forward,
    )


def resolution_field(
    two_theta_deg: float,
    distance_mm: float,
    pixel_size_mm: float,
    beam_col_px: float,
    beam_row_px: float,
    wavelength: float,
    ncols: int,
    nrows: int,
) -> np.ndarray:
    """Vectorised d-spacing (Angstrom) over the whole pixel grid.

    Same maths as :func:`pixel_scattering`, evaluated for every pixel at
    once::

        rel_x = u*cos(2t) - D*sin(2t)
        rel_y = v
        rel_z = u*sin(2t) + D*cos(2t)
        cos(2t_s) = rel_z / |rel| ,   d = lambda / (2 sin(t_s))

    with ``u = (col - col0)*px``, ``v = (row - row0)*px`` measured from the
    **2theta = 0** beam centre.  The value is ``inf`` at the beam strike.

    Note the geometry: the iso-d curves are the intersections of a cone
    about the beam with the *tilted* panel plane, i.e. conic sections --
    circles only when 2theta = 0, ellipses elongated along the swing
    direction otherwise.
    """
    a = math.radians(two_theta_deg)
    sa, ca = math.sin(a), math.cos(a)
    u = (np.arange(ncols, dtype=float) - float(beam_col_px)) * pixel_size_mm
    v = (np.arange(nrows, dtype=float) - float(beam_row_px)) * pixel_size_mm
    U = u[None, :]
    V = v[:, None]
    rel_x = U * ca - float(distance_mm) * sa
    rel_y = np.broadcast_to(V, (nrows, ncols))
    rel_z = U * sa + float(distance_mm) * ca
    r = np.sqrt(rel_x * rel_x + rel_y * rel_y + rel_z * rel_z)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos2ts = np.clip(rel_z / np.where(r > 0, r, 1.0), -1.0, 1.0)
        sin_half = np.sin(np.arccos(cos2ts) / 2.0)
        d = np.where(sin_half > 1e-12, wavelength / (2.0 * sin_half), np.inf)
    return d


def panel_resolution_report(
    two_theta_deg: float,
    distance_mm: float,
    pixel_size_mm: float,
    beam_col_px: float,
    beam_row_px: float,
    nrows: int,
    ncols: int,
    wavelength: float,
) -> list[tuple[str, float, float, float, float, float]]:
    """Resolution (and q) at the beam strike, panel centre and the 4 corners.

    Each row: (label, col_px, row_px, d_A, q_A, two_theta_scat_deg).
    """
    bc, br = swung_beam_pixel(
        beam_col_px, beam_row_px, distance_mm, two_theta_deg, pixel_size_mm
    )
    pts = [
        ("beam strike (2theta=0 centre + swing)", bc, br),
        ("panel centre (0,0)", 0.0, 0.0),
        ("corner top-left", 0.0, 0.0),
        ("corner top-right", float(ncols - 1), 0.0),
        ("corner bottom-left", 0.0, float(nrows - 1)),
        ("corner bottom-right", float(ncols - 1), float(nrows - 1)),
    ]
    pts[1] = ("panel centre", (ncols - 1) / 2.0, (nrows - 1) / 2.0)
    pts[2] = ("corner (row 0, col 0)", 0.0, 0.0)
    out = []
    for label, c, r in pts:
        s = pixel_scattering(
            c, r, two_theta_deg, distance_mm, pixel_size_mm,
            beam_col_px, beam_row_px, wavelength,
        )
        out.append((label, c, r, s["d_A"], s["q_A"], s["two_theta_scat_deg"]))
    return out
