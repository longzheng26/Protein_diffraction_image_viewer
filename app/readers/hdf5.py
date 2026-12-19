"""HDF5 reader for modern detectors: Eiger, Pilatus (h5), ADSC, NXmx/NXmx-style.

Strategy: locate the image dataset (``/entry/data/data``, ``/entry_*/data/data``,
or any large ``data``/``DATA`` dataset), take frame ``index`` (or the whole
stack when the dataset is 3-D and ``index`` is None), then walk the file for
scalar datasets/attributes whose names are known detector-parameter keywords
(case-insensitive) and expose them under canonical names.
"""

from __future__ import annotations

import os

import numpy as np

__all__ = ["is_hdf5", "load_hdf5"]

_DATA_NAMES = ("data",)

# canonical name -> candidate keys (lowercase, substring match on dataset path leaf)
_KEYMAP = {
    "distance_mm": ("detector_distance", "sample_detector_distance", "distance"),
    "pixel_size_mm": ("x_pixel_size",),
    "pixel_size_y_mm": ("y_pixel_size",),
    "beam_col_px": ("beam_center_x", "x_beam_center", "beam_x", "center_x", "x_center", "fast_axis_position"),
    "beam_row_px": ("beam_center_y", "y_beam_center", "beam_y", "center_y", "y_center", "slow_axis_position"),
    "wavelength": ("wavelength",),
    "exposure_time": ("exposure_time", "exposure_period", "live_time"),
    "omega_deg": ("omega",),
    "phi_deg": ("phi",),
    "chi_deg": ("chi",),
    "kappa_deg": ("kappa",),
    "two_theta_deg": ("two_theta", "twotheta", "detector_2theta"),
    "scan_axis": ("scan_axis",),
    "image_index": ("image_key", "image_index", "frame_number"),
    "gain": ("gain", "gain_map"),
    "detector": ("detector", "sensor"),
    "model": ("model",),
}

_EV_TO_KEV = 1000.0
# lambda[A] = 12.39842 keV*A / E[keV]
_HC_KEV_A = 12.398419843320026


def is_hdf5(path) -> bool:
    try:
        with open(path, "rb") as fh:
            return fh.read(8) == b"\x89HDF\r\n\x1a\n"
    except OSError:
        return False


def _scalar(value):
    try:
        arr = np.asarray(value)
        if arr.size == 1 and arr.dtype.kind in "iuf" and not isinstance(value, bytes):
            return arr.ravel()[0].item()
        if arr.size == 1 and isinstance(arr.ravel()[0], (int, float)):
            return arr.ravel()[0]
    except Exception:
        pass
    return None


def load_hdf5(path, index: int = 0):
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "h5py is required for HDF5 images (run.sh/run.bat install it)"
        ) from exc

    path = os.fspath(path)
    meta: dict = {"format_name": "HDF5", "notes": []}

    with h5py.File(path, "r") as fh:
        # --- find the data dataset -------------------------------------
        candidates = []

        def _visit(name, obj):
            if isinstance(obj, h5py.Dataset) and obj.ndim >= 2:
                leaf = name.rsplit("/", 1)[-1].lower()
                if leaf in _DATA_NAMES or name.lower().endswith("/data/data"):
                    candidates.append((name, obj))

        fh.visititems(_visit)
        if not candidates:
            raise ValueError(f"{path}: no image dataset (*/data) found in HDF5 file")
        # prefer the shortest path (usually /entry/data/data)
        candidates.sort(key=lambda t: (len(t[0]), t[0]))
        data_name, ds = candidates[0]
        meta["data_path"] = data_name
        meta["n_images_in_file"] = int(ds.shape[0]) if ds.ndim >= 3 else 1

        if ds.ndim >= 3:
            if index is None:
                arr = np.asarray(ds[()])
            else:
                arr = np.asarray(ds[min(index, ds.shape[0] - 1)])
        else:
            arr = np.asarray(ds[()])

        # --- walk for scalar parameters ---------------------------------
        found: dict = {}

        def _scan(name, obj):
            low = name.lower()
            leaf = low.rsplit("/", 1)[-1]
            if isinstance(obj, h5py.Dataset):
                v = _scalar(obj[()]) if obj.shape in ((), (1,)) else None
                if v is not None:
                    for canon, keys in _KEYMAP.items():
                        if any(k in leaf for k in keys) and canon not in found:
                            found[canon] = (v, name)
            if isinstance(obj, h5py.Group):
                for attr_name, attr_val in obj.attrs.items():
                    v = _scalar(attr_val)
                    if v is None:
                        continue
                    low_attr = str(attr_name).lower()
                    for canon, keys in _KEYMAP.items():
                        if any(k in low_attr for k in keys) and canon not in found:
                            found[canon] = (v, f"{name}.attr:{attr_name}")

        fh.visititems(_scan)

        for canon, (v, src) in found.items():
            meta[canon] = v
            meta.setdefault("param_sources", {})[canon] = src

        # Eiger stores the beam energy in keV; convert when no wavelength
        energy = None

        def _find_energy(name, obj):
            nonlocal energy
            if isinstance(obj, h5py.Dataset) and obj.shape == () and "energy" in name.lower():
                v = _scalar(obj[()])
                if v is not None:
                    energy = (float(v), name)

        if "wavelength" not in meta and energy is None:
            fh.visititems(_find_energy)
        if "wavelength" not in meta and energy is not None:
            e, src = energy
            if e > 100:  # assume eV
                e /= _EV_TO_KEV
            if 1.0 < e < 100.0:
                meta["wavelength"] = _HC_KEV_A / e
                meta["energy_kev"] = e
                meta.setdefault("notes", []).append(
                    f"wavelength derived from energy {e:.4f} keV ({src})"
                )

        meta["h5_structure"] = _structure(fh, h5py)

    if arr.ndim == 2:
        meta.setdefault("nrows", arr.shape[0])
        meta.setdefault("ncols", arr.shape[1])
    elif arr.ndim == 3:
        meta.setdefault("nrows", arr.shape[1])
        meta.setdefault("ncols", arr.shape[2])
    meta.setdefault("dtype", str(arr.dtype))
    return arr, meta


def _structure(fh, h5py, max_groups: int = 60) -> str:
    """Compact textual outline of the file (first ``max_groups`` objects)."""
    lines = []

    def _visit(name, obj):
        if len(lines) < max_groups:
            kind = "D" if isinstance(obj, h5py.Dataset) else "G"
            shape = getattr(obj, "shape", "")
            lines.append(f"  {kind} {name} {shape}")

    try:
        fh.visititems(_visit)
    except Exception:
        pass
    return "\n".join(lines)
