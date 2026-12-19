"""TIFF / PNG / JPEG reader (scientific TIFF via tifffile, rest via Pillow)."""

from __future__ import annotations

import os

import numpy as np

__all__ = ["load_tiff", "load_pil"]


def load_tiff(path, index: int = 0):
    path = os.fspath(path)
    try:
        import tifffile
    except ImportError:
        tifffile = None
    meta: dict = {"format_name": "TIFF", "notes": []}

    if tifffile is not None:
        with tifffile.TiffFile(path) as tf:
            series = tf.series[0] if tf.series else tf.pages[0]
            arr = np.asarray(series.asarray() if series.ndim >= 2 else series.asarray())
            if arr.ndim == 3 and arr.shape[0] in (3, 4) and index == 0:
                # RGB A: keep as-is for display
                pass
            elif arr.ndim == 3:
                arr = arr[min(index, arr.shape[0] - 1)]
            meta["n_pages"] = len(tf.pages)
            meta["dtype"] = str(arr.dtype)
            desc = getattr(tf.pages[0], "description", None)
            if desc:
                meta["image_description"] = str(desc)[:2000]
            for tag in ("ImageDescription", "Software", "DateTime"):
                v = tf.pages[0].tags[tag].value if tag in tf.pages[0].tags else None
                if v:
                    meta.setdefault("tiff_tags", {})[tag] = str(v)[:200]
    else:
        from PIL import Image

        with Image.open(path) as im:
            arr = np.asarray(im)
            meta["tiff_tags"] = dict(im.info)
    if arr.ndim == 2:
        meta.setdefault("nrows", arr.shape[0])
        meta.setdefault("ncols", arr.shape[1])
    return arr, meta


def load_pil(path, index: int = 0):
    from PIL import Image

    path = os.fspath(path)
    meta: dict = {"format_name": os.path.splitext(path)[1].lstrip(".").upper()}
    with Image.open(path) as im:
        arr = np.asarray(im)
        info = {k: str(v)[:200] for k, v in im.info.items()}
        if info:
            meta["image_info"] = info
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        meta.setdefault("notes", []).append("RGB image: shown via luminance")
    if arr.ndim == 2:
        meta.setdefault("nrows", arr.shape[0])
        meta.setdefault("ncols", arr.shape[1])
    return arr, meta
