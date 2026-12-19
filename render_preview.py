"""Render a preview of what the GUI image tab shows, using the GUI's own
prepare_display/downsample + beam-marker logic (Agg backend, head-less)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sys

sys.path.insert(0, ".")
from app.readers import load_image
from app import gui as G

path = sys.argv[1] if len(sys.argv) > 1 else "examples/demo_data/sim_0006.sfrm"
meta, data = load_image(path)
show, k = G.downsample(np.asarray(data))
arr, vmin, vmax = G.prepare_display(show, False, 1.0, 99.8)

fig, ax = plt.subplots(figsize=(9, 9), dpi=110)
im = ax.imshow(arr, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
if meta.beam_col is not None:
    ax.plot(meta.beam_col / k, meta.beam_row / k, "+", color="cyan", ms=16, mew=2)
    ax.annotate("beam (2theta=0)", (meta.beam_col / k, meta.beam_row / k),
                textcoords="offset points", xytext=(8, 8), color="cyan", fontsize=10)
sw = meta.swing()
if sw is not None:
    bc, br = sw["beam_col"] / k, sw["beam_row"] / k
    ax.plot(bc, br, "o", mfc="none", mec="red", ms=20, mew=2)
    ax.annotate("beam strike (swung, 2theta=%.0f deg)" % sw["two_theta"], (bc, br),
                textcoords="offset points", xytext=(10, -14), color="red", fontsize=10)
    ax.plot([meta.beam_col / k, bc], [meta.beam_row / k, br], "r--", lw=1)
title = "%s  |  %s" % (meta.name, meta.format_name)
if sw is not None:
    title += ("\nswing shift = D*tan(2t) = %+.3f mm;  "
              "slant path = D/cos(2t) = %.3f mm" % (sw["shift_mm"], sw["beam_path_mm"]))
ax.set_title(title)
# iso-resolution rings: conic sections on the (tilted) panel
if sw is not None and meta.wavelength:
    from app import geometry as _gm

    field = _gm.resolution_field(sw["two_theta"], meta.distance_mm,
                                 meta.pixel_size_mm, meta.beam_col or 0.0,
                                 meta.beam_row or 0.0, meta.wavelength,
                                 data.shape[-1], data.shape[-2])
    field = field[::k, ::k]
    fin = field[np.isfinite(field)]
    if fin.size:
        dmin = float(fin.min())
        levels = list(np.geomspace(dmin, dmin * 6.0, 6))
        masked = np.ma.masked_where(~np.isfinite(field), field)
        cs = ax.contour(masked, levels=levels, colors="cyan", linewidths=0.9)
        ax.clabel(cs, fmt="%.1f", fontsize=7, colors="cyan")
        ax.set_title(ax.get_title() + f"\niso-d shells: {', '.join(f'{l:.1f}' for l in levels)} A")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="intensity")
fig.tight_layout()
out = sys.argv[2] if len(sys.argv) > 2 else "../previews/crystal_viewer_demo.png"
fig.savefig(out)
print("saved", out)
