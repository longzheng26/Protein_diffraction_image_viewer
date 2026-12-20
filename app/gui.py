"""Tkinter + matplotlib GUI for the Crystal Image Viewer.

Layout::

    +--------------------------------------------------------------+
    | menu: File / Tools / Help                                    |
    +------------------------------+-------------------------------+
    | toolbar: colormap, log,      |  tabs:                       |
    |          percentiles, auto   |   Detector parameters         |
    |------------------------------+   Angles & scan               |
    |                              |   Geometry maths (formulae)   |
    |   image (matplotlib)         |   Checks (per-file + suite)   |
    |   beam-strike marker         |   Raw header                  |
    |------------------------------+-------------------------------+
    | series list (folder mode)    | status bar: cursor readout       |
    +--------------------------------------------------------------+

The cursor readout computes, for the pixel under the mouse: value, mm offset
from the (swung) beam, scattering angle 2theta_scat, resolution d and q --
using exactly the geometry of :mod:`app.geometry`.
"""

from __future__ import annotations

import math
import os
import re
import threading

import numpy as np

try:  # tkinter ships with Python on Windows/macOS and most Linux distros
    import tkinter as tk
    from tkinter import ttk
except ImportError:  # pragma: no cover - handled in run_gui with a hint
    tk = None
    ttk = None

from . import geometry as gm
from .checks import check_file, run_all
from .frame import fmt
from .readers import load_image, supported_extensions

APP_TITLE = "Crystal Image Viewer"
MAX_DISPLAY_PX = 1600

_CMAPS = ["gray", "viridis", "inferno", "magma", "plasma", "cividis", "hot"]


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def collect_files(paths) -> list:
    """Expand files/folders into a sorted list of loadable image files."""
    exts = set(supported_extensions())
    out = []
    for p in paths or []:
        if os.path.isdir(p):
            for name in sorted(os.listdir(p), key=_natural_key):
                full = os.path.join(p, name)
                if os.path.isfile(full) and os.path.splitext(name)[1].lower() in exts:
                    out.append(full)
        elif os.path.isfile(p):
            out.append(p)
    return out


def downsample(a: np.ndarray, max_px: int = MAX_DISPLAY_PX):
    """Block-subsample for display; returns (array, factor)."""
    if a.ndim < 2:
        return a, 1
    m = max(a.shape[-2], a.shape[-1])
    k = int(math.ceil(m / max_px))
    if k <= 1:
        return a, 1
    return a[..., ::k, ::k], k


def prepare_display(data: np.ndarray, log: bool, plo: float, phi: float):
    """Return (imshow_array, vmin, vmax) for the display."""
    a = np.asarray(data)
    if a.ndim == 3 and a.shape[-1] in (3, 4):
        return a, None, None
    a = a.astype(np.float64)
    with np.errstate(invalid="ignore"):
        finite = a[np.isfinite(a)]
    if finite.size == 0:
        return a, 0.0, 1.0
    if log:
        lo = float(np.percentile(finite, plo))
        a = np.log10(np.clip(a - lo + 1.0, 1e-9, None))
        finite = np.log10(np.clip(finite - lo + 1.0, 1e-9, None))
    vmin = float(np.percentile(finite, plo))
    vmax = float(np.percentile(finite, phi))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmax = (vmin if np.isfinite(vmin) else 0.0) + 1.0
    return a, vmin, vmax


class ViewerApp:
    def __init__(self, root, paths=None):
        import matplotlib

        matplotlib.use("TkAgg")
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        self.root = root
        root.title(APP_TITLE)
        root.geometry("1440x900")

        self.files: list[str] = []
        self.idx = -1
        self.meta = None
        self.data = None
        self.ds_factor = 1
        self._busy = False

        # ---------------- menus ----------------
        menubar = tk.Menu(root)
        fm = tk.Menu(root, tearoff=0)
        fm.add_command(label="Open image...", command=self.open_file, accelerator="Ctrl+O")
        fm.add_command(label="Open folder...", command=self.open_folder)
        fm.add_separator()
        fm.add_command(label="Generate demo dataset...", command=self.make_demo)
        fm.add_separator()
        fm.add_command(label="Exit", command=root.quit)
        menubar.add_cascade(label="File", menu=fm)

        tm = tk.Menu(root, tearoff=0)
        tm.add_command(label="Run full maths suite", command=self.run_suite)
        tm.add_command(label="Check current file", command=self.run_file_checks)
        menubar.add_cascade(label="Tools", menu=tm)

        hm = tk.Menu(root, tearoff=0)
        hm.add_command(label="About & conventions", command=self.about)
        menubar.add_cascade(label="Help", menu=hm)
        root.config(menu=menubar)

        # ---------------- layout ----------------

        paned = ttk.PanedWindow(root, orient="horizontal")
        paned.pack(fill="both", expand=True)

        left = ttk.Frame(paned)
        right = ttk.Frame(paned)
        paned.add(left)
        paned.add(right)
        # give the image ~60% of the width once the window is mapped
        def _set_sash():
            try:
                w = paned.winfo_width()
                if w > 100:
                    paned.sashpos(0, int(w * 0.6))
            except Exception:  # noqa: BLE001
                pass

        root.after(200, _set_sash)

        # toolbar
        tb = ttk.Frame(left)
        tb.pack(side="top", fill="x")
        ttk.Button(tb, text="Open...", command=self.open_file).pack(side="left", padx=2, pady=2)
        ttk.Button(tb, text="Folder...", command=self.open_folder).pack(side="left", padx=2)
        ttk.Label(tb, text="colormap:").pack(side="left", padx=(10, 2))
        self.cmap_var = tk.StringVar(value="gray")
        cb = ttk.Combobox(tb, textvariable=self.cmap_var, values=_CMAPS, width=9, state="readonly")
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda e: self.refresh_display())
        self.log_var = tk.BooleanVar(value=False)
        tk.Checkbutton(tb, text="log", variable=self.log_var, command=self.refresh_display).pack(side="left", padx=6)
        ttk.Label(tb, text="low%:").pack(side="left")
        self.plo_var = tk.DoubleVar(value=1.0)
        tk.Spinbox(tb, from_=0.0, to=49.0, increment=0.5, textvariable=self.plo_var, width=5, command=self.refresh_display).pack(side="left")
        ttk.Label(tb, text="high%:").pack(side="left")
        self.phi_var = tk.DoubleVar(value=99.8)
        tk.Spinbox(tb, from_=51.0, to=100.0, increment=0.1, textvariable=self.phi_var, width=6, command=self.refresh_display).pack(side="left")
        ttk.Button(tb, text="Auto", command=self.auto_scale).pack(side="left", padx=4)
        self.rings_var = tk.BooleanVar(value=False)
        tk.Checkbutton(tb, text="d-rings", variable=self.rings_var,
                       command=self.refresh_display).pack(side="left", padx=2)
        ttk.Label(tb, text="shells(A):").pack(side="left")
        self.shells_var = tk.StringVar(value="")
        tk.Entry(tb, textvariable=self.shells_var, width=16).pack(side="left", padx=2)

        # series list
        self.listbox = tk.Listbox(left, height=6, exportselection=False)
        self.listbox.pack(side="bottom", fill="x")
        self.listbox.bind("<<ListboxSelect>>", self.on_list_select)
        self.listbox.bind("<Double-Button-1>", lambda e: self.load_index(self.listbox.curselection()))

        # matplotlib canvas
        self.fig = Figure(figsize=(7, 7), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=left)
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        self.canvas.mpl_connect("motion_notify_event", self.on_motion)
        NavigationToolbar2Tk(self.canvas, left)

        # right: notebook of tabs
        self.notebook = ttk.Notebook(right)
        self.notebook.pack(fill="both", expand=True)
        self.tab_detector = self._make_table_tab("Detector")
        self.tab_angles = self._make_table_tab("Angles & Scan")
        self.tab_geometry = self._make_table_tab("Geometry Maths")
        self.tab_checks = self._make_text_tab("Checks")
        self.tab_header = self._make_text_tab("Raw Header")

        # status bar
        self.status = tk.StringVar(value="Open a file or folder to begin")
        sb = ttk.Label(root, textvariable=self.status, anchor="w", relief="sunken")
        sb.pack(side="bottom", fill="x")

        root.bind("<Control-o>", lambda e: self.open_file())
        root.bind("<Left>", lambda e: self.step(-1))
        root.bind("<Right>", lambda e: self.step(+1))
        root.bind("<Home>", lambda e: self.step(-10**9))
        root.bind("<End>", lambda e: self.step(10**9))

        if paths:
            self.files = collect_files(paths)
            self._sync_list()
            if self.files:
                self.load_index(0)

    # ------------------------------------------------------------------
    def _make_table_tab(self, title):

        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text=title)
        tree = ttk.Treeview(frame, columns=("k", "v"), show="headings", selectmode="browse")
        tree.heading("k", text=title)
        tree.heading("v", text="value")
        tree.column("k", width=300, anchor="w")
        tree.column("v", width=440, anchor="w")
        vsb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=vsb.set)
        tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        return tree

    def _make_text_tab(self, title):

        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text=title)
        txt = tk.Text(frame, wrap="none", background="#1e1e1e", foreground="#d4d4d4")
        vsb = ttk.Scrollbar(frame, orient="vertical", command=txt.yview)
        hsb = ttk.Scrollbar(frame, orient="horizontal", command=txt.xview)
        txt.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        txt.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        return txt

    def _fill_table(self, tree, rows):
        tree.delete(*tree.get_children())
        for label, value in rows:
            tree.insert("", "end", values=(str(label), str(value)))

    # ------------------------------------------------------------------
    # file handling
    # ------------------------------------------------------------------
    def open_file(self):
        from tkinter import filedialog

        path = filedialog.askopenfilename(
            title="Open crystallography image",
            filetypes=[
                ("All supported", "*.sfrm *.cbf *.img *.smv *.mar* *.h5 *.hdf5 *.hdf *.tif *.tiff *.png *.jpg *.jpeg"),
                ("Bruker SFRM", "*.sfrm"),
                ("CBF", "*.cbf"),
                ("HDF5", "*.h5 *.hdf5"),
                ("TIFF", "*.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if path:
            folder = os.path.dirname(path)
            self.files = collect_files([folder]) or [path]
            if path not in self.files:
                self.files = [path]
            self._sync_list()
            try:
                self.load_index(self.files.index(path))
            except ValueError:
                self.load_index(0)

    def open_folder(self):
        from tkinter import filedialog

        folder = filedialog.askdirectory(title="Open folder of images")
        if folder:
            self.files = collect_files([folder])
            self._sync_list()
            if self.files:
                self.load_index(0)
            else:
                self.status.set(f"No supported images found in {folder}")

    def make_demo(self):
        from tkinter import filedialog, messagebox

        folder = filedialog.askdirectory(title="Choose folder for the demo dataset")
        if not folder:
            return

        def _work():
            from .demo import make_demo_dataset

            truth = make_demo_dataset(folder, nrows=1024, ncols=1024)
            self.root.after(0, lambda: self._demo_done(folder, truth))

        self.status.set("Generating demo dataset (swung-out 2theta = 12 deg)...")
        threading.Thread(target=_work, daemon=True).start()

    def _demo_done(self, folder, truth):
        self.files = collect_files([folder])
        self._sync_list()
        if self.files:
            self.load_index(0)
        self.status.set(f"Demo dataset written to {folder} ({len(truth['files'])} frames)")

    def _sync_list(self):
        self.listbox.delete(0, "end")
        for f in self.files:
            self.listbox.insert("end", os.path.basename(f))
        if 0 <= self.idx < len(self.files):
            self.listbox.selection_clear(0, "end")
            self.listbox.selection_set(self.idx)
            self.listbox.see(self.idx)

    def on_list_select(self, _event=None):
        sel = self.listbox.curselection()
        if sel:
            self.load_index(sel[0])

    def step(self, delta):
        if not self.files:
            return
        self.load_index(max(0, min(len(self.files) - 1, self.idx + delta)))

    def load_index(self, i):
        if not (0 <= i < len(self.files)):
            return
        self.idx = i
        path = self.files[i]
        self.status.set(f"Loading {os.path.basename(path)} ...")
        self.root.update_idletasks()
        try:
            self.meta, self.data = load_image(path)
        except Exception as exc:  # noqa: BLE001
            self.data, self.meta = None, None
            # do not leave the previous file's tables on screen
            for tab in (self.tab_detector, self.tab_angles, self.tab_geometry):
                self._fill_table(tab, [("Error", str(exc))])
            self.tab_header.delete("1.0", "end")
            self.refresh_display()
            self.status.set(f"ERROR loading {path}: {exc}")
            return
        self._sync_list()
        self.root.title(f"{APP_TITLE} - {self.meta.name}")
        self._fill_table(self.tab_detector, self.meta.detector_rows())
        self._fill_table(self.tab_angles, self.meta.angle_rows())
        self._fill_table(self.tab_geometry, self.meta.geometry_rows())
        self.tab_header.delete("1.0", "end")
        self.tab_header.insert("1.0", self.meta.header_text() or "(no header text)")
        self.refresh_display()
        self.run_file_checks(quiet=True)
        notes = "; ".join(self.meta.notes)
        self.status.set(
            f"{self.meta.name}  |  {self.meta.format_name}  |  "
            f"{fmt(self.meta.nrows)}x{fmt(self.meta.ncols)}"
            + (f"  |  {notes}" if notes else "")
        )

    # ------------------------------------------------------------------
    # display
    # ------------------------------------------------------------------
    def auto_scale(self):
        self.plo_var.set(1.0)
        self.phi_var.set(99.8)
        self.log_var.set(False)
        self.refresh_display()

    def refresh_display(self):
        self.ax.clear()
        if self.data is None:
            self.ax.text(0.5, 0.5, "No image loaded", ha="center", va="center",
                         transform=self.ax.transAxes)
            self.canvas.draw_idle()
            return
        data = self.data
        show, k = downsample(np.asarray(data))
        self.ds_factor = k
        arr, vmin, vmax = prepare_display(show, self.log_var.get(),
                                          self.plo_var.get(), self.phi_var.get())
        cmap = self.cmap_var.get() or "gray"
        if arr.ndim == 3 and arr.shape[-1] in (3, 4):
            self.ax.imshow(arr)
        else:
            self.ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        self.ax.set_xlabel("column (px)")
        self.ax.set_ylabel("row (px)")

        # iso-resolution rings (conic sections on the panel)
        m = self.meta
        if m is not None and self.rings_var.get():
            self._draw_resolution_rings(m, show, k)

        # beam markers
        if m is not None:
            if m.beam_col is not None and m.beam_row is not None:
                self.ax.plot(m.beam_col / k, m.beam_row / k, "+", color="cyan", ms=14, mew=2)
                self.ax.annotate("beam (2t=0)", (m.beam_col / k, m.beam_row / k),
                                 textcoords="offset points", xytext=(6, 6),
                                 color="cyan", fontsize=8)
            sw = m.swing()
            if sw is not None:
                bc, br = sw["beam_col"] / k, sw["beam_row"] / k
                self.ax.plot(bc, br, "o", mfc="none", mec="red", ms=16, mew=2)
                self.ax.annotate("beam strike (swung)", (bc, br),
                                 textcoords="offset points", xytext=(8, -12),
                                 color="red", fontsize=8)
        self.canvas.draw_idle()

    def _draw_resolution_rings(self, m, show, k):
        """Overlay iso-d contours computed from the geometry module."""
        if not (m.wavelength and m.distance_mm and m.pixel_size_mm and self.data is not None):
            return
        import numpy as _np

        nrows, ncols = self.data.shape[-2], self.data.shape[-1]
        field = gm.resolution_field(
            m.effective_two_theta, m.distance_mm, m.pixel_size_mm,
            m.beam_col or 0.0, m.beam_row or 0.0, m.wavelength, ncols, nrows,
        )
        field = field[::k, ::k]
        finite = field[_np.isfinite(field)]
        if finite.size == 0:
            return
        dmin = float(finite.min())
        txt = self.shells_var.get().strip()
        if txt:
            try:
                levels = sorted(float(x) for x in txt.replace(",", " ").split())
            except ValueError:
                levels = []
        else:
            levels = list(_np.geomspace(dmin, dmin * 6.0, 6))
        levels = [lv for lv in levels if lv > 0]
        if not levels:
            return
        masked = _np.ma.masked_where(~_np.isfinite(field), field)
        cs = self.ax.contour(masked, levels=levels, colors="cyan", linewidths=0.9)
        try:
            self.ax.clabel(cs, fmt="%.1f", fontsize=7, colors="cyan")
        except Exception:  # noqa: BLE001 - labels optional
            pass

    def on_motion(self, event):
        if self.data is None or self.meta is None or event.inaxes is None:
            return
        col = event.xdata * self.ds_factor
        row = event.ydata * self.ds_factor
        c0, r0 = int(round(col)), int(round(row))
        try:
            val = self.data[r0, c0]
        except IndexError:
            return
        if isinstance(val, np.ndarray):
            # RGB/RGBA: show the channels instead of crashing on the format
            val_txt = "[" + ", ".join(f"{v:.6g}" for v in np.ravel(val)[:4]) + "]"
        else:
            val_txt = f"{val:.6g}"
        m = self.meta
        parts = [f"col {c0}  row {r0}  value {val_txt}"]
        if m.pixel_size_mm and m.beam_col is not None:
            sw = m.swing()
            if sw is not None:
                dc = (col - sw["beam_col"]) * m.pixel_size_mm
                dr = (row - sw["beam_row"]) * m.pixel_size_mm
                parts.append(f"offset from beam ({dc:+.2f}, {dr:+.2f}) mm")
                if m.wavelength and m.distance_mm:
                    s = gm.pixel_scattering(
                        col, row, m.effective_two_theta, m.distance_mm,
                        m.pixel_size_mm, m.beam_col, m.beam_row, m.wavelength,
                    )
                    if s["forward"]:
                        parts.append("2t_scat 0.00 deg  d=inf (direct beam)")
                    else:
                        parts.append(
                            f"2t_scat {s['two_theta_scat_deg']:.3f} deg  "
                            f"d {s['d_A']:.3f} A  q {s['q_A']:.4f} 1/A"
                        )
        self.status.set("  |  ".join(parts))

    # ------------------------------------------------------------------
    # checks
    # ------------------------------------------------------------------
    def run_file_checks(self, quiet=False):
        self.tab_checks.delete("1.0", "end")
        if self.meta is None:
            self.tab_checks.insert("end", "No file loaded.")
            return
        results = check_file(self.meta, self.data)
        self._append_checks(results)
        if not quiet:
            self.notebook.select(self.tab_checks)

    def _append_checks(self, results):
        for r in results:
            tag = "pass" if r.ok else "fail"
            self.tab_checks.insert("end", f"[{ 'PASS' if r.ok else 'FAIL'}] {r.name}", tag)
            if not r.ok and r.detail:
                self.tab_checks.insert("end", f"       {r.detail}", "detail")
        n_ok = sum(1 for r in results if r.ok)
        self.tab_checks.insert("end", f"\n{n_ok}/{len(results)} checks passed\n", "summary")
        self.tab_checks.tag_config("pass", foreground="#4ec95a")
        self.tab_checks.tag_config("fail", foreground="#ff6b6b")
        self.tab_checks.tag_config("detail", foreground="#d7ba7d")
        self.tab_checks.tag_config("summary", foreground="#569cd6")

    def run_suite(self):
        self.notebook.select(self.tab_checks)
        self.tab_checks.delete("1.0", "end")
        self.tab_checks.insert("end", "Running full maths verification suite...\n")

        def _work():
            results = run_all(verbose=False)
            self.root.after(0, lambda: self._suite_done(results))

        threading.Thread(target=_work, daemon=True).start()

    def _suite_done(self, results):
        self.tab_checks.delete("1.0", "end")
        self._append_checks(results)
        n_ok = sum(1 for r in results if r.ok)
        self.status.set(f"Maths suite: {n_ok}/{len(results)} passed")

    def about(self):
        from tkinter import messagebox

        messagebox.showinfo(
            "About - Crystal Image Viewer",
            "Visualiser for protein X-ray crystallography detector images:\n"
            "Bruker .sfrm (SIMX), CBF/imgCIF, MAR345, ADSC SMV/IMG,\n"
            "HDF5 (Eiger/Pilatus/NXmx), TIFF, PNG.\n\n"
            "Geometry follows the validated dxtbx-theta / sfrm2imosflm "
            "conventions:\n"
            " - CENTER/DISTANC describe the 2theta=0 geometry;\n"
            " - swung beam strike = col0 + D*tan(2theta)/pixel;\n"
            " - D is the PERPENDICULAR distance (D/cos2theta is only the\n"
            "   beam path);\n"
            " - resolution d = lambda/(2 sin theta), q = 4 pi sin(theta)/lambda.\n\n"
            "Every calculation is verified by Tools > Run full maths suite.",
        )


def run_gui(paths=None) -> int:
    if tk is None:
        print("ERROR: tkinter is not available in this Python installation.")
        print("On Debian/Ubuntu:  sudo apt install python3-tk")
        print("Head-less alternatives:  --info FILE   and   --selftest")
        return 2
    try:
        root = tk.Tk()
    except Exception as exc:  # noqa: BLE001 - e.g. no $DISPLAY
        print(f"GUI could not start: {exc}")
        print("Head-less alternatives:  --info FILE   and   --selftest")
        return 2
    try:
        ViewerApp(root, paths)
    except Exception as exc:  # noqa: BLE001
        root.destroy()
        print(f"GUI failed to start: {exc}")
        print("Head-less alternatives:  --info FILE   and   --selftest")
        return 2
    root.mainloop()
    return 0
