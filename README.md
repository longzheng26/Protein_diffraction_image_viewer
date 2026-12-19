# Crystal Image Viewer

> Companion single-file tool: [`sfrm_flatmap/`](sfrm_flatmap/README.md) re-projects
> swung-out Bruker frames onto a flat, beam-centred detector (numpy only,
> standalone; `python sfrm_flatmap.py selftest`).  The companion projection
> app (flat virtual screen, flux rescaling, peak integration) lives in its
> own folder and gets its own repository.

A **self-contained** desktop app (Windows + Linux) that directly visualises
protein X-ray crystallography detector images, displays **detector
parameters** and **goniometer angles**, and computes the swung-out
(two-theta) geometry with **every calculation verified** by a built-in
maths suite.

The geometry conventions and pixel decoding are ported from the validated
scripts in this project (`dxtbx-theta/dxtbx_theta/{sfrm,geometry,simulate}.py`,
`sfrm2imosflm.py`), so what you see is exactly what the DIALS/MOSFLM
reduction pipeline models.

---

## Quick start

**Linux / macOS**

```sh
cd crystal-viewer
./run.sh                      # GUI
./run.sh --selftest           # verify all maths, head-less
./run.sh --info file.sfrm     # text report of one image
./run.sh --demo demo_data     # write a synthetic swung-out dataset
```

**Windows**

``bat
cd crystal-viewer
run.bat                REM GUI
run.bat --selftest     REM verify all maths
run.bat --info image.cbf
run.bat --demo demo_data
```

The first run creates a virtual environment **inside this folder** (`.venv/`)
and installs the dependencies there — afterwards the whole app (code +
libraries) lives in this one directory and can be copied around or run
offline. Requirements: Python 3.10+ (python.org installers on Windows
include tkinter; on Linux you may need `sudo apt install python3-tk python3-venv`).

> Note: `.venv/` is platform-specific. The one shipped here was built on
> Linux; delete it when copying the folder to Windows (or any other OS) and
> the launcher will rebuild it automatically on first run.

---

## Supported image formats

| Format | Detector examples | What is read |
|---|---|---|
| **Bruker `.sfrm`** (SIMX, FORMAT 100 & 86) | Bruker D8/D9 APEX/PROTEUM | full header: CENTER (2θ=0 convention), DISTANC, ANGLES/ENDING, AXIS, START/INCREME/RANGE, CCDPAR (gain), NEXP (baseline), NOVERFL (underflow/overflow tables), LINEAR, DETPAR, MINIMUM/MAXIMUM/NCOUNTS checksums |
| **CBF / imgCIF** | Pilatus, Eiger, DLS, APS … | MIME binary sections incl. `x-CBF_BYTE_OFFSET` delta compression (bit-exact port of dxtbx's `compression.cc`), `_pdbx_binary` octet strings (`u`/`r` codes, base64 `packed:`), PILATUS comment headers, `_diffrn_scan_axis` / wavelength / distance CIF loops |
| **HDF5** | Eiger, Pilatus-in-h5, ADSC, NXmx | image stack frame selection + automatic parameter harvest (`detector_distance`, `x/y_pixel_size`, `beam_center_x/y`, `wavelength` or energy→λ, exposure, φ/ω/κ …) |
| **MAR345 / MAR** | mar345 image plate | 16-word header (byte-order marker 1234), keyword block (CENTER X/Y, WAVELENGTH, DISTANCE, OMEGA/PHI START/END/OSC, CHI, TWOTHETA, TIME …), high-intensity records, uncompressed pixels. *Compressed `.pck`/SPIRAL codecs are legacy and not bundled — their header parameters are still shown.* |
| **ADSC SMV / `.img`** | ADSC Quantum | brace-delimited `HEADER_BYTES` header of `KEY=value;` lines (and the legacy space-separated block): SIZE1/2, **BEAM_CENTER_X/Y in mm** (X slow / Y fast → col = Y÷PIXEL_SIZE, row = X÷PIXEL_SIZE; `BEAMLINE=TimePix*` stores pixels), BEAMXY fallback, WAVELENGTH, PIXEL_SIZE, DET2THETA/TWOTHETA, OSC_START/RANGE, TYPE (incl. `unsigned_short` …), **BYTE_ORDER** (big- *and* little-endian), GAIN, DISTANCE, TIME/EXPOSURE, AXIS; u8/i16/u16/i32/f32 pixels. Verified bit-exact against dxtbx on a real 2002 Quantum file |
| **TIFF** | all | 8/16/32-bit, LZW etc. via `tifffile` |
| **PNG / JPEG / BMP** | previews | via Pillow |

Not supported (deliberately): ADSC `.mib` multi-image blocks, compressed
`.pck` MAR345, bit-packed CBF octet codes (`s`/`p`).

---

## What the app shows

* **Image** with colour-map / percentile / log controls, the stored beam
  centre (cyan `+`) and the **swung beam strike** (red circle) overlaid,
  plus an optional **d-rings** overlay: iso-resolution shells drawn as the
  conic sections (circles at 2θ=0, ellipses elongated along the swing at
  2θ≠0) on which `d = λ/(2 sin θ)` is constant.  The shell list is
  auto-generated from the best resolution on the panel, or type your own
  (comma-separated, Å).
* **Detector tab** — detector, model, image size, pixel size, perpendicular
  distance, wavelength, gain, baseline, full scale, read noise, data
  min/max/mean.
* **Angles & Scan tab** — 2θ (raw, wrapped, effective incl. DETPAR yaw),
  ω, φ, χ, κ, scan axis, start, oscillation, range, exposure, DETPAR.
* **Geometry Maths tab** — every formula with numbers substituted:
  swing shift `D·tan(2θ)`, beam strike `col0 + D·tan(2θ)/px`, slant path
  `D/cos(2θ)` (flagged as *not* the detector distance), Pythagoras check,
  the **resolution range across the panel** (best d at its pixel → ∞ at the
  beam strike), and a resolution map (`d = λ/(2 sin θ)`, `q = 4π sin θ/λ`)
  at the beam strike, panel centre and corners.  Because the panel is flat
  and (when swung) tilted, the resolution limit differs from edge to edge:
  the iso-d curves are conic sections, not circles.
* **Cursor readout** — value, mm offset from the beam, `2θ_scat`, `d`, `q`
  for the pixel under the mouse.
* **Checks tab** — per-file checks (Bruker MIN/MAX/NCOUNTS checksums,
  plausibility ranges, beam-on-panel) and the full maths suite.
* **Raw Header tab** — the untouched header text (SFRM cards, SMV items,
  CBF head, HDF5 outline); for CBF the text stops before any binary
  section, form feed or base64 blob.
* **CBF header readout** — the Detector tab additionally shows everything
  the imgCIF header carries: gain setting, threshold (eV), count cutoff,
  polarization, flux, filter transmission, tau, exposure period, sensor
  thickness, excluded-pixel / flat-field / trim files, beamline source and
  type, date, header convention, unit cell, `_array_intensities`
  gain/overload/undefined and the array compression/encoding; the Angles
  tab adds alpha and the phi/chi increments.  String-valued items are kept
  as written (an earlier version pushed them through `float()` and silently
  dropped them).

Series navigation: open a folder, then click the list or use ←/→ (Home/End
jumps). Multi-frame HDF5 stacks load the selected frame index.

---

## The maths (and where it comes from)

All conventions follow the validated reference scripts:

1. **Bruker `CENTER` is the beam position at 2θ = 0** (the documented
   `iotbx` beam-centre convention). For a swung-out detector the beam lands at
   `col = col0 + D·tan(2θ)/px`, `row = row0`.
2. **`DISTANC` is the perpendicular sample-to-detector distance.**
   `D/cos(2θ)` is only the slant *beam path* — using it as the detector
   distance is the classic error (warned about in `sfrm2imosflm.py`).
3. **DETPAR yaw adds to 2θ** (as `sfrm2imosflm.py` does); pitch/roll are
   left to refinement.
4. **Pixel decoding**: baseline add-back (`NEXP[2]`), underflow table
   (signed/unsigned disambiguation via header checksums), 2-/4-byte overflow
   tables, `LINEAR` scale/offset — the exact reconstruction of
   `sfrm2imosflm.py:decode_sfrm_pixels`, FORMAT 100 and 86.
5. **Scattering at a pixel** (`sfrm2imosflm.py::_res_at_bruker_px`): panel
   basis `n = (-sin2θ, 0, cos2θ)`, `e_u = (cos2θ, 0, sin2θ)`, `e_v = (0,1,0)`;
   `cos 2θ_scat = (u·sin2θ + D·cos2θ)/|rel|`; `d = λ/(2 sin(2θ_scat/2))`.
6. **Frame mapping** (for the DIALS-compatible model in `dxtbx-theta`):
   Bruker beam `s0=(0,0,+1)`, ω/2θ right-handed about `(0,-1,0)`; dxtbx beam
   `(0,0,-1)`, fast `+x`, slow `-y`; related by the proper rotation
   `Q = diag(1,-1,-1)`.
7. **CBF_BYTE_OFFSET** delta codec: per-value delta encoded as 1 byte
   (|Δ|<128), marker `0x80` + short, or marker + short `-32768` + int32 —
   a faithful port of `dxtbx/boost_python/compression.cc`.

### Verification

`./run.sh --selftest` (or *Tools → Run full maths suite* in the GUI, or
`python selftest.py`) runs 35 checks, including independent re-derivations:

* `D·tan(2θ)` shift vs **numerical ray/plane intersection** with the tilted panel;
* `D/cos(2θ)` vs `sqrt(D² + shift²)`;
* the beam strike maps to the **forward direction** (`d = ∞`);
* `2θ_scat == atan2(r, D)` at 2θ=0 (right-triangle identity), `q == 2π/d`;
* cell basis lengths/angles, volume formula, metric-tensor `d` vs analytic
  cubic/orthogonal cases, `|g*| = 1/d`;
* **Bragg + forward model**: at every ω returned by `bragg_omegas`, the ray
  lands (via `pixel_at_omega` + `pixel_scattering`) at a pixel whose Bragg
  `d` equals the metric-tensor `d` (≈120 observations on a random cell);
* SFRM round trips: plain, **baseline + underflow + 4-byte overflow with
  header checksums**, FORMAT 86; DETTYPE pixel-size spellings; CCDPAR gain;
* MAR345 header + high-intensity round trip;
* ADSC SMV: legacy space-separated header, brace-delimited `HEADER_BYTES`
  header in both endiannesses, `TYPE`/`TWOTHETA`/`TIME`/`AXIS` aliases, the
  mm→px beam-centre conversion (X slow / Y fast) and the TimePix pixel
  exception;
* CBF delta-codec round trip + synthetic MIME CBF file round trip;
* HDF5 and 16-bit TIFF round trips;
* **resolution field**: the vectorised `d` map equals the per-pixel
  `pixel_scattering` formula everywhere, is `inf` at the beam, is
  circle-symmetric at 2θ=0, asymmetric along the swing (but row-symmetric)
  at 2θ≠0, and decreases monotonically away from the strike.

The CBF decoder was additionally validated **bit-for-bit against dxtbx**
(`dxtbx.format.image.cbf_read_buffer` / `FormatCBFFullPilatus`) on a real
Diamond PILATUS 300K file, which is bundled as
`examples/pilatus300k_omega_scan.cbf` (DIALS test fixture, BSD-3-Clause).

---

## Folder contents

```
crystal-viewer/
├── run.sh / run.bat        launchers (create ./.venv with all dependencies)
├── requirements.txt        numpy, matplotlib, h5py, tifffile, Pillow
├── selftest.py             head-less maths verification CLI
├── render_preview.py       head-less PNG preview of any supported image
│                           (uses the GUI's own display code, Agg backend)
├── app/
│   ├── __main__.py         CLI: GUI / --info / --selftest / --demo
│   ├── geometry.py         all crystallographic maths (pure numpy)
│   ├── frame.py            unified metadata model + report rows
│   ├── checks.py           the 22-check verification suite + per-file checks
│   ├── demo.py             synthetic swung-out .sfrm dataset generator
│   ├── gui.py              tkinter + matplotlib interface
│   └── readers/
│       ├── sfrm.py         Bruker SIMX reader/writer (ported, extended)
│       ├── cbf.py          CBF/imgCIF reader (MIME + _pdbx_binary)
│       ├── mar345.py       MAR345 reader
│       ├── adsc.py         ADSC SMV/IMG reader
│       ├── hdf5.py         HDF5/Eiger/NXmx reader
│       └── tiffpng.py      TIFF / PNG / JPEG
└── examples/
    ├── pilatus300k_omega_scan.cbf   real fixture (DIALS, BSD-3)
    └── demo_data/                   synthetic 2θ=12° dataset (--demo)
```

## Credits & licence

Pixel decoding and geometry ported from `sfrm2imosflm.py` and
`dxtbx-theta` (this project, validated against MOSFLM/iMosflm and DIALS).
The CBF delta codec is a port of `dxtbx/boost_python/compression.cc`
(DIALS, BSD-3-Clause). The example CBF is a DIALS test fixture
(BSD-3-Clause). This app folder itself: use and modify freely.
