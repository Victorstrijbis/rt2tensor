"""
Draw the synthetic phantom cases straight from their DICOM files (no RT2Tensor involved):
CT with every structure's contour, the dose, and the probe points from expected.json.

Each case is one row:
  1. axial slice through the parotid sphere       (contours)
  2. axial slice with the most lymph node (GTVn) (contours; vertebra ring with the cord in its hole)
  3. coronal plane through the parotid            (structures rasterized from the contours)
  4. sagittal plane through the midline
  5. the same slice with the dose (70 Gy on the nodes) and the probe points

All views are radiological: patient's right on the image left, anterior at the top,
superior at the top. Whatever the patient position (HFS/FFS/HFP/FFP) or pixel spacing,
a correct phantom looks the same in every row except for its own random anatomy.

Usage:
    python inspect_phantoms.py <phantom_dir>                          # all cases -> <phantom_dir>/phantoms.png
    python inspect_phantoms.py <phantom_dir> --cases case_0001 case_0002 --out two_cases.png
Needs: numpy, pydicom, matplotlib, scipy, scikit-image
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
import numpy as np                                  # noqa: E402
import pydicom                                      # noqa: E402
from matplotlib.lines import Line2D                 # noqa: E402
from scipy.ndimage import map_coordinates           # noqa: E402
from skimage.draw import polygon                    # noqa: E402

# Contour colours: a validated categorical set (dark-surface steps, CVD-checked in this order).
# No white or light yellow, so every contour stands out from bone and soft tissue.
COLOURS = {"Body": "#3987e5", "Mandible": "#d95926", "Parotid": "#199e70",
           "Vertebra": "#c98500", "SpinalCord": "#d55181", "GTVn": "#9085e9"}
DOSE_CMAP = "turbo"                                 # dose colourwash, as in planning systems
WINDOW = (-300, 700)                                # HU display window
INK, MUTED, SURFACE = "#1a1a19", "#5f5e5a", "#ffffff"


def colour(name: str) -> str:
    return COLOURS["Parotid" if name.startswith("Parotid") else name]


# --------------------------------------------------------------------------- #
# Read one case into a canonical, radiological-ready grid
# --------------------------------------------------------------------------- #
def load_case(case_dir: Path) -> dict:
    files = [pydicom.dcmread(f) for f in sorted(case_dir.glob("*.dcm"))]
    cts = sorted([d for d in files if d.Modality == "CT"], key=lambda d: float(d.ImagePositionPatient[2]))
    rs = next(d for d in files if d.Modality == "RTSTRUCT")
    rd = next((d for d in files if d.Modality == "RTDOSE"), None)

    iop = np.array(cts[0].ImageOrientationPatient, float)
    row_dir, col_dir = iop[:3], iop[3:]
    dr, dc = (float(v) for v in cts[0].PixelSpacing)          # (row spacing, column spacing)
    hu = np.stack([d.pixel_array * float(d.RescaleSlope) + float(d.RescaleIntercept) for d in cts])
    ipp0 = np.array(cts[0].ImagePositionPatient, float)
    rows, cols = hu.shape[1:]
    # Canonical array: x (patient right -> left) along columns, y (anterior -> posterior) down rows.
    if row_dir[0] < 0:
        hu = hu[:, :, ::-1]
    if col_dir[1] < 0:
        hu = hu[:, ::-1, :]
    x0 = ipp0[0] if row_dir[0] > 0 else ipp0[0] - (cols - 1) * dc
    y0 = ipp0[1] if col_dir[1] > 0 else ipp0[1] - (rows - 1) * dr
    xs, ys = x0 + np.arange(cols) * dc, y0 + np.arange(rows) * dr
    zs = np.array([float(d.ImagePositionPatient[2]) for d in cts])

    # Structures: rasterize the DICOM contours on this grid (pixel-centre rule, holes by XOR).
    names = {int(r.ROINumber): str(r.ROIName) for r in rs.StructureSetROISequence}
    masks, contours = {}, {}
    for rc in rs.ROIContourSequence:
        name = names[int(rc.ReferencedROINumber)]
        mask = np.zeros(hu.shape, bool)
        contours[name] = []
        for c in getattr(rc, "ContourSequence", []):
            pts = np.asarray(c.ContourData, float).reshape(-1, 3)
            k = int(np.argmin(np.abs(zs - pts[0, 2])))
            contours[name].append((k, pts))
            rr, cc = polygon((pts[:, 1] - y0) / dr, (pts[:, 0] - x0) / dc, shape=hu.shape[1:])
            layer = np.zeros(hu.shape[1:], bool)
            layer[rr, cc] = True
            mask[k] ^= layer
        masks[name] = mask

    dose = _dose_on_grid(rd, xs, ys, zs) if rd is not None else None
    return dict(hu=hu, xs=xs, ys=ys, zs=zs, masks=masks, contours=contours, dose=dose,
                orientation=str(cts[0].PatientPosition), spacing=(dr, dc))


def _dose_on_grid(rd, xs, ys, zs) -> np.ndarray:
    """RTDOSE (Gy) sampled at the CT voxel centres from its own DICOM geometry (trilinear)."""
    iop = np.array(rd.ImageOrientationPatient, float)
    row_dir, col_dir = iop[:3], iop[3:]
    normal = np.cross(row_dir, col_dir)
    sy, sx = (float(v) for v in rd.PixelSpacing)
    ipp = np.array(rd.ImagePositionPatient, float)
    offsets = np.array(rd.GridFrameOffsetVector, float)
    if offsets[0] != 0:                                      # absolute z positions
        offsets = offsets - offsets[0]
    grid = rd.pixel_array.astype(float) * float(rd.DoseGridScaling)
    if grid.ndim == 2:
        grid = grid[None]
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
    rel = np.stack([X, Y, Z], -1) - ipp
    frame = (rel @ normal) / (offsets[1] - offsets[0] if len(offsets) > 1 else 1.0)
    row = (rel @ col_dir) / sy
    col = (rel @ row_dir) / sx
    return map_coordinates(grid, [frame, row, col], order=1, mode="constant", cval=0.0)


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def _axial(ax, case: dict, k: int, title: str, show_dose: bool = False, probes=()):
    xs, ys = case["xs"], case["ys"]
    extent = [xs[0], xs[-1], ys[-1], ys[0]]
    ax.imshow(case["hu"][k], cmap="gray", vmin=WINDOW[0], vmax=WINDOW[1], extent=extent,
              interpolation="nearest")
    if show_dose and case["dose"] is not None:
        d = np.ma.masked_less(case["dose"][k], 5.0)          # show >= 5 Gy
        im = ax.imshow(d, cmap=DOSE_CMAP, vmin=0, vmax=70, alpha=0.55, extent=extent, interpolation="bilinear")
        for name, (k2, pts) in ((n, c) for n, cs in case["contours"].items() for c in cs):
            if k2 == k and (name.startswith("Parotid") or name == "GTVn"):
                ax.plot(*np.vstack([pts, pts[:1]])[:, :2].T, color=colour(name), lw=1.2)
        for p in probes:
            if abs(p["lps_mm"][2] - case["zs"][k]) < 0.6:
                ax.plot(p["lps_mm"][0], p["lps_mm"][1], marker="+", ms=9, mew=1.6, color="#1a1a19")
        ax.set_title(title, fontsize=8, color=INK)
        _tidy(ax)
        return im
    for name, cs in case["contours"].items():
        for k2, pts in cs:
            if k2 == k:
                ax.plot(*np.vstack([pts, pts[:1]])[:, :2].T, color=colour(name), lw=1.2)
    ax.set_title(title, fontsize=8, color=INK)
    _tidy(ax)


def _reformat(ax, case: dict, plane: str, index: int, title: str):
    hu, xs, ys, zs = case["hu"], case["xs"], case["ys"], case["zs"]
    if plane == "coronal":                                   # x across, z up
        img, extent = hu[:, index, :], [xs[0], xs[-1], zs[0], zs[-1]]
        cut = lambda m: m[:, index, :]
    else:                                                    # sagittal: anterior left, z up
        img, extent = hu[:, :, index], [ys[0], ys[-1], zs[0], zs[-1]]
        cut = lambda m: m[:, :, index]
    ax.imshow(img, cmap="gray", vmin=WINDOW[0], vmax=WINDOW[1], extent=extent, origin="lower",
              interpolation="nearest", aspect="equal")
    for name, mask in case["masks"].items():
        sl = cut(mask).astype(float)
        if sl.any():
            h = np.linspace(extent[0], extent[1], sl.shape[1])
            v = np.linspace(extent[2], extent[3], sl.shape[0])
            ax.contour(h, v, sl, levels=[0.5], colors=[colour(name)], linewidths=1.0)
    ax.set_title(title, fontsize=8, color=INK)
    _tidy(ax)


def _tidy(ax):
    im = ax.get_images()[0]                                  # clip contours to the image (field of view)
    x0, x1, y0, y1 = im.get_extent()
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#c3c2b7")
        s.set_linewidth(0.6)


def draw(phantom_dir: Path, cases: list[str], out: Path) -> None:
    expected = json.loads((phantom_dir / "expected.json").read_text())
    fig, axes = plt.subplots(len(cases), 5, figsize=(14, 2.95 * len(cases)), squeeze=False,
                             facecolor=SURFACE)
    dose_im = None
    for row, name in enumerate(cases):
        e = expected[name]
        case = load_case(phantom_dir / name)
        parotid = np.array(e["sphere_centre_LPS_mm"])
        k_par = int(np.argmin(np.abs(case["zs"] - parotid[2])))
        k_nodes = int(np.argmax(case["masks"]["GTVn"].sum(axis=(1, 2))))   # slice with the most GTVn
        i_cor = int(np.argmin(np.abs(case["ys"] - parotid[1])))
        i_sag = int(np.argmin(np.abs(case["xs"] - 0.5 * (case["xs"][0] + case["xs"][-1]))))

        _axial(axes[row, 0], case, k_par, f"axial z = {case['zs'][k_par]:.0f} mm (parotid)")
        _axial(axes[row, 1], case, k_nodes, f"axial z = {case['zs'][k_nodes]:.0f} mm (lymph nodes)")
        _reformat(axes[row, 2], case, "coronal", i_cor, "coronal through the parotid")
        _reformat(axes[row, 3], case, "sagittal", i_sag, "sagittal, midline (anterior left)")
        k_dose = k_nodes                                    # the 70 Gy region covers the GTVn
        dose_im = _axial(axes[row, 4], case, k_dose,
                         f"dose, z = {case['zs'][k_dose]:.0f} mm (GTVn; parotid {e['dose_at_parotid_centre_Gy']:.0f} Gy)",
                         show_dose=True,
                         probes=e["probes"]) or dose_im
        dr, dc = case["spacing"]
        axes[row, 0].set_ylabel(f"{name}\n{e['orientation']}, {dr:g} x {dc:g} mm\n{e['sphere_name']}",
                                fontsize=9, color=INK, rotation=0, ha="right", va="center", labelpad=12)

    handles = [Line2D([], [], color=c, lw=2, label=("Parotid_L / _R" if n == "Parotid" else n))
               for n, c in COLOURS.items()]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=9,
               labelcolor=INK, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("RT2Tensor test phantoms, drawn from DICOM (radiological view: patient right on image left)",
                 fontsize=10, color=MUTED, y=1.012)
    if dose_im is not None:
        cax = fig.add_axes([0.92, 0.35, 0.008, 0.3])
        cb = fig.colorbar(dose_im, cax=cax)
        cb.set_label("dose (Gy)", fontsize=8, color=MUTED)
        cb.ax.tick_params(labelsize=7, colors=MUTED)
        cb.outline.set_visible(False)
    fig.subplots_adjust(left=0.12, right=0.9, top=0.975, bottom=0.01, wspace=0.05, hspace=0.18)
    fig.savefig(out, dpi=110, bbox_inches="tight", facecolor=SURFACE)
    print(f"Saved {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phantom_dir", type=Path, help="folder written by make_phantoms.py")
    ap.add_argument("--cases", nargs="+", help="case folders to draw (default: all)")
    ap.add_argument("--out", type=Path, help="output PNG (default: <phantom_dir>/phantoms.png)")
    args = ap.parse_args()
    cases = args.cases or sorted(json.loads((args.phantom_dir / "expected.json").read_text()))
    draw(args.phantom_dir, cases, args.out or args.phantom_dir / "phantoms.png")


if __name__ == "__main__":
    main()
