"""
Validate RT2Tensor on many random phantoms, across 4 patient positions x 4 pixel geometries.

Each case is a new anatomy from the synthetic_XAI generator (make_phantoms.py) with its own
fixed seed, written as DICOM in one patient position (HFS, FFS, HFP, FFP) and pixel geometry
(1.0 mm square, 1.25 x 1.0 mm, 1.0 x 1.25 mm, 0.8 mm square). The cases cycle through the 16
combinations, so 50 cases cover each combination 3-4 times with different anatomies
(--full writes every anatomy in all 16 instead). Each case is converted with RT2Tensor on the
native grids, compared with the analytic geometry, converted back to DICOM and compared with
the original files.

Per case:
  forward   CT        voxel values and grid identical to an independent reading of the DICOM
            masks     Dice with the analytic shape, for each of the six structures (voxel
                      centres within the polygon-vs-circle band, < 0.002 mm wide, left out)
            parotid   centroid distance to the analytic sphere centre (mm)
            dose      peak (dose-weighted centre of the top 10%) distance to the GTVn (mm)
            probes    the right tissue at every probe point
  reverse   CT        stored pixel values identical to the original
            RTDOSE    stored values and DoseGridScaling identical
            RTPLAN    every MLC/jaw position and the fractions identical
            RTSTRUCT  re-read by RT2Tensor: masks identical to the forward masks

Usage:
    python validate_phantoms.py --rt2tensor /path/to/rt2tensor_repo --out validation          # 50 cases, ~3 min
    python validate_phantoms.py --rt2tensor ... --out ... --n 200 [--full] [--workers 4]
Writes:
    validation/cases.csv        one row per case
    validation/summary.md       pass counts and worst values per check, per position and geometry
    validation/examples.png     four example cases, one per pixel geometry (inspect_phantoms.py)
Seeds are fixed (10001 ... 10000+n): the same n always gives the same phantoms and results.
Runs on one core by default.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import importlib
import io
import json
import shutil
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pydicom

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_phantoms as mp                     # noqa: E402

SEED_BASE = 10000
POSITIONS = list(mp.ORIENTATIONS)              # HFS, FFS, HFP, FFP
GEOMETRIES = list(mp.GEOMETRIES)               # square, anisotropic, anisotropic_cols, fine
COMBOS = [(g, o) for g in GEOMETRIES for o in POSITIONS]          # 16 position/geometry combinations
STRUCTURES = ["Body", "Mandible", "PAROTID", "Vertebra", "SpinalCord", "GTVn"]
CRITERIA = {                                   # pass criteria for the summary
    "min_dice": ("Dice with the analytic shapes (worst structure)", ">=", 0.999),
    "parotid_centroid_mm": ("parotid centroid vs sphere centre (mm)", "<=", 1.0),
    "dose_peak_mm": ("dose peak vs GTVn (mm)", "<=", 1.5),
    "probes_ok": ("CT probes in the right tissue", "==", 1),
    "ct_identical": ("forward CT = DICOM (values and grid)", "==", 1),
    "rev_ct_identical": ("reverse CT pixel data identical", "==", 1),
    "rev_dose_identical": ("reverse RTDOSE values and scaling identical", "==", 1),
    "rev_plan_identical": ("reverse RTPLAN MLC/jaws/gantry/MU/fractions identical", "==", 1),
    "rev_masks_identical": ("reverse RTSTRUCT re-read: masks identical", "==", 1),
}
D = None                                       # rt2tensor.dicoms, imported in each worker


# --------------------------------------------------------------------------- #
# Analytic references
# --------------------------------------------------------------------------- #
# The phantom's circles and ellipses are written as N-point polygons, whose edges lie up to a
# fraction (1 - cos(pi/N)) of the radius inside the true shape. Voxel centres in that band are
# legitimately in or out depending on the polygon, so they are left out of the Dice.
BAND = 1 - np.cos(np.pi / mp.N_CONTOUR_POINTS) + 1e-6


def analytic_masks(an: dict, pts: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """(inside, uncertain) of each structure at LPS points (..., 3), from the analytic shapes."""
    out = {}
    z = pts[..., 2]

    def round_shape(rho, extra=True):                      # rho = normalised radius (1 on the outline)
        return (rho < 1) & extra, (np.abs(rho - 1) < BAND) & extra

    ax = mp._semi_axes(an, z)
    rho = np.sqrt((((pts[..., :2] - an["centre"]) / ax) ** 2).sum(-1))
    out["Body"] = round_shape(rho, z < an["z_head_top"])
    m = an["mandible"]
    out["Mandible"] = (np.all(np.abs((pts - m["centre"]) @ m["frame"]) <= m["half"], axis=-1),
                       np.zeros(z.shape, bool))            # exact polygon: no band

    def sphere(c, r):
        rz = np.sqrt(np.clip(r ** 2 - (z - c[2]) ** 2, 1e-12, None))     # radius of this slice's circle
        return round_shape(np.linalg.norm(pts[..., :2] - c[:2], axis=-1) / rz, np.abs(z - c[2]) < r)

    pc = an["parotid"]
    out[pc["name"]] = sphere(pc["centre"], pc["radius"])
    v = an["vertebra"]
    d = np.linalg.norm(pts[..., :2] - v["centre"], axis=-1)
    low = z <= v["z_top"]
    outer, band_o = round_shape(d / v["r_outer"], low)
    inner, band_i = round_shape(d / v["r_inner"], low)
    out["Vertebra"] = (outer & ~inner, band_o | band_i)
    out["SpinalCord"] = round_shape(np.linalg.norm(pts[..., :2] - an["cord"]["centre"], axis=-1) / an["cord"]["radius"])
    inside, band = np.zeros(z.shape, bool), np.zeros(z.shape, bool)
    for c in an["nodes"]["centres"]:
        i, b = sphere(np.asarray(c), an["nodes"]["radius"])
        inside |= i
        band |= b
    out["GTVn"] = (inside, band)
    return out


def read_ct_independently(case_dir: Path):
    """CT HU and voxel positions from pydicom alone, in RT2Tensor's (rows=y, cols=x, z) layout."""
    cts = sorted((pydicom.dcmread(f) for f in case_dir.glob("CT.*.dcm")),
                 key=lambda d: float(d.ImagePositionPatient[2]))
    iop = np.array(cts[0].ImageOrientationPatient, float)
    dr, dc = (float(v) for v in cts[0].PixelSpacing)
    hu = np.stack([d.pixel_array * float(d.RescaleSlope) + float(d.RescaleIntercept) for d in cts], axis=-1)
    ipp = np.array(cts[0].ImagePositionPatient, float)
    rows, cols = hu.shape[:2]
    if iop[0] < 0:
        hu = hu[:, ::-1]
    if iop[4] < 0:
        hu = hu[::-1]
    x0 = ipp[0] if iop[0] > 0 else ipp[0] - (cols - 1) * dc
    y0 = ipp[1] if iop[4] > 0 else ipp[1] - (rows - 1) * dr
    zs = np.array([float(d.ImagePositionPatient[2]) for d in cts])
    return hu, x0 + np.arange(cols) * dc, y0 + np.arange(rows) * dr, zs


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    return 2 * (a & b).sum() / max(int(a.sum() + b.sum()), 1)


def _positions(beams):
    return [(i.RTBeamLimitingDeviceType, tuple(float(v) for v in i.LeafJawPositions))
            for beam in beams for cp in beam.ControlPointSequence
            for i in getattr(cp, "BeamLimitingDevicePositionSequence", [])]


def _gantry_mu(rp):
    """Gantry angles and meterset weights as stored, and each beam's MU."""
    cps = [(str(cp.get("GantryAngle", "")), str(cp.CumulativeMetersetWeight))
           for beam in rp.BeamSequence for cp in beam.ControlPointSequence]
    return cps, [str(r.BeamMeterset) for r in rp.FractionGroupSequence[0].ReferencedBeamSequence]


# --------------------------------------------------------------------------- #
# One case
# --------------------------------------------------------------------------- #
def check_case(case_dir: Path, an: dict, e: dict) -> dict:
    files, _ = D.categorize_paths(case_dir)
    load = lambda key: D.load_dicom_files(files[key])
    ct_files, rs_files, rd_files, rp_files = load("CT"), load("RS"), load("RD"), load("RP")
    names = ["Body", "Mandible", e["sphere_name"], "Vertebra", "SpinalCord", "GTVn"]
    row = {}
    with contextlib.redirect_stdout(io.StringIO()):
        ct, rs, rd, rp = D.to_tensor(ct_files, rs_files, rd_files, rp_files, query=names, resample_to=None)

    # CT: values and grid identical to an independent reading.
    hu, xs, ys, zs = read_ct_independently(case_dir)
    x0, y0 = ct.meta["origin_xy"]
    dx, dy, _ = ct.spacing
    H, W, Z = ct.volume.shape
    row["ct_identical"] = int(ct.volume.shape == hu.shape and np.array_equal(ct.volume, hu)
                              and np.allclose([x0, y0, dx, dy], [xs[0], ys[0], xs[1] - xs[0], ys[1] - ys[0]])
                              and np.allclose(ct.meta["slice_locations"], zs))

    # Masks vs analytic shapes, on RT2Tensor's own grid.
    jj, ii = np.meshgrid(np.arange(W), np.arange(H))
    pts = np.stack(np.broadcast_arrays((x0 + jj * dx)[..., None], (y0 + ii * dy)[..., None],
                                       np.asarray(ct.meta["slice_locations"])[None, None, :]), axis=-1)
    ref = analytic_masks(an, pts)
    dices = {}
    for name in names:
        mask = rs.masks.get(name)
        inside, uncertain = ref[name]
        dices[name] = _dice(np.asarray(mask, bool) & ~uncertain, inside & ~uncertain) if mask is not None else 0.0
        row[f"dice_{'Parotid' if name.startswith('Parotid') else name}"] = round(dices[name], 4)
    row["min_dice"] = round(min(dices.values()), 4)
    par = np.asarray(rs.masks[e["sphere_name"]], bool)
    centroid = pts[par].mean(0) if par.any() else np.full(3, np.inf)
    row["parotid_centroid_mm"] = round(float(np.linalg.norm(centroid - e["sphere_centre_LPS_mm"])), 3)

    # Dose peak on its own grid (RT2Tensor affine -> LPS).
    dose = rd.volume
    top = np.argwhere(dose >= 0.9 * dose.max())
    peak_ras = D._grid_affine(rd) @ np.r_[np.average(top, axis=0, weights=dose[tuple(top.T)]), 1.0]
    row["dose_peak_mm"] = round(float(np.linalg.norm(peak_ras[:3] - e["dose_max_location_RAS_mm"])), 3)

    # Probes on the CT grid (3x3x3 mean; single voxel for thin structures).
    ok = True
    for p in e["probes"]:
        i = int(round((p["lps_mm"][1] - y0) / dy))
        j = int(round((p["lps_mm"][0] - x0) / dx))
        k = int(np.argmin(np.abs(np.asarray(ct.meta["slice_locations"]) - p["lps_mm"][2])))
        if p["ct_grid_only"]:
            value = float(ct.volume[i, j, k])
        else:
            value = float(ct.volume[i - 1:i + 2, j - 1:j + 2, k - 1:k + 2].mean())
        ok &= p["hu_range"][0] <= value <= p["hu_range"][1]
    row["probes_ok"] = int(ok)

    # Reverse: unchanged volumes back to DICOM must give the original data.
    with contextlib.redirect_stdout(io.StringIO()):
        ct_out, rs_out, rd_out, rp_out = D.to_dicom(
            ct_files, ct=ct, masks=rs, dose=rd, plan=rp, rd_files=rd_files, rp_files=rp_files,
            rs_files=rs_files, query=names, grid=ct)
    by_z = {round(float(d.ImagePositionPatient[2]), 3): d for d in ct_files}
    row["rev_ct_identical"] = int(all(np.array_equal(d.pixel_array,
                                                     by_z[round(float(d.ImagePositionPatient[2]), 3)].pixel_array)
                                      for d in ct_out))
    row["rev_dose_identical"] = int(rd_out.DoseGridScaling == rd_files[0].DoseGridScaling
                                    and np.array_equal(rd_out.pixel_array, rd_files[0].pixel_array))
    row["rev_plan_identical"] = int(_positions(rp_out.BeamSequence) == _positions(rp_files[0].BeamSequence)
                                    and rp_out.FractionGroupSequence[0].NumberOfFractionsPlanned
                                    == rp_files[0].FractionGroupSequence[0].NumberOfFractionsPlanned
                                    and _gantry_mu(rp_out) == _gantry_mu(rp_files[0]))
    with contextlib.redirect_stdout(io.StringIO()):
        contours = D.get_contour_data(ct_files, [rs_out], names)
        back = D.build_rs(ct, [rs_out], contours, query=names, closing_iterations=0)
    row["rev_masks_identical"] = int(all(np.array_equal(np.asarray(back.masks[n], bool),
                                                        np.asarray(rs.masks[n], bool)) for n in names))
    return row


def run_seed(job) -> list[dict]:
    """One anatomy in its position/geometry combination(s)."""
    global D
    seed, rt2tensor, examples_dir, keep_name, combos = job
    if D is None:
        sys.path.insert(0, str(Path(rt2tensor).resolve()))
        D = importlib.import_module("rt2tensor.dicoms")
    an = mp.make_case_anatomy(seed)
    rows, keep = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        for g, o in combos:
            name = f"s{seed}_{g}_{o}"
            case_dir = Path(tmp) / name
            t0 = time.time()
            an["noise_rng"] = np.random.default_rng([seed, GEOMETRIES.index(g), POSITIONS.index(o)])
            e = mp.write_case(case_dir, f"VAL_{name}", g, o, an, seed)
            row = dict(seed=seed, geometry=g, position=o, parotid=e["sphere_name"])
            try:
                row.update(check_case(case_dir, an, e))
                row["error"] = ""
            except Exception as ex:                          # a crash is a failed case, not a stop
                row["error"] = f"{type(ex).__name__}: {ex}"[:200]
            row["seconds"] = round(time.time() - t0, 1)
            rows.append(row)
            if name == keep_name:
                shutil.copytree(case_dir, Path(examples_dir) / name)
                keep[name] = e
    if keep:
        (Path(examples_dir) / f"expected_{seed}.json").write_text(json.dumps(keep))
    return rows


# --------------------------------------------------------------------------- #
def summarize(rows: list[dict], out: Path, n_seeds: int) -> str:
    def passes(r, key):
        if r.get("error"):
            return False
        _, op, limit = CRITERIA[key]
        v = r[key]
        return v >= limit if op == ">=" else v <= limit if op == "<=" else v == limit

    lines = [f"# RT2Tensor phantom validation\n",
             f"{len(rows)} cases from {n_seeds} random anatomies (seeds {SEED_BASE + 1}-{SEED_BASE + n_seeds}), "
             f"over {len(POSITIONS)} patient positions x {len(GEOMETRIES)} pixel geometries.\n",
             f"Crashed cases: {sum(bool(r['error']) for r in rows)}.\n",
             "| check | criterion | pass | worst | median |", "|---|---|---|---|---|"]
    for key, (label, op, limit) in CRITERIA.items():
        vals = np.array([r[key] for r in rows if not r["error"]], float)
        n_pass = sum(passes(r, key) for r in rows)
        if op == "==":
            worst = median = "-"
        else:
            worst = f"{(vals.min() if op == '>=' else vals.max()):.4g}" if len(vals) else "-"
            median = f"{np.median(vals):.4g}" if len(vals) else "-"
        crit = "yes" if op == "==" else f"{op} {limit}"
        lines.append(f"| {label} | {crit} | {n_pass}/{len(rows)} | {worst} | {median} |")

    lines += ["", "Worst Dice per structure (median):", ""]
    for s in ["Body", "Mandible", "Parotid", "Vertebra", "SpinalCord", "GTVn"]:
        vals = np.array([r[f"dice_{s}"] for r in rows if not r["error"]], float)
        if len(vals):
            lines.append(f"- {s}: {vals.min():.4f} ({np.median(vals):.4f})")

    lines += ["", "All checks passed, per patient position and pixel geometry:", "",
              "| | " + " | ".join(POSITIONS) + " |", "|---|" + "---|" * len(POSITIONS)]
    for g in GEOMETRIES:
        cells = []
        for o in POSITIONS:
            sub = [r for r in rows if r["geometry"] == g and r["position"] == o]
            cells.append(f"{sum(all(passes(r, k) for k in CRITERIA) for r in sub)}/{len(sub)}")
        lines.append(f"| {g} {tuple(mp.GEOMETRIES[g]['pixel_spacing'])} mm | " + " | ".join(cells) + " |")

    failed = [r for r in rows if not all(passes(r, k) for k in CRITERIA)]
    if failed:
        lines += ["", f"Failed cases ({len(failed)}, first 20):", ""]
        for r in failed[:20]:
            bad = [k for k in CRITERIA if not passes(r, k)]
            lines.append(f"- seed {r['seed']} {r['geometry']} {r['position']}: {r['error'] or ', '.join(bad)}")
    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text)
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rt2tensor", required=True, type=Path, help="RT2Tensor repo root (contains rt2tensor/ and aliases.json)")
    ap.add_argument("--out", required=True, type=Path, help="output folder")
    ap.add_argument("--n", type=int, default=50, help="number of random anatomies = cases (default 50)")
    ap.add_argument("--full", action="store_true", help="every anatomy in all 16 position/geometry combinations")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes (default 1)")
    ap.add_argument("--examples", type=int, default=4, help="anatomies to keep and draw (default 4)")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    examples_dir = args.out / "examples"
    shutil.rmtree(examples_dir, ignore_errors=True)
    examples_dir.mkdir()
    seeds = [SEED_BASE + i for i in range(1, args.n + 1)]
    # Case i: anatomy seed i in combination i mod 16 (or all 16 with --full).
    combos = {s: (COMBOS if args.full else [COMBOS[i % len(COMBOS)]]) for i, s in enumerate(seeds)}
    # Cases 0, 5, 10, 15, ... : a different position and pixel geometry each (with --full: any case).
    picks = [5 * k for k in range(args.examples) if 5 * k < len(seeds)]
    chosen = {seeds[i]: "s{}_{}_{}".format(seeds[i], *COMBOS[i % len(COMBOS)]) for i in picks}
    jobs = [(s, str(args.rt2tensor), str(examples_dir), chosen.get(s), combos[s]) for s in seeds]

    t0, rows = time.time(), []
    pool = Pool(args.workers) if args.workers > 1 else None
    results = pool.imap(run_seed, jobs) if pool else map(run_seed, jobs)   # one core: no extra processes
    for k, seed_rows in enumerate(results, start=1):
        rows += seed_rows
        bad = sum(bool(r["error"]) for r in seed_rows)
        what = f"{len(seed_rows)} cases" if len(seed_rows) > 1 else f"{seed_rows[0]['geometry']} {seed_rows[0]['position']}"
        print(f"[{k}/{len(seeds)}] seed {seed_rows[0]['seed']}: {what}"
              f"{'  CRASHED' if bad else ''}  ({time.time() - t0:.0f} s)", flush=True)
    if pool:
        pool.close()

    with open(args.out / "cases.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    print("\n" + summarize(rows, args.out, len(seeds)))

    # Example figure: per kept anatomy, one position/geometry combination (all differ).
    expected = {}
    for f in sorted(examples_dir.glob("expected_*.json")):
        expected.update(json.loads(f.read_text()))
    if expected:
        (examples_dir / "expected.json").write_text(json.dumps(expected))
        import inspect_phantoms
        inspect_phantoms.draw(examples_dir, list(chosen.values()), args.out / "examples.png")
    return 0 if all(not r["error"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
