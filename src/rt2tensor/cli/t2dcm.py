#%%

"""
Deep learning output to DICOM-RT conversion (reverse of rt2tensor-dcm2t).
Run after rt2tensor-dcm2t and model inference.

Inputs
------
serialized_dir : output of rt2tensor-dcm2t (<dicom_dir>_serialized). Each
                 patient_NNN/00-meta.json records the original DICOM case folder
                 (source_path) and the grid the arrays were written on.
predictions_dir: one folder per patient, same names and layout as serialized_dir:

    predictions_dir/patient_NNN/
        ct.nii.gz       predicted / converted CT in HU            (optional)
        masks.nii.gz    4D (H, W, Z, C) structure predictions     (optional)
        dose.nii.gz     predicted dose in Gy                      (optional)
        rp.npz          predicted plan arrays, same keys as rp.npz (optional;
                        keys not given, e.g. jaws, are taken from the original)
        00-meta.json    {"masks": {"channels": [...]}} for masks.nii.gz
                        (optional if the channels equal those of serialized_dir)

Arrays must be on the grid of the serialized patient (write predictions with the
affine of the serialized ct.nii.gz / dose.nii.gz); other grids are refused unless
--allow_other_grid is given.

Output: <predictions_dir>_dicom/<original case folder name>/ with a new CT series,
RS, RD and/or RP (new UIDs, research-only, RS/RP unapproved), plus
00_reverse_log.json. Every case is read back and compared with the predictions.

Usage:
    rt2tensor-t2dcm <serialized_dir> <predictions_dir>
    rt2tensor-t2dcm <serialized_dir> <predictions_dir> --objects RS RD --out_dir <dir>
    rt2tensor-t2dcm <serialized_dir> <predictions_dir> --workers 8   # 8 patients at a time
"""

import argparse
import contextlib
import io
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

from rt2tensor import dicoms

OBJECTS = ["CT", "RS", "RD", "RP"]
PRED_FILES = {"CT": "ct.nii.gz", "RS": "masks.nii.gz", "RD": "dose.nii.gz", "RP": "rp.npz"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Convert deep learning outputs back to DICOM-RT.")
    parser.add_argument("serialized_dir",  type=Path, help="Output folder of rt2tensor-dcm2t.")
    parser.add_argument("predictions_dir", type=Path, help="Predictions, one patient_NNN folder per patient.")
    parser.add_argument("--out_dir", type=Path, default=None,
                        help="Output folder (default: <predictions_dir>_dicom).")
    parser.add_argument("--rt_objects", "--objects", dest="objects", nargs="+", default=OBJECTS, choices=OBJECTS,
                        help="Objects to write if a prediction exists (default: CT RS RD RP).")
    parser.add_argument("--allow_other_grid", action="store_true",
                        help="Accept predictions whose affine differs from the serialized grid.")
    parser.add_argument("--no_verify", action="store_true",
                        help="Skip reading the written DICOM back and comparing with the predictions.")
    parser.add_argument("--workers", type=int, default=1,
                        help="Patients converted in parallel, one process each (default: 1).")
    return parser.parse_args(argv)


def environment() -> dict:
    """Machine and package versions, so the timings can be interpreted and reproduced."""
    import scipy, skimage, pydicom, nibabel
    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {
        "cpu": cpu, "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "scikit-image": skimage.__version__,
        "pydicom": pydicom.__version__, "nibabel": nibabel.__version__,
    }


def summarize_times(per_patient: list[dict], steps: list[str], wall_s: float, workers: int) -> dict:
    """Median and range per step (seconds), over all patients that were converted."""
    import statistics
    out = {}
    for step in steps:
        values = [t[step] for t in per_patient if t.get(step) is not None]
        if values:
            out[step] = {"median": round(statistics.median(values), 2),
                         "min": round(min(values), 2), "max": round(max(values), 2), "n": len(values)}
    out["sum_total_s"] = round(sum(t["total_s"] for t in per_patient if "total_s" in t), 1)
    out["wall_s"], out["workers"] = round(wall_s, 1), workers
    return out


def print_times(summary: dict, steps: list[str]) -> None:
    present = [s for s in steps if s in summary]
    if not present:
        return
    n = summary[present[0]]["n"]
    print(f"\nTime per patient (s) over {n} patients, {summary['workers']} worker(s):")
    print(f"  {'step':<11} {'median':>8} {'min':>8} {'max':>8}")
    for s in present:
        v = summary[s]
        print(f"  {s.removesuffix('_s'):<11} {v['median']:8.2f} {v['min']:8.2f} {v['max']:8.2f}")
    print(f"  wall time {summary['wall_s']} s for the whole batch")


def load_meta(folder: Path) -> dict:
    path = folder / "00-meta.json"
    return json.loads(path.read_text()) if path.exists() else {}


def check_grid(name: str, pred_affine, ref_path: Path, allow_other_grid: bool) -> None:
    """Predictions must carry the affine of the serialized array they were made from."""
    if not ref_path.exists():
        return
    _, ref_affine = dicoms.load_nifti_with_affine(ref_path)
    if not np.allclose(pred_affine, ref_affine, atol=1e-3):
        msg = (f"{name}: affine differs from {ref_path.name} of the serialized patient "
               f"(was the prediction saved with the input's affine?)")
        if not allow_other_grid:
            raise ValueError(msg + " — use --allow_other_grid if this is intended.")
        print(f"  WARNING: {msg}; continuing (--allow_other_grid).")


def rasterize_roi(rs_ds, roi_name: str, ct) -> np.ndarray:
    """Rasterize one ROI on the RT2Tensor CT grid (pixel-centre rule, even-odd holes)."""
    H, W, Z = ct.volume.shape
    x0, y0 = ct.meta["origin_xy"]
    dx, dy, _ = ct.spacing
    z_index = {round(float(z), 3): k for k, z in enumerate(ct.meta["slice_locations"])}
    number = next(int(r.ROINumber) for r in rs_ds.StructureSetROISequence if r.ROIName == roi_name)
    rc = next(c for c in rs_ds.ROIContourSequence if int(c.ReferencedROINumber) == number)
    mask = np.zeros((H, W, Z), dtype=bool, order="F")     # same memory order as the masks it is compared with
    for contour in getattr(rc, "ContourSequence", []):
        pts = dicoms._contour_values(contour).reshape(-1, 3)
        k = z_index[round(float(pts[0, 2]), 3)]
        # same pixels as skimage.draw.polygon, but only the contour's bounding box is computed
        found = dicoms._polygon_block((pts[:, 1] - y0) / dy, (pts[:, 0] - x0) / dx, (H, W))
        if found is not None:
            r0, c0, block = found
            mask[r0:r0 + block.shape[0], c0:c0 + block.shape[1], k] ^= block
    return mask


def verify(objs, preds: dict, ct_files: list) -> dict:
    """Read the written objects back with RT2Tensor and compare them with the predictions."""
    ct_out, rs_out, rd_out, rp_out = objs
    reference = dicoms.build_ct(ct_out if ct_out is not None else ct_files)
    result = {}

    if ct_out is not None:
        hu, affine = preds["CT"]
        expected = dicoms._sample_on_ct_grid_linear(hu, affine, reference, fill=-1024.0)
        expected = np.maximum(np.rint(expected), -1024)          # stored as integers; build_ct clips at -1024
        diff = float(np.abs(reference.volume - expected).max())
        result["CT"] = {"max_abs_diff_HU": diff, "passed": diff <= 1.0}

    if rs_out is not None:
        masks, affine = preds["RS"]
        mismatched = {}
        for name, mask in masks.items():
            expected = dicoms._sample_on_ct_grid(np.asarray(mask) > 0.5, affine, reference)
            n = int(np.count_nonzero(rasterize_roi(rs_out, name, reference) != expected))
            if n:
                mismatched[name] = n
        result["RS"] = {"structures": len(masks), "mismatched_voxels": mismatched, "passed": not mismatched}

    if rd_out is not None:
        dose, affine = preds["RD"]
        back = dicoms.build_rd([rd_out])
        same_grid = np.allclose(dicoms._affine_for(back), affine, atol=1e-3)
        diff = float(np.abs(back.volume - np.clip(dose, 0, None)).max()) if same_grid else float("inf")
        tolerance = max(1e-4, 1e-6 * float(np.max(dose)))
        result["RD"] = {"same_grid": bool(same_grid), "max_abs_diff_Gy": diff, "passed": same_grid and diff <= tolerance}

    if rp_out is not None:
        plan = preds["RP"]
        back = dicoms.build_rp([rp_out])
        diff = float(np.abs(back.mlc_positions - plan.mlc_positions).max())
        ok = diff <= 1e-3 and back.fractions == plan.fractions
        result["RP"] = {"max_abs_mlc_diff_mm": diff, "fractions": int(back.fractions), "passed": bool(ok)}

    return result


def reverse_patient(ser_dir: Path, pred_dir: Path, out_root: Path, args) -> dict:
    ser_meta, pred_meta = load_meta(ser_dir), load_meta(pred_dir)
    source = Path(pred_meta.get("source_path") or ser_meta.get("source_path", ""))
    if not source.is_dir():
        raise FileNotFoundError(f"original DICOM folder not found: '{source}' (source_path in 00-meta.json)")

    present = [o for o in args.objects if (pred_dir / PRED_FILES[o]).exists()]
    if not present:
        raise ValueError(f"no predictions for {args.objects} in {pred_dir}")

    files, skipped = dicoms.categorize_paths(source)
    for filepath, reason in skipped:
        print(f"  WARNING: could not parse {Path(filepath).name}: {reason}")
    ct_files = dicoms.load_dicom_files(files["CT"])
    if not ct_files:
        raise ValueError(f"no CT in original folder {source}")
    rd_files = dicoms.load_dicom_files(files["RD"]) if files["RD"] else None
    rp_files = dicoms.load_dicom_files(files["RP"]) if files["RP"] else None

    # several plans: use the plan and dose the forward conversion chose (recorded in 00-meta.json)
    selection = ((ser_meta.get("plan") or {}).get("meta") or {}).get("selection") \
        or ((ser_meta.get("dose") or {}).get("meta") or {}).get("selection")
    if selection:
        pick = lambda files, uid: [d for d in files or [] if str(d.SOPInstanceUID) == uid] or None
        rp_files = pick(rp_files, selection["plan_uid"])
        rd_files = pick(rd_files, selection["dose_uid"]) if selection.get("dose_uid") else rd_files

    rs_files = dicoms.load_dicom_files(files["RS"]) if files["RS"] else None

    preds, kwargs = {}, {}
    grid_affine = None

    if "CT" in present:
        hu, affine = dicoms.load_nifti_with_affine(pred_dir / "ct.nii.gz")
        check_grid("ct.nii.gz", affine, ser_dir / "ct.nii.gz", args.allow_other_grid)
        preds["CT"] = (hu.astype(np.float64), affine)
        kwargs["ct"], grid_affine = preds["CT"][0], affine

    if "RS" in present:
        stack, affine = dicoms.load_nifti_with_affine(pred_dir / "masks.nii.gz")
        check_grid("masks.nii.gz", affine, ser_dir / "masks.nii.gz", args.allow_other_grid)
        if stack.ndim == 3:
            stack = stack[..., None]
        channels = pred_meta.get("masks", {}).get("channels") or ser_meta.get("masks", {}).get("channels", [])
        if len(channels) != stack.shape[-1]:
            raise ValueError(f"masks.nii.gz has {stack.shape[-1]} channels but {len(channels)} names are known; "
                             f"give the names in {pred_dir / '00-meta.json'} under masks.channels")
        if grid_affine is not None and not np.allclose(grid_affine, affine, atol=1e-3):
            raise ValueError("ct.nii.gz and masks.nii.gz predictions are on different grids")
        masks = {name: stack[..., i] for i, name in enumerate(channels)}
        preds["RS"] = (masks, affine)
        kwargs.update(masks=masks, rs_files=rs_files)
        grid_affine = affine

    if "RD" in present:
        dose, affine = dicoms.load_nifti_with_affine(pred_dir / "dose.nii.gz")
        check_grid("dose.nii.gz", affine, ser_dir / "dose.nii.gz", args.allow_other_grid)
        preds["RD"] = (dose.astype(np.float64), affine)
        kwargs.update(dose=preds["RD"][0], dose_grid=affine, rd_files=rd_files)

    if "RP" in present:
        if not rp_files:
            raise ValueError(f"rp.npz predicted but no RTPLAN in {source} to use as template")
        arrays = {}
        if (ser_dir / "rp.npz").exists():                     # original plan arrays as defaults
            with np.load(ser_dir / "rp.npz") as data:
                arrays.update({k: data[k] for k in data.files})
        with np.load(pred_dir / "rp.npz") as data:            # predicted arrays override
            arrays.update({k: data[k] for k in data.files})
        plan_meta = pred_meta.get("plan") or ser_meta.get("plan")
        if plan_meta is None:
            raise ValueError("no plan section (fractions, n_beams) in 00-meta.json of predictions or serialized patient")
        preds["RP"] = dicoms.decode_plan(arrays, plan_meta)
        kwargs.update(plan=preds["RP"], rp_files=rp_files)

    t0 = time.perf_counter()
    objs = dicoms.to_dicom(ct_files, grid=grid_affine, **kwargs)
    out_dir = out_root / source.name
    paths = dicoms.save_dicom(objs, out_dir)
    t_written = time.perf_counter()

    ct_out, rs_out, rd_out, rp_out = objs
    entry = {
        "source_path": str(source),
        "out_dir":     str(out_dir),
        "written":     present,
        "n_files":     len(paths),
        "series_uids": {k: str(v.SeriesInstanceUID) for k, v in
                        (("CT", ct_out[0] if ct_out else None), ("RS", rs_out), ("RD", rd_out), ("RP", rp_out))
                        if v is not None},
        "convert_s":   round(t_written - t0, 3),           # to_dicom + writing the files
    }
    if not args.no_verify:
        entry["verification"] = verify(objs, preds, ct_files)
        entry["verified"] = all(v["passed"] for v in entry["verification"].values())
        entry["verify_s"] = round(time.perf_counter() - t_written, 3)
    return entry


def reverse_one(pred_dir: Path, out_root: Path, args) -> dict:
    """
    Reverse one patient. Runs in a worker process when --workers > 1, so it
    returns its result instead of changing shared state; its console output is
    collected and printed as one block.
    """
    result = {"name": pred_dir.name, "entry": None, "error": None}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        print(f"Reversing {pred_dir.name}")
        ser_dir = args.serialized_dir / pred_dir.name
        try:
            if not ser_dir.is_dir():
                raise FileNotFoundError(f"no serialized patient '{pred_dir.name}' in {args.serialized_dir}")
            t0 = time.perf_counter()
            entry = reverse_patient(ser_dir, pred_dir, out_root, args)
            entry["total_s"] = round(time.perf_counter() - t0, 3)
            result["entry"] = entry
            status = ("" if args.no_verify else
                      "  verified" if entry["verified"] else "  VERIFICATION FAILED")
            print(f"  wrote {', '.join(entry['written'])} -> {entry['out_dir']}{status} "
                  f"({entry['total_s']:.1f} s)")
            if not args.no_verify and not entry["verified"]:
                result["error"] = "verification failed"
                for obj, res in entry["verification"].items():
                    if not res["passed"]:
                        print(f"    {obj}: {res}")
        except Exception as e:
            print(f"  {pred_dir.name} failed: {e}")
            result["error"] = str(e)
    result["log"] = out.getvalue()
    return result


def main(argv=None):
    args = parse_args(argv)
    out_root = args.out_dir or args.predictions_dir.parent / (args.predictions_dir.name + "_dicom")
    out_root.mkdir(parents=True, exist_ok=True)

    patients = sorted(p for p in args.predictions_dir.iterdir() if p.is_dir())
    t_start = time.perf_counter()
    results = []
    if args.workers <= 1:                                   # in-process: simplest to debug
        for pred_dir in patients:
            r = reverse_one(pred_dir, out_root, args)
            print("\n" + r["log"], end="")
            results.append(r)
    else:
        print(f"Reversing {len(patients)} patients with {args.workers} workers ...")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(reverse_one, p, out_root, args) for p in patients]
            for fut in as_completed(futures):               # print each patient as it finishes
                r = fut.result()
                print("\n" + r["log"], end="")
                results.append(r)
    wall_s = time.perf_counter() - t_start

    results.sort(key=lambda r: r["name"])
    entries = {r["name"]: r["entry"] for r in results if r["entry"] is not None}
    failed = [(r["name"], r["error"]) for r in results if r["error"]]
    STEPS = ["convert_s", "verify_s", "total_s"]
    timing_summary = summarize_times(list(entries.values()), STEPS, wall_s, args.workers) if entries else {}

    report = {
        "serialized_dir":  str(args.serialized_dir),
        "predictions_dir": str(args.predictions_dir),
        "out_dir":         str(out_root),
        "timestamp":       datetime.now().isoformat(),
        "objects":         args.objects,
        "allow_other_grid": args.allow_other_grid,
        "verified":        not args.no_verify,
        "total":           len(patients),
        "written":         len(entries),
        "failed":          failed,
        "environment":     environment(),
        "timing_summary":  timing_summary,
        "patients":        entries,
    }
    log_path = out_root / "00_reverse_log.json"
    with open(log_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nDone. {len(patients) - len(failed)}/{len(patients)} converted and verified."
          if not args.no_verify else f"\nDone. {len(entries)}/{len(patients)} converted.")
    if failed:
        print(f"Failed: {failed}")
    if timing_summary:
        print_times(timing_summary, STEPS)
    print(f"Log saved to {log_path}")


if __name__ == "__main__":
    main()
