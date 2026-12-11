#%%

"""
DICOM to deep learning conversion.
Run after rt2tensor-precheck.

Usage:
    rt2tensor-dcm2t <dicom_dir> <structure_1> <structure_2> ...
    rt2tensor-dcm2t <dicom_dir> query.json
    rt2tensor-dcm2t <dicom_dir> query.json --workers 8     # 8 patients at a time
"""

import argparse
import contextlib
import csv
import io
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from rt2tensor import dicoms


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Convert DICOM dataset to deep learning format.")
    parser.add_argument("dicom_dir", type=Path, help="Path to the DICOM dataset directory.")
    parser.add_argument("query",        nargs="+",       help="Structure names, or a single .json file path.")
    parser.add_argument("--resample_to", default="ct", choices=["ct", "rd"],
                        help="Resample target: 'ct' or 'rd' (default: ct).")
    parser.add_argument(
        "--rt_objects",
        nargs="+",
        default=["CT", "RS", "RD", "RP"],
        choices=["CT", "RS", "RD", "RP"],
        help="RT DICOM object types to load and process (default: CT RS RD RP)."
    )
    parser.add_argument("--workers", type=int, default=1,
                        help="Patients converted in parallel, one process each (default: 1). "
                             "Each worker needs the memory of one patient (a few GB for large CTs).")
    parser.add_argument("--plan", default="first", metavar="RULE",
                        help="Plan rule for patients with several plans: first (default), beams=N (the plan with N "
                             "treatment beams) or label=TEXT. The dose that refers to the chosen plan is used.")
    return parser.parse_args(argv)


def environment() -> dict:
    """Machine and package versions, so the timings can be interpreted and reproduced."""
    import numpy, scipy, skimage, pydicom, nibabel
    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {
        "cpu": cpu, "python": platform.python_version(),
        "numpy": numpy.__version__, "scipy": scipy.__version__, "scikit-image": skimage.__version__,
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


def build_structure_matrix(parent_dir, output_csv=None):
    parent = Path(parent_dir)
    if output_csv is None:
        output_csv = parent / "00_structure_matrix.csv"

    subdirs = sorted(d for d in parent.iterdir() if d.is_dir())

    rows = []
    for d in subdirs:
        meta_path = d / "00-meta.json"
        if not meta_path.exists():
            rows.append({"patient": d.name, "rs_found": False, "mapped": set(), "available": set()})
            continue
        with open(meta_path) as f:
            meta = json.load(f)
        masks_meta = meta.get("masks", {})
        mapped    = set(masks_meta.get("resolved", []))
        available = set(masks_meta.get("available", {}).keys())
        rows.append({"patient": d.name, "rs_found": "masks" in meta, "mapped": mapped, "available": available})

    all_structures = sorted({s for r in rows for s in r["mapped"]})

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["patient", "rs_found", "n_mapped"] + all_structures)
        for r in rows:
            presence = [1 if s in r["mapped"] else 0 for s in all_structures]
            writer.writerow([r["patient"], int(r["rs_found"]), len(r["mapped"])] + presence)

    n = len(rows)
    n_rs = sum(r["rs_found"] for r in rows)
    print(f"Patients: {n}  |  meta found: {n_rs}  |  Canonical structures: {len(all_structures)}")
    print(f"\n{'Structure':<35} {'Present':>8}  {'%':>7}")
    print("-" * 55)
    for s in all_structures:
        count = sum(1 for r in rows if s in r["mapped"])
        print(f"{s:<35} {count:>8}  {100*count/max(n_rs, 1):>6.1f}%")
    print(f"\nMatrix written to '{output_csv}'")
    return output_csv


def convert_patient(npat: int, dicom_dir: Path, save_path: Path, querystructures, args) -> dict:
    """
    Convert one patient. Runs in a worker process when --workers > 1, so it
    returns everything the main process needs instead of changing shared state;
    its console output is collected and printed as one block.
    """
    result = {"npat": npat, "error": None, "timing": None, "resample_used": None, "n_beams": None}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            t0 = time.perf_counter()
            ctf, rsf, rdf, rpf, case_dir = dicoms.load_single_patient(
                npat, dicom_dir, rt_objects=args.rt_objects)
            t_load = time.perf_counter()
            print(f"Extracting patient {npat}; {case_dir}")

            if not rdf and "RD" in args.rt_objects:
                print(f"  Patient {npat}: RD requested but missing — skipping.")
                result["error"] = "missing RD"
                return result

            resample_to = args.resample_to
            if resample_to == "rd" and not rdf:
                print("  WARNING: resample_to='rd' requested but RD absent — falling back to 'ct'.")
                resample_to = "ct"
            result["resample_used"] = resample_to

            ct, rs, rd, rp = dicoms.to_tensor(ctf, rsf, rdf, rpf, querystructures, resample_to=resample_to,
                                          plan=args.plan)
            selection = (rp or rd).meta.get("selection") if (rp or rd) is not None else None
            if selection and selection["n_plans"] > 1:
                print(f"  Plan: '{selection['plan_label']}' ({selection['treatment_beams']} treatment beams) "
                      f"of {selection['n_plans']}, rule '{selection['rule']}'")
            t_convert = time.perf_counter()

            if rp is not None:
                result["n_beams"] = rp.n_beams
            print("\nStructures available:"); print(rs.available)
            print("Structures resolved:");   print(rs.resolved)
            for w in rs.meta["warnings"]:
                print(f"  WARNING: {w}")
            if rs.meta["not_found"]:
                print(f"  Not found: {', '.join(rs.meta['not_found'])}")
            dicoms.save_patient(save_path, npat, ct, rs, rd, rp)
            dicoms.save_meta(save_path, npat, original_path=case_dir)
            t_save = time.perf_counter()

            result["timing"] = {
                "patient":      Path(case_dir).name,
                "load_s":       round(t_load - t0, 3),           # reading the DICOM files
                "convert_s":    round(t_convert - t_load, 3),    # to_tensor: CT, masks, dose, plan, resampling
                "save_s":       round(t_save - t_convert, 3),    # NIfTI + npz + meta
                "total_s":      round(t_save - t0, 3),
                "n_ct_slices":  len(ctf),
                "n_structures": len(rs.masks),
                "slice_deviation_mm": ct.meta.get("slice_grid", {}).get("max_deviation_mm"),
                "objects":      [m for m, f in (("RD", rdf), ("RP", rpf)) if f],
                "plan":         selection,
            }
            print(f"Patient {npat} saved in {t_save - t0:.1f} s "
                  f"(load {t_load - t0:.1f}, convert {t_convert - t_load:.1f}, save {t_save - t_convert:.1f}).")
        except Exception as e:
            print(f"Patient {npat} failed: {e}")
            result["error"] = str(e)
    result["log"] = out.getvalue()
    return result


def main(argv=None):
    args = parse_args(argv)
    dicom_dir = args.dicom_dir
    save_path = dicom_dir.parent / (dicom_dir.name + "_serialized")
    save_path.mkdir(exist_ok=True)

    if args.plan != "first" and "RP" not in args.rt_objects:
        raise SystemExit(f"--plan {args.plan} needs the plans: add RP to --rt_objects.")

    if len(args.query) == 1 and args.query[0].endswith(".json"):
        with open(args.query[0]) as f:
            querystructures = json.load(f)["structures"]
    else:
        querystructures = args.query

    all_dirs = sorted(p for p in dicom_dir.iterdir() if p.is_dir())
    jobs = range(len(all_dirs))
    t_start = time.perf_counter()

    results = []
    if args.workers <= 1:                                   # in-process: simplest to debug
        for npat in jobs:
            r = convert_patient(npat, dicom_dir, save_path, querystructures, args)
            print("\n" + r.get("log", ""), end="")
            results.append(r)
    else:
        print(f"Converting {len(all_dirs)} patients with {args.workers} workers ...")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(convert_patient, npat, dicom_dir, save_path, querystructures, args)
                       for npat in jobs]
            for fut in as_completed(futures):               # print each patient as it finishes
                r = fut.result()
                print("\n" + r.get("log", ""), end="")
                results.append(r)
    wall_s = time.perf_counter() - t_start

    results.sort(key=lambda r: r["npat"])
    failed = [(r["npat"], r["error"]) for r in results if r["error"]]
    resample_used = {r["npat"]: r["resample_used"] for r in results if r["resample_used"]}
    timings = {r["npat"]: r["timing"] for r in results if r["timing"]}
    fields = [r["n_beams"] for r in results if r["n_beams"] is not None]

    STEPS = ["load_s", "convert_s", "save_s", "total_s"]
    timing_summary = summarize_times(list(timings.values()), STEPS, wall_s, args.workers) if timings else {}

    report = {
        "dicom_dir":      str(dicom_dir),
        "timestamp":      datetime.now().isoformat(),
        "resample_to":    args.resample_to,   # what was requested
        "resample_used":  resample_used,      # what was actually used, per patient — flags silent fallbacks
        "query":          querystructures,
        "plan_rule":      args.plan,
        "total":          len(all_dirs),
        "saved":          len(all_dirs) - len(failed),
        "failed":         failed,
        "environment":    environment(),
        "timing_summary": timing_summary,
        "timing":         timings,
    }

    log_path = save_path / "00_conversion_log.json"
    with open(log_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nDone. {len(all_dirs) - len(failed)}/{len(all_dirs)} saved.")
    if failed:
        print(f"Failed: {failed}")
    if timing_summary:
        print_times(timing_summary, STEPS)
    print(f"Log saved to {log_path}")

    matrix_path = build_structure_matrix(save_path)
    print(f"Structure matrix saved to {matrix_path}")


if __name__ == "__main__":
    main()
