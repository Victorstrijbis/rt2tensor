#%%

"""
Dataset check, run before converting (step 1 of the workflow).

1. Integrity: can every patient be converted, and will the result be right?
   (missing objects, broken headers, geometry, frames of reference, contours, plan)
2. Structure inventory: which ROI names occur, and which are not covered by aliases.json.
3. Query coverage (when a query is given): per patient, which requested structures
   will not be found, e.g. a missing Body or PTV (then no NormalTissue either).

Usage:
    rt2tensor-precheck <dicom_dir>                                # integrity + inventory
    rt2tensor-precheck <dicom_dir> query.json                     # + query coverage
    rt2tensor-precheck <dicom_dir> query.json --rt_objects CT RS RD RP
    rt2tensor-precheck <dicom_dir> query.json --structures_only   # quick rerun after
                                                                          # editing aliases.json
    rt2tensor-precheck <dicom_dir> query.json --workers 16        # 16 patients at once

Reports are written next to <dicom_dir>:
    <name>_integrity_report.json, <name>_structure_inventory.json,
    <name>_unmapped_structures.json, <name>_query_coverage.json
Exit code 1 if the integrity check finds errors.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from rt2tensor import dicoms
from rt2tensor.integrity import scan_dataset
from rt2tensor.structure_inventory import scan_structures, find_unmapped_structures

ALIASES_PATH = Path(dicoms.__file__).parent / "data" / "aliases.json"


_categorized: dict[str, tuple] = {}


def categorize(case_dir) -> tuple:
    """dicoms.categorize_paths, done once per patient folder for all three parts of the check."""
    key = str(case_dir)
    if key not in _categorized:
        _categorized[key] = dicoms.categorize_paths(Path(case_dir))
    return _categorized[key]


def patient_dirs(dicoms_path: Path) -> list[Path]:
    return sorted(p for p in dicoms_path.iterdir() if p.is_dir() and not p.name.endswith("_serialized"))


def categorize_all(dicoms_path: Path, workers: int) -> None:
    """Sort the files of all patient folders at once (reads a header of every file).
    Worker processes started afterwards inherit the result (fork, the Linux default);
    otherwise they sort a folder again themselves."""
    dirs = patient_dirs(dicoms_path)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for case_dir, result in zip(dirs, pool.map(dicoms.categorize_paths, dirs)):
            _categorized[str(case_dir)] = result


# No part of the check needs pixel data: read headers only (CT pixels are most of the bytes).
load = dicoms.load_dicom_headers


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Check a DICOM dataset before conversion.")
    parser.add_argument("dicoms_path", type=Path, help="Folder with one subfolder per patient.")
    parser.add_argument("query", nargs="*",
                        help="Optional: structure names, or a query .json file (as for the conversion).")
    parser.add_argument("--rt_objects", nargs="+", default=["CT", "RS", "RD", "RP"], choices=["CT", "RS", "RD", "RP"],
                        help="RT DICOM object types required per case (default: CT RS RD RP).")
    parser.add_argument("--plan", default=None, metavar="RULE",
                        help="As for the conversion: check that exactly one plan matches the rule "
                             "(first, beams=N or label=TEXT) and that a dose refers to it.")
    parser.add_argument("--structures_only", action="store_true",
                        help="Skip the integrity check (slow: reads every CT); only inventory and query coverage.")
    parser.add_argument("--workers", type=int, default=1,
                        help="Patients checked at once, in separate processes (default: 1). The reports are "
                             "the same for any number; the structure inventory always runs on one.")
    return parser.parse_args(argv)


def read_query(query_args: list[str]) -> list[str] | None:
    if not query_args:
        return None
    if len(query_args) == 1 and query_args[0].endswith(".json"):
        with open(query_args[0]) as f:
            return json.load(f)["structures"]
    return query_args


def write_json(path: Path, data: dict) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def check_integrity(dicoms_path: Path, rt_objects: list[str], plan_rule: str | None = None,
                    workers: int = 1) -> bool:
    print(f"=== 1. Integrity: {dicoms_path} ===\n")
    report = scan_dataset(dicoms_path, categorize, load,
                          required_modalities=tuple(rt_objects), plan_rule=plan_rule, workers=workers)
    report.summary(verbose=False)
    path = dicoms_path.parent / f"{dicoms_path.name}_integrity_report.json"
    write_json(path, {
        "scanned_path": str(dicoms_path),
        "timestamp":    datetime.now().isoformat(),
        "passed":       report.passed(),
        "errors":       report.errors,
        "warnings":     report.warnings,
        "info":         report.info,
    })
    print(f"Integrity report saved to {path}")
    return report.passed()


def check_inventory(dicoms_path: Path) -> None:
    print("\n=== 2. Structure inventory ===\n")
    inventory = scan_structures(dicoms_path, categorize, load)
    inventory.summary()
    all_names = {name: count for name, count in sorted(inventory.counts().items())}

    path = dicoms_path.parent / f"{dicoms_path.name}_structure_inventory.json"
    write_json(path, {
        "scanned_path": str(dicoms_path),
        "timestamp":    datetime.now().isoformat(),
        "structures":   {str(k): v for k, v in inventory.structures.items()},
        "all_names":    all_names,
        "total_cases":  inventory.total_scanned,
    })
    print(f"\nInventory saved to {path}")

    unmapped = find_unmapped_structures(all_names, dicoms.DEFAULT_ALIASES)
    path = dicoms_path.parent / f"{dicoms_path.name}_unmapped_structures.json"
    write_json(path, {
        "scanned_path":            str(dicoms_path),
        "timestamp":               datetime.now().isoformat(),
        "aliases_path":            str(ALIASES_PATH),
        "total_unique_structures": len(all_names),
        "total_unmapped":          len(unmapped),
        "unmapped_structures":     unmapped,  # name -> occurrence count, most common first
    })
    print(f"\nUnmapped structures: {len(unmapped)}/{len(all_names)} unique names not resolvable by "
          f"aliases.json (present in the data, but skipped under ANY query):")
    if unmapped:
        print(f"{'Count':>6}  Name")
        print("-" * 40)
        for name, count in unmapped.items():
            print(f"{count:>6}  {name}")
    print(f"\nUnmapped-structure report saved to {path}")


def query_case(case_dir: Path, query: list[str]) -> dict:
    """The queried structures select_structures() would not find in one patient, and its warnings."""
    categorized, _ = categorize(case_dir)
    if not categorized["RS"]:
        return {"error": "no RTSTRUCT"}
    log: dict = {}
    try:
        dicoms.select_structures(load(categorized["RS"][:1]), query, log=log)
    except ValueError as e:                           # e.g. a name that is not in aliases.json at all
        return {"error": str(e)}
    return {"not_found": log.get("not_found", []), "warnings": log.get("warnings", [])}


def check_query(dicoms_path: Path, query: list[str], workers: int = 1) -> None:
    """Per patient: the queried structures select_structures() would not find, and its warnings."""
    print(f"\n=== 3. Query coverage: {len(query)} requested structures ===\n")
    dirs = patient_dirs(dicoms_path)
    if workers <= 1:
        entries = [query_case(d, query) for d in dirs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            entries = list(pool.map(query_case, dirs, [query] * len(dirs)))
    per_patient = {d.name: entry for d, entry in zip(dirs, entries)}

    n = len(per_patient)
    missing_count: dict[str, int] = {}
    for entry in per_patient.values():
        for name in entry.get("not_found", []):
            missing_count[name] = missing_count.get(name, 0) + 1
    errors = {k: v["error"] for k, v in per_patient.items() if "error" in v}

    if missing_count:
        print(f"{'Requested structure':<35} {'missing in':>12}")
        print("-" * 50)
        for name, count in sorted(missing_count.items(), key=lambda kv: -kv[1]):
            print(f"{name:<35} {count:>5}/{n} patients")
    else:
        print("Every requested structure was found in every patient.")
    n_warn = sum(1 for v in per_patient.values() if v.get("warnings"))
    if n_warn:
        print(f"\n{n_warn} patient(s) with ambiguous or combined matches (see the report).")
    for case, err in errors.items():
        print(f"  {case}: {err}")

    path = dicoms_path.parent / f"{dicoms_path.name}_query_coverage.json"
    write_json(path, {
        "scanned_path": str(dicoms_path),
        "timestamp":    datetime.now().isoformat(),
        "query":        query,
        "missing_per_structure": dict(sorted(missing_count.items(), key=lambda kv: -kv[1])),
        "patients":     per_patient,
    })
    print(f"\nQuery coverage saved to {path}")


def main(argv=None):
    args = parse_args(argv)
    dicoms_path = args.dicoms_path
    query = read_query(args.query)

    if args.workers > 1:
        categorize_all(dicoms_path, args.workers)
    passed = True if args.structures_only else check_integrity(dicoms_path, args.rt_objects, args.plan,
                                                               args.workers)
    check_inventory(dicoms_path)
    if query:
        check_query(dicoms_path, query, args.workers)

    print()
    if args.structures_only:
        print("Integrity check skipped (--structures_only).")
    elif not passed:
        print("Dataset not ready: resolve the integrity errors above before converting.")
        raise SystemExit(1)
    else:
        print("Dataset ready for conversion.")


if __name__ == "__main__":
    main()
