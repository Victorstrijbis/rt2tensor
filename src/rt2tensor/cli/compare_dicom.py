"""
Compare DICOM tag by tag and structure by structure (e.g. original vs RT2Tensor reverse output).

Usage:
    rt2tensor-compare <dataset_A> <dataset_B>                # two datasets (default for folders)
    rt2tensor-compare <dataset_A> <dataset_B> --workers 12   # 12 patients at a time
    rt2tensor-compare <patient_A> <patient_B> --patient      # two patient folders
    rt2tensor-compare <A.dcm> <B.dcm>                        # two files

    Two datasets: every patient folder present in both is compared (e.g. Data/001 with
    Data_serialized_dicom/001). The full report of each patient goes to
    <dataset_B>/00_compare/<patient>.txt, one row per structure to
    <dataset_B>/00_compare_structures.csv (--csv name.csv: <dataset_B>/name.csv; --csv with a
    folder in it: that path), and a summary per structure across patients is printed at the end.
    A patient that cannot be compared is reported and the others continue.

    Two patient folders (--patient): CT slices paired by z, RS/RD/RP paired by modality; the
    report is printed. Every file under both folders is read into memory, so do not give it
    dataset folders.

"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pydicom


# Some vendors store a private element in another VR than pydicom's private dictionary
# (e.g. Philips/Elscint (01F1,1026) as text, where the dictionary says FD). Read such an element
# as UN (its raw bytes) instead of stopping, in the original and the reverse output alike.
pydicom.config.convert_wrong_length_to_UN = True

import warnings
warnings.filterwarnings("ignore", message="Expected total bytes to be an even multiple")

# Differences a reverse conversion is supposed to produce (new identity, new timestamps,
# research labelling, re-encoded pixel data). Listed separately so real differences stand out.
EXPECTED = {
    "SOPInstanceUID", "MediaStorageSOPInstanceUID", "SeriesInstanceUID", "ReferencedSOPInstanceUID",
    "InstanceCreationDate", "InstanceCreationTime", "SeriesDate", "SeriesTime",
    "StructureSetDate", "StructureSetTime", "RTPlanDate", "RTPlanTime",
    "SeriesDescription", "SeriesNumber", "ImageType", "DerivationDescription", "Manufacturer",
    "RTPlanLabel", "RTPlanName", "RTPlanDescription", "ApprovalStatus",
    "ReviewDate", "ReviewTime", "ReviewerName", "StructureSetLabel", "StructureSetName",
    "TransferSyntaxUID", "ImplementationClassUID", "ImplementationVersionName",
    "PixelData", "SmallestImagePixelValue", "LargestImagePixelValue", "DoseGridScaling",
    "FileMetaInformationGroupLength", "OperatorsName", "SoftwareVersions", "ManufacturerModelName",
    "ContributingEquipmentSequence", "ContributionDateTime",
}
# Per-ROI sequences: their order and length depend on which structures were requested, so an
# index-wise diff is meaningless. They are compared per ROI name in compare_structures().
PER_ROI = ("StructureSetROISequence", "ROIContourSequence", "RTROIObservationsSequence")
# Content that is recomputed rather than copied: contours are re-traced from voxels, plan
# MLC/jaws/fractions are overwritten by the prediction. Compared geometrically/numerically instead.
RECOMPUTED = {
    "ContourData", "NumberOfContourPoints", "ContourImageSequence", "ContourGeometricType",
    "ROIGenerationAlgorithm", "ROIDisplayColor", "ContourSequence",
    "LeafJawPositions", "NumberOfFractionsPlanned",
}


def category(kw, kind, va, vb) -> str:
    if kw in EXPECTED:
        return "expected"
    if kw in RECOMPUTED:
        return "recomputed"
    if kind.startswith("only in") and (va in (None, "") and vb in (None, "")):
        return "empty"                     # an empty type-2/3 attribute added or left out
    return "unexpected"


# --------------------------------------------------------------------------- #
# Key header fields
# --------------------------------------------------------------------------- #
def summarize(ds) -> dict:
    """Fields that decide how the object is interpreted geometrically and by vendor."""
    iop = ds.get("ImageOrientationPatient")
    ipp = ds.get("ImagePositionPatient")
    if iop is None and "SharedFunctionalGroupsSequence" in ds:
        # Enhanced multi-frame objects (e.g. Philips/Siemens enhanced CT/MR) store geometry per functional group
        shared = ds.SharedFunctionalGroupsSequence[0]
        if "PlaneOrientationSequence" in shared:
            iop = shared.PlaneOrientationSequence[0].ImageOrientationPatient
    if ipp is None and "PerFrameFunctionalGroupsSequence" in ds:
        first = ds.PerFrameFunctionalGroupsSequence[0]
        if "PlanePositionSequence" in first:
            ipp = first.PlanePositionSequence[0].ImagePositionPatient

    manufacturer = str(ds.get("Manufacturer", ""))
    pos = ds.get("PatientPosition")
    if pos is None and "PatientSetupSequence" in ds:            # RTPLAN stores it per setup
        pos = ds.PatientSetupSequence[0].get("PatientPosition")
    meta = getattr(ds, "file_meta", None)
    return {
        "Modality":                str(ds.get("Modality", "")),
        "SOPClassUID":             str(ds.get("SOPClassUID", "")),
        "TransferSyntaxUID":       str(meta.get("TransferSyntaxUID", "")) if meta else "",
        "Manufacturer":            manufacturer,
        "Philips":                 "philips" in manufacturer.lower(),
        "ManufacturerModelName":   str(ds.get("ManufacturerModelName", "")),
        "PatientPosition":         str(pos) if pos else None,
        "ImageOrientationPatient": [round(float(v), 6) for v in iop] if iop is not None else None,
        "ImagePositionPatient":    [round(float(v), 3) for v in ipp] if ipp is not None else None,
        "PixelSpacing":            [float(v) for v in ds.PixelSpacing] if "PixelSpacing" in ds else None,
        "Rows x Columns":          (ds.get("Rows"), ds.get("Columns")) if "Rows" in ds else None,
        "BitsStored / PixelRep":   (ds.get("BitsStored"), ds.get("PixelRepresentation")) if "BitsStored" in ds else None,
        "RescaleSlope/Intercept":  (ds.get("RescaleSlope"), ds.get("RescaleIntercept")) if "RescaleSlope" in ds else None,
        "FrameOfReferenceUID":     str(ds.get("FrameOfReferenceUID", "")) or None,
        "StudyInstanceUID":        str(ds.get("StudyInstanceUID", "")),
        "SeriesInstanceUID":       str(ds.get("SeriesInstanceUID", "")),
        "PatientID":               str(ds.get("PatientID", "")),
    }


def print_side_by_side(a, b, name_a="A", name_b="B") -> None:
    sa, sb = summarize(a), summarize(b)
    width = 26
    print(f"{'':{width}} {name_a:<45} {name_b}")
    for key in sa:
        va, vb = sa[key], sb[key]
        flag = "" if va == vb else "   <-- differs"
        print(f"{key:{width}} {str(va)[:44]:<45} {str(vb)[:44]}{flag}")


# --------------------------------------------------------------------------- #
# Full tag-by-tag diff (recursive into sequences)
# --------------------------------------------------------------------------- #
def _short(value, n=60) -> str:
    s = repr(value) if not isinstance(value, (bytes, bytearray)) else f"<{len(value)} bytes>"
    return s if len(s) <= n else s[:n - 3] + "..."


def diff_datasets(a, b, path=""):
    """Yield (path, keyword, kind, value_a, value_b) for every difference, recursing into sequences."""
    tags = sorted(set(a.keys()) | set(b.keys()))
    for tag in tags:
        ea, eb = a.get(tag), b.get(tag)
        elem = ea if ea is not None else eb
        kw = elem.keyword or str(tag)
        where = f"{path}{kw}"
        if ea is None:
            yield where, kw, "only in B", None, eb.value
        elif eb is None:
            yield where, kw, "only in A", ea.value, None
        elif ea.VR == "SQ":
            if len(ea.value) != len(eb.value):
                yield where, kw, "sequence length", len(ea.value), len(eb.value)
            for i, (ia, ib) in enumerate(zip(ea.value, eb.value)):
                yield from diff_datasets(ia, ib, f"{where}[{i}].")
        elif kw == "PixelData":
            if ea.value != eb.value:
                yield where, kw, "differs", f"<{len(ea.value)} bytes>", f"<{len(eb.value)} bytes>"
        elif ea.value != eb.value:
            yield where, kw, "differs", ea.value, eb.value


def compare_files(a, b, show_expected=False, name_a="A", name_b="B") -> int:
    print_side_by_side(a, b, name_a, name_b)

    diffs = list(diff_datasets(a, b))
    if a.get("Modality") == "RTSTRUCT" and b.get("Modality") == "RTSTRUCT":
        diffs = [d for d in diffs if not d[0].startswith(PER_ROI)]
    meta_a, meta_b = getattr(a, "file_meta", None), getattr(b, "file_meta", None)
    if meta_a is not None and meta_b is not None:
        diffs += list(diff_datasets(meta_a, meta_b, "file_meta."))
    groups = {"unexpected": [], "expected": [], "recomputed": [], "empty": []}
    for d in diffs:
        groups[category(d[1], d[2], d[3], d[4])].append(d)
    other = groups["unexpected"]

    print(f"\n{len(diffs)} differing tags: {len(other)} unexpected | {len(groups['expected'])} expected "
          f"(new identity/labels) | {len(groups['recomputed'])} recomputed content | "
          f"{len(groups['empty'])} empty attributes added/removed")
    for where, _, kind, va, vb in other:
        print(f"  {kind:<16} {where}\n{'':19}A: {_short(va)}\n{'':19}B: {_short(vb)}")
    if show_expected:
        for name in ("expected", "recomputed", "empty"):
            if groups[name]:
                print(f"\n  {name}:")
                for where, _, kind, va, vb in groups[name]:
                    print(f"    {kind:<16} {where}: {_short(va, 40)} -> {_short(vb, 40)}")

    # Pixel content: stored values and rescaled values (HU for CT, Gy for RTDOSE)
    if "PixelData" in a and "PixelData" in b:
        pa, pb = a.pixel_array, b.pixel_array
        print(f"\nPixels: shape {pa.shape} vs {pb.shape}, dtype {pa.dtype} vs {pb.dtype}")
        if pa.shape == pb.shape:
            scale_a = float(a.get("DoseGridScaling", a.get("RescaleSlope", 1.0)))
            scale_b = float(b.get("DoseGridScaling", b.get("RescaleSlope", 1.0)))
            va = pa * scale_a + float(a.get("RescaleIntercept", 0.0))
            vb = pb * scale_b + float(b.get("RescaleIntercept", 0.0))
            d = vb - va
            unit = "Gy" if str(a.get("Modality")) == "RTDOSE" else "HU" if str(a.get("Modality")) == "CT" else ""
            print(f"  stored values identical: {np.array_equal(pa, pb)}")
            print(f"  B - A ({unit}): mean {d.mean():.4g}, min {d.min():.4g}, max {d.max():.4g}, "
                  f"differing pixels {int((np.abs(d) > 1e-6).sum())}/{d.size}")
    return len(other)


# --------------------------------------------------------------------------- #
# Folder mode
# --------------------------------------------------------------------------- #
def load_folder(folder: Path) -> dict:
    """Modality -> list of datasets; CT slices keyed by their z position."""
    out = {}
    for p in sorted(folder.rglob("*")):
        if not p.is_file():
            continue
        try:
            ds = pydicom.dcmread(p)
        except Exception:
            continue
        out.setdefault(str(ds.get("Modality", "?")), []).append(ds)
    return out


def compare_folders(dir_a: Path, dir_b: Path, show_expected=False, rows: list | None = None) -> None:
    fa, fb = load_folder(dir_a), load_folder(dir_b)
    print(f"A: { {k: len(v) for k, v in fa.items()} }\nB: { {k: len(v) for k, v in fb.items()} }")

    # CT: pair slices by z; show the first pair in full, then only summarize the rest
    if "CT" in fa and "CT" in fb:
        za = {round(float(d.ImagePositionPatient[2]), 3): d for d in fa["CT"]}
        zb = {round(float(d.ImagePositionPatient[2]), 3): d for d in fb["CT"]}
        common = sorted(set(za) & set(zb))
        print(f"\nCT slices: {len(za)} in A, {len(zb)} in B, {len(common)} at the same z")
        if set(za) ^ set(zb):
            print(f"  z only in A: {sorted(set(za) - set(zb))[:10]}  only in B: {sorted(set(zb) - set(za))[:10]}")
        if common:
            mid = common[len(common) // 2]
            print(f"\n=== CT, middle common slice (z = {mid}) ===")
            compare_files(za[mid], zb[mid], show_expected, "A", "B")
            n_other = sum(compare_quiet(za[z], zb[z]) for z in common if z != mid)
            print(f"\nCT: other {len(common) - 1} slices have {n_other} unexpected tag differences in total")
            hu = lambda d: d.pixel_array * float(d.get("RescaleSlope", 1)) + float(d.get("RescaleIntercept", 0))
            print("CT B - A per slice (HU):  z: mean / min / max")
            for z in common:
                d = hu(zb[z]) - hu(za[z])
                print(f"  {z:9.2f}: {d.mean():8.1f} / {d.min():7.0f} / {d.max():7.0f}")

    a_plan = _counterpart(fa["RTPLAN"], fb["RTPLAN"][0]) if "RTPLAN" in fa and "RTPLAN" in fb else None
    for modality in ("RTSTRUCT", "RTDOSE", "RTPLAN"):
        if modality in fa and modality in fb:
            a = _counterpart(fa[modality], fb[modality][0], a_plan) if modality != "RTSTRUCT" else fa[modality][0]
            n = len(fa[modality])
            print(f"\n=== {modality} ===" + (f"  (A has {n}; compared with "
                                               f"{a.get('RTPlanLabel', '') or a.SOPInstanceUID})" if n > 1 else ""))
            compare_files(a, fb[modality][0], show_expected)
            if modality == "RTSTRUCT" and "CT" in fa:
                compare_structures(a, fb[modality][0], fa["CT"], rows=rows)
            if modality == "RTPLAN":
                compare_plans(a, fb[modality][0])
        elif modality in fa or modality in fb:
            print(f"\n=== {modality}: only in {'A' if modality in fa else 'B'} ===")


def _counterpart(candidates: list, b, a_plan=None):
    """The object in A that B was made from, when A holds several plans or doses: a plan with the
    same beams (names and control points); a dose with the same grid and scaling, else the one
    referring to the chosen plan; otherwise the first."""
    if len(candidates) == 1:
        return candidates[0]
    if b.Modality == "RTPLAN":                        # the reverse plan is relabelled; match its beams
        beams = lambda p: [(str(x.get("BeamName", "")), len(x.get("ControlPointSequence", [])))
                           for x in p.get("BeamSequence", [])]
        same = [a for a in candidates if beams(a) == beams(b)]
        return same[0] if len(same) == 1 else candidates[0]
    key = lambda d: (tuple(float(v) for v in d.ImagePositionPatient), int(d.Rows), int(d.Columns),
                     str(d.get("DoseGridScaling", "")))
    same = [a for a in candidates if key(a) == key(b)]
    if len(same) == 1:
        return same[0]
    if a_plan is not None:
        uid = str(a_plan.SOPInstanceUID)
        refs = [a for a in candidates if any(str(getattr(i, "ReferencedSOPInstanceUID", "")) == uid
                                             for i in a.get("ReferencedRTPlanSequence", []))]
        if len(refs) == 1:
            return refs[0]
    return candidates[0]


def rasterize(rs, roi_name, ct_slices):
    """Rasterize one ROI on the CT slices of folder A (pixel-centre rule, even-odd holes)."""
    from skimage.draw import polygon
    slices = sorted(ct_slices, key=lambda d: float(d.ImagePositionPatient[2]))
    iop = np.array([float(v) for v in slices[0].ImageOrientationPatient])
    row_dir, col_dir = iop[:3], iop[3:]
    dr, dc = (float(v) for v in slices[0].PixelSpacing)
    H, W = int(slices[0].Rows), int(slices[0].Columns)
    ipp = np.array([[float(v) for v in d.ImagePositionPatient] for d in slices])
    mask = np.zeros((len(slices), H, W), dtype=bool)
    number = next(int(r.ROINumber) for r in rs.StructureSetROISequence if r.ROIName == roi_name)
    rc = next(c for c in rs.ROIContourSequence if int(c.ReferencedROINumber) == number)
    for c in getattr(rc, "ContourSequence", []):
        pts = np.asarray(c.ContourData, dtype=float).reshape(-1, 3)
        k = int(np.argmin(np.abs(ipp[:, 2] - pts[0, 2])))
        rel = pts - ipp[k]
        rr, cc = polygon(rel @ col_dir / dr, rel @ row_dir / dc, shape=(H, W))
        layer = np.zeros((H, W), dtype=bool)
        layer[rr, cc] = True
        mask[k] ^= layer
    return mask


def _clip_to_rect(poly: np.ndarray, lo: tuple, hi: tuple) -> np.ndarray:
    """Sutherland-Hodgman clip of a polygon (N, 2) to the rectangle lo..hi."""
    out = poly
    for axis in (0, 1):
        for bound, inside in ((lo[axis], lambda p, b, a=axis: p[a] >= b),
                              (hi[axis], lambda p, b, a=axis: p[a] <= b)):
            if len(out) == 0:
                return out
            src, out = out, []
            prev = src[-1]
            for cur in src:
                if inside(cur, bound) != inside(prev, bound):
                    t = (bound - prev[axis]) / (cur[axis] - prev[axis])
                    out.append(prev + t * (cur - prev))
                if inside(cur, bound):
                    out.append(cur)
                prev = cur
            out = np.array(out) if out else np.empty((0, 2))
    return out


def _area(p: np.ndarray) -> float:
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def polygon_volume(rs, roi_name, ct_slices) -> tuple[float, float]:
    """
    Volume (mm^3) enclosed by the contour polygons themselves: shoelace area of
    every contour, times the CT slice spacing. Same slab convention as a voxel
    mask (each slice stands for one slice spacing), so the difference to the
    mask volume is the in-plane rasterization error only. Nested contours count
    as holes (a contour inside an odd number of others is subtracted), as in
    the even-odd fill; partially overlapping contours are not corrected for.

    Returns (volume inside the CT image, volume outside it): the part of a
    contour beyond the image's pixel area cannot be represented by any mask.
    """
    from matplotlib.path import Path as _MplPath
    slices = sorted(ct_slices, key=lambda d: float(d.ImagePositionPatient[2]))
    iop = np.array([float(v) for v in slices[0].ImageOrientationPatient])
    row_dir, col_dir = iop[:3], iop[3:]
    dr, dc = (float(v) for v in slices[0].PixelSpacing)
    H, W = int(slices[0].Rows), int(slices[0].Columns)
    ipp = np.array([[float(v) for v in d.ImagePositionPatient] for d in slices])
    z = ipp[:, 2]
    dz = float(np.diff(np.unique(z)).min()) if len(z) > 1 else float(getattr(slices[0], "SliceThickness", 1))
    lo, hi = (-0.5 * dc, -0.5 * dr), ((W - 0.5) * dc, (H - 0.5) * dr)    # pixel area of the image, mm
    number = next(int(r.ROINumber) for r in rs.StructureSetROISequence if r.ROIName == roi_name)
    rc = next(c for c in rs.ROIContourSequence if int(c.ReferencedROINumber) == number)

    per_slice: dict[int, list[np.ndarray]] = {}
    for c in getattr(rc, "ContourSequence", []):
        pts = np.asarray(c.ContourData, dtype=float).reshape(-1, 3)
        if len(pts) < 3:
            continue
        k = int(np.argmin(np.abs(z - pts[0, 2])))
        rel = pts - ipp[k]
        per_slice.setdefault(k, []).append(np.c_[rel @ row_dir, rel @ col_dir])   # in-plane mm

    inside_area = total_area = 0.0
    for polys in per_slice.values():
        paths = [_MplPath(p) for p in polys]
        for i, p in enumerate(polys):
            depth = sum(paths[j].contains_point(p[0]) for j in range(len(polys)) if j != i)
            sign = 1 if depth % 2 == 0 else -1
            total_area += sign * _area(p)
            inside_area += sign * _area(_clip_to_rect(p, lo, hi))
    return inside_area * dz, (total_area - inside_area) * dz


def _contours_px(rs, roi_name, ct_slices) -> dict:
    """{slice index: [(rows, cols), ...]} of one ROI, in (fractional) pixel coordinates of A's CT."""
    slices = sorted(ct_slices, key=lambda d: float(d.ImagePositionPatient[2]))
    iop = np.array([float(v) for v in slices[0].ImageOrientationPatient])
    row_dir, col_dir = iop[:3], iop[3:]
    dr, dc = (float(v) for v in slices[0].PixelSpacing)
    ipp = np.array([[float(v) for v in d.ImagePositionPatient] for d in slices])
    number = next(int(r.ROINumber) for r in rs.StructureSetROISequence if r.ROIName == roi_name)
    rc = next(c for c in rs.ROIContourSequence if int(c.ReferencedROINumber) == number)
    out: dict[int, list] = {}
    for c in getattr(rc, "ContourSequence", []):
        pts = np.asarray(c.ContourData, dtype=float).reshape(-1, 3)
        k = int(np.argmin(np.abs(ipp[:, 2] - pts[0, 2])))
        rel = pts - ipp[k]
        out.setdefault(k, []).append((rel @ col_dir / dr, rel @ row_dir / dc))
    return out


def polygon_dice(rs_a, name_a, rs_b, name_b, ct_slices, factor: int = 8) -> float | None:
    """
    Dice between the contour polygons of A and B themselves (not their masks):
    both are filled on a grid `factor` times finer than the CT in-plane (even-odd
    holes), slice by slice. Measures how much shape is lost between the original
    and the reverse contours, i.e. DICOM -> mask -> DICOM; 1.0 only if the
    contours enclose the same area everywhere. Needs RT2Tensor's fast polygon fill.
    """
    try:
        from rt2tensor.dicoms import _polygon_block
    except ImportError:
        return None
    first = min(ct_slices, key=lambda d: float(d.ImagePositionPatient[2]))
    H, W = int(first.Rows), int(first.Columns)
    ca, cb = _contours_px(rs_a, name_a, ct_slices), _contours_px(rs_b, name_b, ct_slices)
    both = overlap = 0
    for k in set(ca) | set(cb):
        polys = [(r, c, "a") for r, c in ca.get(k, [])] + [(r, c, "b") for r, c in cb.get(k, [])]
        r_all = np.concatenate([r for r, _, _ in polys]); c_all = np.concatenate([c for _, c, _ in polys])
        r0, r1 = max(0, int(np.floor(r_all.min())) - 1), min(H - 1, int(np.ceil(r_all.max())) + 1)
        c0, c1 = max(0, int(np.floor(c_all.min())) - 1), min(W - 1, int(np.ceil(c_all.max())) + 1)
        if r1 < r0 or c1 < c0:
            continue
        shape = ((r1 - r0 + 1) * factor, (c1 - c0 + 1) * factor)
        fine = {"a": np.zeros(shape, bool), "b": np.zeros(shape, bool)}
        for r, c, side in polys:      # coarse pixel (r0, c0) covers fine pixels 0..factor-1
            found = _polygon_block((r - r0 + 0.5) * factor - 0.5, (c - c0 + 0.5) * factor - 0.5, shape)
            if found is not None:
                fr, fc, block = found
                fine[side][fr:fr + block.shape[0], fc:fc + block.shape[1]] ^= block
        both += int(fine["a"].sum()) + int(fine["b"].sum())
        overlap += int((fine["a"] & fine["b"]).sum())
    return 2 * overlap / both if both else None


ALIASES_PATH = None      # set with --aliases <file>


def load_aliases(path=None) -> dict:
    """original ROI name (lower case) -> harmonized name, from --aliases or RT2Tensor's aliases.json."""
    import json
    path = path or ALIASES_PATH
    if path:
        data = json.loads(Path(path).read_text())
    else:
        try:
            from rt2tensor.dicoms import DEFAULT_ALIASES as data
        except ImportError:
            return {}
    return {alias.lower(): canonical for canonical, aliases in data.items() for alias in aliases}


def _roi_table(rs) -> dict:
    """ROI name -> dict(number, color, type, label, codes) for one RTSTRUCT."""
    rois = {int(r.ROINumber): {"name": str(r.ROIName)} for r in rs.StructureSetROISequence}
    for rc in getattr(rs, "ROIContourSequence", []):
        if int(rc.ReferencedROINumber) in rois:
            rois[int(rc.ReferencedROINumber)]["color"] = [int(v) for v in rc.get("ROIDisplayColor", [])]
    for obs in getattr(rs, "RTROIObservationsSequence", []):
        if int(obs.ReferencedROINumber) in rois:
            rois[int(obs.ReferencedROINumber)].update(
                type=str(obs.get("RTROIInterpretedType", "")),
                label=str(obs.get("ROIObservationLabel", "")),
                codes=[(str(c.get("CodeValue", "")), str(c.get("CodingSchemeDesignator", "")))
                       for c in obs.get("RTROIIdentificationCodeSequence", [])])
    return {v["name"]: v for v in rois.values()}


def compare_structures(rs_a, rs_b, ct_slices, aliases=None, rows: list | None = None) -> int:
    """Pair ROIs by name (exact, case-insensitive, or via aliases.json), compare their
    metadata, and compare contours as volumes on the CT grid of A (B is re-traced)."""
    aliases = load_aliases() if aliases is None else aliases
    table_a, table_b = _roi_table(rs_a), _roi_table(rs_b)

    def match(name_b):
        for name_a in table_a:                                   # exact, then case-insensitive
            if name_a == name_b:
                return name_a
        for name_a in table_a:
            if name_a.lower() == name_b.lower():
                return name_a
        for name_a in table_a:                                   # original name harmonized to name_b
            if aliases.get(name_a.lower(), "").lower() == name_b.lower():
                return name_a
        return None

    pairs = {name_b: match(name_b) for name_b in table_b}
    matched_a = {a for a in pairs.values() if a}
    print(f"\nStructures: {len(table_a)} in A, {len(table_b)} in B, {len(matched_a)} paired by name")
    not_written = sorted(set(table_a) - matched_a)
    if not_written:
        print(f"  in A but not written to B (not requested or not resolved): {not_written}")
    new_in_b = sorted(b for b, a in pairs.items() if a is None)
    if new_in_b:
        print(f"  in B without an original (derived structures, e.g. NormalTissue/PTV_Total): {new_in_b}")

    unexpected = 0
    first = sorted(ct_slices, key=lambda d: float(d.ImagePositionPatient[2]))
    zs_all = np.unique([float(d.ImagePositionPatient[2]) for d in first])
    voxel_mm3 = (float(first[0].PixelSpacing[0]) * float(first[0].PixelSpacing[1])
                 * (float(np.diff(zs_all).min()) if len(zs_all) > 1 else 1.0))
    print("\n  Volumes in cc. 'polygon' = enclosed by the contours within the CT image (shoelace x slice spacing);"
          "\n  'mask' = voxels of A's contours on A's CT grid (what RT2Tensor stores);"
          "\n  mask-A = rasterization error of the forward conversion, B-A = what a TPS sees after the reverse."
          "\n  Dice poly  = overlap of the polygons A and B (8x finer grid): shape kept from DICOM -> mask -> DICOM."
          "\n  Dice voxel = overlap of A and B rasterized on A's CT: must be 1.0000 (the reverse step loses"
          "\n               nothing); '!' marks a structure whose voxels are not exactly the same.")
    print(f"\n  {'B name':<22} {'<- A name':<22} {'polygon A':>10} {'mask':>10} {'polygon B':>10}"
          f" {'mask-A':>8} {'B-A':>8} {'Dice poly':>9} {'Dice voxel':>11}  metadata")
    totals, outside = [], []
    for name_b, name_a in pairs.items():
        if name_a is None:
            continue
        a, b = rasterize(rs_a, name_a, ct_slices), rasterize(rs_b, name_b, ct_slices)
        dice = 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)           # voxel level: reverse step only
        p_dice = polygon_dice(rs_a, name_a, rs_b, name_b, ct_slices)
        ra, rb = table_a[name_a], table_b[name_b]
        issues = [f"{k} {ra.get(k)!r} -> {rb.get(k)!r}" for k in ("type", "color", "codes")
                  if ra.get(k) != rb.get(k)]
        unexpected += len(issues)
        v_a, outside_a = polygon_volume(rs_a, name_a, ct_slices)
        v_b, _ = polygon_volume(rs_b, name_b, ct_slices)
        if outside_a > 0.0005 * max(v_a, 1):
            outside.append(f"{name_a} ({outside_a / 1e3:.2f} cc)")
        v_mask = a.sum() * voxel_mm3
        pct = (lambda v: f"{100 * (v - v_a) / v_a:+7.2f}%") if v_a > 0 else (lambda v: f"{'':>8}")
        totals.append((v_a, v_mask, v_b, p_dice))
        if rows is not None:
            rows.append({
                "structure": name_b, "roi_A": name_a,
                "polygon_A_cc": round(v_a / 1e3, 4), "mask_cc": round(v_mask / 1e3, 4),
                "polygon_B_cc": round(v_b / 1e3, 4),
                "mask_vs_A_pct": round(100 * (v_mask - v_a) / v_a, 3) if v_a > 0 else None,
                "B_vs_A_pct": round(100 * (v_b - v_a) / v_a, 3) if v_a > 0 else None,
                "dice_polygon": None if p_dice is None else round(p_dice, 4),
                "dice_voxel": round(float(dice), 6), "voxels_identical": bool(np.array_equal(a, b)),
                "outside_image_cc": round(outside_a / 1e3, 4), "metadata_ok": not issues,
            })
        print(f"  {name_b:<22} <- {name_a:<19} {v_a / 1e3:10.2f} {v_mask / 1e3:10.2f} {v_b / 1e3:10.2f}"
              f" {pct(v_mask)} {pct(v_b)} {'n/a' if p_dice is None else f'{p_dice:.3f}':>9}"
              f" {dice:10.4f}{' ' if np.array_equal(a, b) else '!'}  {'ok' if not issues else '; '.join(issues)}")
        if dice < 0.98:
            per_a, per_b = a.sum(axis=(1, 2)), b.sum(axis=(1, 2))
            zs = sorted(float(d.ImagePositionPatient[2]) for d in ct_slices)
            only_a = np.flatnonzero((per_a > 0) & (per_b == 0))
            only_b = np.flatnonzero((per_b > 0) & (per_a == 0))
            print(f"{'':6}slices with contour: A {int((per_a > 0).sum())}, B {int((per_b > 0).sum())}"
                  + (f"; only in A at z {[round(zs[k], 2) for k in only_a[:8]]}" if len(only_a) else "")
                  + (f"; only in B at z {[round(zs[k], 2) for k in only_b[:8]]}" if len(only_b) else ""))
            worst = np.argsort(-np.abs(per_a.astype(int) - per_b.astype(int)))[:5]
            print(f"{'':6}largest per-slice differences (z: voxels A / B): "
                  + ", ".join(f"{zs[k]:.2f}: {int(per_a[k])}/{int(per_b[k])}" for k in worst))
    if outside:
        print("\n  contour parts outside the CT image (left out of 'polygon A'; no mask can hold them): "
              + ", ".join(outside))
    if totals:
        d_mask = [100 * (m - a) / a for a, m, _, _ in totals if a > 0]
        d_b = [100 * (b - a) / a for a, _, b, _ in totals if a > 0]
        dices = [d for *_, d in totals if d is not None]
        print(f"\n  volume change vs. polygon A over {len(d_mask)} structures (median, range):"
              f"\n    mask - A: {np.median(d_mask):+.2f}% ({min(d_mask):+.2f} to {max(d_mask):+.2f})"
              f"\n    B - A:    {np.median(d_b):+.2f}% ({min(d_b):+.2f} to {max(d_b):+.2f})"
              + (f"\n    polygon Dice A-B: {np.median(dices):.3f} ({min(dices):.3f} to {max(dices):.3f})" if dices else ""))
    print(f"  {unexpected} per-ROI metadata differences (type, colour, identification code)")
    return unexpected


def compare_plans(rp_a, rp_b) -> None:
    """Summarize the MLC/jaw changes per beam (only these and the fractions may differ)."""
    def positions(beam, device):
        out = []
        for cp in beam.ControlPointSequence:
            for item in getattr(cp, "BeamLimitingDevicePositionSequence", []):
                if item.RTBeamLimitingDeviceType == device:
                    out.append(np.asarray(item.LeafJawPositions, dtype=float))
        return out
    fa = rp_a.FractionGroupSequence[0].NumberOfFractionsPlanned
    fb = rp_b.FractionGroupSequence[0].NumberOfFractionsPlanned
    print(f"\nPlan: fractions {fa} -> {fb}, beams {len(rp_a.BeamSequence)} -> {len(rp_b.BeamSequence)}")
    for i, (ba, bb) in enumerate(zip(rp_a.BeamSequence, rp_b.BeamSequence)):
        for device in ("MLCX", "ASYMX", "ASYMY"):
            pa, pb = positions(ba, device), positions(bb, device)
            if pa and len(pa) == len(pb):
                d = np.concatenate([y - x for x, y in zip(pa, pb)])
                print(f"  beam {i + 1} {device:<5} change B - A: mean {d.mean():+.2f} mm, "
                      f"min {d.min():+.2f}, max {d.max():+.2f}")


def compare_quiet(a, b) -> int:
    return sum(1 for d in diff_datasets(a, b) if category(d[1], d[2], d[3], d[4]) == "unexpected")


CSV_FIELDS = ["patient", "structure", "roi_A", "polygon_A_cc", "mask_cc", "polygon_B_cc",
              "mask_vs_A_pct", "B_vs_A_pct", "dice_polygon", "dice_voxel", "voxels_identical",
              "outside_image_cc", "metadata_ok"]


def write_csv(rows: list, path: Path) -> None:
    import csv
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nPer-structure results written to {path}")


def compare_patient(root_a: Path, root_b: Path, patient: str, show_expected=False,
                    aliases_path=None) -> dict:
    """
    Compare one patient of two datasets; the full report goes to <root_b>/00_compare/<patient>.txt.
    Runs in a worker process when --workers > 1, so it returns its results instead of printing them.
    """
    import contextlib
    import traceback
    global ALIASES_PATH
    ALIASES_PATH = aliases_path                               # workers do not inherit --aliases
    rows: list = []
    report = root_b / "00_compare" / f"{patient}.txt"         # kept out of the DICOM folders
    report.parent.mkdir(exist_ok=True)
    t0, error = time.perf_counter(), None
    with open(report, "w") as f, contextlib.redirect_stdout(f):
        try:
            compare_folders(root_a / patient, root_b / patient, show_expected, rows=rows)
        except Exception as e:                                # report it, keep the other patients going
            error = f"{type(e).__name__}: {e}"
            print(f"\nComparison failed: {error}\n{traceback.format_exc()}")
    for r in rows:
        r["patient"] = patient
    return {"patient": patient, "rows": rows, "error": error, "report": report,
            "seconds": time.perf_counter() - t0}


def compare_datasets(root_a: Path, root_b: Path, show_expected=False, csv_path: Path | None = None,
                     workers: int = 1) -> None:
    """Compare every patient folder present in both datasets; see the module docstring."""
    patients = sorted(p.name for p in root_b.iterdir() if p.is_dir() and (root_a / p.name).is_dir())
    if not patients:
        raise SystemExit(f"No patient folders found in both {root_a} and {root_b}. "
                         f"To compare two patient folders, add --patient.")
    print(f"Comparing {len(patients)} patients ({root_a} vs {root_b})"
          + (f" with {workers} workers" if workers > 1 else ""))

    def done(i, r):
        flagged = [x["structure"] for x in r["rows"] if not x["voxels_identical"] or not x["metadata_ok"]]
        status = (f"FAILED ({r['error']})" if r["error"] else
                  f"{len(r['rows'])} structures" + (f", CHECK {flagged}" if flagged else ", all voxel-identical"))
        print(f"  [{i}/{len(patients)}] {r['patient']}: {status}  ({r['seconds']:.0f} s)  -> {r['report']}",
              flush=True)

    t_start, results = time.perf_counter(), []
    if workers <= 1:
        for i, patient in enumerate(patients, 1):
            results.append(compare_patient(root_a, root_b, patient, show_expected, ALIASES_PATH))
            done(i, results[-1])
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(compare_patient, root_a, root_b, p, show_expected, ALIASES_PATH)
                       for p in patients]
            for i, fut in enumerate(as_completed(futures), 1):
                results.append(fut.result())
                done(i, results[-1])
    results.sort(key=lambda r: r["patient"])
    rows = [x for r in results for x in r["rows"]]
    failed = [(r["patient"], r["error"]) for r in results if r["error"]]
    print(f"\n{len(patients) - len(failed)}/{len(patients)} patients compared in "
          f"{time.perf_counter() - t_start:.0f} s")
    for patient, error in failed:
        print(f"  FAILED {patient}: {error}")

    if csv_path is None:
        csv_path = root_b / "00_compare_structures.csv"
    elif not csv_path.is_absolute() and csv_path.parent == Path("."):
        csv_path = root_b / csv_path                      # a bare file name goes into dataset B too
    write_csv(rows, csv_path)
    from rt2tensor.compare_summary import summarize as summarize_comparison
    summarize_comparison(csv_path, root_b / "00_compare")


def main(argv=None):
    global ALIASES_PATH
    ap = argparse.ArgumentParser(prog="rt2tensor-compare", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path, help="dataset, patient folder or DICOM file A (e.g. the original)")
    ap.add_argument("b", type=Path, help="dataset, patient folder or DICOM file B (e.g. the RT2Tensor reverse output)")
    ap.add_argument("--patient", action="store_true", help="A and B are two patient folders")
    ap.add_argument("--all", action="store_true",
                    help="also list the differences that are expected for a reverse conversion")
    ap.add_argument("--aliases", help="pair renamed structures with this alias file (default: RT2Tensor's aliases.json)")
    ap.add_argument("--csv", type=Path, help="per-structure volumes and Dice values to this CSV file")
    ap.add_argument("--workers", type=int, default=1, help="datasets: patients compared in parallel (default: 1)")
    ap.add_argument("--batch", action="store_true", help=argparse.SUPPRESS)   # accepted for older commands
    args = ap.parse_args(argv)

    if args.aliases:
        ALIASES_PATH = args.aliases
    A, B = args.a, args.b
    for p in (A, B):
        if not p.exists():
            ap.error(f"not found: {p}")
    if A.is_dir() != B.is_dir():
        ap.error("give two folders or two files, not one of each")
    if A.is_dir() and not args.patient:
        compare_datasets(A, B, args.all, args.csv, args.workers)
    elif A.is_dir():
        rows = [] if args.csv else None
        compare_folders(A, B, args.all, rows=rows)
        if args.csv:
            for r in rows:
                r["patient"] = A.name
            write_csv(rows, args.csv)
    else:
        compare_files(pydicom.dcmread(A), pydicom.dcmread(B), args.all)


if __name__ == "__main__":
    main()
