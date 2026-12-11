#%%
"""
Dataset integrity checks, run by rt2tensor-precheck before conversion.

Errors are problems that make the conversion crash or make its output wrong
without an error (e.g. contours or dose in another frame of reference, a CT
with a missing slice). Warnings are worth a look but may be fine (e.g. two
RTSTRUCTs in one folder: the conversion uses the first).
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rt2tensor.dicoms import (_axial_orientation, _stored_decimals, plan_technique, regular_grid, select_plan,
                          treatment_beams)
# Required DICOM tags per modality for downstream conversions
REQUIRED_TAGS = {
    "CT": [
        "Rows", "Columns", "PixelSpacing",
        "ImagePositionPatient", "ImageOrientationPatient",
        "RescaleIntercept", "RescaleSlope",
    ],
    "RS": [
        "StructureSetROISequence", "ROIContourSequence",
    ],
    "RD": [
        "DoseGridScaling", "GridFrameOffsetVector",
        "ImagePositionPatient", "PixelSpacing",
    ],
    "RP": [
        "BeamSequence", "FractionGroupSequence",
    ],
}

# Value validity checks per tag — applied after presence is confirmed
VALUE_CHECKS = {
    "PixelSpacing":            lambda v: len(v) == 2 and all(float(x) > 0 for x in v),
    "SliceThickness":          lambda v: float(v) > 0,
    "ImagePositionPatient":    lambda v: len(v) == 3,
    "ImageOrientationPatient": lambda v: len(v) == 6,
    "DoseGridScaling":         lambda v: float(v) > 0,
    "GridFrameOffsetVector":   lambda v: len(v) > 0,
    "BeamSequence":            lambda v: len(v) > 0,
    "FractionGroupSequence":   lambda v: len(v) > 0,
    "StructureSetROISequence": lambda v: len(v) > 0,
    "ROIContourSequence":      lambda v: len(v) > 0,
}

WARN_ONLY_TAGS: set[str] = set()   # tags whose invalid values are warnings, not errors

_CONTOUR_DATA = 0x30060050   # (3006,0050) ContourData

POSITION_TOL_MM = 0.01   # slice positions / grid offsets that differ less than this are equal
CONTOUR_TOL_MM  = 0.1    # contours further than this from every CT slice are reported


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

@dataclass
class IntegrityReport:
    errors:   list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info:     list[str] = field(default_factory=list)

    def passed(self) -> bool:
        return len(self.errors) == 0

    def extend(self, other: "IntegrityReport") -> None:
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)
        self.info.extend(other.info)

    def summary(self, verbose: bool = True) -> None:
        """Print every message (verbose) or only the counts."""
        if verbose:
            for e in self.errors:   print(f"ERROR:   {e}")
            for w in self.warnings: print(f"WARNING: {w}")
            for i in self.info:     print(f"INFO:    {i}")
        else:
            print(f"{len(self.errors)} error(s), {len(self.warnings)} warning(s).")
        if self.passed():
            print("All integrity checks passed.")


def _name(ds) -> str:
    return Path(getattr(ds, "filename", "") or "?").name


# ---------------------------------------------------------------------------
# Header completeness — required tags present and valid in every file
# ---------------------------------------------------------------------------

def check_dicom_headers(ct_files: list, rs_files: list, rd_files: list, rp_files: list) -> IntegrityReport:
    """
    Verify that loaded DICOM files contain the tags required for conversion.
    All instances of each modality are checked (not just the first CT slice) —
    ImagePositionPatient in particular varies per slice and needs per-slice
    validation. Failures are aggregated per tag, reported as an N/total count,
    so a systemic issue doesn't produce one line per file.
    """
    report = IntegrityReport()
    modality_files = {"CT": ct_files, "RS": rs_files, "RD": rd_files, "RP": rp_files}

    for modality, files in modality_files.items():
        n_files = len(files)
        for tag in REQUIRED_TAGS[modality]:
            missing, invalid, unvalidatable = [], [], []
            for i, ds in enumerate(files):
                if not hasattr(ds, tag):
                    missing.append(i)
                    continue
                if tag in VALUE_CHECKS:
                    try:
                        val = getattr(ds, tag)
                        if not VALUE_CHECKS[tag](val):
                            invalid.append((i, val))
                    except Exception:
                        unvalidatable.append(i)

            if missing:
                report.errors.append(f"{modality} missing tag '{tag}' in {len(missing)}/{n_files} file(s)")
            if invalid:
                values = sorted({str(v) for _, v in invalid})
                msg = (f"{modality} tag '{tag}' has invalid value in "
                       f"{len(invalid)}/{n_files} file(s): {values}")
                (report.warnings if tag in WARN_ONLY_TAGS else report.errors).append(msg)
            if unvalidatable:
                report.errors.append(f"{modality} tag '{tag}' could not be validated in "
                                     f"{len(unvalidatable)}/{n_files} file(s)")
    return report


# ---------------------------------------------------------------------------
# CT series
# ---------------------------------------------------------------------------

def _hashable(v):
    return tuple(float(x) for x in v) if hasattr(v, "__iter__") else float(v)


def check_single_patient(*file_lists: list) -> IntegrityReport:
    """All files must belong to one patient; otherwise the folder probably holds several patients."""
    report = IntegrityReport()
    patients = {str(getattr(ds, "PatientID", "?")) for files in file_lists for ds in files}
    if len(patients) > 1:
        report.errors.append(
            f"files belong to {len(patients)} different patients ({sorted(patients)[:5]}"
            f"{' ...' if len(patients) > 5 else ''}); is this a folder of patient folders? "
            f"Pass the folder that contains them."
        )
    return report


def check_series_consistency(ct_files: list) -> IntegrityReport:
    """
    Verify all CT instances belong to one internally consistent series.
    A CT folder spanning more than one SeriesInstanceUID (e.g. a stray
    secondary/repeat acquisition) can carry per-slice RescaleSlope/Intercept
    disagreement that build_ct() rejects at conversion time — this surfaces
    the same issue during dataset verification instead.
    """
    report = IntegrityReport()
    if not ct_files:
        return report

    series_uids = {getattr(ds, "SeriesInstanceUID", None) for ds in ct_files}
    if len(series_uids) > 1:
        report.errors.append(f"CT files span {len(series_uids)} distinct series "
                             f"({sorted(str(u) for u in series_uids)})")

    for tag in ("Rows", "Columns", "RescaleSlope", "RescaleIntercept",
                "PixelSpacing", "ImageOrientationPatient"):
        values = {_hashable(getattr(ds, tag)) for ds in ct_files if hasattr(ds, tag)}
        if len(values) > 1:
            report.errors.append(f"CT tag '{tag}' inconsistent across slices: {sorted(values)}")
    return report


def check_ct_geometry(ct_files: list) -> IntegrityReport:
    """
    The geometry build_ct() assumes: an axial series in one of the four standard
    patient positions (anything else raises), slices that all start at the same
    x/y (a tilted gantry or shifted slices would be stacked as if straight), and
    slice positions on a regular grid up to the rounding of the stored positions
    (see dicoms.regular_grid).
    """
    report = IntegrityReport()
    slices = [ds for ds in ct_files
              if hasattr(ds, "ImagePositionPatient") and hasattr(ds, "ImageOrientationPatient")]
    if not slices:
        return report

    try:
        _axial_orientation(slices[0], "CT")
    except ValueError as e:
        report.errors.append(str(e))
        return report

    ipp = np.array([[float(v) for v in ds.ImagePositionPatient] for ds in slices])
    xy_spread = np.ptp(ipp[:, :2], axis=0)
    if np.any(xy_spread > POSITION_TOL_MM):
        report.errors.append(
            f"CT slices do not share one x/y origin (spread x {xy_spread[0]:.2f} mm, "
            f"y {xy_spread[1]:.2f} mm): gantry tilt or shifted slices"
        )

    z = np.sort(ipp[:, 2])
    z_unique = z[np.concatenate([[True], np.diff(z) > POSITION_TOL_MM])]
    n_duplicates = len(z) - len(z_unique)
    if n_duplicates:
        report.warnings.append(f"{n_duplicates} CT slice(s) share a position with another slice; "
                               f"only one per position is kept")

    decimals = [_stored_decimals(ds.ImagePositionPatient[2]) for ds in slices]
    decimals = None if None in decimals else max(decimals)
    grid = regular_grid(z_unique, decimals)
    if not grid["regular"]:
        report.errors.append(
            f"CT slice positions are not on a regular grid: a slice lies {grid['max_deviation_mm']:.3f} mm from "
            f"the best regular grid (dz {grid['dz']:.4f} mm), more than the rounding of the stored positions "
            f"({grid['allowed_mm']:.4g} mm): missing slices, mixed spacing, or positions that vary")
    elif grid["max_deviation_mm"] > 1e-4:
        report.info.append(
            f"CT slice positions rounded in the header: up to {grid['max_deviation_mm']:.3f} mm from a regular "
            f"grid (dz {grid['dz']:.4f} mm), within the rounding of the stored values")
    return report


def check_ct_rescale_validity(ct_files: list) -> IntegrityReport:
    """
    RescaleIntercept validity depends on PixelRepresentation: unsigned pixel
    storage (0) needs a negative intercept to reach air-density HU; signed
    storage (1) can represent negative raw values directly, so intercept=0
    is a normal, valid convention there.
    """
    report = IntegrityReport()
    bad = []
    for i, ds in enumerate(ct_files):
        if not (hasattr(ds, "RescaleIntercept") and hasattr(ds, "PixelRepresentation")):
            continue
        intercept = float(ds.RescaleIntercept)
        signed = int(ds.PixelRepresentation) == 1
        if not signed and intercept >= 0:
            bad.append((i, intercept))

    if bad:
        values = sorted({str(v) for _, v in bad})
        report.errors.append(f"CT tag 'RescaleIntercept' non-negative on unsigned-storage "
                             f"file(s) ({len(bad)}/{len(ct_files)}): {values}")
    return report


def check_ct_slope_validity(ct_files: list) -> IntegrityReport:
    """
    RescaleSlope <= 0 is physically degenerate — a hard error. A slope merely
    not exactly 1 (e.g. 1.001, seen in some cohorts) is a legitimate
    calibration variant — a warning.
    """
    report = IntegrityReport()
    degenerate, atypical = [], []
    for i, ds in enumerate(ct_files):
        if not hasattr(ds, "RescaleSlope"):
            continue
        slope = float(ds.RescaleSlope)
        if slope <= 0:
            degenerate.append((i, slope))
        elif abs(slope - 1) >= 0.01:
            atypical.append((i, slope))

    if degenerate:
        values = sorted({str(v) for _, v in degenerate})
        report.errors.append(f"CT tag 'RescaleSlope' non-positive "
                             f"({len(degenerate)}/{len(ct_files)}): {values}")
    if atypical:
        values = sorted({str(v) for _, v in atypical})
        report.warnings.append(f"CT tag 'RescaleSlope' deviates from 1 "
                               f"({len(atypical)}/{len(ct_files)}): {values}")
    return report


# ---------------------------------------------------------------------------
# Relations between objects
# ---------------------------------------------------------------------------

def check_object_counts(rs_files: list, rd_files: list, rp_files: list) -> IntegrityReport:
    """
    The conversion uses the first RS, RD and RP it finds. More than one per
    patient is reported; per-beam dose files are an error, because converting
    the first one gives the dose of a single beam.
    """
    report = IntegrityReport()
    if len(rs_files) > 1:
        report.warnings.append(f"{len(rs_files)} RS files; the conversion uses only {_name(rs_files[0])}")
    if len(rp_files) > 1:
        report.warnings.append(f"{len(rp_files)} RP files; without a plan rule (--plan) the conversion "
                               f"uses only {_name(rp_files[0])}")
    if len(rd_files) > 1:
        types = [str(getattr(ds, "DoseSummationType", "?")) for ds in rd_files]
        if all(t == "BEAM" for t in types):
            report.errors.append(f"{len(rd_files)} per-beam RD files (DoseSummationType BEAM); "
                                 f"the conversion would use one beam's dose ({_name(rd_files[0])})")
        else:
            report.warnings.append(f"{len(rd_files)} RD files (DoseSummationType {types}); "
                                   f"the conversion uses only {_name(rd_files[0])}")
    return report


def _rs_frames_of_reference(rs) -> set[str]:
    return {str(item.FrameOfReferenceUID)
            for item in getattr(rs, "ReferencedFrameOfReferenceSequence", [])
            if hasattr(item, "FrameOfReferenceUID")}


def _rs_referenced_series(rs) -> set[str]:
    return {str(series.SeriesInstanceUID)
            for frame in getattr(rs, "ReferencedFrameOfReferenceSequence", [])
            for study in getattr(frame, "RTReferencedStudySequence", [])
            for series in getattr(study, "RTReferencedSeriesSequence", [])
            if hasattr(series, "SeriesInstanceUID")}


def check_references(ct_files: list, rs_files: list, rd_files: list, rp_files: list) -> IntegrityReport:
    """
    RS and RD must share the CT's FrameOfReferenceUID: their coordinates are
    used as they are, so a different frame puts contours or dose in the wrong
    place without any error. Weaker links (RS drawn on another CT series, plan
    or dose belonging to another plan) are warnings.
    """
    report = IntegrityReport()
    if not ct_files:
        return report

    ct_frames = {str(getattr(ds, "FrameOfReferenceUID", None)) for ds in ct_files}
    if len(ct_frames) > 1:
        report.errors.append(f"CT slices have {len(ct_frames)} different FrameOfReferenceUIDs")
        return report
    ct_frame = next(iter(ct_frames))
    ct_series = str(getattr(ct_files[0], "SeriesInstanceUID", None))

    if rs_files:
        rs = rs_files[0]
        rs_frames = _rs_frames_of_reference(rs)
        if not rs_frames:
            report.warnings.append("RS has no ReferencedFrameOfReferenceSequence; "
                                   "its frame of reference cannot be checked")
        elif ct_frame not in rs_frames:
            report.errors.append(f"RS frame of reference {sorted(rs_frames)} differs from the CT's "
                                 f"({ct_frame}): contours would be placed wrongly")
        rs_series = _rs_referenced_series(rs)
        if rs_series and ct_series not in rs_series:
            report.warnings.append("RS was drawn on another CT series than the one in this folder "
                                   "(same frame of reference, so positions still agree)")

    if rd_files:
        rd = rd_files[0]
        rd_frame = str(getattr(rd, "FrameOfReferenceUID", None))
        if rd_frame != ct_frame:
            report.errors.append(f"RD frame of reference ({rd_frame}) differs from the CT's "
                                 f"({ct_frame}): dose would be placed wrongly")
        plan_refs = {str(item.ReferencedSOPInstanceUID)
                     for item in getattr(rd, "ReferencedRTPlanSequence", [])
                     if hasattr(item, "ReferencedSOPInstanceUID")}
        if rp_files and plan_refs and str(rp_files[0].SOPInstanceUID) not in plan_refs:
            report.warnings.append("RD references another plan than the RP in this folder")

    if rp_files:
        rp_frame = str(getattr(rp_files[0], "FrameOfReferenceUID", None))
        if rp_frame != ct_frame:
            report.warnings.append(f"RP frame of reference ({rp_frame}) differs from the CT's "
                                   f"({ct_frame}): the plan may belong to another CT")
    return report


# ---------------------------------------------------------------------------
# Content of RS, RD and RP
# ---------------------------------------------------------------------------

def _contour_z(contour) -> float | None:
    """
    z of a contour with 3 or more points, or None for point/line contours.
    Reads the raw ContourData bytes instead of contour.ContourData: converting
    every coordinate to a pydicom DS value takes seconds to minutes for a
    clinical RTSTRUCT, and only the third number is needed here.
    """
    elem = contour.get_item(_CONTOUR_DATA)
    if elem is None:
        return None
    if isinstance(elem.value, (bytes, bytearray)):          # not converted yet
        raw = elem.value
        if raw.count(b"\\") < 8:                          # fewer than 9 numbers
            return None
        return float(raw.split(b"\\", 3)[2])
    values = elem.value                                     # already converted elsewhere
    return float(values[2]) if len(values) >= 9 else None


def check_contours(ct_files: list, rs_files: list) -> IntegrityReport:
    """
    Every contour is assigned to the nearest CT slice. Contours outside the CT
    (beyond half a slice from the first/last slice) would be put on the edge
    slice: an error. Contours between slices (drawn on another grid) are moved
    to the nearest slice: a warning. Point and line ROIs are skipped, as in
    the conversion.
    """
    report = IntegrityReport()
    slices = [ds for ds in ct_files if hasattr(ds, "ImagePositionPatient")]
    if not slices or not rs_files:
        return report

    z = np.unique([float(ds.ImagePositionPatient[2]) for ds in slices])
    half = (np.diff(z).min() / 2) if len(z) > 1 else 0.5
    rs = rs_files[0]
    names = {roi.ROINumber: str(roi.ROIName) for roi in getattr(rs, "StructureSetROISequence", [])}

    outside, between = [], []
    for item in getattr(rs, "ROIContourSequence", []):
        contour_z = [z_c for z_c in map(_contour_z, getattr(item, "ContourSequence", []))
                     if z_c is not None]
        if not contour_z:
            continue
        contour_z = np.array(contour_z)
        offset = np.min(np.abs(contour_z[:, None] - z[None, :]), axis=1)
        name = names.get(getattr(item, "ReferencedROINumber", None), "?")
        is_out = (contour_z < z[0] - half) | (contour_z > z[-1] + half)
        is_between = (offset > CONTOUR_TOL_MM) & ~is_out
        if is_out.any():
            outside.append(f"{name} ({is_out.sum()}/{len(contour_z)})")
        if is_between.any():
            between.append(f"{name} ({is_between.sum()}/{len(contour_z)}, "
                           f"up to {offset[is_between].max():.2f} mm)")

    if outside:
        report.errors.append("contours outside the CT's z-range (would be put on the first/last "
                             "slice): " + ", ".join(outside))
    if between:
        report.warnings.append("contours between CT slices (moved to the nearest slice): "
                               + ", ".join(between))
    return report


def check_dose(rd_files: list) -> IntegrityReport:
    """
    build_rd() reads the first RD as absolute plan dose on an axial grid with
    evenly spaced planes.
    """
    report = IntegrityReport()
    if not rd_files:
        return report
    rd = rd_files[0]

    units = str(getattr(rd, "DoseUnits", "?")).upper()
    if units != "GY":
        report.errors.append(f"RD DoseUnits is '{units}', not GY")

    summation = str(getattr(rd, "DoseSummationType", "?"))
    if summation == "BEAM" and len(rd_files) == 1:
        report.errors.append("RD holds the dose of a single beam (DoseSummationType BEAM)")
    elif summation not in ("PLAN", "MULTI_PLAN", "BEAM"):
        report.warnings.append(f"RD DoseSummationType is {summation}"
                               + (" (dose per fraction)" if summation == "FRACTION" else ""))

    if hasattr(rd, "ImageOrientationPatient"):
        try:
            _axial_orientation(rd, "RD")
        except ValueError as e:
            report.errors.append(str(e))

    offsets = np.array([float(v) for v in getattr(rd, "GridFrameOffsetVector", [])])
    if len(offsets) > 2:
        steps = np.abs(np.diff(offsets))
        if np.ptp(steps) > max(POSITION_TOL_MM, 0.01 * steps.min()):
            report.errors.append(f"RD dose planes are not evenly spaced "
                                 f"(steps {sorted({round(float(s), 3) for s in steps})} mm)")
    return report


def _device_types(cp) -> set[str]:
    return {str(getattr(d, "RTBeamLimitingDeviceType", ""))
            for d in getattr(cp, "BeamLimitingDevicePositionSequence", [])}


def check_plan(rp_files: list) -> IntegrityReport:
    """
    build_rp() reads every beam's first control point and needs the jaws as
    ASYMX/ASYMY and an MLCX with leaf boundaries, the same leaf count in every
    beam, and the number of fractions. For the gantry angles and MU it needs a
    GantryAngle at the first control point, a CumulativeMetersetWeight at every
    control point and the beam's BeamMeterset in the fraction group. Setup beams
    (no MLC) are the usual reason a clinical plan fails here.
    """
    report = IntegrityReport()
    if not rp_files:
        return report
    rp = rp_files[0]

    try:
        int(rp.FractionGroupSequence[0].NumberOfFractionsPlanned)
    except (AttributeError, IndexError, TypeError, ValueError):
        report.errors.append("RP has no NumberOfFractionsPlanned in its first fraction group")

    try:
        meterset = {int(r.ReferencedBeamNumber) for r in rp.FractionGroupSequence[0].ReferencedBeamSequence
                    if getattr(r, "BeamMeterset", None) is not None}
    except (AttributeError, IndexError, TypeError, ValueError):
        meterset = set()

    incomplete, leaf_counts = [], set()
    beams = treatment_beams(rp)                       # setup/imaging beams are not converted
    n_setup = len(getattr(rp, "BeamSequence", [])) - len(beams)
    if not beams:
        report.errors.append("RP has no treatment beams (only setup or imaging beams)")
    elif n_setup:
        report.info.append(f"RP: {n_setup} setup/imaging beam(s) not converted")

    incomplete, leaf_counts = [], set()
    for beam in beams:
        label = (f"{getattr(beam, 'BeamName', '') or getattr(beam, 'BeamNumber', '?')}"
                 f" ({getattr(beam, 'TreatmentDeliveryType', '?')})")
        cps = getattr(beam, "ControlPointSequence", [])
        present = _device_types(cps[0]) if len(cps) else set()
        missing = {"ASYMX", "ASYMY", "MLCX"} - present
        has_boundaries = any(getattr(d, "RTBeamLimitingDeviceType", "") == "MLCX"
                             and hasattr(d, "LeafPositionBoundaries")
                             for d in getattr(beam, "BeamLimitingDeviceSequence", []))
        no_gantry = not len(cps) or "GantryAngle" not in cps[0]
        no_weights = any(getattr(cp, "CumulativeMetersetWeight", None) is None for cp in cps)
        no_mu = int(getattr(beam, "BeamNumber", -1)) not in meterset
        if missing or not has_boundaries or no_gantry or no_weights or no_mu:
            what = (sorted(missing) + ([] if has_boundaries else ["MLCX leaf boundaries"])
                    + (["GantryAngle"] if no_gantry else []) + (["CumulativeMetersetWeight"] if no_weights else [])
                    + (["BeamMeterset"] if no_mu else []))
            incomplete.append(f"{label}: no {', '.join(what)}")
            continue
        for d in cps[0].BeamLimitingDevicePositionSequence:
            if d.RTBeamLimitingDeviceType == "MLCX":
                leaf_counts.add(len(d.LeafJawPositions))

    if incomplete:
        report.errors.append("RP beam(s) the plan conversion cannot read: " + "; ".join(incomplete))
    if len(leaf_counts) > 1:
        report.errors.append(f"RP beams have different numbers of MLC leaves: {sorted(leaf_counts)}")

    if not incomplete:
        try:
            report.info.append(f"RP technique: {plan_technique(rp)[0]}")
        except Exception as e:                       # classification is informative only
            report.warnings.append(f"RP technique could not be determined: {type(e).__name__}: {e}")
    
    return report


# ---------------------------------------------------------------------------
# Combined scan over the full dataset
# ---------------------------------------------------------------------------

def check_plan_selection(rp_files: list, rd_files: list, plan_rule: str) -> tuple[IntegrityReport, list, list]:
    """
    Apply the conversion's plan rule (dicoms.select_plan): exactly one plan must match and a
    dose must refer to it. Returns the report and the selected plan and dose, which the other
    checks then look at instead of the first files.
    """
    report = IntegrityReport()
    try:
        rp_sel, rd_sel, info = select_plan(rp_files, rd_files, plan_rule)
    except ValueError as e:
        report.errors.append(f"plan selection: {e}")
        return report, rp_files, rd_files
    report.info.append(f"plan rule '{plan_rule}': '{info['plan_label']}' ({info['technique']}, "
                       f"{info['treatment_beams']} treatment beams) of {info['n_plans']} plan(s)"
                       + (", dose by reference" if info["dose_by_reference"] else ""))
    # report.info.append(f"plan rule '{plan_rule}': '{info['plan_label']}' ({info['treatment_beams']} treatment "
    #                    f"beams) of {info['n_plans']} plan(s)"
    #                    + (", dose by reference" if info["dose_by_reference"] else ""))
    return report, rp_sel, rd_sel


def check_case(ct_files: list, rs_files: list, rd_files: list, rp_files: list,
               plan_rule: str | None = None) -> IntegrityReport:
    """All content checks for one patient. A check that crashes is reported as an error."""
    report = check_single_patient(ct_files, rs_files, rd_files, rp_files)
    if not report.passed():
        return report                                 # other checks would only repeat the mix-up
    if plan_rule is not None:
        selection, rp_files, rd_files = check_plan_selection(rp_files, rd_files, plan_rule)
        report.extend(selection)
    checks = [
        ("headers",     lambda: check_dicom_headers(ct_files, rs_files, rd_files, rp_files)),
        ("CT series",   lambda: check_series_consistency(ct_files)),
        ("CT geometry", lambda: check_ct_geometry(ct_files)),
        ("CT rescale",  lambda: check_ct_rescale_validity(ct_files)),
        ("CT slope",    lambda: check_ct_slope_validity(ct_files)),
        ("objects",     lambda: check_object_counts(rs_files, rd_files, rp_files)),
        ("references",  lambda: check_references(ct_files, rs_files, rd_files, rp_files)),
        ("contours",    lambda: check_contours(ct_files, rs_files)),
        ("dose",        lambda: check_dose(rd_files)),
        ("plan",        lambda: check_plan(rp_files)),
    ]
    for what, check in checks:
        try:
            report.extend(check())
        except Exception as e:                       # malformed file: report, keep scanning
            report.errors.append(f"{what} check failed: {type(e).__name__}: {e}")
    return report


def scan_case(
    case_dir: Path,
    categorize_paths,
    load_dicom_files,
    required_modalities: tuple[str, ...] = ("CT", "RS"),
    plan_rule: str | None = None,
) -> IntegrityReport:
    """Check one patient folder: missing objects, unreadable files, and check_case."""
    case_report = IntegrityReport()
    categorized, skipped = categorize_paths(case_dir)

    for filepath, reason in skipped:
        case_report.warnings.append(f"Could not parse {Path(filepath).name}: {reason}")

    for modality in ["CT", "RS", "RD", "RP"]:
        if not categorized[modality]:
            if modality in required_modalities:
                case_report.errors.append(f"missing {modality}")
            else:
                case_report.info.append(f"{modality} not present (optional)")

    case_report.extend(check_case(
        ct_files=load_dicom_files(categorized["CT"]),
        rs_files=load_dicom_files(categorized["RS"]),
        rd_files=load_dicom_files(categorized["RD"]),
        rp_files=load_dicom_files(categorized["RP"]),
        plan_rule=plan_rule,
    ))
    return case_report


def scan_dataset(
    dicoms_path: Path,
    categorize_paths,
    load_dicom_files,
    required_modalities: tuple[str, ...] = ("CT", "RS"),
    plan_rule: str | None = None,
    workers: int = 1,
) -> IntegrityReport:
    """
    Check every patient folder in dicoms_path. Per-case errors and warnings
    are printed as the scan goes; the returned report holds all messages,
    prefixed with the folder name. Folders ending in "_serialized" (RT2Tensor
    output) are skipped.

    workers > 1 checks that many patients at once, in separate processes
    (categorize_paths and load_dicom_files must then be module-level functions).
    The results are printed and collected in folder order, so the report is
    the same as with workers=1.
    """
    report = IntegrityReport()
    all_dirs = sorted(p for p in Path(dicoms_path).iterdir()
                      if p.is_dir() and not p.name.endswith("_serialized"))
    args = (categorize_paths, load_dicom_files, required_modalities, plan_rule)

    def results():
        if workers <= 1:
            yield from (scan_case(d, *args) for d in all_dirs)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                yield from pool.map(scan_case, all_dirs, *[[a] * len(all_dirs) for a in args])

    for case_dir, case_report in zip(all_dirs, results()):
        status = "PASS" if case_report.passed() else "FAIL"
        print(f"  {case_dir.name}: {status}")
        for e in case_report.errors:   print(f"    ERROR:   {e}")
        for w in case_report.warnings: print(f"    WARNING: {w}")

        report.errors.extend(f"{case_dir.name}: {e}" for e in case_report.errors)
        report.warnings.extend(f"{case_dir.name}: {w}" for w in case_report.warnings)
        report.info.extend(f"{case_dir.name}: {i}" for i in case_report.info)

    n_failed = len({e.split(":")[0] for e in report.errors})
    report.info.append(f"Scanned {len(all_dirs)} cases; {n_failed} with errors.")
    return report
