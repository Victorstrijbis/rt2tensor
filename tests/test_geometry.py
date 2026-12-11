"""
Geometry regression tests for RT2Tensor, on synthetic phantoms with known ground truth.

Run from the repository root:
    pytest tests/test_geometry.py -v

Phantoms are generated into a temporary folder on every run (no data in the repo,
no patient data), converted with to_tensor() on the CT grid and on the dose grid,
written with save_patient(), reloaded from NIfTI and compared in physical (RAS)
space against the analytic phantom.
"""
from __future__ import annotations

import contextlib
import functools
import io
import json
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
import pytest
from pydicom import config as pydicom_config

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(TESTS_DIR))

import make_phantoms                      # noqa: E402
from rt2tensor import dicoms                  # noqa: E402
from rt2tensor.integrity import check_ct_geometry   # noqa: E402

CASES = [f"case_{n:04d}" for n in range(1, 9)]


@functools.lru_cache(maxsize=None)
def structure(case: str) -> str:
    """The parotid of a case: Parotid_L or Parotid_R (the generator's mirror, fixed by the seed)."""
    return make_phantoms.make_case_anatomy(make_phantoms.case_seed(case))["parotid"]["name"]
GRIDS = ["ct", "rd"]
# Volume tolerance: on the CT grid against the exact count of CT voxel centres inside the
# sphere; on the coarser dose grid against the analytic sphere volume.
VOLUME_TOLERANCE = {"ct": 0.03, "rd": 0.15}


@pytest.fixture(scope="session")
def phantoms(tmp_path_factory):
    root = tmp_path_factory.mktemp("phantoms")
    with contextlib.redirect_stdout(io.StringIO()):
        make_phantoms.main(root)
    return root, json.loads((root / "expected.json").read_text())


@pytest.fixture(scope="session")
def converted(phantoms, tmp_path_factory):
    """Convert every case once per grid; returns {(case, grid): patient_dir}."""
    root, expected = phantoms
    out = tmp_path_factory.mktemp("rt2tensor_out")
    result = {}
    for grid in GRIDS:
        base = out / grid
        base.mkdir()
        for n, case in enumerate(CASES):
            files, _ = dicoms.categorize_paths(root / case)
            load = lambda key: dicoms.load_dicom_files(files[key])
            with contextlib.redirect_stdout(io.StringIO()):
                ct, rs, rd, rp = dicoms.to_tensor(load("CT"), load("RS"), load("RD"), None,
                                              query=[structure(case)], resample_to=grid)
                dicoms.save_patient(base, n, ct, rs, rd, rp)
            result[(case, grid)] = base / f"patient_{n:03d}"
    return result


def _centroid(img, mask):
    return nib.affines.apply_affine(img.affine, np.argwhere(mask).mean(0))


def _tolerance(img, axes=3):
    return 1.5 * np.linalg.norm(img.affine[:3, :axes], axis=0).max()


@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("case", CASES)
def test_geometry(phantoms, converted, case, grid):
    _, expected = phantoms
    e = expected[case]
    pdir = converted[(case, grid)]
    meta = json.loads((pdir / "00-meta.json").read_text())
    sphere_ras = np.array(e["sphere_centre_RAS_mm"])
    label = f"{case} ({e['orientation']}, {e['geometry']}, {grid} grid)"

    # Structure: present, at the right place, right volume.
    mimg = nib.load(pdir / "masks.nii.gz")
    mask = np.asarray(mimg.dataobj)[..., meta["masks"]["channels"].index(structure(case))] > 0
    assert mask.any(), f"{label}: {structure(case)} mask is empty"
    err = np.linalg.norm(_centroid(mimg, mask) - sphere_ras)
    assert err <= _tolerance(mimg), f"{label}: mask centroid {err:.1f} mm off"
    if grid == "ct":
        reference, measured, unit = e["sphere_voxels_on_CT_grid"], int(mask.sum()), "voxels"
    else:
        reference, unit = 4 / 3 * np.pi * e["sphere_radius_mm"] ** 3, "mm3"
        measured = mask.sum() * abs(np.linalg.det(mimg.affine[:3, :3]))
    assert abs(measured / reference - 1) <= VOLUME_TOLERANCE[grid], \
        f"{label}: mask volume {measured:.0f} vs {reference:.0f} {unit}"

    # Dose: peak on the GTVn (dose-weighted centre of the top 10%: the dose comes from a 3 mm
    # grid, so on a finer grid the single hottest voxel can sit up to ~2 mm from the peak).
    dimg = nib.load(pdir / "dose.nii.gz")
    dose = np.asarray(dimg.dataobj, dtype=float)
    assert dose.max() > 0, f"{label}: no dose in the output grid"
    top = np.argwhere(dose >= 0.9 * dose.max())
    peak = nib.affines.apply_affine(dimg.affine, np.average(top, axis=0, weights=dose[tuple(top.T)]))
    err = np.linalg.norm(peak - np.array(e["dose_max_location_RAS_mm"]))
    assert err <= _tolerance(dimg), f"{label}: dose peak {err:.1f} mm off the {e['dose_target']}"

    # CT: the right tissue at known points (parotid on the right, nodes on the left, vertebra
    # posterior, mandible, soft tissue, air): any flip or shift along any axis breaks one of them.
    cimg = nib.load(pdir / "ct.nii.gz")
    hu = np.asarray(cimg.dataobj)
    to_index = np.linalg.inv(cimg.affine)
    checked = []
    for probe in e["probes"]:
        if grid != "ct" and probe["ct_grid_only"]:
            continue                                            # too thin for the dose grid
        ijk = np.rint(nib.affines.apply_affine(to_index, probe["ras_mm"])).astype(int)
        if np.any(ijk < 1) or np.any(ijk >= np.array(hu.shape[:3]) - 1):
            continue                                            # outside this grid (dose grid)
        if grid == "ct" and not probe["ct_grid_only"]:          # mean of 3x3x3 voxels: averages the noise
            value = float(hu[ijk[0] - 1:ijk[0] + 2, ijk[1] - 1:ijk[1] + 2, ijk[2] - 1:ijk[2] + 2].mean())
        else:
            value = float(hu[tuple(ijk)])
        lo, hi = probe["hu_range"]
        assert lo <= value <= hi, f"{label}: CT at {probe['name']} is {value:.0f} HU, expected {lo}..{hi}"
        checked.append(probe["name"])
    if grid == "ct":
        assert len(checked) == len(e["probes"]), f"{label}: only {checked} of the probes inside the CT grid"
    else:
        for key in ("Parotid", "lymph node"):              # the dose grid covers the field of view
            assert any(n.startswith(key) for n in checked), f"{label}: {key} probe outside the dose grid"


@pytest.mark.parametrize("case", CASES)
def test_all_structures_available(phantoms, case):
    """Every phantom structure is usable, including the Mandible, whose first and last contours
    are triangles where the slice plane cuts a corner of the rotated box."""
    root, expected = phantoms
    files, _ = dicoms.categorize_paths(root / case)
    with contextlib.redirect_stdout(io.StringIO()):
        available = dicoms.get_available_structures(dicoms.load_dicom_files(files["RS"]))
    assert sorted(available) == sorted(expected[case]["structures"])


def test_phantoms_cover_both_sides(phantoms):
    """The fixed seeds must give a left and a right parotid (laterality is tested both ways)."""
    _, expected = phantoms
    assert {e["sphere_name"] for e in expected.values()} == {"Parotid_L", "Parotid_R"}


def test_non_axial_ct_is_rejected(phantoms):
    """Oblique acquisitions must raise, not be stacked as if axial."""
    root, _ = phantoms
    files, _ = dicoms.categorize_paths(root / "case_0001")
    cts = dicoms.load_dicom_files(files["CT"])
    c, s = np.cos(np.radians(20)), np.sin(np.radians(20))
    for ds in cts:
        ds.ImageOrientationPatient = [f"{v:.6f}" for v in (c, s, 0, -s, c, 0)]
    with pytest.raises(ValueError, match="not axial"):
        dicoms.build_ct(cts)


def test_absolute_dose_offsets_match_relative(phantoms):
    """GridFrameOffsetVector may be relative (first = 0) or absolute z; both must give the same grid."""
    root, _ = phantoms
    for case in ("case_0001", "case_0002"):                          # HFS and FFS
        files, _ = dicoms.categorize_paths(root / case)
        rd_rel = dicoms.load_dicom_files(files["RD"])[0]
        rd_abs = pydicom.dcmread(files["RD"][0])
        offsets = np.array([float(v) for v in rd_abs.GridFrameOffsetVector])
        iop = np.array([float(v) for v in rd_abs.ImageOrientationPatient])
        normal_z = np.cross(iop[:3], iop[3:])[2]
        rd_abs.GridFrameOffsetVector = [f"{v:.4f}" for v in float(rd_abs.ImagePositionPatient[2]) + offsets * normal_z]
        a, b = dicoms.build_rd([rd_rel]), dicoms.build_rd([rd_abs])
        assert np.array_equal(a.volume, b.volume), case
        assert np.allclose(a.meta["dose_z_positions"], b.meta["dose_z_positions"]), case


# --------------------------------------------------------------------------- #
# RTPLAN: forward extraction against the known phantom plan
# --------------------------------------------------------------------------- #
def test_build_rp_reads_phantom_plan(phantoms):
    root, expected = phantoms
    files, _ = dicoms.categorize_paths(root / "case_0001")
    plan = dicoms.build_rp(dicoms.load_dicom_files(files["RP"]))
    p = expected["case_0001"]["plan"]
    assert plan.n_beams == p["n_beams"] and plan.fractions == p["fractions"]
    for b in range(p["n_beams"]):
        assert np.allclose(plan.jaw_x[b], p["jaw_x"]) and np.allclose(plan.jaw_y[b], p["jaw_y"])
        for c in range(p["n_control_points"]):
            bank_a, bank_b = make_phantoms.plan_mlc(b, c)
            assert np.allclose(plan.mlc_positions[b, c, 0], bank_a), (b, c)
            assert np.allclose(plan.mlc_positions[b, c, 1], bank_b), (b, c)
    assert np.allclose(plan.mlc_boundaries, make_phantoms.LEAF_BOUNDARIES)
    # Gantry angle given once per static beam: carried to every control point
    n_cps = p["n_control_points"]
    assert np.allclose(plan.gantry_angles, np.repeat(np.array(make_phantoms.PLAN["gantry_angles"])[:, None], n_cps, 1))
    assert np.allclose(plan.meterset_weights, np.linspace(0, 1, n_cps)[None].repeat(p["n_beams"], 0), atol=1e-4)
    assert np.allclose(plan.beam_meterset, make_phantoms.PLAN["meterset"])
    assert np.allclose(plan.cumulative_mu()[:, -1], make_phantoms.PLAN["meterset"])
    assert np.isclose(plan.control_point_mu().sum(), p["n_beams"] * make_phantoms.PLAN["meterset"])
    assert plan.meta["technique"] == "IMRT" and "beam_techniques" not in plan.meta
    assert plan.meta["control_points_per_beam"] == [n_cps] * p["n_beams"]


# --------------------------------------------------------------------------- #
# Reverse conversion: to_dicom() / save_dicom() / nifti_to_dicom()
# --------------------------------------------------------------------------- #
def _by_modality(paths):
    out = {}
    for path in paths:
        ds = dicoms.load_dicom_files([path])[0]
        out.setdefault(str(ds.Modality), []).append(ds)
    return out


@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("case", CASES)
def test_reverse_roundtrip(phantoms, converted, case, grid, tmp_path):
    """
    RT2Tensor output (NIfTI) -> nifti_to_dicom() -> CT/RTSTRUCT/RTDOSE files -> RT2Tensor again:
    masks exact on the CT grid, dose to float32 precision, CT on the original geometry
    (and exact on the CT grid), new UIDs, RS referencing the new CT.
    """
    root, expected = phantoms
    e = expected[case]
    pdir = converted[(case, grid)]
    files, _ = dicoms.categorize_paths(root / case)
    ct_files = dicoms.load_dicom_files(files["CT"])

    with contextlib.redirect_stdout(io.StringIO()):
        out = _by_modality(dicoms.nifti_to_dicom(pdir, ct_files, tmp_path, include_ct=True))
        ct_new, rs_new, rd_new = out["CT"], out["RTSTRUCT"], out["RTDOSE"]
        ct_ref = dicoms.build_ct(ct_files)
        ct_back = dicoms.build_ct(ct_new)
        resolved = dicoms.select_structures(rs_new, [structure(case)])
        rs_back = dicoms.build_rs(ct_back, rs_new, dicoms.get_contour_data(ct_new, rs_new, resolved),
                                  query=[structure(case)], closing_iterations=0)
        rd_back = dicoms.build_rd(rd_new)

    # CT: same geometry slice by slice; exact values when the output was on the CT grid.
    assert len(ct_new) == len(ct_files)
    orig_geo = sorted((tuple(map(float, d.ImagePositionPatient)), tuple(map(float, d.ImageOrientationPatient))) for d in ct_files)
    new_geo = sorted((tuple(map(float, d.ImagePositionPatient)), tuple(map(float, d.ImageOrientationPatient))) for d in ct_new)
    assert np.allclose(np.array([g[0] for g in orig_geo]), np.array([g[0] for g in new_geo]))
    assert all(np.allclose(a[1], b[1]) for a, b in zip(orig_geo, new_geo))
    assert np.allclose(dicoms._affine_for(ct_back), dicoms._affine_for(ct_ref))
    if grid == "ct":
        assert np.array_equal(ct_back.volume, ct_ref.volume), f"{case}: CT values changed"
        by_sop = {d.ImagePositionPatient[2]: d for d in ct_files}
        for d in ct_new:                                   # stored orientation preserved
            assert np.array_equal(d.pixel_array, by_sop[d.ImagePositionPatient[2]].pixel_array)
    assert {d.SeriesInstanceUID for d in ct_new} != {d.SeriesInstanceUID for d in ct_files}
    assert all(list(d.ImageType)[:2] == ["DERIVED", "SECONDARY"] for d in ct_new)

    # Masks: exact on the CT grid.
    stack, affine = dicoms.load_nifti_with_affine(pdir / "masks.nii.gz")
    channels = json.loads((pdir / "00-meta.json").read_text())["masks"]["channels"]
    original = dicoms._sample_on_ct_grid(stack[..., channels.index(structure(case))].astype(np.uint8), affine, ct_ref)
    assert np.array_equal(rs_back.masks[structure(case)].astype(bool), original.astype(bool)), f"{case}/{grid}: masks differ"

    # Dose: same grid and values, CT orientation.
    dose, dose_affine = dicoms.load_nifti_with_affine(pdir / "dose.nii.gz")
    assert np.allclose(dicoms._affine_for(rd_back), dose_affine, atol=1e-3)
    assert np.abs(rd_back.volume - dose).max() <= 1e-4
    assert np.allclose([float(v) for v in rd_new[0].ImageOrientationPatient], e["ImageOrientationPatient"])

    # Identity: same patient/study/frame of reference; RS references the NEW CT series.
    rs_ds, rd_ds, ref = rs_new[0], rd_new[0], ct_files[0]
    assert rs_ds.StudyInstanceUID == rd_ds.StudyInstanceUID == ct_new[0].StudyInstanceUID == ref.StudyInstanceUID
    assert rd_ds.FrameOfReferenceUID == ct_new[0].FrameOfReferenceUID == ref.FrameOfReferenceUID
    referenced = (rs_ds.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0]
                  .RTReferencedSeriesSequence[0])
    assert referenced.SeriesInstanceUID == ct_new[0].SeriesInstanceUID
    assert {i.ReferencedSOPInstanceUID for i in referenced.ContourImageSequence} == {d.SOPInstanceUID for d in ct_new}
    assert all(r.ROIGenerationAlgorithm == "AUTOMATIC" for r in rs_ds.StructureSetROISequence)
    assert rs_ds.ApprovalStatus == "UNAPPROVED"


@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("case", ["case_0001", "case_0002", "case_0007"])
def test_to_dicom_from_to_tensor_outputs(phantoms, case, grid, tmp_path):
    """to_dicom() takes to_tensor() outputs directly and returns in-memory datasets (ct, rs, rd, rp)."""
    root, _ = phantoms
    files, _ = dicoms.categorize_paths(root / case)
    load = lambda key: dicoms.load_dicom_files(files[key])
    ct_files, rp_files = load("CT"), load("RP")
    with contextlib.redirect_stdout(io.StringIO()):
        ct, rs, rd, rp = dicoms.to_tensor(ct_files, load("RS"), load("RD"), rp_files, query=[structure(case)], resample_to=grid)
        ct_out, rs_out, rd_out, rp_out = dicoms.to_dicom(ct_files, ct=ct, masks=rs, dose=rd, plan=rp,
                                                         rd_files=load("RD"), rp_files=rp_files,
                                                         query=[structure(case)], grid=ct)
        ct_native = dicoms.build_ct(ct_files)
        resolved = dicoms.select_structures([rs_out], [structure(case)])
        rs2 = dicoms.build_rs(dicoms.build_ct(ct_out), [rs_out],
                              dicoms.get_contour_data(ct_out, [rs_out], resolved),
                              query=[structure(case)], closing_iterations=0)
        rd2 = dicoms.build_rd([rd_out])
        rp2 = dicoms.build_rp([rp_out])

    assert isinstance(ct_out, list) and all(isinstance(d, pydicom.Dataset) for d in ct_out)
    expected_mask = dicoms._sample_on_ct_grid(rs.masks[structure(case)].astype(np.uint8), dicoms._affine_for(ct), ct_native)
    assert np.array_equal(rs2.masks[structure(case)].astype(bool), expected_mask.astype(bool))
    assert np.allclose(dicoms._affine_for(rd2), dicoms._affine_for(rd), atol=1e-3)
    assert np.abs(rd2.volume - rd.volume).max() <= 1e-4
    assert np.allclose(rp2.mlc_positions, rp.mlc_positions)
    assert rp_out.ReferencedStructureSetSequence[0].ReferencedSOPInstanceUID == rs_out.SOPInstanceUID

    paths = dicoms.save_dicom((ct_out, rs_out, rd_out, rp_out), tmp_path)
    names = sorted(p.name.split(".")[0] for p in paths)
    assert names.count("CT") == len(ct_out) and {"RS", "RD", "RP"} <= set(names)
    assert all(pydicom.dcmread(p).SOPInstanceUID in p.name for p in paths)


@pytest.mark.parametrize("case", CASES)
def test_identity_roundtrip_is_lossless(phantoms, case, tmp_path):
    """Forward on native grids -> save_patient (disk) -> reverse unchanged: CT, RD and RP
    must give back the original stored values exactly (bit-identical pixels, MLC/jaws)."""
    import json
    root, _ = phantoms
    files, _ = dicoms.categorize_paths(root / case)
    ct_files, rd_files, rp_files = (dicoms.load_dicom_files(files[k]) for k in ("CT", "RD", "RP"))
    rs_files = dicoms.load_dicom_files(files["RS"])
    ct, rs, rd, rp = dicoms.to_tensor(ct_files, rs_files, rd_files, rp_files, query=["all"], resample_to=None)
    dicoms.save_patient(tmp_path, 0, ct, rs, rd, rp)
    pdir = next(tmp_path.glob("patient_*"))

    hu, ct_affine = dicoms.load_nifti_with_affine(pdir / "ct.nii.gz")
    dose, rd_affine = dicoms.load_nifti_with_affine(pdir / "dose.nii.gz")
    with np.load(pdir / "rp.npz") as data:
        plan = dicoms.decode_plan({k: data[k] for k in data.files},
                                  json.loads((pdir / "00-meta.json").read_text())["plan"])

    ct_out, _, rd_out, rp_out = dicoms.to_dicom(
        ct_files, ct=hu, grid=ct_affine, dose=dose, dose_grid=rd_affine, rd_files=rd_files,
        plan=plan, rp_files=rp_files)

    original = {round(float(d.ImagePositionPatient[2]), 3): d for d in ct_files}
    assert len(ct_out) == len(original)
    for d in ct_out:
        a = original[round(float(d.ImagePositionPatient[2]), 3)]
        assert list(d.ImageOrientationPatient) == list(a.ImageOrientationPatient)
        assert np.array_equal(d.pixel_array, a.pixel_array)

    assert rd_out.DoseGridScaling == rd_files[0].DoseGridScaling
    assert np.array_equal(rd_out.pixel_array, rd_files[0].pixel_array)
    assert list(rd_out.ImagePositionPatient) == list(rd_files[0].ImagePositionPatient)

    def positions(ds):
        return [(i.RTBeamLimitingDeviceType, np.asarray(i.LeafJawPositions, float))
                for beam in ds.BeamSequence for cp in beam.ControlPointSequence
                for i in getattr(cp, "BeamLimitingDevicePositionSequence", [])]
    pa, pb = positions(rp_files[0]), positions(rp_out)
    assert [t for t, _ in pa] == [t for t, _ in pb]
    assert all(np.array_equal(x, y) for (_, x), (_, y) in zip(pa, pb))
    assert (rp_out.FractionGroupSequence[0].NumberOfFractionsPlanned
            == rp_files[0].FractionGroupSequence[0].NumberOfFractionsPlanned)

    def stored(ds):
        cps = [(str(cp.get("GantryAngle", "")), str(cp.CumulativeMetersetWeight))
               for beam in ds.BeamSequence for cp in beam.ControlPointSequence]
        mu = [str(r.BeamMeterset) for r in ds.FractionGroupSequence[0].ReferencedBeamSequence]
        return cps, mu
    assert stored(rp_out) == stored(rp_files[0])                    # same strings, not just values


def test_to_dicom_copies_roi_metadata(phantoms):
    """ROI colour, interpreted type, label and identification codes (as Eclipse writes them)
    are carried over by name, also when the case differs; unmatched ROIs get defaults."""
    import copy
    from pydicom.dataset import Dataset
    from pydicom.sequence import Sequence
    root, _ = phantoms
    name = structure("case_0001")
    files, _ = dicoms.categorize_paths(root / "case_0001")
    ct_files = dicoms.load_dicom_files(files["CT"])
    rs = copy.deepcopy(dicoms.load_dicom_files(files["RS"])[0])

    # Make the original look like an Eclipse export
    scheme = Dataset(); scheme.CodingSchemeDesignator = "FMA"; scheme.CodingSchemeUID = "2.16.840.1.113883.6.119"
    rs.CodingSchemeIdentificationSequence = Sequence([scheme])
    rs.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0].ReferencedSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.3"
    number = {str(r.ROIName): int(r.ROINumber) for r in rs.StructureSetROISequence}[name]
    for rc in rs.ROIContourSequence:
        if int(rc.ReferencedROINumber) == number:
            rc.ROIDisplayColor = [12, 34, 56]
    for obs in rs.RTROIObservationsSequence:
        if int(obs.ReferencedROINumber) == number:
            code = Dataset(); code.CodeValue = "59797"; code.CodingSchemeDesignator = "FMA"; code.CodeMeaning = "Parotid gland"
            obs.RTROIIdentificationCodeSequence = Sequence([code])
            obs.ROIObservationLabel = name
            obs.RTROIInterpretedType = "ORGAN"

    ct = dicoms.build_ct(ct_files)
    contours = dicoms.get_contour_data(ct_files, [rs], [name])
    mask = dicoms.build_rs(ct, [rs], contours, closing_iterations=0).masks[name]
    _, rs_out, _, _ = dicoms.to_dicom(ct_files, masks={name.upper(): mask, "Predicted_new": mask},
                                      grid=ct, rs_files=[rs])

    by_name = {str(r.ROIName): int(r.ROINumber) for r in rs_out.StructureSetROISequence}
    color = {int(rc.ReferencedROINumber): list(rc.ROIDisplayColor) for rc in rs_out.ROIContourSequence}
    obs = {int(o.ReferencedROINumber): o for o in rs_out.RTROIObservationsSequence}
    p, n = by_name[name.upper()], by_name["Predicted_new"]
    assert color[p] == [12, 34, 56]
    assert obs[p].RTROIInterpretedType == "ORGAN" and obs[p].ROIObservationLabel == name.upper()
    assert obs[p].RTROIIdentificationCodeSequence[0].CodeValue == "59797"
    assert obs[n].RTROIInterpretedType == "" and "RTROIIdentificationCodeSequence" not in obs[n]
    assert rs_out.CodingSchemeIdentificationSequence[0].CodingSchemeDesignator == "FMA"
    assert (rs_out.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0].ReferencedSOPClassUID
            == "1.2.840.10008.5.1.4.1.1.481.3")
    # the original was not modified, contours are still our own
    assert rs_out.ROIContourSequence[0].ContourSequence[0].ContourData != rs.ROIContourSequence[0].ContourSequence[0].ContourData


def test_reverse_records_equipment(phantoms):
    """Manufacturer = producer of the instance: the CT copy keeps the scanner and lists RT2Tensor as
    modifying equipment; RS/RD/RP are RT2Tensor and list the original equipment as contributing."""
    root, _ = phantoms
    name = structure("case_0001")
    files, _ = dicoms.categorize_paths(root / "case_0001")
    ct_files, rs_files, rd_files, rp_files = (dicoms.load_dicom_files(files[k]) for k in ("CT", "RS", "RD", "RP"))
    ct = dicoms.build_ct(ct_files)
    contours = dicoms.get_contour_data(ct_files, rs_files, [name])
    masks = dicoms.build_rs(ct, rs_files, contours, closing_iterations=0).masks
    ct_out, rs_out, rd_out, rp_out = dicoms.to_dicom(
        ct_files, ct=ct, masks=masks, dose=dicoms.build_rd(rd_files), plan=dicoms.build_rp(rp_files),
        rd_files=rd_files, rp_files=rp_files, rs_files=rs_files)

    def purposes(ds):
        return [(str(i.Manufacturer), i.PurposeOfReferenceCodeSequence[0].CodeValue)
                for i in ds.get("ContributingEquipmentSequence", [])]

    original = str(ct_files[0].Manufacturer)
    assert all(str(d.Manufacturer) == original for d in ct_out)
    assert all(purposes(d)[-1] == ("RT2Tensor", "109103") for d in ct_out)
    for out, src in ((rs_out, rs_files[0]), (rd_out, rd_files[0]), (rp_out, rp_files[0])):
        assert out.Manufacturer == "RT2Tensor" and out.ManufacturerModelName == "RT2Tensor" and out.SoftwareVersions
        assert purposes(out)[-1] == (str(src.Manufacturer), "109102")


@pytest.mark.parametrize("case", ["case_0001", "case_0002", "case_0007"])
def test_fast_sampling_matches_general_path(phantoms, case, monkeypatch):
    """The axis-aligned fast path of the CT-grid samplers gives the same result as the general
    per-slice path, for other spacings, flips and offsets of the source grid."""
    root, _ = phantoms
    files, _ = dicoms.categorize_paths(root / case)
    ct = dicoms.build_ct(dicoms.load_dicom_files(files["CT"]))
    base = dicoms._grid_affine(ct)
    rng = np.random.default_rng(0)
    for _ in range(5):
        affine = base.copy()
        affine[:3, :3] *= rng.choice([0.5, 1.0, 1.7], 3) * rng.choice([-1, 1], 3)
        affine[:3, 3] += rng.normal(0, 5, 3)
        volume = rng.normal(0, 100, tuple(int(n) for n in rng.integers(10, 40, 3)))
        fast = (dicoms._sample_on_ct_grid(volume, affine, ct),
                dicoms._sample_on_ct_grid_linear(volume, affine, ct, -1024.0))
        with monkeypatch.context() as m:
            m.setattr(dicoms, "_separable_index", lambda *args: None)
            slow = (dicoms._sample_on_ct_grid(volume, affine, ct),
                    dicoms._sample_on_ct_grid_linear(volume, affine, ct, -1024.0))
        assert np.array_equal(fast[0], slow[0])
        assert np.allclose(fast[1], slow[1], atol=1e-9)


def test_closing_keeps_structures_touching_volume_edge(phantoms):
    """Morphological closing must not erode a structure where it touches the edge of the CT
    volume (a Body spanning all slices lost 3 slices at each end with closing_iterations=3)."""
    root, _ = phantoms
    files, _ = dicoms.categorize_paths(root / "case_0001")
    ct_files, rs_files = dicoms.load_dicom_files(files["CT"]), dicoms.load_dicom_files(files["RS"])
    ct = dicoms.build_ct(ct_files)
    H, W, _ = ct.volume.shape
    x0, y0 = ct.meta["origin_xy"]
    dx, dy, _ = ct.spacing
    y1 = y0 + (H - 1) * dy                                  # last row centre: touches the FOV in y
    xm = x0 + (W // 2) * dx

    def rect(z, xa, xb, ya, yb):
        return [[xa, ya, z, xb, ya, z, xb, yb, z, xa, yb, z]]

    contours = {"Full": {z: rect(z, x0 - 1, xm, y0 - 1, y1 + 1) for z in ct.meta["slice_locations"]}}
    plain = dicoms.build_rs(ct, rs_files, contours, closing_iterations=0).masks["Full"]
    closed = dicoms.build_rs(ct, rs_files, contours, closing_iterations=3).masks["Full"]
    assert plain.all(axis=(0, 1)).sum() == 0 and plain.any(axis=(0, 1)).all()   # every slice, partial
    assert np.array_equal(plain, closed)


def test_to_dicom_plan_overwrites_only_mlc_jaws_fractions(phantoms):
    root, _ = phantoms
    files, _ = dicoms.categorize_paths(root / "case_0002")
    ct_files = dicoms.load_dicom_files(files["CT"])
    rp_files = dicoms.load_dicom_files(files["RP"])
    template = rp_files[0]

    plan = dicoms.build_rp(rp_files)
    plan.mlc_positions = plan.mlc_positions.copy()
    plan.mlc_positions[:, :, 1, :] += 1.5                   # open bank B by 1.5 mm
    plan.jaw_x = [np.array([-45.0, 55.0]) for _ in plan.jaw_x]
    plan.fractions = 25

    _, _, _, rp = dicoms.to_dicom(ct_files, plan=plan, rp_files=rp_files)
    back = dicoms.build_rp([rp])
    assert np.allclose(back.mlc_positions, plan.mlc_positions)
    assert all(np.allclose(j, [-45.0, 55.0]) for j in back.jaw_x)
    assert back.fractions == 25

    # Identity and approval
    assert rp.SOPInstanceUID != template.SOPInstanceUID and rp.SeriesInstanceUID != template.SeriesInstanceUID
    assert rp.file_meta.MediaStorageSOPInstanceUID == rp.SOPInstanceUID
    assert rp.ApprovalStatus == "UNAPPROVED" and "ReviewerName" not in rp
    # Everything else unchanged: beams, machine, gantry, meterset, isocentre, patient setup
    for b_new, b_old in zip(rp.BeamSequence, template.BeamSequence):
        assert b_new.TreatmentMachineName == b_old.TreatmentMachineName
        assert len(b_new.ControlPointSequence) == len(b_old.ControlPointSequence)
        assert b_new.ControlPointSequence[0].GantryAngle == b_old.ControlPointSequence[0].GantryAngle
        assert b_new.ControlPointSequence[0].IsocenterPosition == b_old.ControlPointSequence[0].IsocenterPosition
    assert rp.FractionGroupSequence[0].ReferencedBeamSequence[0].BeamMeterset == \
        template.FractionGroupSequence[0].ReferencedBeamSequence[0].BeamMeterset
    assert rp.PatientSetupSequence[0].PatientPosition == template.PatientSetupSequence[0].PatientPosition
    # The template itself is untouched
    assert template.ApprovalStatus == "APPROVED"

    wrong = dicoms.build_rp(rp_files)
    wrong.n_beams = 3
    with pytest.raises(ValueError, match="beams"):
        dicoms.to_dicom(ct_files, plan=wrong, rp_files=rp_files)


def test_to_dicom_input_validation(phantoms, tmp_path):
    root, _ = phantoms
    files, _ = dicoms.categorize_paths(root / "case_0001")
    ct_files = dicoms.load_dicom_files(files["CT"])
    with contextlib.redirect_stdout(io.StringIO()):
        ct = dicoms.build_ct(ct_files)
        plan = dicoms.build_rp(dicoms.load_dicom_files(files["RP"]))
    zeros = np.zeros(ct.volume.shape)
    with pytest.raises(ValueError, match="ct_files is required"):
        dicoms.to_dicom([], masks={"A": zeros}, grid=ct)
    with pytest.raises(ValueError, match="Nothing to write"):
        dicoms.to_dicom(ct_files, grid=ct)
    with pytest.raises(ValueError, match="grid is"):
        dicoms.to_dicom(ct_files, masks={"A": np.zeros((5, 5, 5))}, grid=ct)
    with pytest.raises(ValueError, match="not in masks"):
        dicoms.to_dicom(ct_files, masks={"A": zeros}, query=["B"], grid=ct)
    with pytest.raises(ValueError, match="pass grid"):
        dicoms.to_dicom(ct_files, masks={"A": zeros})
    with pytest.raises(ValueError, match="rp_files"):
        dicoms.to_dicom(ct_files, plan=plan)


# =========================================================================== #
# CT slice positions that are not perfectly regular
#
# CT series whose slice positions are not perfectly regular.
#
# - Positions rounded in the header (e.g. to 0.1 mm) lie on a regular grid within their own
#   rounding: accepted, and the round trip stays exact.
# - Positions that really vary, even by a fraction of a millimetre: refused.
# - Missing slices or mixed spacing: refused.
# For accepted series the contours, the dose and the reverse conversion use each slice's true
# stored position; only the NIfTI geometry uses the fitted regular grid, which agrees with the
# stored positions within their rounding.
# =========================================================================== #
SLICE_GRID_CASE = "case_0001"


# --------------------------------------------------------------------------- #
# regular_grid on its own
# --------------------------------------------------------------------------- #
def test_regular_grid_exact_and_rounded():
    k = np.arange(125)
    exact = -300.0 + 2.5 * k
    g = dicoms.regular_grid(exact, decimals=1)
    assert g["regular"] and g["max_deviation_mm"] == 0 and g["dz"] == 2.5 and g["z0"] == -300.0

    rounded = np.round(10.03 + 2.5013 * k, 1)              # steps 2.4 / 2.5 / 2.6 as stored
    assert np.ptp(np.diff(rounded)) > 0.1
    g = dicoms.regular_grid(rounded, decimals=1)
    assert g["regular"] and g["max_deviation_mm"] <= 0.05 + 1e-9
    assert abs(g["dz"] - 2.5013) < 1e-3


def test_regular_grid_refuses_real_jitter():
    k = np.arange(130)
    z = -1450.0 + 2.5 * k + 0.15 * np.sin(k)               # full precision, really irregular
    g = dicoms.regular_grid(z, decimals=10)
    assert not g["regular"] and g["max_deviation_mm"] > 0.1
    rounded_too_much = np.round(-1450.0 + 2.5 * k + 0.15 * np.sin(k), 1)   # beyond 0.1 mm rounding
    assert not dicoms.regular_grid(rounded_too_much, decimals=1)["regular"]


def test_regular_grid_refuses_missing_slices_and_mixed_spacing():
    k = np.arange(100)
    gap = np.delete(-200.0 + 2.5 * k, 50)
    assert not dicoms.regular_grid(gap, decimals=1)["regular"]
    mixed = np.r_[-200.0 + 3.0 * np.arange(40), -80.0 + 5.0 * np.arange(1, 30)]
    assert not dicoms.regular_grid(mixed, decimals=1)["regular"]


# --------------------------------------------------------------------------- #
# end to end on a phantom with rewritten slice positions
# --------------------------------------------------------------------------- #
def _with_positions(src: Path, dst: Path, new_z, fmt: str, drop: int | None = None) -> Path:
    """Copy a phantom case, give slice k the position new_z(k, z_k) (written with fmt),
    move every contour along with its slice, and optionally leave out one slice."""
    shutil.copytree(src, dst)
    cts = sorted(dst.glob("CT*.dcm"), key=lambda p: float(pydicom.dcmread(p, stop_before_pixels=True).ImagePositionPatient[2]))
    old_to_new = {}
    for k, path in enumerate(cts):
        ds = pydicom.dcmread(path)
        z_old = float(ds.ImagePositionPatient[2])
        if drop is not None and k == drop:
            path.unlink()
            continue
        z_new = new_z(k, z_old)
        old_to_new[round(z_old, 3)] = format(z_new, fmt)
        with pydicom_config.disable_value_validation():
            ds.ImagePositionPatient = [ds.ImagePositionPatient[0], ds.ImagePositionPatient[1], format(z_new, fmt)]
        ds.save_as(path)
    rs_path = next(dst.glob("RS*.dcm"))
    rs = pydicom.dcmread(rs_path)
    for item in rs.ROIContourSequence:
        keep = []
        for c in getattr(item, "ContourSequence", []):
            z_old = round(float(c.ContourData[2]), 3)
            if z_old not in old_to_new:
                continue                                    # contour on the dropped slice
            values = list(c.ContourData)
            values[2::3] = [old_to_new[z_old]] * (len(values) // 3)
            with pydicom_config.disable_value_validation():
                c.ContourData = values
            keep.append(c)
        item.ContourSequence = pydicom.Sequence(keep)
    rs.save_as(rs_path)
    return dst


def _load(case_dir: Path):
    files, _ = dicoms.categorize_paths(case_dir)
    return {k: dicoms.load_dicom_files(v) for k, v in files.items()}


def _round_trip(case_dir: Path, tmp_path: Path):
    """Forward (native grids) -> NIfTI on disk -> reverse onto the original CT -> forward again."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    L = _load(case_dir)
    with contextlib.redirect_stdout(io.StringIO()):
        ct, rs, rd, rp = dicoms.to_tensor(L["CT"], L["RS"], L["RD"], None, ["all"], resample_to=None)
        dicoms.save_patient(tmp_path, 0, ct, rs, rd, rp)
    pdir = tmp_path / "patient_000"
    hu, affine = dicoms.load_nifti_with_affine(pdir / "ct.nii.gz")
    stack, _ = dicoms.load_nifti_with_affine(pdir / "masks.nii.gz")
    masks = {name: stack[..., i] for i, name in enumerate(rs.masks)}
    with contextlib.redirect_stdout(io.StringIO()):
        ct_out, rs_out, _, _ = dicoms.to_dicom(L["CT"], ct=hu, masks=masks, grid=affine, rs_files=L["RS"])
    # every slice comes back onto its own original slice, bit for bit
    original = {round(float(d.ImagePositionPatient[2]), 4): d for d in L["CT"]}
    for d in ct_out:
        assert np.array_equal(d.pixel_array, original[round(float(d.ImagePositionPatient[2]), 4)].pixel_array)
    # and the reverse contours give the same masks again
    with contextlib.redirect_stdout(io.StringIO()):
        _, rs2, _, _ = dicoms.to_tensor(ct_out, [rs_out], None, None, ["all"], resample_to=None)
    for name, mask in rs.masks.items():
        assert np.array_equal(rs2.masks[name], mask), name
    return ct


def test_rounded_positions_are_accepted_and_exact(phantoms, tmp_path):
    # spacing 1.03 mm written with one decimal: steps of 1.0 / 1.1 mm as in many clinical headers
    case = _with_positions(phantoms[0] / SLICE_GRID_CASE, tmp_path / "rounded", lambda k, z: -30.0 + 1.03 * k, ".1f")
    ct = _round_trip(case, tmp_path / "out")
    grid = ct.meta["slice_grid"]
    assert 0 < grid["max_deviation_mm"] <= 0.05 + 1e-9 and abs(grid["dz"] - 1.03) < 1e-3
    affine = dicoms._affine_for(ct)
    z_true = np.array(ct.meta["slice_locations"])
    z_nifti = affine[2, 3] + affine[2, 2] * np.arange(len(z_true))
    assert np.abs(z_nifti - z_true).max() <= grid["max_deviation_mm"] + 1e-9   # header error = deviation
    assert not check_ct_geometry(_load(case)["CT"]).errors


def test_real_jitter_is_refused(phantoms, tmp_path):
    jitter = lambda k, z: z + 0.04 * np.sin(1.7 * k)              # full precision, really irregular
    case = _with_positions(phantoms[0] / SLICE_GRID_CASE, tmp_path / "jitter", jitter, ".6f")
    L = _load(case)
    with pytest.raises(ValueError, match="not on a regular grid"):
        with contextlib.redirect_stdout(io.StringIO()):
            dicoms.to_tensor(L["CT"], L["RS"], None, None, ["all"], resample_to=None)
    assert check_ct_geometry(L["CT"]).errors


def test_missing_slice_is_refused(phantoms, tmp_path):
    case = _with_positions(phantoms[0] / SLICE_GRID_CASE, tmp_path / "gap", lambda k, z: z, ".6f", drop=30)
    L = _load(case)
    with pytest.raises(ValueError, match="not on a regular grid"):
        with contextlib.redirect_stdout(io.StringIO()):
            dicoms.to_tensor(L["CT"], L["RS"], None, None, ["all"], resample_to=None)
    assert check_ct_geometry(L["CT"]).errors


# =========================================================================== #
# Patients with several plans: one is chosen by a rule, with the dose that refers to it
# =========================================================================== #
def _with_plans(src: Path, dst: Path, beam_counts, labels, reference=True) -> Path:
    """Copy a phantom case and replace its plan and dose by one plan per entry of beam_counts
    (beams copied from the original) with its own dose, scaled by the plan's position (1x, 2x, ...)
    and referring to it."""
    import copy
    from pydicom.dataset import Dataset
    from pydicom.uid import generate_uid
    shutil.copytree(src, dst)
    rp_path, rd_path = next(dst.glob("RP*.dcm")), next(dst.glob("RD*.dcm"))
    rp0, rd0 = pydicom.dcmread(rp_path), pydicom.dcmread(rd_path)
    rp_path.unlink(); rd_path.unlink()
    for i, (n, label) in enumerate(zip(beam_counts, labels)):
        rp = copy.deepcopy(rp0)
        rp.SOPInstanceUID = rp.file_meta.MediaStorageSOPInstanceUID = generate_uid()
        rp.RTPlanLabel = label
        beams = [copy.deepcopy(rp0.BeamSequence[b % len(rp0.BeamSequence)]) for b in range(n)]
        for b, beam in enumerate(beams, start=1):
            beam.BeamNumber = b
        rp.BeamSequence = pydicom.Sequence(beams)
        ref0 = rp0.FractionGroupSequence[0].ReferencedBeamSequence[0]
        refs = []
        for b in range(1, n + 1):
            ref = copy.deepcopy(ref0)
            ref.ReferencedBeamNumber = b
            refs.append(ref)
        rp.FractionGroupSequence[0].ReferencedBeamSequence = pydicom.Sequence(refs)
        rp.FractionGroupSequence[0].NumberOfBeams = n
        rp.save_as(dst / f"RP.plan{i}.dcm")
        rd = copy.deepcopy(rd0)
        rd.SOPInstanceUID = rd.file_meta.MediaStorageSOPInstanceUID = generate_uid()
        rd.DoseGridScaling = float(rd0.DoseGridScaling) * (i + 1)
        if reference:
            item = Dataset()
            item.ReferencedSOPClassUID = rp.SOPClassUID
            item.ReferencedSOPInstanceUID = rp.SOPInstanceUID
            rd.ReferencedRTPlanSequence = pydicom.Sequence([item])
        rd.save_as(dst / f"RD.plan{len(beam_counts) - 1 - i}.dcm")   # dose files in a different order
    return dst


def test_plan_rule_selects_plan_and_its_dose(phantoms, tmp_path):
    case = _with_plans(phantoms[0] / "case_0001", tmp_path / "plans", [9, 4, 15], ["IMRT9", "VMAT4", "IMRT15"])
    files, _ = dicoms.categorize_paths(case)
    L = {k: dicoms.load_dicom_files(v) for k, v in files.items()}
    base = float(pydicom.dcmread(next((phantoms[0] / "case_0001").glob("RD*.dcm"))).DoseGridScaling)
    for rule, label, beams, factor in [("beams=4", "VMAT4", 4, 2), ("15", "IMRT15", 15, 3),
                                       ("label=imrt9", "IMRT9", 9, 1)]:
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, rd, rp = dicoms.to_tensor(L["CT"], L["RS"], L["RD"], L["RP"], ["all"], resample_to=None, plan=rule)
        assert rp.n_beams == beams and rp.meta["selection"]["plan_label"] == label
        assert rd.meta["selection"]["dose_by_reference"] and np.isclose(rd.meta["scaling"], base * factor)
    for rule, message in [("beams=3", "no plan"), ("label=IMRT", "2 plans"), ("arcs=4", "unknown plan rule")]:
        with pytest.raises(ValueError, match=message):
            dicoms.select_plan(L["RP"], L["RD"], rule)


def test_plan_rule_needs_a_dose_that_refers_to_the_plan(phantoms, tmp_path):
    case = _with_plans(phantoms[0] / "case_0001", tmp_path / "noref", [9, 4], ["IMRT9", "VMAT4"], reference=False)
    files, _ = dicoms.categorize_paths(case)
    rp_files, rd_files = dicoms.load_dicom_files(files["RP"]), dicoms.load_dicom_files(files["RD"])
    with pytest.raises(ValueError, match="no RTDOSE refers"):
        dicoms.select_plan(rp_files, rd_files, "beams=4")
    [rp], [rd], info = dicoms.select_plan(rp_files, rd_files, "first")       # as before: first of each
    assert rp is rp_files[0] and rd is rd_files[0] and not info["dose_by_reference"]


# =========================================================================== #
# Gantry angles, MU and delivery technique
# =========================================================================== #
def _phantom_plan(phantoms, case="case_0001"):
    files, _ = dicoms.categorize_paths(phantoms[0] / case)
    return dicoms.load_dicom_files(files["CT"]), dicoms.load_dicom_files(files["RP"])


def _as_vmat(rp, start=181.0, step=-2.0):
    """Turn the phantom's static beams into arcs: a gantry angle at every control point."""
    import copy
    rp = copy.deepcopy(rp)
    for beam in rp.BeamSequence:
        for c, cp in enumerate(beam.ControlPointSequence):
            cp.GantryAngle = f"{(start + step * c) % 360:.1f}"
            if c == 0:
                cp.GantryRotationDirection = "CC" if step > 0 else "CW"
    return rp


def test_technique_vmat_imrt_3dcrt(phantoms):
    import copy
    _, (rp,) = _phantom_plan(phantoms)
    assert dicoms.plan_technique(rp)[0] == "IMRT"                    # static gantry, MLC moves

    vmat = _as_vmat(rp)
    plan = dicoms.build_rp([vmat])
    assert plan.meta["technique"] == "VMAT" and plan.meta["gantry_rotation_direction"] == ["CW", "CW"]
    assert np.allclose(plan.gantry_angles[:, :3], [[181.0, 179.0, 177.0]] * 2)

    crt = copy.deepcopy(rp)                                          # one MLC shape per beam
    for beam in crt.BeamSequence:
        first = list(beam.ControlPointSequence[0].BeamLimitingDevicePositionSequence[-1].LeafJawPositions)
        for cp in beam.ControlPointSequence[1:]:
            cp.BeamLimitingDevicePositionSequence[-1].LeafJawPositions = first
    assert dicoms.plan_technique(crt)[0] == "3D-CRT"

    mixed = copy.deepcopy(rp)
    mixed.BeamSequence[0] = _as_vmat(rp).BeamSequence[0]
    assert dicoms.plan_technique(mixed)[0] == "mixed (1 IMRT, 1 VMAT)"

    setup = copy.deepcopy(rp.BeamSequence[0])                        # setup beams are not counted
    setup.TreatmentDeliveryType = "SETUP"
    with_setup = copy.deepcopy(rp)
    with_setup.BeamSequence.append(setup)
    assert dicoms.plan_technique(with_setup) == ("IMRT", ["IMRT", "IMRT"])


def test_select_plan_reports_technique(phantoms):
    _, (rp,) = _phantom_plan(phantoms)
    _, _, info = dicoms.select_plan([rp], [], "first")
    assert info["technique"] == "IMRT"


def test_unequal_control_points_are_padded_without_mu(phantoms):
    import copy
    _, (rp,) = _phantom_plan(phantoms)
    rp = copy.deepcopy(rp)
    cps = rp.BeamSequence[1].ControlPointSequence
    del cps[1]                                                       # beam 2: 2 control points
    cps[1].ControlPointIndex = 1
    plan = dicoms.build_rp([rp])
    assert plan.meta["control_points_per_beam"] == [3, 2] and plan.meterset_weights.shape == (2, 3)
    assert plan.meterset_weights[1, -1] == 1.0 and plan.control_point_mu()[1, -1] == 0.0
    assert plan.gantry_angles[1, -1] == plan.gantry_angles[1, 1]


def test_reverse_writes_gantry_and_mu(phantoms):
    ct_files, (rp,) = _phantom_plan(phantoms)
    vmat = _as_vmat(rp)
    plan = dicoms.build_rp([vmat])
    plan.gantry_angles = (plan.gantry_angles + 10.0) % 360.0         # e.g. a predicted plan
    plan.meterset_weights = plan.meterset_weights ** 2               # still 0 ... 1, increasing
    plan.beam_meterset = np.array([123.4, 87.6])
    _, _, _, out = dicoms.to_dicom(ct_files, plan=plan, rp_files=[vmat])
    back = dicoms.build_rp([out])
    assert np.allclose(back.gantry_angles, plan.gantry_angles, atol=1e-2)
    assert np.allclose(back.meterset_weights, plan.meterset_weights, atol=1e-6)
    assert np.allclose(back.beam_meterset, [123.4, 87.6])
    assert out.BeamSequence[0].ControlPointSequence[0].GantryAngle == 191.0
    assert vmat.BeamSequence[0].ControlPointSequence[0].GantryAngle == 181.0   # template untouched


def test_reverse_refuses_what_the_template_cannot_hold(phantoms):
    ct_files, (rp,) = _phantom_plan(phantoms)
    plan = dicoms.build_rp([rp])                                     # static beams
    plan.gantry_angles = plan.gantry_angles.copy()
    plan.gantry_angles[0, 1] += 5.0                                  # rotate within a static beam
    with pytest.raises(ValueError, match="gantry angle"):
        dicoms.to_dicom(ct_files, plan=plan, rp_files=[rp])
    plan = dicoms.build_rp([rp])
    plan.meterset_weights = plan.meterset_weights[:, ::-1].copy()   # decreasing
    with pytest.raises(ValueError, match="decrease"):
        dicoms.to_dicom(ct_files, plan=plan, rp_files=[rp])


def test_old_plan_files_still_load(phantoms):
    _, rp_files = _phantom_plan(phantoms)
    plan = dicoms.build_rp(rp_files)
    old = {k: v for k, v in dicoms.encode_plan(plan).items()
           if k not in ("gantry_angles", "meterset_weights", "beam_meterset")}
    back = dicoms.decode_plan(old, {"fractions": plan.fractions, "n_beams": plan.n_beams, "meta": {}})
    assert back.gantry_angles is None and back.beam_meterset is None


def test_precheck_requires_gantry_and_mu(phantoms):
    import copy
    from rt2tensor.integrity import check_plan
    _, (rp,) = _phantom_plan(phantoms)
    report = check_plan([rp])
    assert report.passed() and "RP technique: IMRT" in report.info
    no_mu = copy.deepcopy(rp)
    del no_mu.FractionGroupSequence[0].ReferencedBeamSequence[0].BeamMeterset
    no_gantry = copy.deepcopy(rp)
    del no_gantry.BeamSequence[1].ControlPointSequence[0].GantryAngle
    no_weight = copy.deepcopy(rp)
    del no_weight.BeamSequence[0].ControlPointSequence[2].CumulativeMetersetWeight
    for ds, what in [(no_mu, "BeamMeterset"), (no_gantry, "GantryAngle"), (no_weight, "CumulativeMetersetWeight")]:
        report = check_plan([ds])
        assert not report.passed() and what in report.errors[0], report.errors
        with pytest.raises(ValueError, match=what):
            dicoms.build_rp([ds])

# =========================================================================== #
# Setup and imaging beams (CBCT, orthogonal setup fields) are not converted
# =========================================================================== #
def _with_setup_beams(rp, names=("CBCT", "Setup 0", "Setup 90")):
    """Clinical plans often carry setup beams: no MLC, one control point, no MU."""
    import copy
    rp = copy.deepcopy(rp)
    for i, name in enumerate(names):
        setup = copy.deepcopy(rp.BeamSequence[0])
        setup.TreatmentDeliveryType = "SETUP"
        setup.BeamNumber = 90 + i
        setup.BeamName = name
        cp = setup.ControlPointSequence[0]
        cp.BeamLimitingDevicePositionSequence = pydicom.Sequence(
            [d for d in cp.BeamLimitingDevicePositionSequence if d.RTBeamLimitingDeviceType != "MLCX"])
        cp.GantryAngle = f"{90.0 * i:.1f}"
        setup.ControlPointSequence = pydicom.Sequence([cp])
        setup.BeamLimitingDeviceSequence = pydicom.Sequence(
            [d for d in setup.BeamLimitingDeviceSequence if d.RTBeamLimitingDeviceType != "MLCX"])
        rp.BeamSequence.insert(i, setup)                             # setup beams first, as exported
    return rp


def test_setup_beams_are_skipped(phantoms):
    from rt2tensor.integrity import check_plan
    ct_files, (rp,) = _phantom_plan(phantoms)
    clinical = _with_setup_beams(rp)
    report = check_plan([clinical])
    assert report.passed(), report.errors
    assert "RP: 3 setup/imaging beam(s) not converted" in report.info

    plan, ref = dicoms.build_rp([clinical]), dicoms.build_rp([rp])
    assert plan.n_beams == ref.n_beams == 2 and plan.meta["setup_beams_skipped"] == 3
    assert np.array_equal(plan.mlc_positions, ref.mlc_positions)
    assert np.allclose(plan.gantry_angles, ref.gantry_angles) and np.allclose(plan.beam_meterset, ref.beam_meterset)
    assert dicoms.plan_technique(clinical)[0] == "IMRT"


def test_reverse_keeps_setup_beams_unchanged(phantoms):
    ct_files, (rp,) = _phantom_plan(phantoms)
    clinical = _with_setup_beams(rp)
    plan = dicoms.build_rp([clinical])
    plan.mlc_positions = plan.mlc_positions.copy()
    plan.mlc_positions[:, :, 1, :] += 1.0
    plan.beam_meterset = plan.beam_meterset * 1.1
    _, _, _, out = dicoms.to_dicom(ct_files, plan=plan, rp_files=[clinical])
    assert len(out.BeamSequence) == len(clinical.BeamSequence)            # nothing removed
    for new, old in zip(out.BeamSequence[:3], clinical.BeamSequence[:3]):  # setup beams as they were
        assert new.BeamName == old.BeamName and new.TreatmentDeliveryType == "SETUP"
        assert new.ControlPointSequence[0].GantryAngle == old.ControlPointSequence[0].GantryAngle
    back = dicoms.build_rp([out])
    assert np.allclose(back.mlc_positions, plan.mlc_positions) and np.allclose(back.beam_meterset, plan.beam_meterset)


def test_plan_with_only_setup_beams_is_refused(phantoms):
    import copy
    from rt2tensor.integrity import check_plan
    _, (rp,) = _phantom_plan(phantoms)
    only_setup = copy.deepcopy(rp)
    for beam in only_setup.BeamSequence:
        beam.TreatmentDeliveryType = "SETUP"
    assert "no treatment beams" in check_plan([only_setup]).errors[0]
    with pytest.raises(ValueError, match="no treatment beams"):
        dicoms.build_rp([only_setup])