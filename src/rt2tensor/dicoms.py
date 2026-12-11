#%%

import functools
import itertools
import os
import numpy as np
from scipy.ndimage import binary_closing
from scipy.interpolate import RegularGridInterpolator
import glob
import pydicom
from pathlib import Path
import json
from datetime import datetime
import nibabel as nib
import warnings

#%%

"""
Dataclass definition
"""

from dataclasses import dataclass, field
from typing import Any

@dataclass
class CTVolume:
    volume:  np.ndarray          # (H, W, Z) float32, Hounsfield Units
    spacing: tuple[float, float, float]  # (dx, dy, dz) mm
    meta:    dict[str, Any] = field(default_factory=dict)

@dataclass
class DoseVolume:
    volume:  np.ndarray          # (H, W, Z) float32, Gy
    spacing: tuple[float, float, float]  # (dx, dy, dz) mm
    meta:    dict[str, Any] = field(default_factory=dict)

@dataclass
class StructureSet:
    masks:     dict[str, np.ndarray]          # name → (H, W, Z) binary float32
    spacing:   tuple[float, float, float]     # inherited from CT
    available: dict[str, int]                 # all valid structures in the RTStruct file
    resolved:  list[str]                      # structures actually returned
    meta:      dict[str, Any] = field(default_factory=dict)

@dataclass
class TreatmentPlan:
    fractions:      int
    n_beams:        int
    jaw_x:          list[np.ndarray]    # per beam, shape (2,)
    jaw_y:          list[np.ndarray]    # per beam, shape (2,)
    mlc_positions:  np.ndarray          # (beams, control_points, 2, n_leaves)
    mlc_boundaries: np.ndarray          # leaf position boundaries
    apertures:      np.ndarray          # (beams, y_mm, x_mm, control_points)
    meta:           dict[str, Any] = field(default_factory=dict)

    gantry_angles:     np.ndarray | None = None   # (beams, control_points) degrees, IEC 61217
    meterset_weights:  np.ndarray | None = None   # (beams, control_points) cumulative, 0 ... 1
    beam_meterset:     np.ndarray | None = None   # (beams,) MU per fraction (BeamMeterset)

    def cumulative_mu(self) -> np.ndarray:
        """MU delivered up to each control point, (beams, control_points)."""
        return self.meterset_weights * self.beam_meterset[:, None]

    def control_point_mu(self) -> np.ndarray:
        """MU delivered between control point i and i+1, (beams, control_points - 1)."""
        return np.diff(self.cumulative_mu(), axis=1)

#%%

"""
Loading dicom files and categorizing paths (CT, RS, RD, RP)
"""

def load_dicom_files(paths):
    """Load DICOM files directly from given directory paths."""
    return [pydicom.dcmread(f, force=True) for f in paths]

def load_dicom_headers(paths):
    """Like load_dicom_files, without the pixel data: for checks that only read the headers
    (CT and dose pixels are most of the bytes, so this is much faster)."""
    return [pydicom.dcmread(f, force=True, stop_before_pixels=True) for f in paths]


MODALITY_TO_KEY = {
    'CT':       'CT',
    'RTSTRUCT': 'RS',
    'RTDOSE':   'RD',
    'RTPLAN':   'RP',
}


def categorize_paths(directory):
    """Categorize DICOM files in directory by Modality header tag."""
    out = {'CT': [], 'RS': [], 'RD': [], 'RP': []}
    skipped = []

    for filepath in sorted(glob.glob(f"{directory}/**/*", recursive=True)):
        if not os.path.isfile(filepath):
            continue
        try:
            ds = pydicom.dcmread(filepath, stop_before_pixels=True, force=True)
            key = MODALITY_TO_KEY.get(getattr(ds, 'Modality', None))
            if key is not None:
                out[key].append(filepath)
        except Exception as e:
            skipped.append((filepath, str(e)))

    return out, skipped


def load_single_patient(npat, rawdata, rt_objects=None):
    """
    Parameters
    ----------
    rt_objects : list[str] | None
        RT DICOM object types to load and return. Defaults to ["CT", "RS"].
        Valid options: "CT", "RS", "RD", "RP".
    """
    if rt_objects is None:
        rt_objects = ["CT", "RS"]

    all_dirs = sorted(p for p in Path(rawdata).iterdir() if p.is_dir())
    SKIP_CASES = set()
    if npat in SKIP_CASES:
        return None, None, None, None, None

    case_dir = all_dirs[npat]
    categorized, skipped = categorize_paths(case_dir)   # was: categorized = categorize_paths(case_dir)
    for filepath, reason in skipped:
        print(f"  WARNING: could not parse {Path(filepath).name}: {reason}")

    ct_files = load_dicom_files(categorized["CT"]) if "CT" in rt_objects else None
    rs_files = load_dicom_files(categorized["RS"]) if "RS" in rt_objects else None
    rd_files = load_dicom_files(categorized["RD"]) if "RD" in rt_objects else None
    rp_files = load_dicom_files(categorized["RP"]) if "RP" in rt_objects else None

    for modality, files in [("CT", ct_files), ("RS", rs_files),
                            ("RD", rd_files), ("RP", rp_files)]:
        if not files and modality in rt_objects:
            print(f"  ERROR: {modality} not found for patient {npat}")

    return ct_files, rs_files, rd_files, rp_files, case_dir

#%%

"""
Saving and loading data
"""

def _patient_dir(base_dir: Path, npat: int) -> Path:
    return Path(base_dir) / f"patient_{npat:03d}"

def _json_default(obj):
    """
    Fallback for values inside ct.meta/rs.meta/rd.meta/rp.meta that json.dump
    can't serialize natively — e.g. ImageType is a pydicom MultiValue, not a
    plain list, and json.dump has no built-in handling for it.
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if hasattr(obj, "__iter__"):
        return list(obj)
    return str(obj)


_META_KEY_ORDER = ["patient_index", "source_path", "saved_at", "ct", "masks", "dose", "plan"]

def _ordered_meta(d: dict) -> dict:
    """Reorder a merged meta dict per _META_KEY_ORDER. Any key not in that
    list (e.g. extra save_meta(**kwargs)) is kept, appended after, in
    whatever order it was added — same reorder-with-leftovers pattern
    build_rs() already uses for STRUCTURE_ORDER."""
    return {k: d[k] for k in _META_KEY_ORDER if k in d} | {
        k: d[k] for k in d if k not in _META_KEY_ORDER
    }


def _save_nifti(path: Path, volume: np.ndarray, affine: np.ndarray, dtype) -> None:
    nib.save(nib.Nifti1Image(volume.astype(dtype, copy=False), affine), str(path))


def _load_nifti(path: Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).dataobj)


def _update_patient_meta(base_dir: Path, npat: int, section: dict) -> None:
    """
    Merge `section` into this patient's single combined metadata file
    (00-meta.json), without clobbering whatever the other of
    save_patient()/save_meta() already wrote there. Read–merge–write, so
    it's order-independent — safe no matter which of the two is called
    first, or if either is re-run on its own later.
    """
    patient_dir = _patient_dir(base_dir, npat)
    patient_dir.mkdir(parents=True, exist_ok=True)
    meta_path = patient_dir / "00-meta.json"
    existing = {}
    if meta_path.exists():
        with open(meta_path) as f:
            existing = json.load(f)
    existing.update(section)
    existing = _ordered_meta(existing)

    # Write to a temp file and swap it in atomically — if json.dump ever hits
    # another unserializable value we haven't accounted for, this fails
    # *before* touching 00-meta.json, instead of leaving a truncated,
    # unparseable file behind like the MultiValue crash just did.
    tmp_path = meta_path.with_suffix(".json.tmp")
    with open(tmp_path, "w") as f:
        json.dump(existing, f, indent=2, default=_json_default)
    tmp_path.replace(meta_path)


def save_patient(
    base_dir: Path,
    npat: int,
    ct: CTVolume,
    rs: StructureSet,
    rd: DoseVolume | None = None,
    rp: TreatmentPlan | None = None,
) -> None:
    """
    Serializes CT, masks, and dose as NIfTI: ct.nii.gz / masks.nii.gz
    (single 4D stack) / dose.nii.gz — lossless and readable by any standard
    viewer (ITK-SNAP, 3D Slicer, SimpleITK, ...).

    RTPlan (rp) has no meaningful NIfTI representation — beam
    apertures/MLC positions aren't a scan of the patient, no anatomical
    affine applies — so it's always written as rp.npz.

    Everything else (spacing, available/resolved structures, RTPlan scalars,
    and each object's free-form `meta` dict) merges into this patient's
    single 00-meta.json — see encode_plan for RP's array payload vs.
    metadata split; CT/masks/dose metadata is captured directly below.
    """
    patient_dir = _patient_dir(base_dir, npat)
    patient_dir.mkdir(exist_ok=True)

    channels = list(rs.masks.keys())
    meta_section = {
        "ct":    {"spacing": ct.spacing, "meta": ct.meta},
        "masks": {"spacing": rs.spacing, "available": rs.available,
                  "resolved": rs.resolved, "meta": rs.meta, "channels": channels},
    }
    if rd is not None:
        meta_section["dose"] = {"spacing": rd.spacing, "meta": rd.meta}
    if rp is not None:
        meta_section["plan"] = {"fractions": rp.fractions, "n_beams": rp.n_beams, "meta": rp.meta}

    ct_affine = _affine_for(ct)
    _save_nifti(patient_dir / "ct.nii.gz", ct.volume, ct_affine, np.int16)
    # Masks always share CT's grid (built directly on it in build_rs(), and
    # any later resample() in to_tensor() moves ct and the masks onto the same
    # target together) — reuse ct_affine rather than rederiving it.
    # Filled in NIfTI's own memory order (first axis fastest): nibabel then writes it
    # straight through instead of reordering 4D data in small blocks, which took
    # most of the saving time.
    H, W, Z = ct.volume.shape
    mask_stack = np.zeros((H, W, Z, len(channels)), dtype=np.uint8, order="F")
    for i, name in enumerate(channels):
        mask_stack[..., i] = rs.masks[name]
    _save_nifti(patient_dir / "masks.nii.gz", mask_stack, ct_affine, np.uint8)

    if rd is not None:
        _save_nifti(patient_dir / "dose.nii.gz", rd.volume, _affine_for(rd), np.float64)
    
    if rp is not None:
        np.savez_compressed(patient_dir / "rp.npz", **encode_plan(rp))

    _update_patient_meta(base_dir, npat, meta_section)


def load_patient(base_dir: Path, npat: int) -> dict:
    """
    Load a patient written by save_patient(): CT, masks and dose from NIfTI,
    the plan from rp.npz, and spacing/structure names/meta from 00-meta.json.
    Returns {"ct", "rs", "rd", "rp"}; rd and rp are None when absent.
    """
    patient_dir = _patient_dir(base_dir, npat)
    meta = load_meta(base_dir, npat)

    ct = CTVolume(
        volume  = _load_nifti(patient_dir / "ct.nii.gz"),
        spacing = tuple(meta["ct"]["spacing"]),
        meta    = meta["ct"]["meta"],
    )

    channels   = meta["masks"]["channels"]
    mask_stack = _load_nifti(patient_dir / "masks.nii.gz")
    rs = StructureSet(
        masks     = {name: mask_stack[..., i].astype(bool) for i, name in enumerate(channels)},
        spacing   = tuple(meta["masks"]["spacing"]),
        available = meta["masks"]["available"],
        resolved  = meta["masks"]["resolved"],
        meta      = meta["masks"]["meta"],
    )

    rd = None
    if (patient_dir / "dose.nii.gz").exists():
        rd = DoseVolume(
            volume  = _load_nifti(patient_dir / "dose.nii.gz"),
            spacing = tuple(meta["dose"]["spacing"]),
            meta    = meta["dose"]["meta"],
        )

    rp = None
    if (patient_dir / "rp.npz").exists():
        with np.load(patient_dir / "rp.npz") as data:
            rp = decode_plan(data, meta["plan"])

    return {"ct": ct, "rs": rs, "rd": rd, "rp": rp}



def save_meta(base_dir: Path, npat: int, original_path: Path, **kwargs) -> None:
    """Merge patient provenance info into the combined per-patient meta json."""
    section = {
        "patient_index": npat,
        "source_path":   str(original_path),
        "saved_at":      datetime.now().isoformat(),
        **kwargs
    }
    _update_patient_meta(base_dir, npat, section)


def load_meta(base_dir: Path, npat: int) -> dict:
    """Load this patient's combined 00-meta.json (provenance + ct/masks/dose/plan sections)."""
    meta_path = _patient_dir(base_dir, npat) / "00-meta.json"
    with open(meta_path) as f:
        return json.load(f)

#%%

"""
Plan (de)serialization

encode_plan/decode_plan convert a TreatmentPlan to and from the arrays in
rp.npz; its scalars and meta live in 00-meta.json.
"""

def encode_plan(rp: TreatmentPlan) -> dict:
    return {
        "jaw_x":          rp.jaw_x,
        "jaw_y":          rp.jaw_y,
        "mlc_positions":  rp.mlc_positions,
        "mlc_boundaries": rp.mlc_boundaries,
        "apertures":      rp.apertures,
        **{k: v for k, v in (("gantry_angles", rp.gantry_angles),
                            ("meterset_weights", rp.meterset_weights),
                            ("beam_meterset", rp.beam_meterset)) if v is not None},
    }

def decode_plan(data: dict, meta: dict) -> TreatmentPlan:
    return TreatmentPlan(
        fractions      = meta["fractions"],
        n_beams        = meta["n_beams"],
        jaw_x          = data["jaw_x"],
        jaw_y          = data["jaw_y"],
        mlc_positions  = data["mlc_positions"],
        mlc_boundaries = data["mlc_boundaries"],
        apertures      = data["apertures"],
        meta           = meta["meta"],
        gantry_angles    = data["gantry_angles"] if "gantry_angles" in data else None,
        meterset_weights = data["meterset_weights"] if "meterset_weights" in data else None,
        beam_meterset    = data["beam_meterset"] if "beam_meterset" in data else None,
    )

#%%

"""
Resampling logic
"""

def _get_origin(vol) -> tuple[float, float, float]:
    meta = vol.meta
    if "origin_xy" in meta:
        x0, y0 = meta["origin_xy"]
        if "slice_grid" in meta:                      # fitted regular grid (CT)
            z0 = meta["slice_grid"]["z0"]
        else:
            z0 = meta["slice_locations"][0] if "slice_locations" in meta else 0.0
    elif "image_position" in meta:
        x0, y0, z0 = meta["image_position"]
    elif "image_position_dose" in meta:
        x0, y0, z0 = meta["image_position_dose"]
    else:
        x0, y0, z0 = 0.0, 0.0, 0.0
    return float(x0), float(y0), float(z0)


def _nifti_affine(origin_xy: tuple[float, float], z0: float,
                   spacing: tuple[float, float, float]) -> np.ndarray:
    """
    Build a NIfTI affine for a volume in RT2Tensor's HFS array layout, which
    build_ct()/build_rd() produce for every supported patient position:
    column index increases with +X, row index with +Y and slice index with +Z,
    in DICOM's patient (LPS) frame.

    NIfTI's world frame is RAS, not LPS, so X and Y must be negated relative to
    the raw DICOM values — the same LPS→RAS flip tools like dcm2niix apply.
    Skipping this doesn't show up as a shape or ordering error: it silently
    mirrors left/right and anterior/posterior in every viewer that reads the
    file, which for laterality-sensitive structures (Parotid_L/_R, etc.) is a
    correctness bug, not a cosmetic one.
    """
    x0, y0 = origin_xy
    dx, dy, dz = spacing
    return np.array([
        [0.0, -dx, 0.0, -x0],
        [-dy, 0.0, 0.0, -y0],
        [0.0, 0.0,  dz,  z0],
        [0.0, 0.0, 0.0, 1.0],
    ])


def _affine_for(vol) -> np.ndarray:
    """NIfTI affine for a CTVolume/DoseVolume, from its own (possibly resampled) grid."""
    x0, y0, z0 = _get_origin(vol)
    return _nifti_affine((x0, y0), z0, vol.spacing)


def _axis_lookup(grid, x):
    """Interval index, normalised distance and out-of-bounds flag per target
    coordinate, as scipy's RegularGridInterpolator computes them."""
    i = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, len(grid) - 2)
    t = (x - grid[i]) / (grid[i + 1] - grid[i])
    return i, t, (x < grid[0]) | (x > grid[-1])


def _interpolate_separable(src, x_src, y_src, z_src, x_tgt, y_tgt, z_tgt, method):
    """
    RegularGridInterpolator((z, y, x), src.transpose(2, 0, 1), fill_value=0)
    evaluated on the full target grid, for a (H, W, Z) source. Both grids are
    axis-aligned, so the lookup is done once per axis and the corners are
    gathered with np.ix_. The arithmetic (order of terms and weight products)
    is that of scipy, so the result is the same.
    """
    iy, ty, oy = _axis_lookup(y_src, y_tgt)
    ix, tx, ox = _axis_lookup(x_src, x_tgt)
    iz, tz, oz = _axis_lookup(z_src, z_tgt)
    if method == "nearest":
        value = src[np.ix_(np.where(ty <= .5, iy, iy + 1),
                           np.where(tx <= .5, ix, ix + 1),
                           np.where(tz <= .5, iz, iz + 1))]
    else:
        corners = itertools.product(((iz, 1 - tz), (iz + 1, tz)),
                                    ((iy, 1 - ty), (iy + 1, ty)),
                                    ((ix, 1 - tx), (ix + 1, tx)))
        value = np.array([0.])
        for (kz, wz), (ky, wy), (kx, wx) in corners:
            weight = ((np.array([1.]) * wz[None, None, :]) * wy[:, None, None]) * wx[None, :, None]
            value = value + src[np.ix_(ky, kx, kz)] * weight
    value[oy[:, None, None] | ox[None, :, None] | oz[None, None, :]] = 0
    return value


def resample(vol, target, method="linear"):
    """
    Resample a CTVolume/DoseVolume onto the grid of `target` (another
    CTVolume/DoseVolume), by interpolation in physical coordinates. Points
    outside the source volume become 0. Returns a new object of the same type
    as `vol`, carrying the target's origin, spacing and slice positions.
    """
    src = vol.volume
    H, W, Z = src.shape
    sx, sy, sz = vol.spacing
    x0, y0, z0 = _get_origin(vol)

    # Source physical coordinates
    x_src = x0 + np.arange(W) * sx
    y_src = y0 + np.arange(H) * sy
    z_src = (np.array(vol.meta["slice_locations"]) if "slice_locations" in vol.meta
             else np.array(vol.meta.get("dose_z_positions", z0 + np.arange(Z) * sz)))

    # Target physical coordinates
    tx, ty, tz = target.spacing
    Ht, Wt, Zt = target.volume.shape
    xt0, yt0, zt0 = _get_origin(target)
    x_tgt = xt0 + np.arange(Wt) * tx
    y_tgt = yt0 + np.arange(Ht) * ty
    z_tgt = (np.array(target.meta["slice_locations"]) if "slice_locations" in target.meta
             else zt0 + np.arange(Zt) * tz)

    separable = all(len(g) >= 2 and np.all(np.diff(g) > 0) for g in (x_src, y_src, z_src))
    if separable:                       # the usual case: ascending grids, fast per-axis lookup
        resampled = _interpolate_separable(src, x_src, y_src, z_src,
                                           x_tgt, y_tgt, z_tgt, method).astype(np.float32)
    else:
        interpolator = RegularGridInterpolator(
            (z_src, y_src, x_src),
            src.transpose(2, 0, 1),
            method=method,
            bounds_error=False,
            fill_value=0.0,
        )
        Xg, Yg, Zg = np.meshgrid(x_tgt, y_tgt, z_tgt, indexing="xy")
        pts = np.stack([Zg, Yg, Xg], axis=-1)
        resampled = interpolator(pts).astype(np.float32)

    new_spacing = (tx, ty, tz)
    new_meta = {**vol.meta, "resampled_from_spacing": vol.spacing, "resampled_to_spacing": new_spacing,
                "origin_xy": (float(xt0), float(yt0)), "slice_locations": z_tgt.tolist()}
    new_meta.pop("slice_grid", None)                  # the geometry is now the target's
    if "slice_grid" in target.meta:
        new_meta["slice_grid"] = dict(target.meta["slice_grid"])
    return type(vol)(volume=resampled, spacing=new_spacing, meta=new_meta)

#%%

"""
Image builders: CT and RD
"""

def _axial_orientation(ds, what: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Read ImageOrientationPatient and require an axial acquisition in one of the
    four standard patient positions (HFS/FFS/HFP/FFP): rows along ±x, columns
    along ±y. Oblique, coronal and sagittal stacks raise instead of being
    stacked wrongly.
    """
    iop = np.array([float(v) for v in ds.ImageOrientationPatient])
    row_dir, col_dir = iop[:3], iop[3:]
    if not (np.allclose(np.abs(row_dir), [1, 0, 0], atol=1e-3)
            and np.allclose(np.abs(col_dir), [0, 1, 0], atol=1e-3)):
        raise ValueError(
            f"{what}: ImageOrientationPatient {iop.tolist()} is not axial "
            f"(HFS/FFS/HFP/FFP); oblique, coronal and sagittal acquisitions are not supported."
        )
    return np.sign(row_dir[0]), np.sign(col_dir[1])


def _to_hfs_layout(volume: np.ndarray, x_first: float, y_first: float,
                   x_sign: float, y_sign: float, dx: float, dy: float):
    """
    Flip a (H, W, ...) stack so that column index increases with +x and row index
    with +y (the HFS layout the rest of this module assumes), and return the
    x/y position of the new first voxel. FFS stores columns towards -x, prone
    positions store rows towards -y; both are undone here.
    """
    H, W = volume.shape[:2]
    if x_sign < 0:
        volume = volume[:, ::-1, ...]
        x_first = x_first - (W - 1) * dx
    if y_sign < 0:
        volume = volume[::-1, :, ...]
        y_first = y_first - (H - 1) * dy
    return np.ascontiguousarray(volume), float(x_first), float(y_first)


def _stored_decimals(value) -> int | None:
    """Decimals with which a DS value was written in the file (None: exponent notation or unknown)."""
    text = (getattr(value, "original_string", None) or str(value)).strip()
    if "e" in text.lower():
        return None
    return len(text.split(".")[1]) if "." in text else 0


def regular_grid(z, decimals: int | None = None) -> dict:
    """
    Fit slice positions z (sorted, unique) with a regular grid z0 + k*dz, minimising the
    largest deviation of any slice from it.

    A series counts as regular only if every stored position equals the grid position up
    to the rounding of the stored value (half a unit of its last decimal; at least 1e-2 mm
    for floating-point noise): the NIfTI geometry then agrees with the DICOM within the
    precision of the DICOM itself. Larger deviations (missing slices, mixed spacing, or
    positions that really vary) make the series irregular.

    Returns {"z0", "dz", "max_deviation_mm", "allowed_mm", "regular"}.
    """
    z = np.asarray(z, dtype=float)
    allowed = 1e-2 if decimals is None else max(1e-2, 0.5 * 10.0 ** -decimals)
    if len(z) < 2:
        return {"z0": float(z[0]), "dz": None, "max_deviation_mm": 0.0, "allowed_mm": allowed, "regular": True}

    steps = np.diff(z)
    if np.ptp(steps) <= 1e-4:                        # evenly spaced as stored: keep the stored values
        z0, dz = float(z[0]), float(steps.min())
    else:                                            # minimax line fit (small linear programme)
        from scipy.optimize import linprog
        k = np.arange(len(z), dtype=float)
        zc = z - z[0]
        a_ub = np.r_[np.c_[-np.ones_like(k), -k, -np.ones_like(k)],
                     np.c_[np.ones_like(k), k, -np.ones_like(k)]]
        b_ub = np.r_[-zc, zc]
        fit = linprog([0, 0, 1], A_ub=a_ub, b_ub=b_ub,
                      bounds=[(None, None), (None, None), (0, None)], method="highs")
        z0, dz = float(z[0] + fit.x[0]), float(fit.x[1])
    deviation = float(np.abs(z - (z0 + np.arange(len(z)) * dz)).max())
    return {"z0": z0, "dz": dz, "max_deviation_mm": round(deviation, 6),
            "allowed_mm": allowed, "regular": deviation <= allowed + 1e-9}


def build_ct(ct_files, align_to=None, require_regular: bool = True):
    """
    Construct a 3D CT volume from a series of DICOM slices.
    Returns:
        volume       (H, W, Z) HU array, in HFS layout (see below)
        spacing      (dx, dy, dz) voxel spacing in mm
        metadata     dict with useful tags (e.g., orientation, origin)

    Geometry is read from ImageOrientationPatient/ImagePositionPatient, so all
    four axial patient positions (HFS, FFS, HFP, FFP) are supported. The volume
    is always returned in HFS layout (column index -> +x, row index -> +y,
    slice index -> +z, in DICOM LPS), so masks, dose and affines line up and
    arrays are consistent across patients regardless of patient position.
    Non-axial (oblique/coronal/sagittal) acquisitions raise a ValueError.

    The slices must lie on a regular grid in z, up to the rounding of the stored positions
    (see regular_grid). The fitted grid (z0, dz) defines the volume's geometry and is stored
    in meta["slice_grid"] with the largest deviation; meta["slice_locations"] keeps every
    slice's true stored position, which contours, dose resampling and the reverse conversion
    use. Other series raise a ValueError. require_regular=False skips that check; the reverse
    conversion uses it to read the original CT, onto which it writes slice by slice.
    """
    valid_slices = [ds for ds in ct_files if hasattr(ds, "ImagePositionPatient")]
    if len(valid_slices) == 0:
        raise ValueError("No CT slices contain ImagePositionPatient.")

    x_sign, y_sign = _axial_orientation(valid_slices[0], "CT")
    iop0 = [float(v) for v in valid_slices[0].ImageOrientationPatient]
    for ds in valid_slices:
        if not np.allclose([float(v) for v in ds.ImageOrientationPatient], iop0, atol=1e-4):
            raise ValueError("ImageOrientationPatient differs between CT slices.")

    # Sort by patient z from ImagePositionPatient (SliceLocation is optional and
    # its sign convention is vendor-dependent, so it is not used).
    valid_slices.sort(key=lambda ds: float(ds.ImagePositionPatient[2]))
    zs = np.array([float(ds.ImagePositionPatient[2]) for ds in valid_slices])

    # PixelSpacing is (row spacing, column spacing) = (dy, dx).
    dy, dx = map(float, valid_slices[0].PixelSpacing)
    uniq_vals, uniq_idx = np.unique(zs, return_index=True)
    decimals = [_stored_decimals(ds.ImagePositionPatient[2]) for ds in valid_slices]
    grid = regular_grid(uniq_vals, None if None in decimals else max(decimals))
    if require_regular and not grid["regular"]:
        raise ValueError(
            f"CT slice positions are not on a regular grid: a slice lies {grid['max_deviation_mm']:.3f} mm "
            f"from the best regular grid (dz {grid['dz']:.4f} mm), more than the rounding of the stored "
            f"positions ({grid['allowed_mm']:.4g} mm): missing slices, mixed spacing, or positions that vary.")
    dz = grid["dz"] if grid["dz"] is not None else float(valid_slices[0].SliceThickness)
    spacing = (dx, dy, dz)

    slopes = [float(getattr(ds, "RescaleSlope", 1.0)) for ds in valid_slices]
    inters = [float(getattr(ds, "RescaleIntercept", 0.0)) for ds in valid_slices]
    if len(set(slopes)) != 1 or len(set(inters)) != 1:
        raise ValueError("Inconsistent RescaleSlope/Intercept in CT series.")

    # -----------------------------------------------------
    # Fill CT stack (as stored), then convert to HFS layout
    # -----------------------------------------------------
    H, W = valid_slices[0].pixel_array.shape
    Z    = len(uniq_idx)
    volume = np.zeros((H, W, Z), dtype=np.float32)
    for k, idx in enumerate(uniq_idx):
        ds = valid_slices[idx]
        volume[:, :, k] = ds.pixel_array * slopes[idx] + inters[idx]
    volume[volume < -1024] = -1024

    ipp0 = [float(v) for v in valid_slices[uniq_idx[0]].ImagePositionPatient]
    volume, x0, y0 = _to_hfs_layout(volume, ipp0[0], ipp0[1], x_sign, y_sign, dx, dy)

    meta = {
        "origin_xy": (x0, y0),
        "slice_grid": {"z0": grid["z0"], "dz": dz, "max_deviation_mm": grid["max_deviation_mm"],
                       "allowed_mm": grid["allowed_mm"]},
        "image_type": getattr(valid_slices[0], "ImageType", None),
        "patient_position": getattr(valid_slices[0], "PatientPosition", None),
        "image_orientation": iop0,
        "flipped_to_hfs_layout": {"columns": bool(x_sign < 0), "rows": bool(y_sign < 0)},
        "n_slices": Z,
        "rows": H,
        "cols": W,
        "slice_locations": uniq_vals.tolist(),
    }

    ct_vol = CTVolume(volume=volume.astype(np.float32), spacing=spacing, meta=meta)

    if align_to is not None:
        return resample(ct_vol, target=align_to)

    return ct_vol

def build_rd(rd_files, align_to=None):
    """
    Construct a dose volume (Gy) from RTDOSE files.
    Returns DoseVolume in native RD geometry, in the same HFS layout as build_ct().
    Use resample() to align to CT or any other grid.
    """
    if len(rd_files) == 0:
        raise ValueError("No RD files provided.")

    conversion_warnings = []
    if len(rd_files) > 1:
        conversion_warnings.append(
            f"{len(rd_files)} RD files found; using rd_files[0], "
            f"{len(rd_files) - 1} file(s) ignored."
        )

    rd    = rd_files[0]
    x_sign, y_sign = _axial_orientation(rd, "RTDOSE")

    raw   = rd.pixel_array.astype(np.float64)

    if raw.ndim == 2:
        raw = raw[None]                       # single-frame dose grid
    scale = float(rd.DoseGridScaling)
    dose  = raw * scale  # Gy, (frames, rows, cols)

    # PixelSpacing is (row spacing, column spacing) = (dy, dx).
    dy, dx = map(float, rd.PixelSpacing)
    ipp    = [float(v) for v in rd.ImagePositionPatient]
    offsets = np.array(getattr(rd, "GridFrameOffsetVector", [0.0]), dtype=float)

    # GridFrameOffsetVector is either relative to the first frame (first value 0),
    # measured along the slice normal, or absolute z (both are legal DICOM).
    # For feet-first grids the normal points to -z.
    normal_z = float(x_sign * y_sign)         # z-component of row_dir x col_dir for axial grids
    if np.isclose(offsets[0], 0.0):
        dose_z = ipp[2] + offsets * normal_z
    else:
        dose_z = offsets.copy()

    order  = np.argsort(dose_z)               # frames ascending in patient z
    dose   = dose[order]
    dose_z = dose_z[order]

    dz           = float(np.diff(dose_z).min()) if len(dose_z) > 1 else 1.0
    dose_spacing = (dx, dy, dz)

    dose = dose.transpose(1, 2, 0)            # (rows, cols, frames) = (H, W, Z)
    dose, x0, y0 = _to_hfs_layout(dose, ipp[0], ipp[1], x_sign, y_sign, dx, dy)

    meta = {
        "units":            "Gy",
        "dose_spacing":     dose_spacing,
        "dose_z_positions": dose_z.tolist(),
        "image_position":   (x0, y0, float(dose_z[0])),
        "image_orientation": [float(v) for v in rd.ImageOrientationPatient],
        "flipped_to_hfs_layout": {"columns": bool(x_sign < 0), "rows": bool(y_sign < 0)},
        "shape":            dose.shape,
        "scaling":          scale,
        "warnings":         conversion_warnings,
    }

    rd_vol = DoseVolume(volume=dose.astype(np.float64), spacing=dose_spacing, meta=meta)
    
    if align_to is not None:
        return resample(rd_vol, target=align_to)

    return rd_vol

#%%

with open(Path(__file__).parent / "data" / "aliases.json") as f:
    DEFAULT_ALIASES = json.load(f)

#%%

"""
Structure loading: helper functions
"""

_CONTOUR_DATA = 0x30060050   # (3006,0050) ContourData


def _contour_values(contour) -> np.ndarray:
    """
    ContourData of one contour as a flat float64 array (x0, y0, z0, x1, ...).
    Parsed from the raw bytes: going through contour.ContourData would create
    a pydicom DS object per coordinate, which takes much of the conversion
    time for a clinical RTSTRUCT. Gives the same numbers.
    """
    elem = contour.get_item(_CONTOUR_DATA)
    if elem is None:
        return np.empty(0)
    if isinstance(elem.value, (bytes, bytearray)):          # not converted by pydicom yet
        raw = elem.value.rstrip(b"\x00 ")
        return np.array([float(v) for v in raw.split(b"\\")]) if raw else np.empty(0)
    return np.asarray(elem.value, dtype=float)


def _n_contour_values(contour) -> int:
    """Number of values in ContourData (3 per point), without parsing them."""
    elem = contour.get_item(_CONTOUR_DATA)
    if elem is None:
        return 0
    if isinstance(elem.value, (bytes, bytearray)):
        raw = elem.value.rstrip(b"\x00 ")
        return raw.count(b"\\") + 1 if raw else 0
    return len(elem.value)


def _scan_rois(rs_files: list) -> tuple[dict[str, int], dict[str, str]]:
    """
    Sort the ROIs of an RTSTRUCT into usable and skipped ones.

    Returns
    -------
    available : {ROI name: index into ROIContourSequence} for every ROI with at
        least one contour of 3 or more points.
    skipped   : {ROI name: reason} for ROIs without contour data and for
        point or line ROIs (e.g. markers, reference points).

    Only the first RTSTRUCT in rs_files is read. Nothing is printed: build_rs()
    stores `skipped` in StructureSet.meta["skipped_rois"], which ends up in the
    patient's 00-meta.json.
    """
    rs = rs_files[0]
    roi_contour_seq = list(getattr(rs, "ROIContourSequence", []))
    contour_idx_by_roi_number = {
        item.ReferencedROINumber: pos
        for pos, item in enumerate(roi_contour_seq)
        if hasattr(item, "ReferencedROINumber")
    }

    available: dict[str, int] = {}
    skipped: dict[str, str] = {}
    for roi in rs.StructureSetROISequence:
        name = roi.ROIName
        idx = contour_idx_by_roi_number.get(roi.ROINumber)
        contour_seq = getattr(roi_contour_seq[idx], "ContourSequence", None) if idx is not None else None
        if not contour_seq:
            skipped[name] = "no contour data"
        elif all(_n_contour_values(c) < 9 for c in contour_seq):   # no contour with 3+ points
            skipped[name] = "point or line ROI (no contour with 3 or more points)"
        else:
            available[name] = idx
    return available, skipped


def get_available_structures(rs_files: list) -> dict[str, int]:
    """
    {ROI name: index into ROIContourSequence} for every ROI in the first
    RTSTRUCT that has at least one contour of 3 or more points. ROIs without
    usable contours are left out; see _scan_rois() for why each was skipped.
    """
    return _scan_rois(rs_files)[0]

"""
Software was initially designed for H&N dicoms, which contains several bilateral structures.
The following structures are automatically complemented.
"""

_STANDARD_BILATERAL = [
    "Parotid",
    "Submandibular",
    "Lacrimal",
    "Eye",
    "Lens",
    "OpticNerve",
    "Hippocampus",
    "Cochlea",
]

_PLURAL_MAP: dict[str, str] = {
    "parotids":        "Parotid",
    "submandibulars":  "Submandibular",
    "cochleae":        "Cochlea",
    "hippocampi":      "Hippocampus",
    "eyes":            "Eye",
    "lenses":          "Lens",
    "opticnerves":     "OpticNerve",
    "lacrimals":       "Lacrimal",
    "lungs":           "Lung"
}

BILATERAL_PAIRS: dict[str, tuple[str, str]] = {
    name: (f"{name}_L", f"{name}_R") for name in _STANDARD_BILATERAL
}

_BILATERAL_CHILD_TO_PARENT: dict[str, str] = {
    child: parent
    for parent, (left, right) in BILATERAL_PAIRS.items()
    for child in (left, right)
}

BILATERAL_COMBINED: dict[str, tuple[str, str]] = {
    "Parotids":      ("Parotid_L",       "Parotid_R"),
    "Submandibular": ("Submandibular_L",  "Submandibular_R"),
    "Eyes":          ("Eye_L",            "Eye_R"),
    "Lacrimals":     ("Lacrimal_L",       "Lacrimal_R"),
    "Lungs":         ("Lung_L",           "Lung_R"),
}

DERIVED_REQUIRE_ALL = {"PCM_Total", "Larynx"}

#%%

def _record(log: dict | None, key: str, message: str) -> None:
    """
    Append message to log[key] (a list), or print it when no log is given.
    to_tensor()/build_rs() pass a log, so a conversion prints nothing and the
    messages end up in StructureSet.meta (and the patient's 00-meta.json).
    Called on their own, the functions below print as before.
    """
    if log is None:
        print(message)
    else:
        log.setdefault(key, []).append(message)


"""
select_structures() "resolves" each queried structure: it finds the ROI in the
RTSTRUCT that matches the structure's canonical name or one of its aliases in
aliases.json. Extend aliases.json with the naming conventions of your own
institution.
"""

def select_structures(
    rs_files: list | None,
    query: list[str] | str,
    aliases: dict[str, list[str]] | None = None,
    log: dict | None = None,
) -> list[str]:
    """
    ROI names in the RTSTRUCT that match the queried canonical structures
    (see aliases.json); "all" queries every structure in aliases.json. Body is
    always included. Messages go to log["warnings"] (ambiguous or combined
    matches) and log["not_found"] (queried structures without a matching ROI);
    without a log they are printed.
    """
    if aliases is None:
        aliases = DEFAULT_ALIASES

    available = get_available_structures(rs_files)
    available_names = set(available.keys())
    available_lower = {name.lower(): name for name in available_names}

    if isinstance(query, str):
        query = [query]

    if any(q.lower() == "all" for q in query):
        query = list(aliases.keys())

    query = [_PLURAL_MAP.get(q.lower(), q) for q in query]

    expanded: list[str] = []
    for name in query:
        if name in BILATERAL_PAIRS:
            expanded.extend(BILATERAL_PAIRS[name])
        else:
            expanded.append(name)

    if "Body" not in expanded:  # always required, no toggle
        expanded.append("Body")

    resolved: list[str] = []
    for canonical in expanded:
        candidates = aliases.get(canonical, [canonical])
        matches = list(dict.fromkeys(
            available_lower[name.lower()] for name in candidates if name.lower() in available_lower
        ))

        if len(matches) > 1:
            _record(log, "warnings", f"multiple ROIs match '{canonical}': {matches}; using '{matches[-1]}'")

        if matches:
            resolved.append(matches[-1])
        elif canonical.lower() in available_lower:
            resolved.append(available_lower[canonical.lower()])
        elif canonical in aliases:
            # Normal match failed — try bilateral parent fallback
            parent = _BILATERAL_CHILD_TO_PARENT.get(canonical)
            if parent is not None:
                parent_candidates = aliases.get(parent, [parent])
                parent_matches = list(dict.fromkeys(
                    available_lower[n.lower()] for n in parent_candidates
                    if n.lower() in available_lower
                ))
                if parent_matches:
                    left, right = BILATERAL_PAIRS[parent]
                    other = right if canonical == left else left
                    _record(log, "warnings", f"'{canonical}' not found; using combined ROI '{parent_matches[-1]}' for both '{canonical}' and '{other}' (identical masks)")
                    resolved.append(parent_matches[-1])
                    if other not in expanded and other not in resolved:
                        expanded.append(other)
                else:
                    _record(log, "not_found", canonical)
            else:
                _record(log, "not_found", canonical)
        else:
            raise ValueError(
                f"'{canonical}' is not a known canonical name and was not found in RTStruct."
            )

    for derived, components in DERIVED_MANDATORY.items():
        component_matches = []
        for component in components:
            candidates = aliases.get(component, [component])
            matches = list(dict.fromkeys(
                available_lower[name.lower()] for name in candidates if name.lower() in available_lower
            ))
            if matches and matches[-1] in resolved:
                component_matches.append(matches[-1])

        if len(component_matches) == len(components):
            for match in component_matches:
                if match not in resolved:
                    resolved.append(match)

    for derived, components in DERIVED_OPTIONAL.items():
        resolved_lower = {name.lower() for name in resolved}
        
        require_all = derived in DERIVED_REQUIRE_ALL
        
        def component_in_resolved(component):
            return any(
                name.lower() in resolved_lower
                for name in aliases.get(component, [component])
            )
        
        check = all if require_all else any
        if not check(component_in_resolved(c) for c in components):
            continue
    
        component_matches = []
        for component in components:
            candidates = aliases.get(component, [component])
            matches = list(dict.fromkeys(
            available_lower[name.lower()] for name in candidates if name.lower() in available_lower
            ))

            if matches:
                component_matches.append(matches[-1])

        if len(component_matches) == len(components):
            for match in component_matches:
                if match not in resolved:
                    resolved.append(match)

    return list(dict.fromkeys(resolved))


#%%

"""
Loading per-slice contour data (polygons)
"""

def get_contour_data(
    ct_files: list,
    rs_files: list,
    selected_structures: list[str],
) -> dict[str, dict[float, list]]:
    available = get_available_structures(rs_files)
    rs = rs_files[0]

    slice_z = sorted(float(ds.ImagePositionPatient[2]) for ds in ct_files)

    result: dict[str, dict[float, list]] = {}

    for structure in selected_structures:
        idx = available[structure]
        contour_seq = rs.ROIContourSequence[idx].ContourSequence

        contour: dict[float, list] = {z: [] for z in slice_z}

        for contour_slice in contour_seq:
            values = _contour_values(contour_slice)        # flat (x, y, z, x, y, z, ...)
            if len(values) < 3:
                continue
            z = float(values[2])
            if z in contour:
                contour[z].append(values)
            else:
                nearest = min(slice_z, key=lambda x: abs(x - z))
                contour[nearest].append(values)

        result[structure] = contour

    return result

#%%

"""
Recognized DICOM ROI names are mapped to their canonical (resolved) structure name
"""

_DICOM_TO_CANONICAL: dict[str, str] = {
    dicom_name: canonical
    for canonical, aliases in DEFAULT_ALIASES.items()
    for dicom_name in aliases
}

"""
Some structures can be automatically built if requested but unavailable in given SSet.
One such structure is PTV total. Others are also larynx and PCM_total. PTV_total is 
automatically built, even if not queried, because it is needed for normal tissue definition.
The others must be explicitly queried in order to be built.
"""

# Always built if components are available (needed for NormalTissue)
DERIVED_MANDATORY: dict[str, tuple[str, ...]] = {
    "PTV_Total": ("PTV_Low", "PTV_High"),
}

# Only built if at least one component was explicitly requested
DERIVED_OPTIONAL: dict[str, tuple[str, ...]] = {
    "Larynx":    ("LarynxUpper", "LarynxLower"),
    "PCM_Total": ("PCM_I", "PCM_M", "PCM_S"),
}

DERIVED_STRUCTURES = {**DERIVED_MANDATORY, **DERIVED_OPTIONAL}

TARGET_STRUCTURES: set[str] = {"PTV_Low", "PTV_High", "PTV_Total"}

def _build_normal_tissue(masks: dict[str, np.ndarray], log: dict | None = None) -> None:
    if "Body" not in masks:
        return
    targets = sorted(t for t in TARGET_STRUCTURES if t in masks)
    if not targets:
        return
    ptv_union = functools.reduce(np.logical_or, [masks[t] for t in targets])   # keeps the memory order
    masks["NormalTissue"] = np.logical_and(
        masks["Body"], ~ptv_union
    ).astype(np.float32)
    _record(log, "derived", f"NormalTissue: Body minus {', '.join(targets)}")

def _apply_derived_structures(masks: dict[str, np.ndarray], log: dict | None = None) -> None:
    for derived, components in DERIVED_STRUCTURES.items():
        if derived not in masks and all(c in masks for c in components):
            masks[derived] = functools.reduce(            # keeps the memory order
                np.logical_or, [masks[c] for c in components]
            ).astype(np.float32)
            _record(log, "derived", f"{derived}: union of {', '.join(components)}")

#%%

"""
The actual mask builder function
"""

def resample_masks(rs: StructureSet, source: CTVolume, target) -> StructureSet:
    resampled_masks = {}
    for name, mask in rs.masks.items():
        mock_vol = CTVolume(
            volume  = mask.astype(np.float32),
            spacing = source.spacing,
            meta    = source.meta,
        )

        resampled_masks[name] = (resample(mock_vol, target=target, method="nearest").volume > 0.5)

    return StructureSet(
        masks     = resampled_masks,
        spacing   = target.spacing,
        available = rs.available,
        resolved  = rs.resolved,
        meta      = rs.meta,
    )

#%%

def _polygon_block(rows, cols, shape):
    """
    Pixel centres inside a polygon given in (fractional) row/column
    coordinates, as (r0, c0, block): block is a boolean array covering rows
    r0.. and columns c0.. of an image of the given shape (None if the polygon
    lies outside the image). The same pixels as skimage.draw.polygon, which
    tests every pixel of the bounding box against every edge with O'Rourke's
    crossing rule (inside, on an edge or on a vertex counts). Here the
    crossings are found once per row and edge, and skimage's expression is
    only evaluated at the columns next to each crossing, which decide the result.
    """
    H, W = shape
    yp = np.ascontiguousarray(rows, dtype=np.float64)
    xp = np.ascontiguousarray(cols, dtype=np.float64)
    if len(yp) == 0:
        return None
    yq, xq = np.roll(yp, 1), np.roll(xp, 1)                # edge (i-1, i), as in skimage

    # skimage's bounding box (pixels outside it are never tested)
    r_lo, r_hi = int(max(0, yp.min())), min(H - 1, int(np.ceil(yp.max())))
    c_lo, c_hi = int(max(0, xp.min())), min(W - 1, int(np.ceil(xp.max())))
    if r_hi < r_lo or c_hi < c_lo:
        return None
    n_rows, n_cols = r_hi - r_lo + 1, c_hi - c_lo + 1

    y = np.arange(r_lo, r_hi + 1, dtype=np.float64)[:, None]
    y0, y1 = yp - y, yq - y                                # (rows, edges)

    def crossing(c, rr, ee):                               # skimage's expression at column c
        x0, x1 = xp[ee] - c, xq[ee] - c
        a, b = y0[rr, ee], y1[rr, ee]
        return (x0 * b - x1 * a) / (b - a)

    def parity(straddles, right):
        rr, ee = np.nonzero(straddles)
        if len(rr) == 0:
            return np.zeros((n_rows, n_cols), dtype=bool)
        xc = xp[ee] + (xq[ee] - xp[ee]) * (y[rr, 0] - yp[ee]) / (yq[ee] - yp[ee])
        if right:      # counted at columns c with crossing(c) > 0, i.e. c < xc: columns < k
            k = np.clip(np.ceil(xc), c_lo, c_hi + 1).astype(np.intp)
            for _ in range(2):
                down = (k > c_lo) & (crossing(k - 1, rr, ee) <= 0)
                k[down] -= 1
                up = (k <= c_hi) & (crossing(np.minimum(k, c_hi), rr, ee) > 0)
                k[up] += 1
            hist = np.bincount(rr * (n_cols + 1) + (k - c_lo),
                               minlength=n_rows * (n_cols + 1)).reshape(n_rows, n_cols + 1)
            counts = hist[:, ::-1].cumsum(axis=1)[:, ::-1][:, 1:]     # crossings with k > c
        else:          # counted at columns c with crossing(c) < 0, i.e. c > xc: columns >= s
            s = np.clip(np.floor(xc) + 1, c_lo, c_hi + 1).astype(np.intp)
            for _ in range(2):
                up = (s <= c_hi) & (crossing(np.minimum(s, c_hi), rr, ee) >= 0)
                s[up] += 1
                down = (s > c_lo) & (crossing(s - 1, rr, ee) < 0)
                s[down] -= 1
            hist = np.bincount(rr * (n_cols + 1) + (s - c_lo),
                               minlength=n_rows * (n_cols + 1)).reshape(n_rows, n_cols + 1)
            counts = hist.cumsum(axis=1)[:, :n_cols]                  # crossings with s <= c
        return (counts & 1).astype(bool)

    block = (parity((y0 > 0) != (y1 > 0), right=True)        # odd right crossings: inside
             | parity((y0 < 0) != (y1 < 0), right=False))    # parities differ: on an edge

    # vertices within 1e-12 of a pixel centre
    eps = 1e-12
    vr, vc = np.round(yp), np.round(xp)
    vertex = ((-eps < xp - vc) & (xp - vc < eps) & (-eps < yp - vr) & (yp - vr < eps)
              & (vr >= r_lo) & (vr <= r_hi) & (vc >= c_lo) & (vc <= c_hi))
    block[vr[vertex].astype(np.intp) - r_lo, vc[vertex].astype(np.intp) - c_lo] = True
    return r_lo, c_lo, block


def _polygon_mask(rows, cols, shape) -> np.ndarray:
    """Boolean (H, W) mask of the pixel centres inside a polygon; see _polygon_block."""
    out = np.zeros(shape, dtype=bool)
    found = _polygon_block(rows, cols, shape)
    if found is not None:
        r0, c0, block = found
        out[r0:r0 + block.shape[0], c0:c0 + block.shape[1]] = block
    return out


def build_rs(
    ct: CTVolume,
    rs_files: list,
    contours: dict[str, dict[float, list]],
    query: list[str] | None = None,
    closing_iterations: int = 0,
    log: dict | None = None,
) -> StructureSet:

    log = {} if log is None else log      # to_tensor passes the log select_structures wrote to
    if not rs_files:
        raise ValueError("no RTSTRUCT loaded (include RS in the objects to load, e.g. --rt_objects CT RS RD RP)")
    available, skipped = _scan_rois(rs_files)
    H, W, Z  = ct.volume.shape
    x0, y0   = ct.meta["origin_xy"]
    dx, dy   = ct.spacing[0], ct.spacing[1]
    slice_z  = ct.meta["slice_locations"]

    masks: dict[str, np.ndarray] = {}

    for name, contour in contours.items():
        # (Z, W, H) in C order is (H, W, Z) in Fortran order: the transposed view below
        # needs no copy and is already in the memory order NIfTI files use
        slices = np.zeros((Z, W, H), dtype=bool)

        for k, z in enumerate(slice_z):
            for polygon_data in contour.get(z, []):
                pts  = np.asarray(polygon_data, dtype=float).reshape(-1, 3)
                cols = (pts[:, 0] - x0) / dx      # sub-pixel, no rounding
                rows = (pts[:, 1] - y0) / dy
                found = _polygon_block(rows, cols, (H, W))   # pixel centres inside
                if found is not None:             # even-odd: nested contours become holes
                    r0, c0, block = found
                    slices[k, c0:c0 + block.shape[1], r0:r0 + block.shape[0]] ^= block.T

        mask = slices.transpose(2, 1, 0)          # (H, W, Z) view, Fortran-ordered

        if closing_iterations > 0:                # iterations=0 means "until convergence" in scipy
            pad = closing_iterations + 1
            padded = np.pad(mask, pad, mode="edge")
            mask = binary_closing(
                padded,
                structure=None,
                iterations=closing_iterations,
            )[pad:-pad, pad:-pad, pad:-pad]

        masks[name] = mask

    masks = {_DICOM_TO_CANONICAL.get(name, name): mask for name, mask in masks.items()}

    for combined, (left, right) in BILATERAL_COMBINED.items():
        if combined in masks:
            _record(log, "warnings",
                f"'{combined}' split into '{left}' and '{right}' — masks will be "
                f"identical (no true anatomical split available from a single "
                f"combined contour)."
            )
            masks[left]  = masks.pop(combined).copy()
            masks[right] = masks[left].copy()

    _apply_derived_structures(masks, log)  # PTV_Total, Larynx, PCM_Total

    if query is not None:
        queried_canonical: set[str] = set()
        for name in query:
            if name in BILATERAL_PAIRS:
                queried_canonical.update(BILATERAL_PAIRS[name])
            else:
                queried_canonical.add(name)

        all_components = {c for comps in DERIVED_STRUCTURES.values() for c in comps}
        for name in all_components - queried_canonical:
            masks.pop(name, None)

    _build_normal_tissue(masks, log)       # Body - PTVs, always attempted

    masks = {                              # sort
        k: masks[k] for k in STRUCTURE_ORDER if k in masks
    } | {
        k: masks[k] for k in masks if k not in STRUCTURE_ORDER
    }

    return StructureSet(
        masks=masks,
        spacing=ct.spacing,
        available=available,
        resolved=list(masks.keys()),
        meta={
            "shape": (H, W, Z),
            "closing_iterations": closing_iterations,
            "warnings":     log.get("warnings", []),
            "not_found":    log.get("not_found", []),
            "derived":      log.get("derived", []),
            "skipped_rois": skipped,
        },
    )

#%%

"""
After building masks, they are mapped to channel numbers. Some structures are inherently more
useful than others. Based on this, a prioritization is made. The following file may be altered
according to the user's wishes.
"""

STRUCTURE_ORDER: list[str] = [
    # Body and derived
    "Body", "NormalTissue",

    # Targets
    "PTV_High", "PTV_Low", "PTV_Total",

    # Major salivary glands
    "Parotid_L", "Parotid_R", "Parotid",
    "Submandibular_L", "Submandibular_R", "Submandibular",
    "Sublingual",

    # Swallowing / pharynx
    "OralCavity", "Lips",
    "Pharynx",
    "PCM_S", "PCM_M", "PCM_I", "PCM_Total",
    "Cricopharynx",
    "LarynxUpper", "LarynxLower", "Larynx",
    "Esophagus", "U_EsophSphinc",

    # Spinal / neural axis
    "SpinalCord", "Brainstem", "Brain",

    # Neck / thorax
    "Thyroid", "Trachea", "Mandible",

    # Cranial OARs
    "Chiasm",
    "OpticNerve_L", "OpticNerve_R", "OpticNerve",
    "Eye_L", "Eye_R", "Eye",
    "Lens_L", "Lens_R", "Lens",
    "LacrimalGland_L", "LacrimalGland_R", "LacrimalGland",
    "PituitaryGland",
    "Hippocampus_L", "Hippocampus_R", "Hippocampus",
    "Cochlea_L", "Cochlea_R", "Cochlea",

    # Other
    "Lung",
]

#%%

"""
RTPlan builder helper functions
"""

def _device_positions(bdp_seq, device_type: str) -> list | None:
    for item in bdp_seq:
        if getattr(item, "RTBeamLimitingDeviceType", "") == device_type:
            return list(item.LeafJawPositions)
    return None

def mlc_to_binary_image_variable_width(bank_a, bank_b, leaf_boundaries,
                                       jaw_x=None, jaw_y=None, pixel_size=1.0):
    bank_a     = np.array(bank_a)
    bank_b     = np.array(bank_b)
    boundaries = np.array(leaf_boundaries)

    n_leaves = len(bank_a)
    if len(boundaries) != n_leaves + 1:
        raise ValueError("Leaf boundaries length must be num_leaves + 1")

    if jaw_x is None:
        jaw_x = (min(bank_a), max(bank_b))

    height_mm = boundaries[-1] - boundaries[0]
    width_mm  = jaw_x[1] - jaw_x[0]
    ny = int(np.ceil(height_mm / pixel_size))
    nx = int(np.ceil(width_mm  / pixel_size))

    aperture_img = np.zeros((ny, nx), dtype=np.uint8)

    for i in range(n_leaves):
        y_start_px = int(np.floor((boundaries[i]     - boundaries[0]) / pixel_size))
        y_end_px   = int(np.ceil( (boundaries[i + 1] - boundaries[0]) / pixel_size))
        x_start_px = max(0,  int(np.floor((bank_a[i] - jaw_x[0]) / pixel_size)))
        x_end_px   = min(nx, int(np.ceil( (bank_b[i] - jaw_x[0]) / pixel_size)))

        if x_end_px > x_start_px:
            aperture_img[y_start_px:y_end_px, x_start_px:x_end_px] = 1

    if jaw_y is not None:
        y0 = int(np.floor((jaw_y[0] - boundaries[0]) / pixel_size))
        y1 = int(np.ceil( (jaw_y[1] - boundaries[0]) / pixel_size))
        aperture_img[:max(0, y0), :] = 0
        aperture_img[min(ny, y1):, :] = 0

    return aperture_img

#%%

"""
RTPlan builder functions
"""

def _beam_technique(beam) -> str:
    """
    "VMAT"           gantry rotates during the beam and the MLC moves
    "conformal arc"  gantry rotates, MLC does not move
    "IMRT"           static gantry, MLC moves between control points (step-and-shoot or
                     sliding window; field-in-field plans also end up here)
    "static"         static gantry, one MLC shape (3D-CRT field)
    """
    cps = beam.ControlPointSequence
    angles = {round(float(cp.GantryAngle), 3) for cp in cps if "GantryAngle" in cp}
    rotation = str(getattr(cps[0], "GantryRotationDirection", "NONE")).upper()
    arc = rotation in ("CW", "CC") or len(angles) > 1
    shapes = {tuple(round(float(v), 3) for v in pos) for cp in cps
              if (pos := _device_positions(getattr(cp, "BeamLimitingDevicePositionSequence", []), "MLCX"))
              is not None}
    moving = len(shapes) > 1
    if arc:
        return "VMAT" if moving else "conformal arc"
    return "IMRT" if moving else "static"

def treatment_beams(rp) -> list:
    """
    The beams that deliver dose: TreatmentDeliveryType TREATMENT (or absent, which DICOM
    treats as TREATMENT). Setup and imaging beams (SETUP, e.g. CBCT or orthogonal setup
    fields) carry no MLC and no dose, and are left out of the conversion.
    """
    return [b for b in getattr(rp, "BeamSequence", [])
            if str(getattr(b, "TreatmentDeliveryType", "TREATMENT") or "TREATMENT").upper() == "TREATMENT"]

def plan_technique(rp) -> tuple[str, list[str]]:
    """
    Delivery technique of an RTPLAN dataset from its treatment beams: "VMAT", "IMRT",
    "3D-CRT", "conformal arc", or "mixed (...)". Returns (technique, per-beam techniques).
    """
    beams = treatment_beams(rp)
    per_beam = [_beam_technique(b) for b in beams]
    kinds = sorted(set(per_beam))
    if not kinds:
        return "none", per_beam
    if len(kinds) == 1:
        return {"static": "3D-CRT"}.get(kinds[0], kinds[0]), per_beam
    return "mixed (" + ", ".join(f"{per_beam.count(k)} {k}" for k in kinds) + ")", per_beam


def _beam_meterset(rp) -> dict[int, float]:
    """BeamNumber -> BeamMeterset (MU per fraction) from the first fraction group."""
    out = {}
    for ref in getattr(rp.FractionGroupSequence[0], "ReferencedBeamSequence", []):
        if "BeamMeterset" in ref and ref.BeamMeterset is not None:
            out[int(ref.ReferencedBeamNumber)] = float(ref.BeamMeterset)
    return out

def build_rp(rp_files: list) -> TreatmentPlan:
    rp        = rp_files[0]
    fractions = int(rp.FractionGroupSequence[0].NumberOfFractionsPlanned)
    beams     = treatment_beams(rp)                  # setup/imaging beams are skipped
    n_beams   = len(beams)
    if not beams:
        raise ValueError("RP has no treatment beams (only setup or imaging beams)")
    n_beams   = len(beams)

    jaw_x_list:    list[np.ndarray] = []
    jaw_y_list:    list[np.ndarray] = []
    mlcx_list:     list[np.ndarray] = []
    mlc_boundaries = None

    gantry_list:   list[np.ndarray] = []
    weight_list:   list[np.ndarray] = []
    mu_list:       list[float] = []
    rotation:      list[str] = []
    meterset_by_beam = _beam_meterset(rp)

    for beam in beams:
        n_cps = len(beam.ControlPointSequence)
        cp0   = beam.ControlPointSequence[0]
        bdps0 = cp0.BeamLimitingDevicePositionSequence

        jaw_x_list.append(np.array(_device_positions(bdps0, "ASYMX"), dtype=float))
        jaw_y_list.append(np.array(_device_positions(bdps0, "ASYMY"), dtype=float))

        if mlc_boundaries is None:
            for dev in beam.BeamLimitingDeviceSequence:
                if dev.RTBeamLimitingDeviceType == "MLCX":
                    mlc_boundaries = np.array(dev.LeafPositionBoundaries, dtype=float)
                    break

        n_leaves_total = len(_device_positions(bdps0, "MLCX"))
        mlcx = np.zeros((n_cps, n_leaves_total))

        if "GantryAngle" not in cp0:
            raise ValueError(f"Beam {getattr(beam, 'BeamNumber', '?')}: no GantryAngle at the first control point")
        gantry = np.empty(n_cps)
        weights = np.empty(n_cps)
        for i, cp in enumerate(beam.ControlPointSequence):
            gantry[i] = float(cp.GantryAngle) if "GantryAngle" in cp else gantry[i - 1]
            if "CumulativeMetersetWeight" not in cp or cp.CumulativeMetersetWeight is None:
                raise ValueError(f"Beam {getattr(beam, 'BeamNumber', '?')}: control point {i} has no "
                                 f"CumulativeMetersetWeight")
            weights[i] = float(cp.CumulativeMetersetWeight)
        final = float(getattr(beam, "FinalCumulativeMetersetWeight", None) or weights[-1])
        if final <= 0:
            raise ValueError(f"Beam {getattr(beam, 'BeamNumber', '?')}: FinalCumulativeMetersetWeight {final}")
        gantry_list.append(gantry)
        weight_list.append(weights / final)
        number = int(getattr(beam, "BeamNumber", -1))
        if number not in meterset_by_beam:
            raise ValueError(f"Beam {number}: no BeamMeterset in the fraction group (MU unknown)")
        mu_list.append(meterset_by_beam[number])
        rotation.append(str(getattr(cp0, "GantryRotationDirection", "NONE")).upper())

        for i, cp in enumerate(beam.ControlPointSequence):
            positions = _device_positions(cp.BeamLimitingDevicePositionSequence, "MLCX")
            if positions is not None:
                mlcx[i, :] = positions
            elif i > 0:
                mlcx[i, :] = mlcx[i - 1, :]
        mlcx_list.append(mlcx)

    global_jaw_x = (
        min(jx[0] for jx in jaw_x_list),
        max(jx[1] for jx in jaw_x_list),
    )

    # n_cps      = len(beams[0].ControlPointSequence)
    n_leaves   = n_leaves_total // 2

    ny_ap = int(np.ceil((mlc_boundaries[-1] - mlc_boundaries[0]) / 1.0))
    nx_ap = int(np.ceil((global_jaw_x[1] - global_jaw_x[0]) / 1.0))

    max_n_cps = max(mlcx.shape[0] for mlcx in mlcx_list)
    def _pad(rows):                       # repeat each beam's last control point
        return np.stack([np.r_[r, np.full(max_n_cps - len(r), r[-1])] for r in rows])

    technique, beam_techniques = plan_technique(rp)

    apertures   = np.zeros((n_beams, ny_ap, nx_ap, max_n_cps), dtype=np.uint8)
    mlc_pos_arr = np.zeros((n_beams, max_n_cps, 2, n_leaves))

    for f, mlcx in enumerate(mlcx_list):
        for cp, positions in enumerate(mlcx):
            # LeafJawPositions lists all bank A (-x side) leaves, then all bank B
            bank_a, bank_b = positions.reshape(2, n_leaves)
            mlc_pos_arr[f, cp] = bank_a, bank_b
            apertures[f, :, :, cp] = mlc_to_binary_image_variable_width(
                bank_a, bank_b,
                mlc_boundaries, global_jaw_x, jaw_y=jaw_y_list[f], pixel_size=1.0,
            )

    return TreatmentPlan(
        fractions=fractions,
        n_beams=n_beams,
        jaw_x=jaw_x_list,
        jaw_y=jaw_y_list,
        mlc_positions=mlc_pos_arr,
        mlc_boundaries=mlc_boundaries,
        apertures=apertures,
        meta={"n_control_points": max_n_cps, "n_leaves": n_leaves,
              "control_points_per_beam": [int(m.shape[0]) for m in mlcx_list],
              "technique": technique, "gantry_rotation_direction": rotation,
              "setup_beams_skipped": len(getattr(rp, "BeamSequence", [])) - n_beams},
        gantry_angles=_pad(gantry_list),
        meterset_weights=_pad(weight_list),
        beam_meterset=np.array(mu_list, dtype=float),
    )

#%%

"""
Final wrapper
"""

def _treatment_beams(rp) -> int:
    """Number of treatment beams in a plan (setup beams and the like are not counted)."""
    # return sum(1 for b in getattr(rp, "BeamSequence", [])
    #            if str(getattr(b, "TreatmentDeliveryType", "TREATMENT")).upper() == "TREATMENT")
    return len(treatment_beams(rp))

def _describe_plan(rp) -> str:
    return f"'{getattr(rp, 'RTPlanLabel', '?')}' ({plan_technique(rp)[0]}, {_treatment_beams(rp)} treatment beams)"

def select_plan(rp_files: list, rd_files: list | None = None, rule: str = "first") -> tuple[list, list, dict]:
    """
    Choose one plan when a patient has several, and the dose that belongs to it.

    rule
        "first"     the first plan in file order (RT2Tensor's behaviour without a rule)
        "beams=N"   the plan with exactly N treatment beams (setup beams not counted)
        "label=TXT" the plan whose RTPlanLabel contains TXT (case-insensitive)
    The dose is the RTDOSE whose ReferencedRTPlanSequence refers to the chosen plan. With
    rule "first" and no referencing dose, the first dose is used as before; with any other
    rule a dose must refer to the chosen plan.

    Returns ([plan], [dose] or [], info) and raises ValueError when no plan or more than one
    plan matches, or no dose belongs to the chosen plan.
    """
    rd_files = list(rd_files or [])
    rule = str(rule).strip()
    if rule.isdigit():
        rule = f"beams={rule}"
    if not rp_files:
        raise ValueError(f"plan rule '{rule}' needs the RTPLAN files (include RP in the objects to load)")
    if rule == "first":
        matches = list(rp_files[:1])
    elif rule.startswith("beams="):
        n = int(rule.split("=", 1)[1])
        matches = [rp for rp in rp_files if _treatment_beams(rp) == n]
    elif rule.startswith("label="):
        text = rule.split("=", 1)[1].lower()
        matches = [rp for rp in rp_files if text in str(getattr(rp, "RTPlanLabel", "")).lower()]
    else:
        raise ValueError(f"unknown plan rule '{rule}' (use first, beams=N or label=TEXT)")
    if len(matches) != 1:
        plans = ", ".join(_describe_plan(rp) for rp in rp_files)
        raise ValueError(f"{'no plan' if not matches else f'{len(matches)} plans'} match '{rule}' "
                         f"(plans: {plans})")
    rp = matches[0]
    uid = str(rp.SOPInstanceUID)

    referencing = [rd for rd in rd_files
                   if any(str(getattr(item, "ReferencedSOPInstanceUID", "")) == uid
                          for item in getattr(rd, "ReferencedRTPlanSequence", []))]
    if len(referencing) > 1:
        raise ValueError(f"{len(referencing)} RTDOSE files refer to plan {_describe_plan(rp)}")
    if referencing:
        doses = referencing
    elif not rd_files:
        doses = []
    elif rule == "first":
        doses = rd_files[:1]                          # no references in the files: as before
    else:
        raise ValueError(f"no RTDOSE refers to the selected plan {_describe_plan(rp)}")

    info = {"rule": rule, "n_plans": len(rp_files), "plan_label": str(getattr(rp, "RTPlanLabel", "")),
            "plan_uid": uid, "treatment_beams": _treatment_beams(rp), "technique": plan_technique(rp)[0],
            "dose_uid": str(doses[0].SOPInstanceUID) if doses else None,
            "dose_by_reference": bool(referencing)}
    return [rp], doses, info


def to_tensor(ct_files, rs_files, rd_files=None, rp_files=None,
          query=None, *, resample_to, plan: str = "first"):
    """
    Build CT, dose, structure masks and treatment plan from DICOM files.

    Parameters
    ----------
    plan : rule for patients with several plans, see select_plan(): "first" (default),
        "beams=N" or "label=TEXT". The dose that belongs to the chosen plan is used; the
        choice is recorded in rp.meta["selection"] and rd.meta["selection"].
    resample_to : "rd" | "ct" | None
        "rd"  — CT and masks resampled to RD grid
        "ct"  — RD resampled to CT grid (default when RD is optional)
        None  — no resampling, all outputs in their native grids
    """

    if not rs_files:
        raise ValueError("no RTSTRUCT loaded (include RS in the objects to load, e.g. --rt_objects CT RS RD RP)")

    log      = {}                     # messages end up in rs.meta, nothing is printed
    ct       = build_ct(ct_files)
    resolved = select_structures(rs_files, query, log=log)
    contours = get_contour_data(ct_files, rs_files, resolved)
    rs       = build_rs(ct, rs_files, contours, query=query, log=log)
    selection = None
    if rp_files:
        rp_files, rd_files, selection = select_plan(rp_files, rd_files, plan)
    elif plan != "first":
        raise ValueError(f"plan rule '{plan}' needs the RTPLAN files (include RP in the objects to load)")
    rd       = build_rd(rd_files) if rd_files else None
    rp       = build_rp(rp_files) if rp_files else None
    for obj in (rd, rp):
        if obj is not None and selection is not None:
            obj.meta["selection"] = selection

    if resample_to == "rd":
        if rd is None:
            raise ValueError("resample_to='rd' requested but no RD files provided.")
        rs = resample_masks(rs, source=ct, target=rd)
        ct = resample(ct, target=rd)
    elif resample_to == "ct":
        if rd is not None:
            rd = resample(rd, target=ct)
    elif resample_to is not None:
        raise ValueError(f"resample_to must be 'rd', 'ct', or None. Got: {resample_to}")

    return ct, rs, rd, rp


#%%

"""
Reverse conversion: voxelized outputs back to DICOM-RT (inverse of to_tensor)

to_dicom() turns arrays on any RT2Tensor grid (CT grid, RD grid, or a model's
output grid, described by a CTVolume/DoseVolume or a NIfTI/RAS affine) back
into in-memory pydicom datasets; save_dicom() writes them to disk.

  CT : the original CT series is copied as a template and its pixel values are
       replaced (e.g. converted or generated HU). Geometry, orientation and
       acquisition tags are kept.
  RS : new structure set; contours on every CT slice they cover.
  RD : new dose grid, in the CT's orientation (as a TPS would export it).
  RP : the original plan is copied as a template and only the MLC/jaw
       positions (and number of fractions) are overwritten. Beams, control
       points, machine and meterset are kept, so the TPS must re-check
       deliverability and recalculate dose/MU.

Every object gets new SOP/Series Instance UIDs, is labelled as automatically
generated research data, and RS/RP are UNAPPROVED. Patient, study and frame of
reference always come from the original CT.

Conventions: masks are sampled onto the CT grid (nearest neighbour, in physical
space) before contouring; contours are traced with marching squares at
half-pixel positions, so rasterizing them again with build_rs() (pixel-centre
rule, even-odd holes) reproduces the mask exactly.
"""

import copy as _copy

from scipy.ndimage import map_coordinates as _map_coordinates
from skimage import measure as _measure
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence as _DicomSequence
from pydicom.dataelem import RawDataElement as _RawDataElement
from pydicom.tag import Tag as _Tag
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

_RT_STRUCT_STORAGE = "1.2.840.10008.5.1.4.1.1.481.3"
_RT_DOSE_STORAGE   = "1.2.840.10008.5.1.4.1.1.481.2"
_STUDY_MANAGEMENT  = "1.2.840.10008.3.1.2.3.1"     # retired, but what TPSs write and expect
RESEARCH_LABEL     = "RT2Tensor research output - not for clinical use"
_LPS_TO_RAS        = np.diag([-1.0, -1.0, 1.0])     # its own inverse

_PATIENT_STUDY_KEYWORDS = (
    "PatientName", "PatientID", "PatientBirthDate", "PatientSex",
    "StudyInstanceUID", "StudyDate", "StudyTime", "StudyID",
    "AccessionNumber", "ReferringPhysicianName", "StudyDescription",
)
_DEFAULT_COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255),
    (255, 0, 255), (255, 128, 0), (128, 0, 255), (0, 128, 255), (128, 255, 0),
]
_FILE_PREFIX = {"CT": "CT", "RTSTRUCT": "RS", "RTDOSE": "RD", "RTPLAN": "RP"}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def load_nifti_with_affine(path) -> tuple[np.ndarray, np.ndarray]:
    """Array and RAS affine of a NIfTI file (e.g. a model prediction or an RT2Tensor output)."""
    img = nib.load(str(path))
    return np.asarray(img.dataobj), img.affine


def _ds_values(values, decimals: int = 4) -> list[str]:
    # DS values are limited to 16 characters; 4 decimals keeps sub-micron precision.
    return [f"{float(v):.{decimals}f}" for v in values]


def _raw_ds(tag: int, values: list[str]) -> _RawDataElement:
    """
    A DS element from ready-made strings, written to file exactly as given. Setting
    the value the usual way makes pydicom create one DS object per number, which for
    the contours of a clinical structure set took longer than the rest of the reverse
    conversion; the file comes out byte for byte the same.
    """
    raw = "\\".join(values).encode("ascii")
    if len(raw) % 2:
        raw += b" "                                       # DICOM values have even length
    return _RawDataElement(_Tag(tag), "DS", len(raw), raw, 0, False, True)


def _now() -> tuple[str, str]:
    now = datetime.now()
    return now.strftime("%Y%m%d"), now.strftime("%H%M%S")


def _new_rt_dataset(sop_class: str, modality: str, ref, series_description: str) -> FileDataset:
    """Empty RT object carrying the patient/study identity of `ref` (a CT slice)."""
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SpecificCharacterSet = getattr(ref, "SpecificCharacterSet", "ISO_IR 100")
    ds.InstanceCreationDate, ds.InstanceCreationTime = _now()
    ds.SOPClassUID = sop_class
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    for kw in _PATIENT_STUDY_KEYWORDS:
        setattr(ds, kw, ref.data_element(kw).value if kw in ref else "")
    ds.Modality = modality
    ds.SeriesInstanceUID = generate_uid()
    ds.SeriesNumber = 999
    ds.SeriesDescription = series_description
    ds.SeriesDate, ds.SeriesTime = ds.InstanceCreationDate, ds.InstanceCreationTime
    ds.Manufacturer = "RT2Tensor"
    ds.OperatorsName = ""
    return ds



def _rt2tensor_version() -> str:
    try:
        from importlib.metadata import version
        return version("rt2tensor")
    except Exception:
        return "unknown"


_EQUIPMENT_PURPOSE = {"modifying":  ("109103", "Modifying Equipment"),
                      "processing": ("109102", "Processing Equipment")}


def _equipment_item(manufacturer, model, software, purpose: str, description: str) -> Dataset:
    item = Dataset()
    item.Manufacturer = manufacturer
    if model:
        item.ManufacturerModelName = model
    if software:
        item.SoftwareVersions = software
    code = Dataset()
    code.CodeValue, code.CodeMeaning = _EQUIPMENT_PURPOSE[purpose]
    code.CodingSchemeDesignator = "DCM"
    item.PurposeOfReferenceCodeSequence = _DicomSequence([code])
    date, time = _now()
    item.ContributionDateTime = date + time
    item.ContributionDescription = description
    return item


def record_equipment(ds, source=None) -> None:
    """
    Manufacturer of `ds` is whoever produced this instance; the other party is listed in
    ContributingEquipmentSequence (appended to any existing items):
      - Manufacturer RT2Tensor (RS, RD, RP): RT2Tensor model/version; the equipment that made
        `source` (the original object) is added as processing equipment.
      - otherwise (CT template copy keeps the scanner): RT2Tensor is added as modifying equipment.
    """
    items = list(ds.get("ContributingEquipmentSequence", []))
    if str(ds.get("Manufacturer", "")) == "RT2Tensor":
        ds.ManufacturerModelName = "RT2Tensor"
        ds.SoftwareVersions = _rt2tensor_version()
        if source is not None and source.get("Manufacturer"):
            items.append(_equipment_item(str(source.Manufacturer), str(source.get("ManufacturerModelName", "")),
                                         source.get("SoftwareVersions", ""), "processing",
                                         "Created the original object this instance was derived from"))
    else:
        items.append(_equipment_item("RT2Tensor", "RT2Tensor", _rt2tensor_version(), "modifying",
                                     "RT2Tensor reverse conversion: content replaced by converted/generated data"))
    if items:
        ds.ContributingEquipmentSequence = _DicomSequence(items)



def _renew_identity(ds, series_uid: str, series_description: str) -> None:
    """Give a template copy new SOP/Series UIDs, a creation time and the research label."""
    ds.SOPInstanceUID = generate_uid()
    if getattr(ds, "file_meta", None) is None:
        ds.file_meta = FileMetaDataset()
        ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.SeriesInstanceUID = series_uid
    ds.SeriesNumber = 999
    ds.SeriesDescription = series_description
    ds.InstanceCreationDate, ds.InstanceCreationTime = _now()
    ds.SeriesDate, ds.SeriesTime = ds.InstanceCreationDate, ds.InstanceCreationTime


def _ct_reference(ct_files: list):
    """The original CT as RT2Tensor sees it (HFS layout) plus the header of every slice, in grid order."""
    ct = build_ct(ct_files, require_regular=False)   # the reverse writes slice by slice
    by_z = {}
    for ds in ct_files:
        if hasattr(ds, "ImagePositionPatient"):
            by_z.setdefault(round(float(ds.ImagePositionPatient[2]), 3), ds)
    slices = [by_z[round(float(z), 3)] for z in ct.meta["slice_locations"]]
    return ct, slices


def _ct_grid_points(ct: CTVolume):
    """In-plane LPS coordinates of every CT voxel centre (HFS layout) and the slice z positions."""
    H, W, _ = ct.volume.shape
    x0, y0 = ct.meta["origin_xy"]
    dx, dy, _ = ct.spacing
    jj, ii = np.meshgrid(np.arange(W), np.arange(H))
    return x0 + jj * dx, y0 + ii * dy, ct.meta["slice_locations"]

def _separable_index(affine: np.ndarray, ct: CTVolume):
    """
    Fractional source index along each source axis, as a 1-D array over one CT axis, when the
    mapping CT grid -> source grid is axis-aligned (every RT2Tensor grid: diagonal affine, possibly
    with flips or axis swaps). Returns [(ct_axis, idx_1d)] per source axis, or None otherwise.
    """
    inv = np.linalg.inv(affine)
    m, t = inv[:3, :3], inv[:3, 3]
    H, W, _ = ct.volume.shape
    x0, y0 = ct.meta["origin_xy"]
    dx, dy, _ = ct.spacing
    ras = {0: (1, -(x0 + np.arange(W) * dx)),                       # R = -x, along CT columns
           1: (0, -(y0 + np.arange(H) * dy)),                       # A = -y, along CT rows
           2: (2, np.asarray(ct.meta["slice_locations"], float))}   # S =  z, along CT slices
    out, used = [], set()
    for a in range(3):
        nonzero = np.flatnonzero(np.abs(m[a]) > 1e-9)
        if len(nonzero) != 1:
            return None
        ct_axis, values = ras[int(nonzero[0])]
        if ct_axis in used:
            return None
        used.add(ct_axis)
        idx = m[a, nonzero[0]] * values + t[a]
        snapped = np.rint(idx)
        # Snap to whole voxels within 1e-3 voxel: NIfTI stores its affine in float32, so a grid
        # read back from a file is off by up to ~1e-5 voxel and must still count as the same grid.
        # Along z, also within the CT's own deviation from its fitted regular grid (rounded or
        # slightly irregular slice positions), so slice k maps back onto original slice k.
        tol = 1e-3
        if ct_axis == 2 and "slice_grid" in ct.meta:
            tol = min(0.45, tol + ct.meta["slice_grid"]["max_deviation_mm"] * abs(m[a, nonzero[0]]))
        out.append((ct_axis, np.where(np.abs(idx - snapped) < tol, snapped, idx)))
    return out


def _is_same_grid(sep, shape) -> bool:
    """True if the source array already is the CT grid (same axes, no flips, same size)."""
    return sep is not None and all(
        ct_axis == a and len(idx) == shape[a] and np.array_equal(idx, np.arange(shape[a]))
        for a, (ct_axis, idx) in enumerate(sep))


def _along(values: np.ndarray, ct_axis: int) -> np.ndarray:
    shape = [1, 1, 1]
    shape[ct_axis] = -1
    return values.reshape(shape)


def _sample_on_ct_grid(volume: np.ndarray, affine: np.ndarray, ct: CTVolume) -> np.ndarray:
    """Nearest-neighbour sample a (H, W, Z) array with RAS affine at every voxel centre of the CT grid."""
    sep = _separable_index(affine, ct)
    if _is_same_grid(sep, volume.shape):
        return np.array(volume, copy=True)
    if sep is not None:                                    # fast path: one take per axis, no loops
        v, inside = volume, np.ones((1, 1, 1), dtype=bool)
        for a, (ct_axis, idx) in enumerate(sep):
            i = np.rint(idx).astype(int)
            inside = inside & _along((i >= 0) & (i < volume.shape[a]), ct_axis)
            v = np.take(v, np.clip(i, 0, volume.shape[a] - 1), axis=a)
        order = [next(a for a, (c, _) in enumerate(sep) if c == ct_axis) for ct_axis in range(3)]
        return np.where(inside, v.transpose(order), np.zeros((), dtype=volume.dtype))

    x, y, zs = _ct_grid_points(ct)                        # general (oblique) case, slice by slice
    inv = np.linalg.inv(affine)
    src_shape = np.array(volume.shape[:3])
    out = np.zeros(ct.volume.shape, dtype=volume.dtype)
    for k, z in enumerate(zs):
        ras = np.stack([-x, -y, np.full_like(x, float(z))], axis=-1)
        idx = np.rint(ras @ inv[:3, :3].T + inv[:3, 3]).astype(int)
        inside = np.all((idx >= 0) & (idx < src_shape), axis=-1)
        out[..., k][inside] = volume[idx[inside, 0], idx[inside, 1], idx[inside, 2]]
    return out


def _sample_on_ct_grid_linear(volume: np.ndarray, affine: np.ndarray, ct: CTVolume,
                              fill: float) -> np.ndarray:
    """Trilinear version of _sample_on_ct_grid (for HU); points outside the source get `fill`."""
    volume = np.asarray(volume, dtype=np.float64)
    sep = _separable_index(affine, ct)
    if _is_same_grid(sep, volume.shape):
        return volume.copy()
    if sep is not None:                                    # fast path: interpolate axis by axis
        v, outside = volume, np.zeros((1, 1, 1), dtype=bool)
        for a, (ct_axis, idx) in enumerate(sep):
            n = volume.shape[a]
            outside = outside | _along((idx < -0.5) | (idx > n - 0.5), ct_axis)
            idx = np.clip(idx, 0, n - 1)                   # 'nearest' beyond the edge voxels
            i0 = np.minimum(np.floor(idx).astype(int), max(n - 2, 0))
            w = idx - i0
            shape = [1, 1, 1]
            shape[a] = -1
            w = w.reshape(shape)
            v0 = np.take(v, i0, axis=a)
            v1 = np.take(v, np.minimum(i0 + 1, n - 1), axis=a)
            v = v0 * (1 - w) + v1 * w                      # w = 0 or 1 gives the sample exactly
        order = [next(a for a, (c, _) in enumerate(sep) if c == ct_axis) for ct_axis in range(3)]
        return np.where(outside, fill, v.transpose(order))

    x, y, zs = _ct_grid_points(ct)                        # general (oblique) case, slice by slice
    inv = np.linalg.inv(affine)
    out = np.empty(ct.volume.shape, dtype=np.float64)
    shape = np.array(volume.shape[:3])
    for k, z in enumerate(zs):
        ras = np.stack([-x, -y, np.full_like(x, float(z))], axis=-1)
        idx = ras @ inv[:3, :3].T + inv[:3, 3]
        snapped = np.rint(idx)
        idx = np.where(np.abs(idx - snapped) < 1e-3, snapped, idx)      # exact on shared grids (float32 affines)
        outside = np.any((idx < -0.5) | (idx > shape - 0.5), axis=-1)  # beyond the source voxels
        values = _map_coordinates(volume, [idx[..., 0], idx[..., 1], idx[..., 2]], order=1, mode="nearest")
        values[outside] = fill
        out[..., k] = values
    return out


def _remove_collinear(poly: np.ndarray) -> np.ndarray:
    """Drop vertices that lie on a straight line between their neighbours (closed polygon)."""
    if len(poly) <= 3:
        return poly
    a = poly - np.roll(poly, 1, axis=0)
    b = np.roll(poly, -1, axis=0) - poly
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    keep = (np.abs(cross) > 1e-9) | ((a * b).sum(axis=1) < 0)
    return poly[keep] if keep.sum() >= 3 else poly


def _slice_contours(slice_mask: np.ndarray) -> list[np.ndarray]:
    """Closed (row, col) contours of one 2D mask; holes come out as separate nested contours."""
    padded = np.pad(slice_mask.astype(np.uint8), 1)
    contours = []
    for c in _measure.find_contours(padded, 0.5):
        c = c - 1.0
        if np.allclose(c[0], c[-1]):
            c = c[:-1]
        c = _remove_collinear(c)
        if len(c) >= 3:
            contours.append(c)
    return contours


def _grid_affine(grid) -> np.ndarray:
    """NIfTI (RAS) affine of a grid given as a CTVolume/DoseVolume or as a 4x4 affine."""
    if isinstance(grid, (CTVolume, DoseVolume)):
        return _affine_for(grid)
    grid = np.asarray(grid, dtype=float)
    if grid.shape == (4, 4):
        return grid
    raise TypeError("grid must be a CTVolume/DoseVolume (e.g. from to_tensor()) or a 4x4 NIfTI affine.")


def _check_on_grid(array, grid, what: str) -> None:
    """Arrays given with a CTVolume/DoseVolume grid must have that volume's shape."""
    if isinstance(grid, (CTVolume, DoseVolume)) and np.shape(array)[:3] != grid.volume.shape[:3]:
        raise ValueError(
            f"{what} has shape {np.shape(array)[:3]} but the grid is {grid.volume.shape[:3]}; "
            f"pass the volume (or affine) the arrays were produced on."
        )


# --------------------------------------------------------------------------- #
# Object builders (in memory)
# --------------------------------------------------------------------------- #
def hu_to_ct_series(hu: np.ndarray, affine: np.ndarray, ct_files: list, *,
                    fill_hu: float = -1024.0,
                    series_description: str = RESEARCH_LABEL) -> list:
    """
    Copy the original CT series and replace its pixel values with `hu` (Hounsfield
    units, (H, W, Z) on the grid described by `affine`). Values are resampled
    (trilinear) onto the original CT grid; points outside `hu` get `fill_hu`.
    Returns a new series (list of datasets) with new UIDs, ImageType DERIVED.
    """
    ref_ct, slices = _ct_reference(ct_files)
    vol = _sample_on_ct_grid_linear(hu, affine, ref_ct, fill=fill_hu)
    flips = ref_ct.meta["flipped_to_hfs_layout"]
    series_uid = generate_uid()

    series = []
    for k, src in enumerate(slices):
        img = vol[:, :, k]
        if flips["rows"]:                       # back to the slice's stored orientation
            img = img[::-1, :]
        if flips["columns"]:
            img = img[:, ::-1]

        ds = _copy.deepcopy(src)
        slope = float(getattr(src, "RescaleSlope", 1.0))
        intercept = float(getattr(src, "RescaleIntercept", 0.0))
        bits = int(getattr(src, "BitsStored", 16))
        signed = int(getattr(src, "PixelRepresentation", 0)) == 1
        lo, hi = (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if signed else (0, 2 ** bits - 1)
        stored = np.clip(np.rint((img - intercept) / slope), lo, hi)
        dtype = np.int16 if signed else np.uint16
        if int(getattr(src, "BitsAllocated", 16)) != 16:
            raise ValueError("Only 16-bit CT pixel data is supported as a template.")

        ds.PixelData = np.ascontiguousarray(stored.astype(dtype)).tobytes()
        ds["PixelData"].VR = "OW"
        ds["PixelData"].is_undefined_length = False
        for kw in ("SmallestImagePixelValue", "LargestImagePixelValue"):
            if kw in ds:
                del ds[kw]
        _renew_identity(ds, series_uid, series_description)
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian   # pixel data written uncompressed
        image_type = list(getattr(src, "ImageType", ["ORIGINAL", "PRIMARY", "AXIAL"]))
        ds.ImageType = ["DERIVED", "SECONDARY"] + image_type[2:]
        ds.DerivationDescription = "RT2Tensor: pixel values replaced by converted/generated HU"
        record_equipment(ds)
        series.append(ds)
    return series


def masks_to_rtstruct(masks: dict, affine: np.ndarray, ct_files: list, *,
                      colors: dict | None = None, interpreted_types: dict | None = None,
                      threshold: float = 0.5, label: str = "RT2Tensor",
                      series_description: str = RESEARCH_LABEL) -> FileDataset:
    """
    New RTSTRUCT (in memory) referencing the CT series `ct_files`.

    masks  : name -> (H, W, Z) array on the grid described by `affine`
             (binary or probability; thresholded at `threshold`)
    affine : NIfTI (RAS) affine of that grid
    """
    ct, slices = _ct_reference(ct_files)
    ref = slices[0]
    x0, y0 = ct.meta["origin_xy"]
    dx, dy, _ = ct.spacing
    zs = ct.meta["slice_locations"]
    colors = dict(colors or {})
    interpreted_types = dict(interpreted_types or {})
    for_uid = str(ref.FrameOfReferenceUID)

    ds = _new_rt_dataset(_RT_STRUCT_STORAGE, "RTSTRUCT", ref, series_description)
    ds.StructureSetLabel = label[:16]
    ds.StructureSetName = label[:64]
    ds.StructureSetDate, ds.StructureSetTime = ds.InstanceCreationDate, ds.InstanceCreationTime
    ds.ApprovalStatus = "UNAPPROVED"

    def image_ref(s):
        item = Dataset()
        item.ReferencedSOPClassUID = s.SOPClassUID
        item.ReferencedSOPInstanceUID = s.SOPInstanceUID
        return item

    series_item = Dataset()
    series_item.SeriesInstanceUID = ref.SeriesInstanceUID
    series_item.ContourImageSequence = _DicomSequence([image_ref(s) for s in slices])
    study_item = Dataset()
    study_item.ReferencedSOPClassUID = _STUDY_MANAGEMENT
    study_item.ReferencedSOPInstanceUID = ref.StudyInstanceUID
    study_item.RTReferencedSeriesSequence = _DicomSequence([series_item])
    for_item = Dataset()
    for_item.FrameOfReferenceUID = for_uid
    for_item.RTReferencedStudySequence = _DicomSequence([study_item])
    ds.ReferencedFrameOfReferenceSequence = _DicomSequence([for_item])

    roi_seq, contour_seq, obs_seq = [], [], []
    for number, (name, mask) in enumerate(masks.items(), start=1):
        binary = np.asarray(mask) > threshold
        on_ct = _sample_on_ct_grid(binary, affine, ct)
        if binary.any() and not on_ct.any():
            raise ValueError(f"'{name}' lies entirely outside the CT field of view "
                             f"(wrong affine or wrong patient?).")

        roi = Dataset()
        roi.ROINumber = number
        roi.ReferencedFrameOfReferenceUID = for_uid
        roi.ROIName = name
        roi.ROIGenerationAlgorithm = "AUTOMATIC"
        roi_seq.append(roi)

        contours = []
        for k in np.flatnonzero(on_ct.any(axis=(0, 1))):
            layer = on_ct[:, :, k]
            rows, cols = np.flatnonzero(layer.any(axis=1)), np.flatnonzero(layer.any(axis=0))
            r0, c0 = rows[0], cols[0]                       # trace only the structure's bounding box
            for poly in _slice_contours(layer[r0:rows[-1] + 1, c0:cols[-1] + 1]):
                poly = poly + (r0, c0)
                pts = np.c_[x0 + poly[:, 1] * dx, y0 + poly[:, 0] * dy, np.full(len(poly), float(zs[k]))]
                c = Dataset()
                c.ContourImageSequence = _DicomSequence([image_ref(slices[k])])
                c.ContourGeometricType = "CLOSED_PLANAR"
                c.NumberOfContourPoints = len(pts)
                c[_CONTOUR_DATA] = _raw_ds(_CONTOUR_DATA, _ds_values(pts.ravel()))
                contours.append(c)

        roi_contour = Dataset()
        roi_contour.ROIDisplayColor = list(colors.get(name, _DEFAULT_COLORS[(number - 1) % len(_DEFAULT_COLORS)]))
        roi_contour.ReferencedROINumber = number
        if contours:
            roi_contour.ContourSequence = _DicomSequence(contours)
        else:
            print(f"WARNING: '{name}' is empty; written without contours.")
        contour_seq.append(roi_contour)

        obs = Dataset()
        obs.ObservationNumber = number
        obs.ReferencedROINumber = number
        obs.RTROIInterpretedType = interpreted_types.get(name, "")
        obs.ROIInterpreter = ""
        obs_seq.append(obs)

    ds.StructureSetROISequence = _DicomSequence(roi_seq)
    ds.ROIContourSequence = _DicomSequence(contour_seq)
    ds.RTROIObservationsSequence = _DicomSequence(obs_seq)
    record_equipment(ds)
    return ds


def dose_to_rtdose(dose: np.ndarray, affine: np.ndarray, ct_files: list, *,
                   template_rd=None, keep_plan_reference: bool = False,
                   dose_summation_type: str = "PLAN", dose_type: str = "PHYSICAL",
                   series_description: str = RESEARCH_LABEL) -> FileDataset:
    """
    New RTDOSE (in memory) from a (H, W, Z) dose array in Gy on the grid described by
    `affine`. The grid is kept (no resampling) and re-expressed in the CT's orientation.
    `template_rd` (original RD, optional) supplies DoseType/DoseSummationType and, only
    if keep_plan_reference=True, the ReferencedRTPlanSequence.
    """
    ref = next(ds for ds in ct_files if hasattr(ds, "ImageOrientationPatient"))
    iop = np.array([float(v) for v in ref.ImageOrientationPatient])
    row_dir, col_dir = iop[:3], iop[3:]
    normal = np.cross(row_dir, col_dir)

    dose = np.asarray(dose, dtype=np.float64)
    steps = [_LPS_TO_RAS @ affine[:3, a] for a in range(3)]     # per-axis step vectors, LPS
    origin = _LPS_TO_RAS @ affine[:3, 3]

    # Array axis 1 (columns) must run along row_dir, axis 0 (rows) along col_dir,
    # axis 2 (frames) along the slice normal; flip axes that run the other way.
    for axis, target in ((1, row_dir), (0, col_dir), (2, normal)):
        length = np.linalg.norm(steps[axis])
        cos = float(np.dot(steps[axis] / length, target))
        if abs(abs(cos) - 1.0) > 1e-3:
            raise ValueError("Dose grid is not aligned with the CT orientation (oblique grids are not supported).")
        if cos < 0:
            dose = np.flip(dose, axis=axis)
            origin = origin + (dose.shape[axis] - 1) * steps[axis]
            steps[axis] = -steps[axis]
    dy, dx, dz = (float(np.linalg.norm(s)) for s in steps)

    if dose.min() < 0:
        if dose.min() < -1e-3 * max(float(dose.max()), 1e-12):
            print(f"WARNING: dose contains negative values (min {dose.min():.4g} Gy); clipped to 0.")
        dose = np.clip(dose, 0, None)

    dmax = float(dose.max())
    scaling = float(f"{(dmax / 2_000_000_000 if dmax > 0 else 1.0):.8e}")
    scaling_text = f"{scaling:.8e}"
    if template_rd is not None and "DoseGridScaling" in template_rd:
        # Reuse the original scaling when the dose still fits in uint32: an unchanged
        # dose then gives back exactly the original stored integers.
        original = float(template_rd.DoseGridScaling)
        if original > 0 and dmax / original < 2**32 - 1:
            scaling, scaling_text = original, str(template_rd.DoseGridScaling)

    # scaling = float(f"{(dmax / 2_000_000_000 if dmax > 0 else 1.0):.8e}")
    frames = np.ascontiguousarray(dose.transpose(2, 0, 1))      # (frames, rows, cols)
    pixels = np.round(frames / scaling).astype(np.uint32)
    n_frames, rows, cols = frames.shape

    ds = _new_rt_dataset(_RT_DOSE_STORAGE, "RTDOSE", ref, series_description)
    ds.FrameOfReferenceUID = ref.FrameOfReferenceUID
    ds.PositionReferenceIndicator = ""
    ds.DoseUnits, ds.DoseType, ds.DoseSummationType = "GY", dose_type, dose_summation_type
    if template_rd is not None:
        if str(template_rd.FrameOfReferenceUID) != str(ref.FrameOfReferenceUID):
            raise ValueError("Template RD frame of reference does not match the CT.")
        ds.DoseType = getattr(template_rd, "DoseType", dose_type)
        ds.DoseSummationType = getattr(template_rd, "DoseSummationType", dose_summation_type)
        if keep_plan_reference and "ReferencedRTPlanSequence" in template_rd:
            ds.ReferencedRTPlanSequence = _copy.deepcopy(template_rd.ReferencedRTPlanSequence)

    ds.ImagePositionPatient = _ds_values(origin)
    ds.ImageOrientationPatient = _ds_values(iop, 6)
    ds.PixelSpacing = _ds_values([dy, dx])                      # (row spacing, column spacing)
    ds.SliceThickness = ""
    ds.NumberOfFrames = n_frames
    ds.FrameIncrementPointer = _Tag(0x3004, 0x000C)
    ds.GridFrameOffsetVector = _ds_values(np.arange(n_frames) * dz)
    # ds.DoseGridScaling = f"{scaling:.8e}"
    ds.DoseGridScaling = scaling_text
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.Rows, ds.Columns = rows, cols
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 32, 32, 31
    ds.PixelRepresentation = 0
    ds.PixelData = pixels.tobytes()
    ds["PixelData"].VR = "OW"
    record_equipment(ds, source=template_rd)
    return ds

def _set_ds(ds, keyword: str, value: float, decimals: int) -> None:
    """Set a DS attribute, but keep the stored string when it already has this value, so
    an unchanged plan comes back byte for byte."""
    if keyword in ds and ds[keyword].value is not None and np.isclose(float(ds[keyword].value), value,
                                                                       rtol=0, atol=10.0 ** -(decimals + 1)):
        return
    setattr(ds, keyword, f"{float(value):.{decimals}f}")

def plan_to_rtplan(plan: TreatmentPlan, rp_template, *, rs_dataset=None,
                   label: str = "RT2Tensor", series_description: str = RESEARCH_LABEL) -> FileDataset:
    """
    Copy the original RTPLAN and overwrite only the MLC (MLCX) positions at every
    control point, the X/Y jaw positions at the first control point of each beam, and
    the number of fractions, from `plan` (same layout as build_rp() returns).
    Beams, control-point structure, machine, energies and meterset are kept, so the
    TPS must re-check deliverability and recalculate dose/MU. New UIDs, UNAPPROVED.
    Control points without an MLCX item in the template (positions carried forward)
    are left untouched.
    """
    rp = _copy.deepcopy(rp_template)
    beams = treatment_beams(rp)                       # setup/imaging beams are kept unchanged
    if plan.n_beams != len(beams):
        raise ValueError(f"Plan has {plan.n_beams} beams, template has {len(beams)} treatment beams.")
    mlc = np.asarray(plan.mlc_positions)                        # (beams, cps, 2, n_leaves)
    n_leaves = mlc.shape[-1]

    for b, beam in enumerate(beams):
        cps = beam.ControlPointSequence
        if len(cps) > mlc.shape[1]:
            raise ValueError(f"Beam {b}: template has {len(cps)} control points, plan has {mlc.shape[1]}.")
        for c, cp in enumerate(cps):
            for item in getattr(cp, "BeamLimitingDevicePositionSequence", []):
                device = getattr(item, "RTBeamLimitingDeviceType", "")
                if device == "MLCX":
                    if len(item.LeafJawPositions) != 2 * n_leaves:
                        raise ValueError(f"Beam {b}: template MLC has {len(item.LeafJawPositions) // 2} "
                                         f"leaf pairs, plan has {n_leaves}.")
                    item.LeafJawPositions = _ds_values(np.r_[mlc[b, c, 0], mlc[b, c, 1]], 3)
                elif c == 0 and device == "ASYMX":
                    item.LeafJawPositions = _ds_values(plan.jaw_x[b], 3)
                elif c == 0 and device == "ASYMY":
                    item.LeafJawPositions = _ds_values(plan.jaw_y[b], 3)

        if plan.gantry_angles is not None:
            angles = np.asarray(plan.gantry_angles)[b]
            for c, cp in enumerate(cps):
                if "GantryAngle" in cp:
                    _set_ds(cp, "GantryAngle", angles[c] % 360.0, 2)
                elif not np.isclose(angles[c], angles[c - 1], atol=1e-3):
                    raise ValueError(f"Beam {b}: plan changes the gantry angle at control point {c}, "
                                     f"where the template beam has none (static beam)")
        if plan.meterset_weights is not None:
            final = float(getattr(beam, "FinalCumulativeMetersetWeight", None)
                          or cps[-1].CumulativeMetersetWeight)
            weights = np.asarray(plan.meterset_weights)[b]
            if np.any(np.diff(weights[:len(cps)]) < -1e-9):
                raise ValueError(f"Beam {b}: cumulative meterset weights decrease")
            for c, cp in enumerate(cps):
                _set_ds(cp, "CumulativeMetersetWeight", weights[c] * final, 6)

    if plan.beam_meterset is not None:
        refs = {int(r.ReferencedBeamNumber): r
                for r in rp.FractionGroupSequence[0].ReferencedBeamSequence}
        for b, beam in enumerate(beams):
            ref = refs.get(int(beam.BeamNumber))
            if ref is None:
                raise ValueError(f"Beam {b}: no entry in the template's fraction group for its MU")
            _set_ds(ref, "BeamMeterset", float(np.asarray(plan.beam_meterset)[b]), 4)

    rp.FractionGroupSequence[0].NumberOfFractionsPlanned = int(plan.fractions)

    _renew_identity(rp, generate_uid(), series_description)
    rp.Manufacturer = "RT2Tensor"
    record_equipment(rp, source=rp_template)
    rp.RTPlanLabel = label[:16]
    rp.RTPlanName = label[:64]
    rp.RTPlanDescription = series_description
    rp.RTPlanDate, rp.RTPlanTime = rp.InstanceCreationDate, rp.InstanceCreationTime
    rp.ApprovalStatus = "UNAPPROVED"
    for kw in ("ReviewDate", "ReviewTime", "ReviewerName"):
        if kw in rp:
            del rp[kw]
    if rs_dataset is not None:
        ref = Dataset()
        ref.ReferencedSOPClassUID = rs_dataset.SOPClassUID
        ref.ReferencedSOPInstanceUID = rs_dataset.SOPInstanceUID
        rp.ReferencedStructureSetSequence = _DicomSequence([ref])
    if "ReferencedDoseSequence" in rp:
        del rp.ReferencedDoseSequence
    return rp


# --------------------------------------------------------------------------- #
# Final wrapper and saving
# --------------------------------------------------------------------------- #

_ROI_CODING_MODULE = ("CodingSchemeIdentificationSequence", "ContextGroupIdentificationSequence",
                      "MappingResourceIdentificationSequence")


def _match_original_rois(names, rs_template) -> dict:
    """New ROI name -> ROINumber in the original RTSTRUCT: exact name, then case-insensitive,
    then an original name that aliases.json harmonizes to the new name."""
    canonical = {k.lower(): v.lower() for k, v in _DICOM_TO_CANONICAL.items()}
    originals = {int(r.ROINumber): str(r.ROIName) for r in rs_template.StructureSetROISequence}
    tests = (lambda o, n: o == n,
             lambda o, n: o.lower() == n.lower(),
             lambda o, n: canonical.get(o.lower()) == n.lower())
    out = {}
    for name in names:
        for test in tests:
            hit = next((num for num, o in originals.items() if test(o, name)), None)
            if hit is not None:
                out[name] = hit
                break
    return out


def copy_roi_metadata(rs, rs_template) -> list[str]:
    """
    Carry over what the TPS stored about each ROI from the original RTSTRUCT, for ROIs that
    have an original (see _match_original_rois): display colour, RTROIInterpretedType,
    ROIObservationLabel (set to the new name) and RTROIIdentificationCodeSequence, plus the
    coding-scheme sequences those codes refer to and the TPS's RTReferencedStudySequence
    SOP class. Contours, names and numbering stay as built. Returns the matched names.
    """
    names = {int(r.ROINumber): str(r.ROIName) for r in rs.StructureSetROISequence}
    matches = _match_original_rois(names.values(), rs_template)
    contour_t = {int(rc.ReferencedROINumber): rc for rc in getattr(rs_template, "ROIContourSequence", [])}
    obs_t = {int(o.ReferencedROINumber): o for o in getattr(rs_template, "RTROIObservationsSequence", [])}

    for rc in rs.ROIContourSequence:
        t = contour_t.get(matches.get(names[int(rc.ReferencedROINumber)]))
        if t is not None and "ROIDisplayColor" in t:
            rc.ROIDisplayColor = list(t.ROIDisplayColor)

    for obs in rs.RTROIObservationsSequence:
        name = names[int(obs.ReferencedROINumber)]
        t = obs_t.get(matches.get(name))
        if t is None:
            continue
        if t.get("RTROIInterpretedType"):
            obs.RTROIInterpretedType = t.RTROIInterpretedType
        if "ROIObservationLabel" in t:
            obs.ROIObservationLabel = name[:16]          # VR SH: at most 16 characters
        if "RTROIIdentificationCodeSequence" in t:
            obs.RTROIIdentificationCodeSequence = _copy.deepcopy(t.RTROIIdentificationCodeSequence)

    if any("RTROIIdentificationCodeSequence" in o for o in rs.RTROIObservationsSequence):
        for keyword in _ROI_CODING_MODULE:
            if keyword in rs_template:
                setattr(rs, keyword, _copy.deepcopy(rs_template[keyword].value))

    try:
        study_t = rs_template.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0]
        study = rs.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0]
        if study_t.get("ReferencedSOPClassUID"):
            study.ReferencedSOPClassUID = study_t.ReferencedSOPClassUID
    except (AttributeError, IndexError):
        pass
    return sorted(matches)

def to_dicom(ct_files, ct=None, masks=None, dose=None, plan=None,
             rd_files=None, rp_files=None, query=None, *, rs_files=None,
             grid=None, dose_grid=None, keep_plan_reference=False, label="RT2Tensor"):
    """
    Build DICOM-RT objects from voxelized outputs. Inverse of to_tensor().

    Parameters
    ----------
    ct_files  : original CT datasets of the patient. Required: patient, study and
                frame of reference come from here, and the CT series is the template
                for a new CT and the reference for new contours.
    ct        : (H, W, Z) HU array or CTVolume -> new CT series (template copy of the
                original with these pixel values). Optional.
    masks     : dict name -> (H, W, Z) array, or a StructureSet -> new RTSTRUCT. Optional.
    dose      : (H, W, Z) array in Gy, or a DoseVolume -> new RTDOSE. Optional.
    plan      : TreatmentPlan (as from build_rp) -> RTPLAN; requires rp_files. Optional.
    rd_files  : original RTDOSE, template for DoseType/DoseSummationType (and plan
                reference if keep_plan_reference=True). Optional.
    rp_files  : original RTPLAN, template for the new plan. Required with `plan`.
    rs_files  : original RTSTRUCT. Optional; for ROIs with an original (same name, any case,
                or an alias of it) colour, interpreted type and identification codes are
                copied (see copy_roi_metadata).
    query     : structure names to write (default: all masks).
    grid      : grid the ct/masks arrays live on: the CTVolume or DoseVolume returned
                by to_tensor(), or a 4x4 NIfTI affine. Defaults to `ct` if that is a CTVolume.
    dose_grid : grid of the dose if it differs (default: the DoseVolume itself, else `grid`).

    Returns
    -------
    (ct, rs, rd, rp) — ct is a list of datasets (one per slice), the others single
    datasets; None for anything not requested. Use save_dicom() to write them.
    If a new CT is built, the new RTSTRUCT references it; otherwise the original CT.
    """
    if not ct_files:
        raise ValueError("ct_files is required: patient, study and frame-of-reference "
                         "metadata are taken from the original CT.")
    if all(x is None for x in (ct, masks, dose, plan)):
        raise ValueError("Nothing to write: provide ct, masks, dose and/or plan.")
    if grid is None and isinstance(ct, CTVolume):
        grid = ct

    def need_grid(what):
        if grid is None:
            raise ValueError(f"{what} given as array(s): pass grid= (the to_tensor() volume or a 4x4 affine).")
        return grid

    ct_out = rs_out = rd_out = rp_out = None

    if ct is not None:
        hu = ct.volume if isinstance(ct, CTVolume) else np.asarray(ct)
        ct_grid = ct if isinstance(ct, CTVolume) else need_grid("ct")
        _check_on_grid(hu, ct_grid, "CT")
        ct_out = hu_to_ct_series(hu, _grid_affine(ct_grid), ct_files)

    reference_ct = ct_out if ct_out is not None else ct_files

    if masks is not None:
        mask_dict = masks.masks if isinstance(masks, StructureSet) else dict(masks)
        if query is not None:
            query = [query] if isinstance(query, str) else list(query)
            missing = [q for q in query if q not in mask_dict]
            if missing:
                raise ValueError(f"Requested structures not in masks: {missing}")
            mask_dict = {q: mask_dict[q] for q in query}
        if mask_dict:
            mask_grid = need_grid("masks")
            for name, m in mask_dict.items():
                _check_on_grid(m, mask_grid, f"Mask '{name}'")
            rs_out = masks_to_rtstruct(mask_dict, _grid_affine(mask_grid), reference_ct, label=label)
            if rs_files:
                copy_roi_metadata(rs_out, rs_files[0])
            record_equipment(rs_out, source=rs_files[0] if rs_files else None)

    if dose is not None:
        dose_array = dose.volume if isinstance(dose, DoseVolume) else np.asarray(dose)
        if dose_grid is None:
            dose_grid = dose if isinstance(dose, DoseVolume) else need_grid("dose")
        _check_on_grid(dose_array, dose_grid, "Dose")
        if rd_files and len(rd_files) > 1:
            print(f"WARNING: {len(rd_files)} RD files given; using rd_files[0] as template.")
        rd_out = dose_to_rtdose(dose_array, _grid_affine(dose_grid), reference_ct,
                                template_rd=rd_files[0] if rd_files else None,
                                keep_plan_reference=keep_plan_reference)

    if plan is not None:
        if not rp_files:
            raise ValueError("plan given without rp_files: the original RTPLAN is needed as template.")
        if len(rp_files) > 1:
            print(f"WARNING: {len(rp_files)} RP files given; using rp_files[0] as template.")
        rp_out = plan_to_rtplan(plan, rp_files[0], rs_dataset=rs_out, label=label)

    return ct_out, rs_out, rd_out, rp_out


def save_dicom(objects, out_dir) -> list[Path]:
    """
    Write datasets returned by to_dicom() to `out_dir` as CT.<uid>.dcm / RS.<uid>.dcm /
    RD.<uid>.dcm / RP.<uid>.dcm. Accepts a dataset, a list of datasets (e.g. the CT
    series), or a tuple/list mixing both; None entries are skipped.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flat = []
    for obj in (objects if isinstance(objects, (list, tuple)) else [objects]):
        if obj is None:
            continue
        flat.extend(obj if isinstance(obj, (list, tuple)) else [obj])
    paths = []
    previous = pydicom.config.convert_wrong_length_to_UN
    pydicom.config.convert_wrong_length_to_UN = True
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Expected total bytes to be an even multiple")
            for ds in flat:
                prefix = _FILE_PREFIX.get(str(ds.Modality), str(ds.Modality))
                path = out_dir / f"{prefix}.{ds.SOPInstanceUID}.dcm"
                ds.save_as(str(path), enforce_file_format=True)
                paths.append(path)
    finally:
        pydicom.config.convert_wrong_length_to_UN = previous
    return paths

def nifti_to_dicom(patient_dir, ct_files, out_dir, *, structures=None,
                   include_ct=False, include_dose=True, rd_files=None) -> list[Path]:
    """
    Convert one saved RT2Tensor patient folder (ct.nii.gz / masks.nii.gz / dose.nii.gz /
    00-meta.json) back to DICOM via to_dicom() and write the result with save_dicom().
    `structures` selects mask channels (default: all).
    """
    patient_dir = Path(patient_dir)
    meta = json.loads((patient_dir / "00-meta.json").read_text())

    stack, affine = load_nifti_with_affine(patient_dir / "masks.nii.gz")
    channels = meta["masks"]["channels"]
    masks = {name: stack[..., i] for i, name in enumerate(channels)} or None

    hu = None
    if include_ct:
        hu, ct_affine = load_nifti_with_affine(patient_dir / "ct.nii.gz")
        if not np.allclose(ct_affine, affine, atol=1e-4):
            raise ValueError("ct.nii.gz and masks.nii.gz are on different grids.")

    dose = dose_affine = None
    if include_dose and (patient_dir / "dose.nii.gz").exists():
        dose, dose_affine = load_nifti_with_affine(patient_dir / "dose.nii.gz")

    objects = to_dicom(ct_files, ct=hu, masks=masks, dose=dose, rd_files=rd_files,
                       query=structures, grid=affine, dose_grid=dose_affine)
    return save_dicom(objects, out_dir)
