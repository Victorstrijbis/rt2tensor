"""
Standalone synthetic head-and-neck DICOM-RT phantoms (CT + RTSTRUCT + RTDOSE + RTPLAN)
for testing RT2Tensor. Fixed seeds: every run writes byte-identical files.

The anatomy is the random head phantom of the XAI project (synthetic_XAI generator), with
the same parameters, distributions and placement, in millimetres instead of voxels
(1 voxel = 1 mm), so that CT, contours and dose all follow from one exact geometry:

  * head/neck: elliptical cylinder, semi-axes diam*r2 (anterior-posterior) and diam*r1
    (left-right); 0.8x smaller below neck_end. Seen through the original 128 x 128 x 64
    crop, so the head may be cut by the field of view, as in the generator.
  * rod ("mandible"), (2b+1) mm square, from a to 60 mm along the left-right axis, plus
    a sphere ("parotid", radius 13 mm) centred at 60 mm; the pair is rotated by three
    random angles (scipy.ndimage.rotate with reshape=True, reproduced exactly) and placed
    with the generator's offsets (yc, xc, zc). The rod overlaps the sphere, as in the
    generator; the overlap is bone.
  * mirror: left-right flip. Unmirrored the sphere lies on the patient's left (Parotid_L),
    mirrored on the right (Parotid_R).
  * densities -> HU: background -1000, body 0, parotid -100, rod 1000 (density 1 = 1000 HU),
    Gaussian noise 0.03 -> 30 HU, clipped to [-1024, 1000] like the generator's [0, 1].

Added for RT2Tensor (not in the generator): a vertebra (bone ring, contour with a hole) with
the spinal cord in its canal, posterior; two lymph nodes (GTVn: one ROI in separate parts)
on the side opposite the parotid; a 70 Gy dose on the GTVn (a steep Gaussian fall-off around
the segment joining the two nodes plus a broad low-dose bath, so both nodes are covered
and the parotid on the far side gets a few Gy; zero outside the body) on a dose grid covering the whole field of view; and a two-beam
plan with known MLC/jaw positions (plan_mlc()) and its isocentre at the GTVn.

  Structure                 HU    tests
  Body                       0    touches the volume edges (all slices, often the FOV)
  Mandible                1000    contours = exact plane cuts of a rotated box
  Parotid_L / Parotid_R   -100    position, volume, laterality
  Vertebra                 700    contours with a hole
  SpinalCord                40    nested in the hole, every slice
  GTVn                     100    one ROI in separate parts

Cases 1-4 (square pixels) share one anatomy and cases 5-8 (non-square pixels) another, so the
four patient positions show the same phantom; the two anatomies have the parotid on opposite sides.

expected.json lists per case the generator parameters, the parotid sphere and "probes":
points deep inside one tissue with the HU range the converted CT must show there.

Usage:   python make_phantoms.py <out_dir>
Needs:   numpy, pydicom
Output:  <out_dir>/case_0001 ... case_0008 and <out_dir>/expected.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from pydicom import config as pydicom_config
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.tag import Tag
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

CT_STORAGE = "1.2.840.10008.5.1.4.1.1.2"
RTSTRUCT_STORAGE = "1.2.840.10008.5.1.4.1.1.481.3"
RTDOSE_STORAGE = "1.2.840.10008.5.1.4.1.1.481.2"
RTPLAN_STORAGE = "1.2.840.10008.5.1.4.1.1.481.5"
STUDY_MANAGEMENT = "1.2.840.10008.3.1.2.3.1"
DATE, TIME = "20260101", "120000"                            # fixed: reproducible files

# One fixed seed per pixel geometry: cases 1-4 (square pixels, HFS/FFS/HFP/FFP) share one
# anatomy and cases 5-8 (non-square pixels) another, so the four patient positions can be
# compared directly; the two anatomies put the parotid on opposite sides.
SEEDS = {"square": 2023, "anisotropic": 2025}        # Parotid_L and Parotid_R

# ImageOrientationPatient for axial scans in each patient position.
ORIENTATIONS = {
    "HFS": [1, 0, 0, 0, 1, 0],
    "FFS": [-1, 0, 0, 0, 1, 0],
    "HFP": [-1, 0, 0, 0, -1, 0],
    "FFP": [1, 0, 0, 0, -1, 0],
}
# The generator's crop is 128 x 128 x 64 voxels of 1 mm. Cases 1-4 use that grid; cases
# 5-8 cover the same field of view with non-square pixels, to expose PixelSpacing
# (row, column) order mistakes.
GEOMETRIES = {                                               # all cover the same ~128 mm field of view
    "square":           dict(rows=128, cols=128, pixel_spacing=(1.0, 1.0)),    # (row, column) spacing, mm
    "anisotropic":      dict(rows=102, cols=128, pixel_spacing=(1.25, 1.0)),
    "anisotropic_cols": dict(rows=128, cols=102, pixel_spacing=(1.0, 1.25)),
    "fine":             dict(rows=160, cols=160, pixel_spacing=(0.8, 0.8)),
}
TEST_GEOMETRIES = ("square", "anisotropic")                  # the pytest cases; all four in validate_phantoms.py
N_SLICES, SLICE_THICKNESS = 64, 1.0
CASES = [(g, o) for g in TEST_GEOMETRIES for o in ORIENTATIONS]   # case_0001 ... case_0008


def case_seed(case: str) -> int:
    """Seed of a case folder name, e.g. 'case_0005' -> the anisotropic anatomy."""
    return SEEDS[CASES[int(case[-4:]) - 1][0]]
FOV_CENTRE = np.array([3.0, -2.0, 15.0])                     # LPS, mm (off-origin on purpose)

# Generator volume (voxels = mm) and crop, as in synthetic_XAI.
SX, SY, SZ = 256, 256, 128
CROP = (64, 64, 32)                                          # removed at each side of axes 0, 1, 2
SPHERE_RADIUS = 13.0                                         # diam2, constant ('const' setting)
NOISE = 0.03                                                 # in density units; 1 unit = 1000 HU

AIR, BODY, PAROTID, MANDIBLE, VERTEBRA, CANAL, CORD, NODE = range(8)
HU = {AIR: -1000.0, BODY: 0.0, PAROTID: -100.0, MANDIBLE: 1000.0,
      VERTEBRA: 700.0, CANAL: 10.0, CORD: 40.0, NODE: 100.0}
HU_RANGE = (-1024.0, 1000.0)                                 # the generator clips to [0, 1]

DOSE = dict(peak=70.0, sigma=8.0,                           # Gaussian fall-off around the GTVn, mm
            bath=(0.3, 40.0),                                # low-dose bath: fraction of the peak, width (mm)
            spacing=(3.0, 2.5, 3.0),                         # (column, row, frame) spacing, mm
            size=(40, 48, 20),                               # (columns, rows, frames): the whole field of view
            offset=np.array([0.7, -0.4, 0.5]))               # grid centre vs FOV centre: no shared voxel centres
N_CONTOUR_POINTS = 120

# Synthetic plan: 60 leaf pairs (10 x 10 mm, 40 x 5 mm, 10 x 10 mm, Millennium-120-like).
LEAF_BOUNDARIES = np.r_[np.arange(-200, -100, 10), np.arange(-100, 100, 5), np.arange(100, 201, 10)].astype(float)
PLAN = dict(gantry_angles=(0.0, 180.0), n_control_points=3, fractions=30,
            jaw_x=(-50.0, 60.0), jaw_y=(-40.0, 45.0), energy=6, meterset=100.0)


def plan_mlc(beam: int, control_point: int) -> tuple[np.ndarray, np.ndarray]:
    """Known MLC positions (bank A, bank B) in mm for a beam/control point of the phantom plan."""
    leaf = np.arange(len(LEAF_BOUNDARIES) - 1)
    bank_a = -(5.0 + leaf % 7 + control_point + 2 * beam)
    bank_b = 5.0 + leaf % 5 + 2 * control_point + beam
    return bank_a.astype(float), bank_b.astype(float)


# --------------------------------------------------------------------------- #
# The generator's random parameters (same distributions as synthetic_XAI)
# --------------------------------------------------------------------------- #
def _truncnorm(rng, lower, upper, mu, std) -> float:
    while True:                                              # = scipy.stats.truncnorm
        v = rng.normal(mu, std)
        if lower <= v <= upper:
            return float(v)


def draw_parameters(rng: np.random.Generator) -> dict:
    diam = int(SX / 3.2)
    diam += int(rng.integers(int(diam / 2.67)))
    angle_std = 30.0
    return dict(
        r1=_truncnorm(rng, 0.6, 0.8, 0.7, 0.05),
        r2=_truncnorm(rng, 0.8, 0.9, 0.85, 0.025),
        diam1=diam,
        neck_end=32 + int(rng.integers(10)),
        head_end=24 + int(rng.integers(8)),
        rod_length=10 + int(rng.random() * 10),             # 'a': rod starts here (mm along the rod)
        rod_width=int(rng.integers(1, 4)),                  # 'b': rod is 2b+1 mm wide
        angle1=int(_truncnorm(rng, -30, 30, 0, angle_std)),
        angle2=int(_truncnorm(rng, -30, 30, 0, angle_std)),
        angle3=int(_truncnorm(rng, -30, 30, 0, angle_std)),
        trans_x=int(rng.random() * 15 - 10),
        trans_y=int(rng.random() * 30 - 15),
        trans_z=int(rng.random() * 20 - 10),
        mirror=int(rng.integers(2)),
    )


# --------------------------------------------------------------------------- #
# Generator index space -> patient (LPS) millimetres
#   axis 0 -> anterior-posterior (+y), axis 1 -> left-right (+x), axis 2 -> inferior-superior (+z)
# --------------------------------------------------------------------------- #
_CROP_CENTRE = np.array([CROP[0] + (SX - 2 * CROP[0] - 1) / 2,
                         CROP[1] + (SY - 2 * CROP[1] - 1) / 2,
                         CROP[2] + (SZ - 2 * CROP[2] - 1) / 2])


def _to_lps(idx: np.ndarray, mirror: int) -> np.ndarray:
    d = np.asarray(idx, float) - _CROP_CENTRE
    x = -d[..., 1] if mirror else d[..., 1]                  # the generator flips axis 1 (after cropping)
    return FOV_CENTRE + np.stack([x, d[..., 0], d[..., 2]], axis=-1)


def _rotate_point(p, shape, angle: float, axes):
    """Where scipy.ndimage.rotate(..., reshape=True) puts input index p. Returns (point, new shape)."""
    a0, a1 = sorted(axes)
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    m = np.array([[c, s], [-s, c]])
    shape = np.array(shape)
    iy, ix = shape[[a0, a1]]
    bounds = m @ np.array([[0, 0, iy, iy], [0, ix, 0, ix]])
    out_plane = (np.ptp(bounds, axis=1) + 0.5).astype(int)
    q = np.array(p, float)
    q[..., [a0, a1]] = (np.asarray(p, float)[..., [a0, a1]] - (shape[[a0, a1]] - 1) / 2) @ m + (out_plane - 1) / 2
    new_shape = shape.copy()
    new_shape[[a0, a1]] = out_plane
    return q, tuple(new_shape)


def _rod_to_volume(prm: dict):
    """Affine map from the generator's rod array (40 x 80 x 40) to its 256 x 256 x 128 volume."""
    def transform(p):
        shape = (40, 80, 40)
        q = np.asarray(p, float)
        for angle, axes in ((prm["angle1"], (1, 0)), (prm["angle2"], (0, 2)), (prm["angle3"], (1, 2))):
            q, shape = _rotate_point(q, shape, angle, axes)
        offset = np.array([SY // 2 - shape[0] // 2 + prm["trans_y"],
                           SX // 2 - int(shape[1] - 55) + prm["trans_x"],
                           SZ // 2 - shape[2] // 2 + prm["trans_z"]], float)
        return q + offset
    return transform


def draw_additions(rng: np.random.Generator) -> dict:
    """Random parameters for the structures added for RT2Tensor (vertebra, cord, lymph nodes)."""
    return dict(
        vertebra_ap=float(rng.uniform(0.45, 0.6)),           # vertebra centre, fraction of the neck AP semi-axis
        vertebra_r_outer=float(rng.uniform(10, 14)),
        vertebra_r_inner=float(rng.uniform(4.5, 6)),
        cord_radius=float(rng.uniform(3, 4)),
        node_radius=float(rng.uniform(5, 9)),
        node_lr=[float(v) for v in rng.uniform(20, 34, 2)],  # mm from the midline, opposite the parotid
        node_ap=[float(v) for v in rng.uniform(-20, 8, 2)],  # mm from the body centre (negative = anterior)
        node_z=[float(v) for v in np.sort(rng.uniform(10, 26, 2))],   # mm above the bottom slice
    )


def make_anatomy(prm: dict, add: dict) -> dict:
    """Exact geometry (LPS, mm) of the generator's phantom for one parameter set."""
    mirror = prm["mirror"]
    rod = _rod_to_volume(prm)
    to_lps = lambda p: _to_lps(rod(p), mirror)
    a, b = prm["rod_length"], prm["rod_width"]
    # Rod voxels 20-b..20+b (axes 0, 2) and a..59 (axis 1): a box with these faces.
    centre_idx = np.array([20.0, (a - 0.5 + 59.5) / 2, 20.0])
    half = np.array([b + 0.5, (60 - a) / 2, b + 0.5])
    origin = to_lps(centre_idx)
    frame = np.stack([to_lps(centre_idx + e) - origin for e in np.eye(3)], axis=1)   # orthonormal columns
    sphere_centre = to_lps([20.0, 60.0, 20.0])

    centre_xy = _to_lps(np.array([SY // 2, SX // 2, 0.0]), mirror)[:2]
    z_neck = float(_to_lps(np.array([0, 0, prm["neck_end"] - 0.5]), 0)[2])
    z_head_top = float(_to_lps(np.array([0, 0, SZ - prm["head_end"] - 0.5]), 0)[2])
    diam = prm["diam1"]
    head = np.array([diam * prm["r1"], diam * prm["r2"]])   # semi-axes (x = left-right, y = AP), mm

    side = 1.0 if (sphere_centre[0] - FOV_CENTRE[0]) > 0 else -1.0     # +1: parotid on patient left
    z_lo = FOV_CENTRE[2] - (N_SLICES - 1) / 2 * SLICE_THICKNESS
    neck_ap = 0.8 * head[1]
    vertebra = dict(centre=np.r_[centre_xy[0], centre_xy[1] + min(add["vertebra_ap"] * neck_ap, 40.0)],
                    r_outer=add["vertebra_r_outer"], r_inner=add["vertebra_r_inner"], z_top=FOV_CENTRE[2] - 5.0)
    nodes = dict(radius=add["node_radius"],
                 centres=[np.r_[centre_xy[0] - side * lr, centre_xy[1] + ap, z_lo + z]
                          for lr, ap, z in zip(add["node_lr"], add["node_ap"], add["node_z"])])
    return dict(params=prm, additions=add, mirror=mirror, side=side, centre=centre_xy, head=head, neck=0.8 * head,
                z_neck=z_neck, z_head_top=z_head_top, z_lo=z_lo,
                parotid=dict(name="Parotid_L" if side > 0 else "Parotid_R", centre=sphere_centre,
                             radius=SPHERE_RADIUS),
                mandible=dict(centre=origin, frame=frame, half=half),
                vertebra=vertebra, cord=dict(centre=vertebra["centre"], radius=add["cord_radius"]), nodes=nodes)


def _semi_axes(an: dict, z) -> np.ndarray:
    z = np.asarray(z)[..., None]
    return np.where(z < an["z_neck"], an["neck"], an["head"])


def labels_at(an: dict, p: np.ndarray) -> np.ndarray:
    """Tissue label at LPS points p (..., 3); later structures are painted over earlier ones."""
    lab = np.full(p.shape[:-1], AIR, dtype=np.int8)
    d = (p[..., :2] - an["centre"]) / _semi_axes(an, p[..., 2])
    lab[((d ** 2).sum(-1) < 1) & (p[..., 2] < an["z_head_top"])] = BODY

    v = an["vertebra"]
    r = np.linalg.norm(p[..., :2] - v["centre"], axis=-1)
    low = p[..., 2] <= v["z_top"]
    lab[low & (r <= v["r_outer"]) & (r > v["r_inner"])] = VERTEBRA
    lab[low & (r <= v["r_inner"])] = CANAL
    lab[r <= an["cord"]["radius"]] = CORD
    for c in an["nodes"]["centres"]:
        lab[np.linalg.norm(p - c, axis=-1) <= an["nodes"]["radius"]] = NODE

    pc = an["parotid"]                                       # sphere, then the rod over it (rod wins)
    lab[np.linalg.norm(p - pc["centre"], axis=-1) < pc["radius"]] = PAROTID
    m = an["mandible"]
    local = (p - m["centre"]) @ m["frame"]
    lab[np.all(np.abs(local) <= m["half"], axis=-1)] = MANDIBLE
    return lab


def _plausible(an: dict) -> bool:
    """Generator anatomy without collisions with the added vertebra and lymph nodes."""
    pc, v, m = an["parotid"], an["vertebra"], an["mandible"]
    along = np.linspace(-1, 1, 41)[:, None] * m["half"][1] * m["frame"][:, 1] + m["centre"]
    rod_pts = np.vstack([along, pc["centre"]])
    reach = np.r_[np.full(len(along), np.linalg.norm(m["half"][[0, 2]])), pc["radius"]]
    for c in an["nodes"]["centres"]:
        if np.any(np.linalg.norm(rod_pts - c, axis=1) < reach + an["nodes"]["radius"] + 3):
            return False
        d = (c[:2] - an["centre"]) / _semi_axes(an, c[2])
        if (d ** 2).sum() > 0.7:                              # well inside the neck
            return False
    a, b = (np.asarray(c, float) for c in an["nodes"]["centres"])
    r = an["nodes"]["radius"]
    if np.linalg.norm(a - b) < 2 * r + 2:                     # two separate parts
        return False
    for c in (a, b):                                          # clear of the vertebra
        if c[2] - r < v["z_top"] and np.linalg.norm(c[:2] - v["centre"]) < r + v["r_outer"] + 2:
            return False
    ring = v["centre"] + v["r_outer"] * np.c_[np.cos(np.linspace(0, 2 * np.pi, 36)), np.sin(np.linspace(0, 2 * np.pi, 36))]
    if np.any((((ring - an["centre"]) / (an["neck"] - 3)) ** 2).sum(-1) > 1):   # vertebra inside the neck
        return False
    near_vertebra = rod_pts[:, 2] - reach < v["z_top"]
    gap = np.linalg.norm(rod_pts[:, :2] - v["centre"], axis=1) - reach - v["r_outer"]
    if np.any(near_vertebra & (gap < 3)):
        return False
    d = (pc["centre"][:2] - an["centre"]) / (_semi_axes(an, pc["centre"][2]) - pc["radius"] - 2)
    return (d ** 2).sum() < 1 and abs(pc["centre"][2] - FOV_CENTRE[2]) < (N_SLICES / 2 - pc["radius"] - 4)


def make_case_anatomy(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    for _ in range(200):                                     # redraw until the added structures fit
        an = make_anatomy(draw_parameters(rng), draw_additions(rng))
        if not _plausible(an):
            continue
        try:
            probes(an)                                       # every tissue must have a clean probe point
        except RuntimeError:
            continue
        an["noise_rng"] = rng
        return an
    raise RuntimeError(f"No plausible anatomy for seed {seed}")


# --------------------------------------------------------------------------- #
# Contours and probes
# --------------------------------------------------------------------------- #
def _ellipse(centre_xy, ax: float, ay: float, z: float) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, N_CONTOUR_POINTS, endpoint=False)
    return np.c_[centre_xy[0] + ax * np.cos(t), centre_xy[1] + ay * np.sin(t), np.full_like(t, z)]


def _circle(centre_xy, radius: float, z: float) -> np.ndarray:
    return _ellipse(centre_xy, radius, radius, z)


def _box_section(m: dict, z: float) -> np.ndarray | None:
    """Convex polygon where the plane at height z cuts the rod box (None if it misses)."""
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    corners = m["centre"] + (signs * m["half"]) @ m["frame"].T
    points = []
    for a in range(8):
        for b in range(a + 1, 8):
            if np.count_nonzero(signs[a] != signs[b]) != 1:    # box edges only
                continue
            za, zb = corners[a, 2] - z, corners[b, 2] - z
            if za * zb < 0:
                points.append(corners[a] + za / (za - zb) * (corners[b] - corners[a]))
    if len(points) < 3:
        return None
    points = np.array(points)
    centre = points.mean(0)
    return points[np.argsort(np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0]))]


def structure_polygons(an: dict, z: float) -> dict[str, list[np.ndarray]]:
    """Exact contours of every structure on the slice at height z."""
    pc = an["parotid"]
    out = {name: [] for name in ("Body", "Mandible", pc["name"], "Vertebra", "SpinalCord", "GTVn")}
    if z < an["z_head_top"]:
        out["Body"].append(_ellipse(an["centre"], *_semi_axes(an, z), z))
    section = _box_section(an["mandible"], z)
    if section is not None:
        out["Mandible"].append(section)
    if abs(z - pc["centre"][2]) < pc["radius"]:
        out[pc["name"]].append(_circle(pc["centre"], np.sqrt(pc["radius"] ** 2 - (z - pc["centre"][2]) ** 2), z))
    v = an["vertebra"]
    if z <= v["z_top"]:
        out["Vertebra"] += [_circle(v["centre"], v["r_outer"], z), _circle(v["centre"], v["r_inner"], z)]  # hole
    out["SpinalCord"].append(_circle(an["cord"]["centre"], an["cord"]["radius"], z))
    for c in an["nodes"]["centres"]:
        if abs(z - c[2]) < an["nodes"]["radius"]:
            out["GTVn"].append(_circle(c, np.sqrt(an["nodes"]["radius"] ** 2 - (z - c[2]) ** 2), z))
    return out


def _fov_half() -> np.ndarray:
    """Half the field of view (x, y, z) covered by every geometry."""
    hx = min(g["cols"] * g["pixel_spacing"][1] for g in GEOMETRIES.values()) / 2
    hy = min(g["rows"] * g["pixel_spacing"][0] for g in GEOMETRIES.values()) / 2
    return np.array([hx, hy, (N_SLICES - 1) / 2 * SLICE_THICKNESS])


def _uniform(an: dict, p: np.ndarray, tissue: int, half: float) -> bool:
    """True if a cube of +-half mm around p lies inside the field of view and in one tissue."""
    if np.any(np.abs(p - FOV_CENTRE) + half + 2 > _fov_half()):
        return False
    g = np.linspace(-half, half, 7)
    cube = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) + p
    return bool(np.all(labels_at(an, cube) == tissue))


def probes(an: dict) -> list[dict]:
    """Points deep inside one tissue, with the HU range the converted CT must show there.
    'ct_grid_only': too thin to survive resampling to the dose grid."""
    pc, m, v = an["parotid"], an["mandible"], an["vertebra"]
    u = m["frame"][:, 1] * np.sign(np.dot(pc["centre"] - m["centre"], m["frame"][:, 1]))   # rod -> sphere
    perp = np.cross(u, [0.0, 0.0, 1.0])
    perp /= np.linalg.norm(perp)
    z_mid = (an["z_lo"] + v["z_top"]) / 2
    candidates = {
        PAROTID: [pc["centre"] + k * u + j * perp for k in (5, 6, 4, 7) for j in (0, 3, -3)],
        MANDIBLE: [m["centre"] + k * u for k in (0, -5, 5, -10, 10)],
        VERTEBRA: [np.r_[v["centre"] + r * np.array([np.cos(t), np.sin(t)]), z_mid]
                   for t in (0, np.pi, np.pi / 2) for r in ((v["r_inner"] + v["r_outer"]) / 2,)],
        NODE: [an["nodes"]["centres"][0], an["nodes"]["centres"][1]],
        BODY: [np.r_[an["centre"] + [dx, dy], z] for z in (FOV_CENTRE[2] + 15, an["z_lo"] + 10, FOV_CENTRE[2])
               for dx in (0, 20, -20) for dy in (-25, -35)],
        AIR: [FOV_CENTRE + [sx * 58, sy * 57, dz] for dz in (20, 0, -20) for sx in (1, -1) for sy in (-1, 1)],
    }
    spec = {PAROTID: (f"{pc['name']} ({'left' if an['side'] > 0 else 'right'})", (-180, -30), 3.0, False),
            MANDIBLE: ("mandible rod (bone)", (300, 1000), 0.4, True),
            VERTEBRA: ("vertebra (bone, posterior)", (450, 950), 2.0, False),
            NODE: (f"lymph node ({'right' if an['side'] > 0 else 'left'})", (40, 160),
                   min(3.0, 0.4 * an["nodes"]["radius"]), False),
            BODY: ("soft tissue", (-60, 60), 4.0, False),
            AIR: ("air", (-1024, -900), 3.0, False)}
    out = []
    for tissue, cands in candidates.items():
        name, hu_range, half, ct_only = spec[tissue]
        point = next((np.asarray(c, float) for c in cands if _uniform(an, np.asarray(c, float), tissue, half)), None)
        if point is None:
            if tissue in (AIR, BODY):                         # the head can fill the whole field of view
                continue
            raise RuntimeError(f"No probe point found for {name}")
        out.append(dict(name=name, lps=point, hu=hu_range, ct_grid_only=ct_only))
    return out


# --------------------------------------------------------------------------- #
# DICOM writers
# --------------------------------------------------------------------------- #
def _uid(*parts) -> str:
    """Deterministic UID: the same phantom always gets the same UIDs."""
    return generate_uid(entropy_srcs=["RT2Tensor phantom", *map(str, parts)])


def _fmt(values, decimals=4):
    return [f"{float(v):.{decimals}f}" for v in values]


def _new_dataset(sop_class: str, sop_uid: str, modality: str, ids: dict, series_uid: str,
                 description: str) -> FileDataset:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = sop_uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SpecificCharacterSet = "ISO_IR 100"
    ds.SOPClassUID = sop_class
    ds.SOPInstanceUID = sop_uid
    ds.Modality = modality
    ds.PatientName = "Phantom^RT2Tensor"
    ds.PatientID = ids["patient_id"]
    ds.PatientBirthDate = ""
    ds.PatientSex = "O"
    ds.StudyInstanceUID = ids["study"]
    ds.StudyDate, ds.StudyTime, ds.StudyID = DATE, TIME, "1"
    ds.AccessionNumber = ""
    ds.ReferringPhysicianName = ""
    ds.SeriesInstanceUID = series_uid
    ds.SeriesDescription = description
    ds.Manufacturer = "RT2Tensor phantom"
    return ds


def write_ct(case_dir: Path, orientation: str, geom: dict, ids: dict, an: dict):
    iop = np.array(ORIENTATIONS[orientation], dtype=float)
    row_dir, col_dir = iop[:3], iop[3:]          # row_dir: along a row (column index), col_dir: down a column
    normal = np.cross(row_dir, col_dir)
    rows, cols = geom["rows"], geom["cols"]
    dr, dc = geom["pixel_spacing"]               # DICOM PixelSpacing = (row spacing, column spacing)
    origin = (FOV_CENTRE - (cols - 1) / 2 * dc * row_dir - (rows - 1) / 2 * dr * col_dir
              - (N_SLICES - 1) / 2 * SLICE_THICKNESS * normal)

    hu_of = np.array([HU[t] for t in range(len(HU))])
    ii, jj = np.mgrid[0:rows, 0:cols]
    series_uid = _uid(ids["patient_id"], "CT series")
    slices, sphere_voxels = [], 0
    pc = an["parotid"]
    rng = an["noise_rng"]
    for k in range(N_SLICES):
        ipp = origin + k * SLICE_THICKNESS * normal
        pos = ipp + (jj * dc)[..., None] * row_dir + (ii * dr)[..., None] * col_dir   # LPS of every pixel
        hu = hu_of[labels_at(an, pos)] + rng.normal(0, NOISE * 1000, (rows, cols))
        hu = np.clip(hu, *HU_RANGE)
        sphere_voxels += int((np.linalg.norm(pos - pc["centre"], axis=-1) < pc["radius"]).sum())

        ds = _new_dataset(CT_STORAGE, _uid(ids["patient_id"], "CT", k), "CT", ids, series_uid,
                          f"Phantom CT {orientation}")
        ds.SeriesNumber = 1
        ds.InstanceNumber = k + 1
        ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
        ds.PatientPosition = orientation
        ds.FrameOfReferenceUID = ids["frame_of_reference"]
        ds.PositionReferenceIndicator = ""
        ds.ImagePositionPatient = _fmt(ipp)
        ds.ImageOrientationPatient = _fmt(iop, 1)
        ds.SliceLocation = f"{ipp[2]:.4f}"
        ds.SliceThickness = f"{SLICE_THICKNESS}"
        ds.PixelSpacing = _fmt([dr, dc])
        ds.Rows, ds.Columns = rows, cols
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
        ds.PixelRepresentation = 1
        ds.RescaleIntercept, ds.RescaleSlope, ds.RescaleType = "-1024", "1", "HU"
        ds.PixelData = np.rint(hu + 1024).astype(np.int16).tobytes()
        ds.save_as(str(case_dir / f"CT.{k + 1:04d}.dcm"), enforce_file_format=True)
        slices.append((ds, ipp))
    return slices, row_dir, col_dir, normal, sphere_voxels


def write_rs(case_dir: Path, slices: list, ids: dict, an: dict) -> str:
    sop_uid = _uid(ids["patient_id"], "RS")
    ds = _new_dataset(RTSTRUCT_STORAGE, sop_uid, "RTSTRUCT", ids, _uid(ids["patient_id"], "RS series"),
                      "Phantom structures")
    ds.SeriesNumber = 2
    ds.StructureSetLabel = "PHANTOM"
    ds.StructureSetName = "PHANTOM"
    ds.StructureSetDate, ds.StructureSetTime = DATE, TIME

    def image_ref(ct):
        ref = Dataset()
        ref.ReferencedSOPClassUID = ct.SOPClassUID
        ref.ReferencedSOPInstanceUID = ct.SOPInstanceUID
        return ref

    series_item = Dataset()
    series_item.SeriesInstanceUID = slices[0][0].SeriesInstanceUID
    series_item.ContourImageSequence = Sequence([image_ref(ct) for ct, _ in slices])
    study_item = Dataset()
    study_item.ReferencedSOPClassUID = STUDY_MANAGEMENT
    study_item.ReferencedSOPInstanceUID = ids["study"]
    study_item.RTReferencedSeriesSequence = Sequence([series_item])
    for_item = Dataset()
    for_item.FrameOfReferenceUID = ids["frame_of_reference"]
    for_item.RTReferencedStudySequence = Sequence([study_item])
    ds.ReferencedFrameOfReferenceSequence = Sequence([for_item])

    polygons: dict[str, list] = {}
    for ct, ipp in slices:
        for name, polys in structure_polygons(an, ipp[2]).items():
            polygons.setdefault(name, []).extend((ct, pts) for pts in polys)

    colors = {"Body": [0, 255, 0], "Mandible": [255, 255, 255], an["parotid"]["name"]: [255, 0, 0],
              "Vertebra": [255, 255, 0], "SpinalCord": [0, 255, 255], "GTVn": [255, 0, 255]}
    types = {"Body": "EXTERNAL", "GTVn": "GTV"}
    roi_seq, contour_seq, obs_seq = [], [], []
    for number, (name, items) in enumerate(polygons.items(), start=1):
        roi = Dataset()
        roi.ROINumber = number
        roi.ReferencedFrameOfReferenceUID = ids["frame_of_reference"]
        roi.ROIName = name
        roi.ROIGenerationAlgorithm = "MANUAL"
        roi_seq.append(roi)

        contours = []
        for ct, pts in items:
            c = Dataset()
            c.ContourImageSequence = Sequence([image_ref(ct)])
            c.ContourGeometricType = "CLOSED_PLANAR"
            c.NumberOfContourPoints = len(pts)
            with pydicom_config.disable_value_validation():    # our own fixed-format strings
                c.ContourData = _fmt(pts.ravel())
            contours.append(c)
        rc = Dataset()
        rc.ROIDisplayColor = colors[name]
        rc.ReferencedROINumber = number
        rc.ContourSequence = Sequence(contours)
        contour_seq.append(rc)

        obs = Dataset()
        obs.ObservationNumber = number
        obs.ReferencedROINumber = number
        obs.RTROIInterpretedType = types.get(name, "ORGAN")
        obs.ROIInterpreter = ""
        obs_seq.append(obs)

    ds.StructureSetROISequence = Sequence(roi_seq)
    ds.ROIContourSequence = Sequence(contour_seq)
    ds.RTROIObservationsSequence = Sequence(obs_seq)
    ds.save_as(str(case_dir / "RS.phantom.dcm"), enforce_file_format=True)
    return sop_uid


def dose_target(an: dict) -> tuple[np.ndarray, np.ndarray]:
    """The two lymph node centres: the dose covers the segment between them."""
    a, b = (np.asarray(c, float) for c in an["nodes"]["centres"])
    return a, b


def dose_at(an: dict, p: np.ndarray) -> np.ndarray:
    """70 Gy on the segment joining the two lymph nodes: a steep Gaussian fall-off around it on
    top of a broad low-dose bath, so the far-side parotid still receives a few Gy."""
    a, b = dose_target(an)
    t = np.clip(((p - a) @ (b - a)) / np.dot(b - a, b - a), 0.0, 1.0)
    d2 = ((p - (a + t[..., None] * (b - a))) ** 2).sum(-1)
    fraction, width = DOSE["bath"]
    return DOSE["peak"] * ((1 - fraction) * np.exp(-d2 / (2 * DOSE["sigma"] ** 2))
                           + fraction * np.exp(-d2 / (2 * width ** 2)))


def write_rd(case_dir: Path, row_dir, col_dir, normal, ids: dict, orientation: str, an: dict) -> None:
    """Dose grid with the same orientation as the CT, as a planning system would export it,
    covering the field of view; the dose peaks on the GTVn."""
    sx, sy, sz = DOSE["spacing"]
    n_cols, n_rows, n_frames = DOSE["size"]
    centre = FOV_CENTRE + DOSE["offset"]
    origin = (centre - (n_cols - 1) / 2 * sx * row_dir - (n_rows - 1) / 2 * sy * col_dir
              - (n_frames - 1) / 2 * sz * normal)
    offsets = np.arange(n_frames) * sz                  # relative to the first frame, along the normal

    f, i, j = np.meshgrid(np.arange(n_frames), np.arange(n_rows), np.arange(n_cols), indexing="ij")
    pos = (origin + offsets[f][..., None] * normal + j[..., None] * sx * row_dir
           + i[..., None] * sy * col_dir)               # (frames, rows, cols, 3)
    dose = dose_at(an, pos) * (labels_at(an, pos) != AIR)      # no dose outside the patient, as in a TPS

    scaling = float(f"{DOSE['peak'] / 2e9:.8e}")
    ds = _new_dataset(RTDOSE_STORAGE, _uid(ids["patient_id"], "RD"), "RTDOSE", ids,
                      _uid(ids["patient_id"], "RD series"), f"Phantom dose {orientation}")
    ds.SeriesNumber = 3
    ds.FrameOfReferenceUID = ids["frame_of_reference"]
    ds.PositionReferenceIndicator = ""
    ds.DoseUnits, ds.DoseType, ds.DoseSummationType = "GY", "PHYSICAL", "PLAN"
    ds.ImagePositionPatient = _fmt(origin)
    ds.ImageOrientationPatient = _fmt(np.r_[row_dir, col_dir], 1)
    ds.PixelSpacing = _fmt([sy, sx])                    # (row spacing, column spacing)
    ds.SliceThickness = ""
    ds.NumberOfFrames = n_frames
    ds.FrameIncrementPointer = Tag(0x3004, 0x000C)
    ds.GridFrameOffsetVector = _fmt(offsets)
    ds.DoseGridScaling = f"{scaling:.8e}"
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.Rows, ds.Columns = n_rows, n_cols
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 32, 32, 31
    ds.PixelRepresentation = 0
    ds.PixelData = np.round(dose / scaling).astype(np.uint32).tobytes()
    ds["PixelData"].VR = "OW"
    ds.save_as(str(case_dir / "RD.phantom.dcm"), enforce_file_format=True)


def write_rp(case_dir: Path, ids: dict, orientation: str, rs_uid: str, isocentre: np.ndarray) -> None:
    """Minimal dynamic-MLC photon plan with known MLC/jaw positions (see plan_mlc)."""
    ds = _new_dataset(RTPLAN_STORAGE, _uid(ids["patient_id"], "RP"), "RTPLAN", ids,
                      _uid(ids["patient_id"], "RP series"), "Phantom plan")
    ds.SeriesNumber = 4
    ds.FrameOfReferenceUID = ids["frame_of_reference"]
    ds.PositionReferenceIndicator = ""
    ds.RTPlanLabel, ds.RTPlanName = "PHANTOM", "PHANTOM"
    ds.RTPlanDate, ds.RTPlanTime = DATE, TIME
    ds.RTPlanGeometry = "PATIENT"
    ds.ApprovalStatus = "APPROVED"
    ds.ReviewDate, ds.ReviewTime, ds.ReviewerName = DATE, TIME, "Phantom^Physicist"

    ref_rs = Dataset()
    ref_rs.ReferencedSOPClassUID = RTSTRUCT_STORAGE
    ref_rs.ReferencedSOPInstanceUID = rs_uid
    ds.ReferencedStructureSetSequence = Sequence([ref_rs])

    setup = Dataset()
    setup.PatientSetupNumber = 1
    setup.PatientPosition = orientation
    ds.PatientSetupSequence = Sequence([setup])

    n_beams = len(PLAN["gantry_angles"])
    fg = Dataset()
    fg.FractionGroupNumber = 1
    fg.NumberOfFractionsPlanned = PLAN["fractions"]
    fg.NumberOfBeams = n_beams
    fg.NumberOfBrachyApplicationSetups = 0
    refs = []
    for b in range(n_beams):
        rb = Dataset()
        rb.ReferencedBeamNumber = b + 1
        rb.BeamMeterset = f"{PLAN['meterset']:.1f}"
        refs.append(rb)
    fg.ReferencedBeamSequence = Sequence(refs)
    ds.FractionGroupSequence = Sequence([fg])

    def device(kind, n_pairs, boundaries=None):
        d = Dataset()
        d.RTBeamLimitingDeviceType = kind
        d.NumberOfLeafJawPairs = n_pairs
        if boundaries is not None:
            d.LeafPositionBoundaries = _fmt(boundaries, 1)
        return d

    def position(kind, values):
        p = Dataset()
        p.RTBeamLimitingDeviceType = kind
        p.LeafJawPositions = _fmt(values, 1)
        return p

    n_pairs = len(LEAF_BOUNDARIES) - 1
    n_cps = PLAN["n_control_points"]
    beams = []
    for b, gantry in enumerate(PLAN["gantry_angles"]):
        beam = Dataset()
        beam.BeamNumber = b + 1
        beam.BeamName = f"G{int(gantry)}"
        beam.BeamType = "DYNAMIC"
        beam.RadiationType = "PHOTON"
        beam.TreatmentMachineName = "PhantomLinac"
        beam.PrimaryDosimeterUnit = "MU"
        beam.SourceAxisDistance = "1000.0"
        beam.BeamLimitingDeviceSequence = Sequence([device("ASYMX", 1), device("ASYMY", 1),
                                                    device("MLCX", n_pairs, LEAF_BOUNDARIES)])
        beam.TreatmentDeliveryType = "TREATMENT"
        beam.NumberOfWedges = beam.NumberOfCompensators = beam.NumberOfBoli = beam.NumberOfBlocks = 0
        beam.FinalCumulativeMetersetWeight = "1.0"
        beam.NumberOfControlPoints = n_cps
        beam.ReferencedPatientSetupNumber = 1
        cps = []
        for c in range(n_cps):
            cp = Dataset()
            cp.ControlPointIndex = c
            cp.CumulativeMetersetWeight = f"{c / (n_cps - 1):.4f}"
            bank_a, bank_b = plan_mlc(b, c)
            positions = [position("MLCX", np.r_[bank_a, bank_b])]
            if c == 0:
                positions = [position("ASYMX", PLAN["jaw_x"]), position("ASYMY", PLAN["jaw_y"])] + positions
                cp.NominalBeamEnergy = PLAN["energy"]
                cp.GantryAngle = f"{gantry:.1f}"
                cp.GantryRotationDirection = "NONE"
                cp.BeamLimitingDeviceAngle = "0.0"
                cp.BeamLimitingDeviceRotationDirection = "NONE"
                cp.PatientSupportAngle = "0.0"
                cp.PatientSupportRotationDirection = "NONE"
                cp.IsocenterPosition = _fmt(isocentre, 2)
            cp.BeamLimitingDevicePositionSequence = Sequence(positions)
            cps.append(cp)
        beam.ControlPointSequence = Sequence(cps)
        beams.append(beam)
    ds.BeamSequence = Sequence(beams)
    ds.save_as(str(case_dir / "RP.phantom.dcm"), enforce_file_format=True)


# --------------------------------------------------------------------------- #
def write_case(case_dir: Path, pid: str, geom_name: str, orientation: str, an: dict, seed: int) -> dict:
    """Write CT, RTSTRUCT, RTPLAN and RTDOSE of one phantom; return its expected.json entry."""
    case_dir.mkdir(parents=True, exist_ok=True)
    ids = {"patient_id": pid, "study": _uid(pid, "study"), "frame_of_reference": _uid(pid, "FoR")}
    geom = GEOMETRIES[geom_name]
    pc = an["parotid"]
    slices, row_dir, col_dir, normal, sphere_voxels = write_ct(case_dir, orientation, geom, ids, an)
    rs_uid = write_rs(case_dir, slices, ids, an)
    target = np.mean(dose_target(an), axis=0)                  # centre of the 70 Gy region
    write_rp(case_dir, ids, orientation, rs_uid, target)
    write_rd(case_dir, row_dir, col_dir, normal, ids, orientation, an)

    lps_to_ras = np.array([-1.0, -1.0, 1.0])
    return {
        "orientation": orientation,
        "geometry": geom_name,
        "seed": seed,
        "lymph_node_centres_LPS_mm": [np.asarray(c).tolist() for c in an["nodes"]["centres"]],
        "generator_parameters": an["params"],
        "added_structure_parameters": an["additions"],
        "PixelSpacing": list(geom["pixel_spacing"]),
        "Rows_Columns": [geom["rows"], geom["cols"]],
        "ImageOrientationPatient": ORIENTATIONS[orientation],
        "sphere_name": pc["name"],
        "sphere_centre_LPS_mm": pc["centre"].tolist(),
        "sphere_centre_RAS_mm": (pc["centre"] * lps_to_ras).tolist(),
        "sphere_radius_mm": pc["radius"],
        "sphere_voxels_on_CT_grid": sphere_voxels,
        "dose_max_Gy": DOSE["peak"],
        "dose_target": "GTVn",
        "dose_max_location_LPS_mm": target.tolist(),
        "dose_max_location_RAS_mm": (target * lps_to_ras).tolist(),
        "dose_at_parotid_centre_Gy": float(dose_at(an, pc["centre"])),
        "structures": ["Body", "Mandible", pc["name"], "Vertebra", "SpinalCord", "GTVn"],
        "probes": [dict(name=p["name"], lps_mm=p["lps"].tolist(), ras_mm=(p["lps"] * lps_to_ras).tolist(),
                        hu_range=list(p["hu"]), ct_grid_only=p["ct_grid_only"]) for p in probes(an)],
        "plan": {"n_beams": len(PLAN["gantry_angles"]), "n_control_points": PLAN["n_control_points"],
                 "fractions": PLAN["fractions"], "jaw_x": list(PLAN["jaw_x"]), "jaw_y": list(PLAN["jaw_y"])},
    }


def main(out_root: Path) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    expected = {}
    for n, (geom_name, orientation) in enumerate(CASES, start=1):
        case_dir = out_root / f"case_{n:04d}"
        an = make_case_anatomy(SEEDS[geom_name])               # same anatomy within a pixel geometry
        expected[case_dir.name] = write_case(case_dir, f"PHANTOM_{n:04d}", geom_name, orientation, an,
                                             SEEDS[geom_name])
        print(f"{case_dir.name}: {orientation} {geom_name}, {an['parotid']['name']}")

    (out_root / "expected.json").write_text(json.dumps(expected, indent=2))
    print(f"\nWrote {len(CASES)} cases and expected.json to {out_root}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
