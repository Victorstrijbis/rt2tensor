"""
Summary of a structure comparison (the per-structure CSV that compare_dicom writes), e.g. of an
original dataset against its RT2Tensor round trip.

    summarize(csv_path, out_dir)          -> writes summary.txt and per_structure.csv, returns the text
    python -m rt2tensor.compare_summary <00_compare_structures.csv> [--out DIR] [--min_cc 0.05] [--group REGEX]

The summary reports, for all structures together and by original volume:
  - identity: masks of the reverse output, rasterized again, against the forward masks;
  - voxelization: mask volume against the original polygon (what rasterizing a contour changes);
  - tracing: the written polygon against the mask it was traced from (what the reverse step changes);
  - polygon Dice between original and written contours.
Polygons smaller than min_cc are listed separately: a few voxels decide their volume.
--group REGEX groups patients by the first group of the regex on the patient name
(e.g. "^([A-Za-z]+)" for a collection prefix); without it there is no grouping.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

NUMERIC = ["polygon_A_cc", "mask_cc", "polygon_B_cc", "mask_vs_A_pct", "B_vs_A_pct",
           "dice_polygon", "dice_voxel", "outside_image_cc"]
SIZE_BINS = [0.5, 1, 5, 20, 100, 1000, np.inf]          # cc, after the min_cc lower bound


def _q(s: pd.Series, p: float) -> float:
    return float(np.nanpercentile(s, p)) if s.notna().any() else np.nan


def _describe(s: pd.Series, fmt: str = "{:.2f}") -> str:
    """median [IQR] (5th to 95th percentile)"""
    s = s.dropna()
    if s.empty:
        return "n/a"
    f = fmt.format
    return f"{f(s.median())} [{f(_q(s, 25))}, {f(_q(s, 75))}] (5-95%: {f(_q(s, 5))} to {f(_q(s, 95))})"


def load(csv_path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    for col in ("voxels_identical", "metadata_ok"):
        if df[col].dtype != bool:
            df[col] = df[col].astype(str).str.strip().str.lower().eq("true")
    df[NUMERIC] = df[NUMERIC].apply(pd.to_numeric, errors="coerce")
    with np.errstate(divide="ignore", invalid="ignore"):
        df["B_vs_mask_pct"] = 100 * (df["polygon_B_cc"] - df["mask_cc"]) / df["mask_cc"]
    return df


def summarize(csv_path, out_dir=None, min_cc: float = 0.05, group: str | None = None,
              verbose: bool = True) -> str:
    """Summarize a comparison CSV; writes summary.txt and per_structure.csv to out_dir (default: next to the CSV)."""
    csv_path = Path(csv_path)
    out_dir = Path(out_dir) if out_dir else csv_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load(csv_path)
    lines: list[str] = []
    say = lambda s="": lines.append(s)

    # identity of the round trip
    n_pat, n_str = df["patient"].nunique(), len(df)
    ident, meta = df["voxels_identical"], df["metadata_ok"]
    bad = df.loc[~ident | ~meta, "patient"].unique()
    say(f"Patients: {n_pat}   structures: {n_str}   distinct structures: {df['structure'].nunique()}")
    say(f"Voxel-identical structures: {ident.sum()}/{n_str}   metadata OK: {meta.sum()}/{n_str}")
    say(f"Patients with every structure identical and metadata OK: {n_pat - len(bad)}/{n_pat}")
    if len(bad):
        say("  not identical: " + ", ".join(map(str, bad[:20])) + (" ..." if len(bad) > 20 else ""))
    empty = df["mask_cc"].eq(0)
    if empty.any():
        say(f"Empty masks (no voxel centre inside the polygon): {empty.sum()} in "
            f"{df.loc[empty, 'patient'].nunique()} patients; polygons "
            f"{df.loc[empty, 'polygon_A_cc'].min():.4f}-{df.loc[empty, 'polygon_A_cc'].max():.4f} cc")
    outside = df["outside_image_cc"] > 0
    if outside.any():
        say(f"Structures partly outside the image: {outside.sum()} "
            f"({df.loc[outside, 'patient'].nunique()} patients; {df.loc[outside, 'outside_image_cc'].sum():.2f} cc)")

    # voxelization, tracing, Dice
    tiny = df["polygon_A_cc"] < min_cc
    d = df[~tiny]
    say()
    if tiny.any():
        say(f"Polygons below {min_cc} cc, left out below: {tiny.sum()} in {df.loc[tiny, 'patient'].nunique()} patients")
    say(f"Mask vs original polygon volume (%): {_describe(d['mask_vs_A_pct'])}")
    say(f"  masks smaller than their polygon: {100 * (d['mask_vs_A_pct'] < 0).mean():.1f}%")
    say(f"Written polygon vs mask (%) (reverse tracing): {_describe(d['B_vs_mask_pct'].replace([np.inf, -np.inf], np.nan))}")
    say(f"Written polygon vs original polygon (%): {_describe(d['B_vs_A_pct'])}")
    say(f"Polygon Dice, original vs written: {_describe(d['dice_polygon'], '{:.3f}')}")

    bins = [min_cc] + [b for b in SIZE_BINS if b > min_cc]
    d = d.assign(size_cc=pd.cut(d["polygon_A_cc"], bins, right=False))
    by_size = d.groupby("size_cc", observed=True).agg(
        n=("mask_vs_A_pct", "size"),
        median_pct=("mask_vs_A_pct", "median"),
        q25=("mask_vs_A_pct", lambda s: _q(s, 25)),
        q75=("mask_vs_A_pct", lambda s: _q(s, 75)),
        dice_median=("dice_polygon", "median"),
    ).round(3)
    say("\nMask vs polygon (%) by original volume (cc):")
    say(by_size.to_string())

    per_struct = d.groupby("structure").agg(
        n=("patient", "size"),
        volume_median_cc=("polygon_A_cc", "median"),
        mask_vs_A_median=("mask_vs_A_pct", "median"),
        mask_vs_A_q25=("mask_vs_A_pct", lambda s: _q(s, 25)),
        mask_vs_A_q75=("mask_vs_A_pct", lambda s: _q(s, 75)),
        dice_polygon_median=("dice_polygon", "median"),
        voxels_identical=("voxels_identical", "mean"),
    ).sort_values("volume_median_cc", ascending=False).round(3)
    per_struct.to_csv(out_dir / "per_structure.csv")
    say("\nPer structure (by median volume):")
    say(per_struct.to_string())

    if group:
        rx = re.compile(group)
        key = df["patient"].astype(str).map(lambda p: (m := rx.search(p)) and (m.group(1) if m.groups() else m.group(0)) or "other")
        per_group = df.assign(group=key).groupby("group").agg(
            patients=("patient", "nunique"), structures=("patient", "size"),
            voxels_identical=("voxels_identical", "mean"),
            mask_vs_A_median=("mask_vs_A_pct", "median"), dice_polygon_median=("dice_polygon", "median"),
        ).round(3)
        per_group.to_csv(out_dir / "per_group.csv")
        say("\nPer group:")
        say(per_group.to_string())

    text = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(text)
    if verbose:
        print(text + f"Summary written to {out_dir / 'summary.txt'}")
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, help="output folder (default: next to the CSV)")
    ap.add_argument("--min_cc", type=float, default=0.05)
    ap.add_argument("--group", help="regex on the patient name; its first group defines the groups")
    a = ap.parse_args(argv)
    summarize(a.csv, a.out, a.min_cc, a.group)


if __name__ == "__main__":
    main()
