#%%

"""
Interactive visualizer for serialized DICOM data.

Usage:
    rt2tensor-inspect <serialized_dir> <patient> [options]

Examples:
    rt2tensor-inspect /data/DICOMs_serialized/ 0
    rt2tensor-inspect /data/DICOMs_serialized/ 0 --structures Parotid_L Parotid_R
    rt2tensor-inspect /data/DICOMs_serialized/ 0 --structures
"""

import argparse
from pathlib import Path

from rt2tensor.dicoms import load_patient
from rt2tensor.visualization import visualize


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Visualize a serialized patient.")
    parser.add_argument("serialized_dir", type=Path, help="Path to the serialized DICOM directory.")
    parser.add_argument("patient",        type=int,  help="Patient index to visualize.")
    parser.add_argument("--structures",   nargs="*", default=None,
                        help="Show structure masks. Pass names to filter, or no names for all.")
    parser.add_argument("--crop",         type=int, nargs=2, default=(0, 0), metavar=("ROW", "COL"),
                        help="Crop margins (rows, cols) to trim from each side of the image.")
    parser.add_argument("--save",         type=Path, default=None, metavar="PATH",
                        help="Save a static, high-DPI figure to this path instead of opening the interactive window.")
    parser.add_argument("--slice",        type=int, default=0, metavar="IDX",
                        help="Slice index to show initially (or to save with --save).")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    data = load_patient(args.serialized_dir, args.patient)

    visualize(
        ct=              data["ct"],
        dose=            data["rd"],
        structs=         data["rs"] if args.structures is not None else None,
        structure_names= args.structures if args.structures        else None,
        crop=            tuple(args.crop),
        slice_idx=       args.slice,
        save_path=       args.save,
    )


if __name__ == "__main__":
    main()
