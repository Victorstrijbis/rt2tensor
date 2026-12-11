# RT2Tensor

**Bidirectional conversion of radiotherapy DICOM (CT, RTSTRUCT, RTDOSE, RTPLAN) to tensors, with configurable structure name mapping.**

RT2Tensor converts complete radiotherapy datasets into spatially aligned tensors, and converts tensors (e.g. model predictions) back into DICOM-RT that references the original patient data. It is, to our knowledge, the first open-source tool that does this for all four RT objects, including treatment plans at control-point level (MLC and jaw positions, gantry angles, meterset weights, monitor units).

- **Precheck** – checks a dataset before conversion and reports, per case, what would make the conversion fail.
- **Forward conversion** – CT, structures and dose to NIfTI; plan parameters to `.npz`.
- **Reverse conversion** – tensors (e.g. model predictions) back to DICOM-RT.
- **Structure mapping** – institution-specific structure names are mapped to canonical names through one editable file (`aliases.json`).
- **Inspection and comparison** – an interactive viewer for converted cases and a DICOM comparison tool.

> RT2Tensor is research software. Its output is labelled as research output and is not intended for clinical use.

## Installation

Python ≥ 3.10.

```bash
pip install rt2tensor
```

From source:

```bash
git clone https://github.com/victorstrijbis/rt2tensor
cd rt2tensor
pip install -e ".[test]"
```

## Quick start

The structures to convert are listed in a `query.json` file. The default list ships with the package; copy it to your working folder and edit it as needed:

```bash
cp "$(python -c "import importlib.resources as r; print(r.files('rt2tensor') / 'data' / 'query.json')")" query.json
```

```bash
# 1. Check the dataset
rt2tensor-precheck /data/DICOMs query.json

# 2. Convert to tensors (writes /data/DICOMs_serialized)
rt2tensor-dcm2t /data/DICOMs query.json --workers 8

# 3. Look at a converted case
rt2tensor-inspect /data/DICOMs_serialized 0 --structures Parotid Submandibular_L SpinalCord

# 4. Convert predictions back to DICOM-RT
rt2tensor-t2dcm /data/DICOMs_serialized /data/predictions

# 5. Compare original and written DICOM
rt2tensor-compare /data/DICOMs /data/predictions_dicom --workers 8
```

Every command has `--help`.

To test the reverse step without a model, pass the serialized folder as its own predictions:

```bash
rt2tensor-t2dcm /data/DICOMs_serialized /data/DICOMs_serialized --out_dir /data/roundtrip
rt2tensor-compare /data/DICOMs /data/roundtrip --workers 8
```

## Workflow

```
rt2tensor-precheck ──► rt2tensor-dcm2t ──► (your model) ──► rt2tensor-t2dcm
                         │                                  │
                   rt2tensor-inspect                       rt2tensor-compare
```

| Command | Input | Output |
|---|---|---|
| `rt2tensor-precheck` | DICOM folder | Integrity checks per case (headers, geometry, slice grid, references, plan, dose), structure inventory and query coverage. Errors predict which cases the conversion will refuse. |
| `rt2tensor-dcm2t` | DICOM folder | `<dicom_dir>_serialized/`: CT/RS/RD as NIfTI, RP as `.npz`, per case |
| `rt2tensor-t2dcm` | serialized folder + predictions | `<predictions_dir>_dicom/`: DICOM-RT per case (any subset of CT/RS/RD/RP) |
| `rt2tensor-inspect` | serialized folder | slice views of one case (CT, structures, dose) |
| `rt2tensor-compare` | two DICOM files, cases or folders | tag differences, structure volumes, Dice |

### Plan selection

Cases with several plans need a rule (`--plan`): `first` (default), `beams=N` (the plan with N treatment beams), or `label=TEXT`. The dose that refers to the selected plan is used. Setup and imaging beams are skipped. If you use `--plan`, give the same rule to `rt2tensor-precheck` and `rt2tensor-dcm2t`, so that the precheck checks the plan that will be converted.

## Command reference

Full `--help` output of each command.

<!-- help:start -->
<details>
<summary><code>rt2tensor-precheck</code></summary>

```text
usage: rt2tensor-precheck [-h] [--rt_objects {CT,RS,RD,RP} [{CT,RS,RD,RP} ...]] [--plan RULE]
                      [--structures_only] [--workers WORKERS]
                      dicoms_path [query ...]

Check a DICOM dataset before conversion.

positional arguments:
  dicoms_path           Folder with one subfolder per patient.
  query                 Optional: structure names, or a query .json file (as for the conversion).

options:
  -h, --help            show this help message and exit
  --rt_objects {CT,RS,RD,RP} [{CT,RS,RD,RP} ...]
                        RT DICOM object types required per case (default: CT RS RD RP).
  --plan RULE           As for the conversion: check that exactly one plan matches the rule
                        (first, beams=N or label=TEXT) and that a dose refers to it.
  --structures_only     Skip the integrity check (slow: reads every CT); only inventory and query
                        coverage.
  --workers WORKERS     Patients checked at once, in separate processes (default: 1). The reports
                        are the same for any number; the structure inventory always runs on one.
```

</details>

<details>
<summary><code>rt2tensor-dcm2t</code></summary>

```text
usage: rt2tensor-dcm2t [-h] [--resample_to {ct,rd}]
                      [--rt_objects {CT,RS,RD,RP} [{CT,RS,RD,RP} ...]] [--workers WORKERS]
                      [--plan RULE]
                      dicom_dir query [query ...]

Convert DICOM dataset to deep learning format.

positional arguments:
  dicom_dir             Path to the DICOM dataset directory.
  query                 Structure names, or a single .json file path.

options:
  -h, --help            show this help message and exit
  --resample_to {ct,rd}
                        Resample target: 'ct' or 'rd' (default: ct).
  --rt_objects {CT,RS,RD,RP} [{CT,RS,RD,RP} ...]
                        RT DICOM object types to load and process (default: CT RS RD RP).
  --workers WORKERS     Patients converted in parallel, one process each (default: 1). Each worker
                        needs the memory of one patient (a few GB for large CTs).
  --plan RULE           Plan rule for patients with several plans: first (default), beams=N (the
                        plan with N treatment beams) or label=TEXT. The dose that refers to the
                        chosen plan is used.
```

</details>

<details>
<summary><code>rt2tensor-t2dcm</code></summary>

```text
usage: rt2tensor-t2dcm [-h] [--out_dir OUT_DIR] [--rt_objects {CT,RS,RD,RP} [{CT,RS,RD,RP} ...]]
                      [--allow_other_grid] [--no_verify] [--workers WORKERS]
                      serialized_dir predictions_dir

Convert deep learning outputs back to DICOM-RT.

positional arguments:
  serialized_dir        Output folder of rt2tensor-dcm2t.
  predictions_dir       Predictions, one patient_NNN folder per patient.

options:
  -h, --help            show this help message and exit
  --out_dir OUT_DIR     Output folder (default: <predictions_dir>_dicom).
  --rt_objects {CT,RS,RD,RP} [{CT,RS,RD,RP} ...], --objects {CT,RS,RD,RP} [{CT,RS,RD,RP} ...]
                        Objects to write if a prediction exists (default: CT RS RD RP).
  --allow_other_grid    Accept predictions whose affine differs from the serialized grid.
  --no_verify           Skip reading the written DICOM back and comparing with the predictions.
  --workers WORKERS     Patients converted in parallel, one process each (default: 1).
```

</details>

<details>
<summary><code>rt2tensor-inspect</code></summary>

```text
usage: rt2tensor-inspect [-h] [--structures [STRUCTURES ...]] [--crop ROW COL] [--save PATH]
                     [--slice IDX]
                     serialized_dir patient

Visualize a serialized patient.

positional arguments:
  serialized_dir        Path to the serialized DICOM directory.
  patient               Patient index to visualize.

options:
  -h, --help            show this help message and exit
  --structures [STRUCTURES ...]
                        Show structure masks. Pass names to filter, or no names for all.
  --crop ROW COL        Crop margins (rows, cols) to trim from each side of the image.
  --save PATH           Save a static, high-DPI figure to this path instead of opening the
                        interactive window.
  --slice IDX           Slice index to show initially (or to save with --save).
```

</details>

<details>
<summary><code>rt2tensor-compare</code></summary>

```text
usage: rt2tensor-compare [-h] [--patient] [--all] [--aliases ALIASES] [--csv CSV] [--workers WORKERS]
                     a b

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

positional arguments:
  a                  dataset, patient folder or DICOM file A (e.g. the original)
  b                  dataset, patient folder or DICOM file B (e.g. the RT2Tensor reverse output)

options:
  -h, --help         show this help message and exit
  --patient          A and B are two patient folders
  --all              also list the differences that are expected for a reverse conversion
  --aliases ALIASES  pair renamed structures with this alias file (default: RT2Tensor's aliases.json)
  --csv CSV          per-structure volumes and Dice values to this CSV file
  --workers WORKERS  datasets: patients compared in parallel (default: 1)
```

</details>
<!-- help:end -->

## Input layout

Any folder layout works: files are sorted into CT, RS, RD and RP by their DICOM `Modality`, not by folder or file name. The only requirement is one sub-folder per case:

```
DICOMs/
├── case_001/          # flat: all files of one case
│   ├── CT.*.dcm
│   ├── RS.*.dcm
│   ├── RD.*.dcm
│   └── RP.*.dcm
└── case_002/
    └── ...            # nested sub-folders are fine too
```

## Output

`rt2tensor-dcm2t` writes one numbered folder per case to `<DICOM_dir>_serialized/`. The original case folder is recorded in `00-meta.json`:

```
DICOMs_serialized/
├── patient_000/
│   ├── 00-meta.json      # original geometry, structure resolution, warnings, source folder
│   ├── ct.nii.gz         # CT in HU
│   ├── masks.nii.gz      # structure masks, one channel per queried structure
│   ├── dose.nii.gz       # dose in Gy
│   └── rp.npz            # plan parameters
├── patient_001/
└── ...
```

`rp.npz` contains per beam and control point the MLC positions, gantry angles and cumulative meterset weights (0–1); per beam the jaw positions (first control point) and monitor units (`beam_meterset`). MU per control point = `meterset_weights × beam_meterset`.

All volumes are aligned on one grid: the CT grid by default, or the dose grid with `--resample_to rd`.

## Structure mapping

Two JSON files control which structures are converted and how they are recognized:

- **`query.json`** – the canonical structure names to convert.
- **`aliases.json`** – for each canonical name, the names used in clinical data:

```json
{
  "Parotid_L": ["Parotid_Lt", "L_Parotid", "Parotis_li"],
  "SpinalCord": ["Spinal_Cord", "Myelon"]
}
```

Matching ignores case; the canonical name always matches. To use RT2Tensor at a new institution, add its naming conventions to `aliases.json` and run `rt2tensor-precheck`: it lists every structure name that is not yet resolved.

Pass your own query file as the `query` argument. The alias file is part of the package (`src/rt2tensor/data/aliases.json`). To add your institution's names, install from source (see Installation) and edit that file. With `pip install -e`, your edits take effect immediately.

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests generate synthetic head-and-neck phantoms (CT, RTSTRUCT, RTDOSE, RTPLAN) with known geometry in four patient positions and several pixel spacings, and check the converted tensors against that geometry as well as the round trip back to DICOM.

## Citation

Citation details will be added once the accompanying manuscript is published.

## License

MIT – see `LICENSE`.

## Acknowledgements

Supported by the Swiss National Science Foundation (grant 10001696). Parts of the code were developed with AI coding assistance (Claude, Anthropic); the conversion is verified by the test suite described above.

