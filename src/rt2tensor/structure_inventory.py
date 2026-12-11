#%%

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------

@dataclass
class StructureInventory:
    structures:    dict[str, list[str]] = field(default_factory=dict)
    total_scanned: int                  = 0


    def all_names(self) -> list[str]:
        """All unique structure names across the dataset, sorted alphabetically."""
        return sorted({name for names in self.structures.values() for name in names})

    def counts(self) -> Counter:
        """Occurrence count per structure name across all patients."""
        return Counter(name for names in self.structures.values() for name in names)

    def summary(self) -> None:
        """Print all unique structure names with occurrence count."""
        n_scanned = self.total_scanned
        n_rs      = len(self.structures)
        print(f"Cases scanned:      {n_scanned}")
        print(f"RS detected:        {n_rs}/{n_scanned}")
        print(f"Unique structures:  {len(self.all_names())}\n")
        for name, count in sorted(self.counts().items()):
            print(f"  {count:>4}/{n_scanned}  {name}")


# ---------------------------------------------------------------------------
# Alias-gap check: which raw names in this dataset does aliases.json not
# resolve at all, so they'd silently be skipped no matter what's queried?
# ---------------------------------------------------------------------------

def _known_names(aliases: dict[str, list[str]]) -> set[str]:
    """
    Every raw DICOM ROI name select_structures() can actually resolve, given
    this alias table — lower-cased for case-insensitive comparison, matching
    select_structures()'s own matching. Includes each canonical name itself
    (not just its alias list), since select_structures() also accepts a raw
    name that matches the canonical literally.
    """
    known: set[str] = set()
    for canonical, alias_list in aliases.items():
        known.add(canonical.lower())
        known.update(name.lower() for name in alias_list)
    return known


def find_unmapped_structures(
    all_names: dict[str, int],
    aliases: dict[str, list[str]],
) -> dict[str, int]:
    """
    Structure names present in the data that aliases.json doesn't resolve to
    any canonical structure — candidates for a new aliases.json entry.

    Sorted by occurrence count (most common first, then alphabetically): a
    name appearing across many patients is far more likely to be a real,
    worth-aliasing structure than a one-off (couch hardware, a typo, a
    site-specific QA structure).

    Deliberately NOT fuzzy-matched against existing canonicals to suggest a
    likely target — tried it (difflib.SequenceMatcher) and it isn't reliable
    for this data: 'ThyroidGland' vs. its true match 'Thyroid' scores 0.74,
    while 'ConstrictorInf' vs. the anatomically distinct 'ConstrictorMid'
    scores 0.86. A cutoff that catches the real gap also confidently
    "matches" two different structures — worse than no suggestion, since it
    invites merging things that shouldn't be merged. Left for a human to
    decide, same as the ThyroidGland case was.
    """
    known    = _known_names(aliases)
    unmapped = {name: count for name, count in all_names.items() if name.lower() not in known}
    return dict(sorted(unmapped.items(), key=lambda kv: (-kv[1], kv[0])))

# ---------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------

def scan_structures(dicoms_path: Path, categorize_paths, load_dicom_files) -> StructureInventory:
    """
    Collect all structure names from every RS file in the dataset.
    """

    all_dirs = sorted(p for p in dicoms_path.iterdir() if p.is_dir())
    inventory = StructureInventory(total_scanned=len(all_dirs))
    for case_dir in all_dirs:
        categorized, skipped = categorize_paths(case_dir)   # was: categorized = categorize_paths(case_dir)
        rs_files = load_dicom_files(categorized["RS"])

        for rs in rs_files:
            if hasattr(rs, "StructureSetROISequence"):
                inventory.structures[case_dir.name] = [
                    roi.ROIName for roi in rs.StructureSetROISequence
                ]

    return inventory