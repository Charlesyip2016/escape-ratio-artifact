"""Primary replicate-test roster: unique antibody and serum selections.

A row is keyed by the repository label and selection condition emitted by
``03_replicate_test.py``. The primary roster excludes non-antibody selections
and retains only the first publication of an otherwise duplicated selection.
"""
from __future__ import annotations

NON_ANTIBODY_CONDITIONS = {
    "230613-antibody-dimeric-ACE2",
    "230614-monomeric_ACE2",
    "230822-pH",
    "231002-pH",
    "250301-monomeric_ACE2",
    "250517-monomeric_ACE2",
    "251218-duck_MHCII",
    "260107-duck_MHCII",
    "260529-H5",
}

# This publication is the duplicate of the same selection in the VRC mAbs repo.
DUPLICATE_SELECTIONS = {
    ("SARS-CoV-2 XBB.1.5 spike VRC A", "240216-A43-10.4"),
}


def is_primary_key(dataset: str, condition: str) -> bool:
    """Whether a repository/condition key belongs in the chosen primary roster."""
    return condition not in NON_ANTIBODY_CONDITIONS and (dataset, condition) not in DUPLICATE_SELECTIONS


def primary_rows(rows: list[dict]) -> list[dict]:
    """Return unique antibody/serum rows, preserving source order."""
    selected = []
    seen: set[tuple[str, str, int, float, float]] = set()
    for row in rows:
        if row.get("kept") is None or not is_primary_key(row["dataset"], row["condition"]):
            continue
        signature = (row["condition"], row["n_shared"], row["r2"],
                     row["rho_numerator"], row["rho_ratio"])
        if signature in seen:
            continue
        seen.add(signature)
        selected.append(row)
    return selected
