"""Access to the AAV2 deep mutational scan used as the case study.

The scan distributes four processed tables rather than raw reads: two
independent A20 antibody selections, a packaging library, and a thermostability
series.  The escape phenotype is built from them exactly as the source analysis
scripts do -- antibody-arm frequency divided by packaging frequency, normalised
by the median among wild-type barcodes.

Nothing here depends on the parent AAV tool: the small amount of shared
machinery was vendored so the case study can be reproduced on its own.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "aav"

#: the index levels every table shares
INDEX = ["abs_pos", "aa", "wt_bc", "lib_type"]

#: columns the source analysis drops as failed replicates
BAD_REPS = [
    ("CMV", "virus", "1", "a", "count", "GEN00105095"),
    ("CMV", "virus", "2", "a", "count", "GEN00105096"),
    ("Rep", "virus", "4", "c", "count", "GEN00105094"),
    ("Rep", "virus", "3", "c", "count", "GEN00105093"),
]

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}


def packaging_rep2_frequency() -> pd.Series:
    """Packaging frequency of the Rep-4 library: the denominator of selection."""
    counts = pd.read_csv(DATA / "aav_packaging_all.csv.gz",
                         index_col=list(range(0, 11)), header=[0, 1, 2, 3, 4, 5],
                         low_memory=False)
    counts = counts.drop(labels=[c for c in BAD_REPS if c in counts.columns], axis=1)
    counts = counts.T.groupby(level=[0, 1, 2]).sum().T
    rep2 = counts.xs(("Rep", "4"), level=["promoter", "virus_rep"], axis=1)
    rep2 = rep2.groupby(level=INDEX).sum().sum(axis=1)
    return rep2 / np.nansum(rep2)


def antibody_frequency() -> pd.DataFrame:
    """Per (position, substitution) antibody-library frequency -- the numerator.

    The file carries **two** count columns, both named ``count`` in the CSV so
    pandas renames the second.  They are the two A20 selections distributed with
    the dataset; the GEO sample titles name them
    ``antibody_A20_AAV_rep_1`` and ``antibody_A20_AAV_rep_2``.
    """
    counts = pd.read_csv(DATA / "aav_antibody_all.csv.gz",
                         index_col=list(range(0, 11)), low_memory=False)
    summed = counts.groupby(level=INDEX).sum()
    return summed.apply(lambda column: column / np.nansum(column))


def selection(numerator: pd.DataFrame | None = None) -> pd.DataFrame:
    """The published escape measure: antibody over packaging, wild-type normalised."""
    numerator = antibody_frequency() if numerator is None else numerator
    ratio = numerator.div(packaging_rep2_frequency(), axis="index")
    ratio = ratio.replace([np.inf, -np.inf, 0], np.nan)
    return ratio.div(ratio.xs(1, level="wt_bc").median())


def load_positions() -> pd.DataFrame:
    """Per-VP1-position table: measured tolerance, exposure, and the features."""
    mapping = pd.read_csv(DATA / "numbering_map.csv")
    residues = pd.read_csv(DATA / "residue_sasa.csv")
    residues["vp1_pos"] = residues["pdb_resnum"].map(
        dict(zip(mapping["pdb_resnum"], mapping["vp1_pos"])))
    fitness = pd.read_csv(DATA / "fitness_packaging.csv")
    per_position = fitness.groupby("vp1_pos")["fitness_cmv"].median().rename("fit_med")
    return residues.merge(per_position, on="vp1_pos", how="inner").dropna(
        subset=["fit_med"])


def conservation() -> pd.DataFrame:
    """Per-position conservation across the paper's 18-serotype alignment."""
    from Bio import AlignIO

    alignment = AlignIO.read(DATA / "AAV_protein_alignment.phy", "phylip")
    aav2 = next(str(record.seq) for record in alignment if record.id == "aav2")
    long = np.array([list(str(record.seq)) for record in alignment], dtype="<U1")
    assert long.shape[1] == len(aav2)

    rows, position = [], 0
    for column, letter in enumerate(aav2):
        if letter == "-":
            continue                      # a gap in AAV2 is a position VP1 lacks
        position += 1
        values = long[:, column]
        present = values[values != "-"]
        rows.append({
            "vp1_pos": position,
            "conservation": float((present == letter).mean()),
            "entropy": float(-sum((n / len(present)) * np.log(n / len(present))
                                  for n in Counter(present).values())),
        })
    return pd.DataFrame(rows)


def residue_order(pdb: Path) -> list:
    """``[(pdb_resnum, one_letter), ...]`` in file order, for the structure."""
    from Bio.PDB import PDBParser

    structure = PDBParser(QUIET=True).get_structure("t", str(pdb))
    return [(int(residue.id[1]), AA3_TO_1[residue.resname])
            for residue in structure[0]["A"]
            if residue.id[0] == " " and residue.resname in AA3_TO_1]
