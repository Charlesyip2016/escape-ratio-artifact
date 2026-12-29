"""Sweep the ratio diagnostic across selection strength, for every reachable dataset.

Two things had to be learned before this scan was worth running, and both came
from getting it wrong first:

1. **Which file you pick changes the answer by two orders of magnitude.**  A
   first pass took the smallest ``prob_escape`` file per dataset and got
   R2 = 0.000 on RSV; the median-sized file from the same dataset gives 0.81.
2. **Selection strength is the variable, not the virus.**  Within one SARS-CoV-2
   dataset, raising the antibody concentration takes the numerator from a median
   count of 116 (25% zeros) to 1 (80% zeros) -- and the numerator-denominator R2
   from 0.72 to ~0.  A scan that reports one number per dataset averages that
   away.

So this scans **one selection per dataset, across its concentrations**, and
reports the count statistics beside the diagnostic, because the counts are what
explain it.

Every repository in the ``dms-vep`` organisation runs the same pipeline, whose
per-selection output carries the numerator, the denominator and the published
escape value in one file:

    barcode, aa_substitutions, prob_escape, prob_escape_uncensored,
    antibody_count, no-antibody_count

    python analysis/02_sweep_diagnostic.py               # every dataset
    python analysis/02_sweep_diagnostic.py --limit 3     # first three
    python analysis/02_sweep_diagnostic.py --per 5       # 5 concentrations each (the default)

The diagnostic is computed **barcode by barcode**, over the barcodes with both
counts positive: that is the level at which the files report the counts.  A
"selection" is whatever one selection directory holds -- for most datasets an
antibody titration, for the SARS-CoV-2 datasets also soluble ACE2, which the
pipeline records in the same ``antibody_count`` column.

Outputs: analysis/results/dms_sweep.json, analysis/results/dms_sweep.txt
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from io import StringIO
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ORG, RESULTS, dataset_file, dataset_tree, http, raw_url,
)

import numpy as np
import pandas as pd
from scipy import stats


#: (label, repo).  Deliberately spans viruses and assay designs; several are
#: expected to sit in the harmless regime, which is the point.
DATASETS = [
    ("RSV F", "dms-vep/RSV_Long_F_DMS"),
    ("SARS-CoV-2 XBB.1.5 spike", "dms-vep/SARS-CoV-2_XBB.1.5_spike_DMS"),
    ("SARS-CoV-2 Omicron BA.2 spike", "dms-vep/SARS-CoV-2_Omicron_BA.2_spike_DMS"),
    ("SARS-CoV-2 Delta spike", "dms-vep/SARS-CoV-2_Delta_spike_DMS_REGN10933"),
    ("HIV Env TRO11", "dms-vep/HIV_Envelope_TRO11_DMS_007"),
    ("HIV Env BF520 (04-A06)", "dms-vep/HIV_Envelope_BF520_DMS_04-A06"),
    ("Influenza H3 (Massachusetts 2022)", "dms-vep/Flu_H3_Massachusetts2022_DMS"),
    ("Influenza H7 (Anhui 2013)", "dms-vep/Flu_H7_Anhui13_DMS"),
    ("Lassa GP", "dms-vep/LASV_Josiah_GP_DMS"),
    ("Nipah RBP", "dms-vep/Nipah_Malaysia_RBP_DMS"),
    ("Rabies G", "dms-vep/RABV_Pasteur_G_DMS"),
    ("Chikungunya E", "dms-vep/CHIKV-181-25-E-DMS"),
    ("Human 229E spike", "dms-vep/229E_spike_1984_DMS"),
]




def concentration_of(stem: str) -> float | None:
    """A *hint* at the antibody concentration from a file name, or None.

    Naming is not consistent enough to be trusted: ``..._ACE2_233`` puts the
    concentration last, ``...-10-1074-20.0-1`` puts a sequencing-replicate index
    after it, and ``RSV-F-LibB-250723-NirFab-15`` has a date two tokens earlier
    that parses just as happily.  Parsing a trailing replicate index off first -- the rule that
    suits the HIV names -- turned every RSV concentration into the date
    250723.  So this is reported as a label only; the analysis is ordered by
    **measured** selection strength instead.
    """
    for token in reversed(re.split(r"[_\-]", stem)):
        try:
            return float(token)
        except ValueError:
            continue
    return None


def group_by_selection(paths: list) -> dict:
    """``{selection_dir: [(concentration, path), ...]}``."""
    grouped: dict = {}
    for path in paths:
        if not path.endswith("_prob_escape.csv"):
            continue
        selection = path.rsplit("/", 1)[0]
        concentration = concentration_of(Path(path).stem.replace("_prob_escape", ""))
        if concentration is None:
            continue
        grouped.setdefault(selection, []).append((concentration, path))
    for points in grouped.values():
        points.sort(key=lambda item: item[1])
    return grouped


def diagnose(text: str) -> dict:
    """The diagnostic, plus the count statistics that explain it."""
    frame = pd.read_csv(StringIO(text))
    needed = {"antibody_count", "no-antibody_count"}
    if not needed.issubset(frame.columns):
        raise ValueError(f"missing columns: {list(frame.columns)}")
    frame = frame.dropna(subset=list(needed))
    zeros = float((frame["antibody_count"] == 0).mean())
    usable = frame[(frame["antibody_count"] > 0) & (frame["no-antibody_count"] > 0)]
    if len(usable) < 300:
        raise ValueError(f"only {len(usable)} usable rows")
    log_a = np.log(usable["antibody_count"].to_numpy(float))
    log_p = np.log(usable["no-antibody_count"].to_numpy(float))
    slope, _, r, _, _ = stats.linregress(log_p, log_a)
    var_a, var_ratio = float(log_a.var()), float((log_a - log_p).var())
    return {
        "n": int(len(usable)),
        "r2": round(float(r ** 2), 3),
        "slope": round(float(slope), 3),
        "spearman": round(float(stats.spearmanr(log_p, log_a).statistic), 3),
        "var_removed_pct": round(100 * (1 - var_ratio / var_a), 1),
        "median_antibody_count": float(usable["antibody_count"].median()),
        "fraction_antibody_zero": round(zeros, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--per", type=int, default=5,
                        help="concentrations sampled per dataset (default 5)")
    args = parser.parse_args()

    out, results = [], []
    datasets = DATASETS[:args.limit] if args.limit else DATASETS

    def emit(line=""):
        print(line, flush=True)
        out.append(line)

    emit("=" * 104)
    emit("Ratio diagnostic vs selection strength")
    emit("=" * 104)

    for label, repo in datasets:
        emit()
        emit(f"--- {label}  ({repo}) ---")
        try:
            paths = dataset_tree(repo)
        except Exception as exc:                                # noqa: BLE001
            emit(f"  tree unavailable: {str(exc)[:80]}")
            results.append({"label": label, "repo": repo, "error": str(exc)[:200]})
            continue

        grouped = group_by_selection(paths)
        if not grouped:
            emit("  no concentration-labelled prob_escape files")
            results.append({"label": label, "repo": repo, "error": "no data"})
            continue
        # the selection with the most concentrations tells the clearest story
        selection = max(grouped, key=lambda key: len(grouped[key]))
        points = grouped[selection]
        if len(points) > args.per:
            index = np.linspace(0, len(points) - 1, args.per).round().astype(int)
            points = [points[i] for i in sorted(set(index))]
        emit(f"  selection: {selection.split('/')[-1][:60]}")

        curve = []
        for hint, path in points:
            try:
                text = http(raw_url(repo, path)
                            ).decode("utf-8", errors="ignore")
                point = diagnose(text)
            except Exception as exc:                            # noqa: BLE001
                emit(f"  {path.split('/')[-1][:48]}  {type(exc).__name__}: "
                     f"{str(exc)[:40]}")
                continue
            point["name_hint"] = hint
            point["file"] = path
            curve.append(point)

        # Ordered by measured selection strength, not by the parsed name: the
        # fraction of barcodes with no antibody reads is what the hypothesis is
        # actually about, and it cannot be mis-parsed.
        curve.sort(key=lambda point: point["fraction_antibody_zero"])
        emit(f"  {'ab=0':>7} {'ab median':>10} {'variants':>9} {'R2':>7} "
             f"{'slope':>7} {'rho':>7} {'var removed':>12}")
        for point in curve:
            emit(f"  {100 * point['fraction_antibody_zero']:>6.1f}% "
                 f"{point['median_antibody_count']:>10.0f} {point['n']:>9,} "
                 f"{point['r2']:>7.3f} {point['slope']:>7.3f} "
                 f"{point['spearman']:>7.3f} {point['var_removed_pct']:>11.0f}%")
        results.append({"label": label, "repo": repo, "selection": selection,
                        "curve": curve})

    emit()
    emit("=" * 104)
    flat = [point for record in results for point in record.get("curve", [])]
    if flat:
        r2s = sorted(point["r2"] for point in flat)
        emit(f"{len(flat)} concentration points across "
             f"{len([r for r in results if r.get('curve')])} datasets")
        emit(f"  numerator-denominator R2 : min {r2s[0]:.3f}  "
             f"median {r2s[len(r2s) // 2]:.3f}  max {r2s[-1]:.3f}")
        emit("  AAV2 A20 (validation/19) sits at R2 = 0.79, 78% of variance removed")

    (RESULTS / "dms_sweep.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    (RESULTS / "dms_sweep.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwrote {RESULTS / 'dms_sweep.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
