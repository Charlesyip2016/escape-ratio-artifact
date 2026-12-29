"""The replicate test across every dataset that has the multi-library structure.

The question is whether the more the numerator and denominator share, the more
of the numerator's reproducibility the ratio throws away.  The statistic of
record is the difference between the two cross-library correlations (delta rho,
written Δρ in the manuscript); the ratio of the two ("kept") is stored beside it
and is reported in the supplement only.  One dataset cannot say whether such a
trend is a property of ratio-defined endpoints or of that dataset, so this runs
the test on every dataset the finder flags, with the same construction.

``01_find_multilibrary_datasets.py`` finds the repositories whose files name a
library; this runs them all with the same test, matching selection strength
between libraries by the pair of files whose median counts are closest in log
space.  The roster is read from the finder's output rather than copied, so the
two stay in step.

The multi-library structure means: the SAME selection made in two separately
constructed, separately packaged libraries.  Different barcodes, different
library composition, so agreement between them is real reproducibility rather
than resampling.  Everything is compared at the variant level, because barcodes
do not carry across libraries.

The primary roster is chosen here, by the rules in ``roster.py`` that the scripts
downstream of this one import as well.  An audit of 2026-12-21 found three
things about the screened rows, and the author decided how each is handled:

* The screen matches condition names without regard to what was selected.  Ten
  of the usable rows are ACE2 binding, pH stability, MHC-II binding or HA
  binding selections (nine condition names; ``230614-monomeric_ACE2`` is
  published under two repositories).  They are not antibody or serum escape and
  are kept out of the primary roster.
* One selection is published under two repositories and would enter twice:
  ``240216-A43-10.4`` (``..._VRC_mAbs`` and ``..._VRC_A43-10.4``, byte-identical
  files).  The copy under ``..._VRC_A43-10.4`` is dropped.
* A repository is taken as a dataset, and the clustering statistics stay at that
  level.  Several repositories publish different antibody panels assayed on the
  same two libraries, so the 22 repositories are 9 library pairs and the
  dataset-level statistics treat the panels as independent.  The size of that
  dependence, and the trend on each alternative roster, is in
  ``roster_sensitivity.json``, from ``17_roster_sensitivity.py``.

Of the 80 screened rows, 77 reach a numerator agreement of 0.05; the primary
roster is the 66 antibody and serum rows that remain, across 19 repositories.
Every screened row is kept in ``replicate_multi_all.json``.

    python analysis/03_replicate_test.py
    python analysis/03_replicate_test.py --conditions 6 --per 2

Outputs: analysis/results/replicate_multi.json, replicate_multi.txt (the
    primary roster); replicate_multi_all.json, replicate_multi_all.txt (every
    screened row); roster_counts.json (how one becomes the other)
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from io import StringIO
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ORG, RESULTS, dataset_file, dataset_tree, http, raw_url,
)
from roster import DUPLICATE_SELECTIONS, NON_ANTIBODY_CONDITIONS, primary_rows  # noqa: E402

import numpy as np
import pandas as pd
from scipy import stats

ORG = "dms-vep"

#: Fallback list, used only if the finder's output is missing.  Normally the
#: dataset list comes from multilibrary_scan.json, so the pipeline stays
#: "find, then test" rather than a hand-copied roster that drifts.
REPOS_FALLBACK = [
    ("RSV F", "dms-vep/RSV_Long_F_DMS"),
]


def datasets() -> list:
    """Every dataset the finder flagged, largest first."""
    scan = RESULTS / "multilibrary_scan.json"
    if not scan.exists():
        return REPOS_FALLBACK
    hits = json.loads(scan.read_text(encoding="utf-8"))
    hits.sort(key=lambda hit: -hit["n_shared_conditions"])
    out = []
    for hit in hits:
        # the finder stores the bare repository name; the API needs the owner
        repo = hit["repo"]
        if "/" not in repo:
            repo = f"{ORG}/{repo}"
        label = repo.replace(f"{ORG}/", "").replace("_DMS", "").replace("_", " ")
        out.append((label[:30], repo))
    return out

LIBRARY = re.compile(r"(?:^|[-_])((?:Lib|LIB|lib)[A-Za-z0-9]{0,3})(?=[-_]|$)")




def split_name(path: str) -> tuple:
    """``(library, condition)`` from a prob_escape path, or ``(None, None)``."""
    stem = Path(path).stem.replace("_prob_escape", "")
    match = LIBRARY.search(stem)
    if not match:
        return None, None
    condition = (stem[:match.start()] + "-" + stem[match.end():]).strip("-_")
    condition = re.sub(r"[-_]\d{6}", "", condition)
    condition = re.sub(r"[-_][\d.]+$", "", condition)
    return match.group(1), condition


def variant_table(text: str) -> pd.DataFrame:
    frame = pd.read_csv(StringIO(text))
    frame = frame[(frame["antibody_count"] > 0) & (frame["no-antibody_count"] > 0)]
    grouped = frame.groupby("aa_substitutions")[
        ["antibody_count", "no-antibody_count"]].sum()
    grouped = grouped[(grouped > 0).all(axis=1)]
    grouped["log_ab"] = np.log(grouped["antibody_count"])
    grouped["ratio"] = np.log(grouped["antibody_count"] / grouped["no-antibody_count"])
    return grouped


def load(repo: str, path: str):
    """One selection's per-variant table, or None if it is too small."""
    text = http(raw_url(repo, path)).decode("utf-8", errors="ignore")
    table = variant_table(text)
    return table if len(table) >= 400 else None


def diagnostic(table: pd.DataFrame) -> tuple:
    log_ab = table["log_ab"].to_numpy(float)
    log_no = np.log(table["no-antibody_count"].to_numpy(float))
    slope, _, r, _, _ = stats.linregress(log_no, log_ab)
    var_ab = float(log_ab.var())
    var_ratio = float((log_ab - log_no).var())
    return (round(float(r ** 2), 3),
            round(100 * (1 - var_ratio / var_ab), 1),
            float(table["antibody_count"].median()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    #: Six is what the manuscript's committed artifacts were produced with and
    #: what its Methods describe ("we took up to six conditions").  The default
    #: has to match, or a plain re-run disagrees with the committed numbers for
    #: a reason that has nothing to do with the data.
    parser.add_argument("--conditions", type=int, default=6,
                        help="conditions tested per dataset (default 6)")
    parser.add_argument("--per", type=int, default=2,
                        help="concentration files fetched per library (default 2)")
    args = parser.parse_args()

    out, all_rows = [], []

    def emit(line=""):
        print(line, flush=True)
        out.append(line)

    emit("=" * 100)
    emit(f"Does the ratio keep what the numerator knew?  {len(datasets())} datasets, independent libraries")
    emit("=" * 100)

    for label, repo in datasets():
        emit()
        emit(f"--- {label}  ({repo}) ---")
        try:
            paths = [path for path in dataset_tree(repo)
                     if path.endswith("_prob_escape.csv")]
        except Exception as exc:                                # noqa: BLE001
            emit(f"  tree unavailable: {str(exc)[:70]}")
            continue

        grouped = defaultdict(lambda: defaultdict(list))
        for path in paths:
            library, condition = split_name(path)
            if library and condition:
                grouped[condition][library].append(path)
        shared = {c: libs for c, libs in grouped.items() if len(libs) >= 2}
        emit(f"  conditions measured in two libraries: {len(shared)}")
        if not shared:
            continue

        # even spacing over the alphabetically ordered conditions, so the sample
        # is not all one antibody family
        names = sorted(shared)
        if len(names) > args.conditions:
            index = np.linspace(0, len(names) - 1, args.conditions).round().astype(int)
            names = [names[i] for i in sorted(set(index))]

        emit(f"  {'condition':<26} {'variants':>9} {'R2 A/B':>13} "
             f"{'numerator':>10} {'ratio':>8} {'kept':>7} {'delta':>9}")
        for condition in names:
            libraries = shared[condition]
            try:
                tables = {}
                for library, files in libraries.items():
                    got = []
                    for path in files[:args.per]:
                        table = load(repo, path)
                        if table is not None:
                            got.append((path, table))
                    if got:
                        tables[library] = got
            except Exception as exc:                            # noqa: BLE001
                emit(f"  {condition[:24]:<26} {type(exc).__name__}: {str(exc)[:40]}")
                continue
            if len(tables) < 2:
                continue

            # closest pair by median count, in log space (selection strength)
            best, best_gap = None, None
            keys = sorted(tables)
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    for path_a, a in tables[keys[i]]:
                        for path_b, b in tables[keys[j]]:
                            gap = abs(np.log10(a["antibody_count"].median() + 1)
                                      - np.log10(b["antibody_count"].median() + 1))
                            if best_gap is None or gap < best_gap:
                                best, best_gap = (path_a, a, path_b, b), gap
            if best is None:
                continue
            path_a, a, path_b, b = best
            joined = a.join(b, lsuffix="_A", rsuffix="_B", how="inner")
            if len(joined) < 400:
                emit(f"  {condition[:24]:<26} only {len(joined)} shared variants")
                continue

            rho_num = float(stats.spearmanr(joined["log_ab_A"],
                                            joined["log_ab_B"]).statistic)
            rho_ratio = float(stats.spearmanr(joined["ratio_A"],
                                              joined["ratio_B"]).statistic)
            r2_a, removed_a, _ = diagnostic(a)
            r2_b, removed_b, _ = diagnostic(b)
            # Two ways to express the same comparison.  The kept value is a ratio
            # of correlations and is unstable when the numerator's agreement
            # approaches zero; delta rho is a plain difference and is the
            # statistic the manuscript's inference rests on.  Both are stored,
            # and rows whose numerator agreement is too small for the ratio to
            # mean anything are marked rather than silently dropped.
            kept = rho_ratio / rho_num if abs(rho_num) > 0.05 else None
            all_rows.append({
                "dataset": label, "condition": condition,
                "file_A": path_a, "file_B": path_b,
                "n_shared": int(len(joined)),
                "r2": round((r2_a + r2_b) / 2, 3),
                "var_removed": round((removed_a + removed_b) / 2, 1),
                "rho_numerator": round(rho_num, 3),
                "rho_ratio": round(rho_ratio, 3),
                "delta_rho": round(rho_ratio - rho_num, 3),
                "kept": (round(kept, 3) if kept is not None else None),
            })
            kept_text = f"{kept:>7.2f}" if kept is not None else f"{'--':>7}"
            emit(f"  {condition[:24]:<26} {len(joined):>9,} "
                 f"{r2_a:>6.3f}/{r2_b:<6.3f} {rho_num:>10.3f} "
                 f"{rho_ratio:>8.3f} {kept_text} {rho_ratio - rho_num:>+9.3f}")

    emit()
    emit("=" * 100)
    full_rows = all_rows
    full_transcript = list(out)
    all_rows = primary_rows(full_rows)
    usable = [r for r in all_rows if r["kept"] is not None]
    emit(f"primary roster: {len(all_rows)} antibody/serum rows after de-duplication "
         f"across {len({r['dataset'] for r in all_rows})} repositories; "
         f"{len(usable)} have numerator agreement >= 0.05")
    # The manuscript states how the screened rows become the primary roster
    # (80, 77, 10, 1, 66, 19).  Writing the counts down lets
    # manuscript/check_prose_numbers.py confirm them from an artifact instead
    # of taking them on trust.
    with_agreement = [r for r in full_rows if r["kept"] is not None]
    roster_counts = {
        "screened_rows": len(full_rows),
        "screened_repositories": len({r["dataset"] for r in full_rows}),
        "rows_below_numerator_agreement": len(full_rows) - len(with_agreement),
        "rows_with_numerator_agreement": len(with_agreement),
        "non_antibody_rows": sum(r["condition"] in NON_ANTIBODY_CONDITIONS
                                 for r in with_agreement),
        "duplicate_rows": sum((r["dataset"], r["condition"]) in DUPLICATE_SELECTIONS
                              for r in with_agreement),
        "primary_rows": len(all_rows),
        "primary_repositories": len({r["dataset"] for r in all_rows}),
    }
    (RESULTS / "roster_counts.json").write_text(
        json.dumps(roster_counts, indent=2) + "\n", encoding="utf-8")
    if usable:
        r2 = np.array([r["r2"] for r in usable])
        kept = np.array([r["kept"] for r in usable])
        rho = stats.spearmanr(r2, kept)
        emit(f"{len(all_rows)} conditions across "
             f"{len({r['dataset'] for r in all_rows})} datasets "
             f"({len(usable)} usable: numerator agreement above 0.05)")
        emit()
        emit("  per dataset:")
        for label, _ in datasets():
            sub = [r for r in usable if r["dataset"] == label]
            if not sub:
                continue
            emit(f"    {label:<22} n={len(sub):>2}  "
                 f"R2 median {np.median([r['r2'] for r in sub]):.3f}  "
                 f"numerator {np.median([r['rho_numerator'] for r in sub]):+.3f} -> "
                 f"ratio {np.median([r['rho_ratio'] for r in sub]):+.3f}  "
                 f"kept {np.median([r['kept'] for r in sub]):.2f}")
        emit()
        emit(f"  overall Spearman(R2, delta rho) = "
             f"{stats.spearmanr(r2, np.array([r['delta_rho'] for r in usable])).statistic:+.3f}"
             f"  (p = {stats.spearmanr(r2, np.array([r['delta_rho'] for r in usable])).pvalue:.1e},"
             f" n = {len(usable)})")
        emit(f"  overall Spearman(R2, kept)      = {rho.statistic:+.3f}"
             f"  (p = {rho.pvalue:.1e}, n = {len(usable)})")
        emit("  delta rho is the primary statistic; kept is the same comparison as a")
        emit("  ratio and is unstable where the numerator's agreement is small.")
        emit("  Neither n is the right n: conditions cluster within datasets.  The")
        emit("  dataset-level, within-dataset and cluster-bootstrap versions are in")
        emit("  analysis/08_grouped_statistics.py.")
        # Both medians must come from the *same* masked rows.  An earlier version
        # masked the ratio and the kept-value but took the numerator over every
        # usable row, printing the overall median in both halves and making it
        # look as though the two had identical numerator agreement.  They do not
        # (+0.19 against +0.42), and R2 correlates with that agreement at +0.75 --
        # so "the halves are matched" is not available here.  What is available
        # is a within-group paired test, which needs no matching.
        half = np.median(r2)
        for name, mask in (("R2 above median", r2 >= half), ("R2 below median", r2 < half)):
            if mask.sum() == 0:
                continue
            sub = [row for row, keep in zip(usable, mask) if keep]
            numerator = np.array([row["rho_numerator"] for row in sub])
            ratio = np.array([row["rho_ratio"] for row in sub])
            paired = stats.wilcoxon(ratio, numerator)
            emit(f"    {name}: n={int(mask.sum())}  "
                 f"numerator {np.median(numerator):+.3f} -> ratio {np.median(ratio):+.3f}  "
                 f"difference {np.median(ratio - numerator):+.3f} "
                 f"(paired p={paired.pvalue:.1e})  "
                 f"kept {np.median([row['kept'] for row in sub]):.2f}")

        # Does R2 still predict the paired difference once each condition's own
        # numerator agreement is partialled out?
        numerator_all = np.array([row["rho_numerator"] for row in usable])
        ratio_all = np.array([row["rho_ratio"] for row in usable])
        difference = ratio_all - numerator_all
        residual_difference = difference - np.polyval(
            np.polyfit(numerator_all, difference, 1), numerator_all)
        residual_r2 = r2 - np.polyval(np.polyfit(numerator_all, r2, 1), numerator_all)
        partial = stats.spearmanr(residual_r2, residual_difference)
        emit()
        emit(f"  R2 vs numerator agreement: {stats.spearmanr(r2, numerator_all).statistic:+.3f}"
             f"  (why the two halves cannot be matched on it)")
        emit(f"  R2 vs delta rho, numerator agreement partialled out: "
             f"{partial.statistic:+.3f}  (p = {partial.pvalue:.1e})")
        emit()
        emit("  AAV2 A20 (validation/19): numerator 0.894 -> ratio 0.332, kept 0.37, R2 0.79")

    (RESULTS / "replicate_multi_all.txt").write_text(
        "\n".join(full_transcript) + "\n", encoding="utf-8")
    (RESULTS / "replicate_multi_all.json").write_text(
        json.dumps(full_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (RESULTS / "replicate_multi.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    (RESULTS / "replicate_multi.json").write_text(
        json.dumps(all_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwrote {RESULTS / 'replicate_multi.json'}, the full roster "
          f"replicate_multi_all.json and roster_counts.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
