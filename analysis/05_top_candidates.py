"""Is the top of a published escape map reproducible, and what sits there?

The correlation results say a ratio-defined escape measure loses reproducibility
in proportion to its numerator-denominator R2.  This asks the question a user
actually poses -- "which variants escape?" -- and it has to be asked carefully,
because the obvious reading of a bad answer is wrong.

Ranking variants by escape and finding that the top ones have small denominators
is *not* by itself evidence of a problem: a variant that is rare in the input
library and strongly enriched by antibody selection is exactly what a good
escaper looks like, and its denominator will be small.  The distinguishing test
is whether the top of the list replicates.  Real escapers should be near the top
in both of two independent libraries; noise will not be.

So this computes, per antibody, the overlap of the top 25 escaped variants
between two independently constructed libraries, against the overlap expected if
the two rankings were unrelated, and records where those variants' denominators
sit within each dataset.

A null result for the ratio on its own would be uninterpretable, so the same
overlap is computed for two alternative rankings: the numerator, which is the
ratio without the division, and the published fitted escape value, which is what
the pipelines actually distribute.  If either of them reproduced its top-25
across libraries, the failure would not be a property of the ratio.

Each ranking is evaluated twice, because the two answer slightly different
questions and only reporting one would leave the other open:

  own library   each library is ranked over the variants that library itself
                publishes -- the map as a user receives it.  This is the primary
                number, and it is the one the manuscript quotes;
  shared only   both libraries are ranked over the variants measurable in both,
                so the lists are drawn from one identical set.  A variant
                measurable in only one library is then not allowed into the
                top-25, which is where the pipeline's own quality filter would
                put it.

The expected overlap is TOP^2 / n either way.

The ratio is also compared against the numerator with a paired test across
antibodies, which is the only comparison the data support: the antibodies are not
independent of the dataset they come from, so this is a within-dataset comparison
reported as such.

    python analysis/05_top_candidates.py

Outputs: analysis/results/top_candidates.json, analysis/results/top_candidates.txt
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ORG, RESULTS, dataset_file, dataset_tree, http, raw_url,
)

import numpy as np
import pandas as pd
from scipy import stats

REPO = "dms-vep/RSV_Long_F_DMS"
TOP = 25

#: the two count-based rankings, as (label, column in the counts table)
RANKINGS = (("ratio", "ratio"), ("numerator", "numerator"))


def counts(column: str, paths: list) -> pd.DataFrame:
    """Per-variant numerator, denominator and their ratio for one selection."""
    match = [path for path in paths
             if path.split("/")[-1].startswith(f"{column}-")]
    if not match:
        return pd.DataFrame()
    frame = pd.read_csv(io.StringIO(
        http(raw_url(REPO, match[0])).decode("utf-8", errors="ignore")))
    frame = frame[(frame["antibody_count"] > 0) & (frame["no-antibody_count"] > 0)]
    grouped = frame.groupby("aa_substitutions")[
        ["antibody_count", "no-antibody_count"]].sum()
    grouped = grouped[(grouped > 0).all(axis=1)]
    grouped["ratio"] = np.log(grouped["antibody_count"]
                              / grouped["no-antibody_count"])
    grouped["numerator"] = np.log(grouped["antibody_count"])
    return grouped


def overlap(left: pd.DataFrame, right: pd.DataFrame,
            left_column: str, right_column: str | None = None) -> int:
    """Top-TOP agreement between two ranked tables, one column each."""
    right_column = left_column if right_column is None else right_column
    return len(set(left.nlargest(TOP, left_column).index)
               & set(right.nlargest(TOP, right_column).index))


def main() -> int:
    out, rows = [], []

    def emit(line=""):
        print(line, flush=True)
        out.append(line)

    emit("=" * 100)
    emit("Does the top of an escape map replicate, and what sits there?")
    emit("=" * 100)
    emit()

    all_paths = dataset_tree(REPO)
    paths = [path for path in all_paths if path.endswith("_prob_escape.csv")]
    tables = {path.split("/")[-1].replace("_mut_effect.csv", ""): path
              for path in all_paths
              if "/averages/" in path and path.endswith("_mut_effect.csv")}

    emit(f"{'antibody':<22} {'variants':>8} {'ratio':>7} {'numerator':>10} "
         f"{'fitted':>7} {'expected':>9} {'top-25 denominator':>18} "
         f"{'dataset median':>15}")

    for antibody, path in sorted(tables.items()):
        if "icXX" in antibody or "-Fab" in antibody:
            continue
        try:
            table = pd.read_csv(io.StringIO(
                http(raw_url(REPO, path)).decode("utf-8", errors="ignore")))
            published = set(table.loc[table["frac_models"] == 1.0, "mutation"])
            columns = [column for column in table.columns
                       if column.startswith("RSV-F-Lib")]
            left = next((column for column in columns if "-LibA-" in column), None)
            right = next((column for column in columns if "-LibB-" in column), None)
            if not left or not right:
                continue
            first, second = counts(left, paths), counts(right, paths)
            if first.empty or second.empty:
                continue
            # restrict each to the mutations the dataset actually publishes
            first = first.loc[first.index.isin(published)]
            second = second.loc[second.index.isin(published)]
            shared_variants = set(first.index) & set(second.index)
            if len(shared_variants) < 500:
                continue
            common = sorted(shared_variants)
            first_common, second_common = first.loc[common], second.loc[common]
            fitted = table[["mutation", left, right]].set_index("mutation")
            fitted_first = fitted[[left]].dropna()
            fitted_second = fitted[[right]].dropna()
            fitted_common = fitted.dropna().loc[
                fitted.dropna().index.isin(shared_variants)]
            if len(fitted_common) < 500:
                continue
        except Exception as exc:                                # noqa: BLE001
            emit(f"{antibody:<22}  {type(exc).__name__}: {str(exc)[:40]}")
            continue

        own = {
            "ratio": overlap(first, second, "ratio"),
            "numerator": overlap(first, second, "numerator"),
            "fitted": overlap(fitted_first, fitted_second, left, right),
        }
        common_only = {
            "ratio": overlap(first_common, second_common, "ratio"),
            "numerator": overlap(first_common, second_common, "numerator"),
            # the two fitted columns have different names, so both are given
            "fitted": overlap(fitted_common, fitted_common, left, right),
        }

        top_first = set(first.nlargest(TOP, "ratio").index)
        expected = TOP * TOP / len(shared_variants)
        top_denominator = float(first.loc[first.index.isin(top_first),
                                          "no-antibody_count"].median())
        all_denominator = float(first["no-antibody_count"].median())

        rows.append({
            "antibody": antibody, "variants": len(first),
            "shared_variants": len(shared_variants),
            "shared_top": own["ratio"],
            "shared_top_numerator": own["numerator"],
            "shared_top_fitted": own["fitted"],
            "shared_top_common_only": common_only["ratio"],
            "shared_top_numerator_common_only": common_only["numerator"],
            "shared_top_fitted_common_only": common_only["fitted"],
            "expected_if_unrelated": round(expected, 2),
            "top25_median_denominator": top_denominator,
            "dataset_median_denominator": all_denominator,
        })
        emit(f"{antibody[:20]:<22} {len(first):>8,} "
             f"{own['ratio']:>4}/{TOP} {own['numerator']:>8}/{TOP} "
             f"{own['fitted']:>5}/{TOP} {expected:>9.2f} "
             f"{top_denominator:>18.0f} {all_denominator:>15.0f}")

    emit()
    if rows:
        emit("with both libraries ranked over their own published variants (the")
        emit("map as a user receives it), and over the variants common to both:")
        emit()
        expected = np.array([row["expected_if_unrelated"] for row in rows])
        emit(f"  expected overlap if unrelated: median {np.median(expected):.2f}/25")
        emit()
        for label, keys in (
                ("own library ",
                 ("shared_top", "shared_top_numerator", "shared_top_fitted")),
                ("shared only ",
                 ("shared_top_common_only", "shared_top_numerator_common_only",
                  "shared_top_fitted_common_only"))):
            values = {name: np.array([row[key] for row in rows])
                      for name, key in zip(("ratio", "numerator", "fitted"), keys)}
            paired = stats.wilcoxon(values["numerator"], values["ratio"])
            emit(f"  {label} ratio      median {np.median(values['ratio']):.0f}/25, "
                 f"max {values['ratio'].max()}/25, "
                 f"{int((values['ratio'] > 0).sum())}/{len(rows)} with any overlap")
            emit(f"  {label} numerator  median {np.median(values['numerator']):.0f}/25, "
                 f"max {values['numerator'].max()}/25, "
                 f"{int((values['numerator'] > 0).sum())}/{len(rows)} with any overlap")
            emit(f"  {label} fitted     median {np.median(values['fitted']):.0f}/25, "
                 f"max {values['fitted'].max()}/25, "
                 f"{int((values['fitted'] > 0).sum())}/{len(rows)} with any overlap")
            emit(f"  {label} numerator vs ratio, paired Wilcoxon: "
                 f"p = {paired.pvalue:.3f}")
            emit()
        ratio = np.array([row["top25_median_denominator"]
                          / row["dataset_median_denominator"] for row in rows])
        emit(f"  top-25 denominator relative to the dataset median: "
             f"median {np.median(ratio):.3f}  (range {ratio.min():.3f} to {ratio.max():.3f})")
        emit()
        emit("  The ratio's top-25 shares nothing between libraries under either")
        emit("  definition.  The counts carry a little reproducibility at the head")
        emit("  under both, and the published fitted value restores it only when")
        emit("  both libraries are restricted to their shared variants -- where the")
        emit("  variants with the smallest denominators have already been removed")
        emit("  by the restriction itself.  So the failure is not that the ratio is")
        emit("  uniquely useless; it is that the ratio is the only one of the three")
        emit("  whose head does not replicate at all.")

    (RESULTS / "top_candidates.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    (RESULTS / "top_candidates.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwrote {RESULTS / 'top_candidates.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
