"""What the published columns contain, against what the manuscript analyses.

Two sentences in the first version of the manuscript made claims about the
pipeline's own columns that no artifact backed: that the published escape value
"tracks the raw log ratio almost exactly" (a correlation quoted to three
decimals that no script had computed), and that "we analyse the ratio as the
pipeline defines it".  Both are checked here from the files already read.

  the barcode column    What ``prob_escape`` holds, file by file: whether it is
                        the count ratio times a constant, where it is capped,
                        what ``prob_escape_uncensored`` holds, and what each
                        kind of zero count is assigned.  The head the committed
                        rule ranks -- the top 25 by raw count ratio -- is then
                        read off it: how many of its barcodes sit at the cap.

  the fitted value      The per-library value in the pipeline's averages table,
                        against the raw log ratio and the log numerator of every
                        concentration file of that library.

    python analysis/16_published_column.py

Outputs: analysis/results/published_column.json, .txt
"""

from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NETWORK_READS, RESULTS, dataset_tree, http, raw_url  # noqa: E402

import numpy as np
import pandas as pd
from scipy import stats

REPO = "dms-vep/RSV_Long_F_DMS"
COUNTS = ["antibody_count", "no-antibody_count"]
TOP_K = 25


def variants(text: str) -> pd.DataFrame:
    """The barcode rows of one file that carry a substitution and two counts."""
    frame = pd.read_csv(io.StringIO(text)).dropna(subset=COUNTS)
    return frame[frame["aa_substitutions"].notna()].copy()


def files_for(prob_escape: list, column: str) -> list:
    """The concentration files of one library column, in concentration order."""
    pattern = re.compile(rf"^{re.escape(column)}-(\d+)_prob_escape\.csv$")
    return sorted((item for item in prob_escape if pattern.match(item.split("/")[-1])),
                  key=lambda item: int(pattern.match(item.split("/")[-1]).group(1)))


def double_positive(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[(frame["antibody_count"] > 0) & (frame["no-antibody_count"] > 0)]


def column_semantics(frame: pd.DataFrame) -> dict:
    """What ``prob_escape`` holds, relative to the two counts, in one file."""
    both = double_positive(frame)
    at_cap = both["prob_escape"] == 1
    out = {
        "variant_barcodes": int(len(frame)),
        "double_positive": int(len(both)),
        "at_cap": int(at_cap.sum()),
        "at_cap_share": round(float(at_cap.mean()), 4),
        "control_count_median_at_cap": float(both.loc[at_cap, "no-antibody_count"].median()) if at_cap.any() else None,
        "control_count_median_below_cap": float(both.loc[~at_cap, "no-antibody_count"].median()) if (~at_cap).any() else None,
    }
    if "prob_escape_uncensored" in frame:
        unc = both["prob_escape_uncensored"]
        scale = unc / (both["antibody_count"] / both["no-antibody_count"])
        # the published column is printed to four decimals, so the constant is
        # asked for to the rounding, not to a relative tolerance: a small
        # constant would otherwise look inconstant on every depleted barcode
        out.update({
            "cap_is_min_of_uncensored_and_one": bool(np.allclose(
                both["prob_escape"], np.minimum(unc, 1.0))),
            "scale_median": round(float(scale.median()), 4),
            "scale_constant_share": round(float((abs(unc - scale.median()
                                                     * both["antibody_count"] / both["no-antibody_count"]) <= 1e-4).mean()), 4),
        })
    no_control = frame[(frame["antibody_count"] > 0) & (frame["no-antibody_count"] == 0)]
    no_antibody = frame[(frame["antibody_count"] == 0) & (frame["no-antibody_count"] > 0)]
    no_reads = frame[(frame["antibody_count"] == 0) & (frame["no-antibody_count"] == 0)]
    out.update({
        "no_control_barcodes": int(len(no_control)),
        "no_control_value_one": round(float((no_control["prob_escape"] == 1).mean()), 4) if len(no_control) else None,
        "no_control_uncensored_infinite": round(float(np.isinf(no_control["prob_escape_uncensored"]).mean()), 4)
        if len(no_control) and "prob_escape_uncensored" in frame else None,
        "no_antibody_barcodes": int(len(no_antibody)),
        "no_antibody_value_zero": round(float((no_antibody["prob_escape"] == 0).mean()), 4) if len(no_antibody) else None,
        "no_reads_barcodes": int(len(no_reads)),
        "no_reads_undefined": round(float(no_reads["prob_escape"].isna().mean()), 4) if len(no_reads) else None,
    })
    return out


def variant_table(frame: pd.DataFrame, published: set | None = None) -> pd.DataFrame:
    """The committed rule: double-positive barcodes, summed to the substitution."""
    table = double_positive(frame).groupby("aa_substitutions")[COUNTS].sum()
    table = table[(table > 0).all(axis=1)]
    if published is not None:
        table = table[table.index.isin(published)]
    return table.sort_index()


def head_at_cap(frame: pd.DataFrame, published: set | None = None) -> dict | None:
    """The barcodes behind the top 25 by raw count ratio: are they at the cap?

    The head is cut exactly as the committed scripts cut it, so that this is the
    same head whose cross-library overlap is reported elsewhere.
    """
    both = double_positive(frame)
    table = variant_table(frame, published)
    if len(table) < TOP_K:
        return None
    log_ratio = np.log(table["antibody_count"] / table["no-antibody_count"])
    top = set(log_ratio.sort_values(ascending=False, kind="mergesort").head(TOP_K).index)
    theirs = both[both["aa_substitutions"].isin(top)]
    others = both[~both["aa_substitutions"].isin(top)]
    return {
        "top_barcodes": int(len(theirs)),
        "top_at_cap_share": round(float((theirs["prob_escape"] == 1).mean()), 4),
        "top_control_count_median": float(theirs["no-antibody_count"].median()),
        "others_at_cap_share": round(float((others["prob_escape"] == 1).mean()), 4),
        "others_control_count_median": float(others["no-antibody_count"].median()),
    }


def rsv_libraries() -> tuple:
    """Every library of the ten two-library antibodies, with its fitted values."""
    paths = dataset_tree(REPO)
    prob_escape = [path for path in paths if path.endswith("_prob_escape.csv")]
    libraries = []
    for path in sorted(item for item in paths
                       if "/averages/" in item and item.endswith("_mut_effect.csv")):
        antibody = Path(path).name.replace("_mut_effect.csv", "")
        if "icXX" in antibody or "-Fab" in antibody:
            continue
        table = pd.read_csv(io.StringIO(http(raw_url(REPO, path)).decode("utf-8", errors="ignore")))
        published = set(table.loc[table["frac_models"] == 1.0, "mutation"])
        columns = [column for column in table.columns if column.startswith("RSV-F-Lib")]
        # the same two libraries the committed head analysis takes: the first
        # of each construction
        chosen = [next((column for column in columns if f"-Lib{side}-" in column), None)
                  for side in ("A", "B")]
        if not all(chosen):
            continue
        for column in chosen:
            files = files_for(prob_escape, column)
            if files:
                libraries.append({"antibody": antibody, "column": column, "files": files,
                                  "library": "A" if "-LibA-" in column else "B",
                                  "fitted": table.set_index("mutation")[column],
                                  "published": published})
    return libraries


def fitted_against_raw(libraries: list) -> tuple:
    """Per concentration file: the fitted library value against the raw values.

    Also returns, per file, what the published column holds and where the head
    by raw ratio sits relative to its cap -- the files are read once.
    """
    comparisons, file_rows = [], []
    for library in libraries:
        fitted = library["fitted"].dropna()
        for path in library["files"]:
            frame = variants(http(raw_url(REPO, path)).decode("utf-8", errors="ignore"))
            table = variant_table(frame, library["published"])
            shared = fitted.index.intersection(table.index)
            ratio = np.log(table["antibody_count"] / table["no-antibody_count"])
            numerator = np.log(table["antibody_count"])
            head_ratio = set(ratio.sort_values(ascending=False, kind="mergesort").head(TOP_K).index)
            head_numerator = set(numerator.sort_values(ascending=False, kind="mergesort").head(TOP_K).index)
            head_fitted = set(fitted.sort_values(ascending=False, kind="mergesort").head(TOP_K).index)
            name = Path(path).name.replace("_prob_escape.csv", "")
            comparisons.append({
                "antibody": library["antibody"], "library": library["library"], "file": name,
                "n": int(len(shared)),
                "spearman_fitted_log_ratio": round(float(stats.spearmanr(
                    fitted.loc[shared], ratio.loc[shared]).statistic), 3),
                "spearman_fitted_log_numerator": round(float(stats.spearmanr(
                    fitted.loc[shared], numerator.loc[shared]).statistic), 3),
                "top25_overlap_fitted_ratio": len(head_fitted & head_ratio),
                "top25_overlap_fitted_numerator": len(head_fitted & head_numerator),
            })
            file_rows.append({"antibody": library["antibody"], "library": library["library"],
                              "file": name, **column_semantics(frame),
                              "head": head_at_cap(frame, library["published"])})
    return comparisons, file_rows


def sweep_files() -> list:
    """The published column in the 51 conditions of the sweep."""
    rows = []
    for record in json.loads((RESULTS / "dms_sweep.json").read_text(encoding="utf-8")):
        for point in record.get("curve") or []:
            frame = variants(http(raw_url(record["repo"], point["file"])).decode("utf-8", errors="ignore"))
            rows.append({"dataset": record["label"], "file": point["file"],
                         **column_semantics(frame)})
    return rows


def column_summary(rows: list) -> dict:
    """Across files: the cap, the constant, the zero counts."""
    with_uncensored = [row for row in rows if "scale_median" in row]
    caps = np.array([row["at_cap_share"] for row in rows if row["double_positive"] > 0])
    control = [row["no_control_value_one"] for row in rows if row["no_control_barcodes"] > 0]
    no_antibody = [row["no_antibody_value_zero"] for row in rows if row["no_antibody_barcodes"] > 0]
    no_reads = [row["no_reads_undefined"] for row in rows if row["no_reads_barcodes"] > 0]
    return {
        "n_files": len(rows),
        "n_files_with_uncensored_column": len(with_uncensored),
        "double_positive_barcodes": int(sum(row["double_positive"] for row in rows)),
        "at_cap_barcodes": int(sum(row["at_cap"] for row in rows)),
        "at_cap_share_median": round(float(np.median(caps)), 4),
        "at_cap_share_min": round(float(caps.min()), 4),
        "at_cap_share_max": round(float(caps.max()), 4),
        "cap_is_min_of_uncensored_and_one_in_every_file": all(row["cap_is_min_of_uncensored_and_one"] for row in with_uncensored),
        "scale_constant_share_min": round(min(row["scale_constant_share"] for row in with_uncensored), 4) if with_uncensored else None,
        "no_control_barcodes": int(sum(row["no_control_barcodes"] for row in rows)),
        "no_control_assigned_one_everywhere": all(value == 1 for value in control) if control else None,
        "no_control_uncensored_infinite_everywhere": all(row["no_control_uncensored_infinite"] == 1 for row in with_uncensored
                                                         if row["no_control_barcodes"] > 0) if with_uncensored else None,
        "no_antibody_barcodes": int(sum(row["no_antibody_barcodes"] for row in rows)),
        "no_antibody_assigned_zero_everywhere": all(value == 1 for value in no_antibody) if no_antibody else None,
        "no_reads_barcodes": int(sum(row["no_reads_barcodes"] for row in rows)),
        "no_reads_undefined_everywhere": all(value == 1 for value in no_reads) if no_reads else None,
    }


def head_summary(file_rows: list) -> dict:
    """The head by raw ratio, across the RSV concentration files."""
    heads = [row["head"] for row in file_rows if row["head"] is not None]
    top = np.array([head["top_at_cap_share"] for head in heads])
    others = np.array([head["others_at_cap_share"] for head in heads])
    return {
        "n_files": len(heads),
        "top_at_cap_share_median": round(float(np.median(top)), 4),
        "top_at_cap_share_min": round(float(top.min()), 4),
        "n_files_head_entirely_at_cap": int((top == 1).sum()),
        "top_control_count_median_of_medians": float(np.median([head["top_control_count_median"] for head in heads])),
        "top_control_count_max_of_medians": float(max(head["top_control_count_median"] for head in heads)),
        "others_at_cap_share_median": round(float(np.median(others)), 4),
        "others_control_count_median_of_medians": float(np.median([head["others_control_count_median"] for head in heads])),
    }


def main() -> int:
    out = []

    def emit(line=""):
        print(line, flush=True)
        out.append(line)

    emit("=" * 100)
    emit("The published columns, against what the manuscript analyses")
    emit("=" * 100)
    emit()

    comparisons, file_rows = fitted_against_raw(rsv_libraries())
    against_ratio = np.array([row["spearman_fitted_log_ratio"] for row in comparisons])
    against_numerator = np.array([row["spearman_fitted_log_numerator"] for row in comparisons])
    overlap_ratio = [row["top25_overlap_fitted_ratio"] for row in comparisons]
    overlap_numerator = [row["top25_overlap_fitted_numerator"] for row in comparisons]
    emit(f"--- the fitted library value against the raw values of each of its concentration files: "
         f"{len(comparisons)} comparisons over {len({(row['antibody'], row['library']) for row in comparisons})} libraries "
         f"of {len({row['antibody'] for row in comparisons})} antibodies ---")
    for row in comparisons:
        emit(f"  {row['antibody']:<18} Lib{row['library']}  {row['file']:<36} n {row['n']:>6,}  "
             f"against log ratio {row['spearman_fitted_log_ratio']:+.3f}  against log numerator "
             f"{row['spearman_fitted_log_numerator']:+.3f}  top 25 shared with the ratio "
             f"{row['top25_overlap_fitted_ratio']:>2}, with the numerator {row['top25_overlap_fitted_numerator']:>2}")
    emit(f"  against the log ratio: median {np.median(against_ratio):+.3f}, range {against_ratio.min():+.3f} to "
         f"{against_ratio.max():+.3f}; at least +0.9 in {int((against_ratio >= 0.9).sum())} of {len(against_ratio)}; "
         f"negative in {int((against_ratio < 0).sum())}")
    emit(f"  against the log numerator: median {np.median(against_numerator):+.3f}, range "
         f"{against_numerator.min():+.3f} to {against_numerator.max():+.3f}")
    emit(f"  top 25 of the fitted value against the top 25 of the raw ratio in the same library: median "
         f"{np.median(overlap_ratio):.0f}/25, at most {max(overlap_ratio)}/25; against the raw numerator: median "
         f"{np.median(overlap_numerator):.0f}/25, at most {max(overlap_numerator)}/25")
    emit()

    sweep = sweep_files()
    rsv = column_summary(file_rows)
    other = column_summary(sweep)
    emit(f"--- what prob_escape holds: {len(file_rows)} RSV concentration files and {len(sweep)} sweep files "
         f"from {len({row['dataset'] for row in sweep})} datasets ---")
    for label, summary in (("RSV F", rsv), ("the sweep", other)):
        emit(f"  {label}: {summary['n_files']} files, {summary['n_files_with_uncensored_column']} with prob_escape_uncensored; "
             f"{summary['double_positive_barcodes']:,} double-positive barcodes, of which {summary['at_cap_barcodes']:,} "
             f"at the cap of 1 (per file: median {summary['at_cap_share_median']:.3f}, from "
             f"{summary['at_cap_share_min']:.3f} to {summary['at_cap_share_max']:.3f})")
        emit(f"      prob_escape equals min(prob_escape_uncensored, 1) in every file with the column: "
             f"{summary['cap_is_min_of_uncensored_and_one_in_every_file']}; the uncensored column is the count ratio "
             f"times one constant in a share of at least {summary['scale_constant_share_min']} of barcodes")
        emit(f"      antibody reads and no control reads: {summary['no_control_barcodes']:,} barcodes, assigned 1 in every "
             f"file ({summary['no_control_assigned_one_everywhere']}), uncensored column infinite "
             f"({summary['no_control_uncensored_infinite_everywhere']})")
        emit(f"      control reads and no antibody reads: {summary['no_antibody_barcodes']:,} barcodes, assigned 0 in every "
             f"file ({summary['no_antibody_assigned_zero_everywhere']}); no reads in either arm: "
             f"{summary['no_reads_barcodes']:,} barcodes, undefined in every file ({summary['no_reads_undefined_everywhere']})")
    heads = head_summary(file_rows)
    emit("  the head the committed rule ranks -- the top 25 by raw count ratio, per RSV concentration file:")
    emit(f"      barcodes of those variants that sit at the cap: median {heads['top_at_cap_share_median']:.3f}, "
         f"at least {heads['top_at_cap_share_min']:.3f}; all of them in "
         f"{heads['n_files_head_entirely_at_cap']} of {heads['n_files']} files")
    emit(f"      their control counts: median {heads['top_control_count_median_of_medians']:.0f} per file, at most "
         f"{heads['top_control_count_max_of_medians']:.0f}; every other double-positive barcode: at the cap in a median "
         f"share of {heads['others_at_cap_share_median']:.3f}, control counts median "
         f"{heads['others_control_count_median_of_medians']:.0f}")
    emit()

    payload = {
        "fitted_against_raw": {
            "rows": comparisons, "n_comparisons": len(comparisons),
            "n_libraries": len({(row["antibody"], row["library"]) for row in comparisons}),
            "median_spearman_log_ratio": round(float(np.median(against_ratio)), 3),
            "min_spearman_log_ratio": round(float(against_ratio.min()), 3),
            "max_spearman_log_ratio": round(float(against_ratio.max()), 3),
            "n_spearman_log_ratio_at_least_0.9": int((against_ratio >= 0.9).sum()),
            "n_spearman_log_ratio_negative": int((against_ratio < 0).sum()),
            "median_spearman_log_numerator": round(float(np.median(against_numerator)), 3),
            "min_spearman_log_numerator": round(float(against_numerator.min()), 3),
            "max_spearman_log_numerator": round(float(against_numerator.max()), 3),
            "median_top25_overlap_fitted_ratio": float(np.median(overlap_ratio)),
            "max_top25_overlap_fitted_ratio": int(max(overlap_ratio)),
            "median_top25_overlap_fitted_numerator": float(np.median(overlap_numerator)),
            "max_top25_overlap_fitted_numerator": int(max(overlap_numerator)),
        },
        "published_column": {
            "rsv": {**rsv, "rows": file_rows},
            "sweep": {**other, "rows": sweep},
            "head_by_raw_ratio": heads,
        },
        "files_read_off_network": len(NETWORK_READS),
    }
    (RESULTS / "published_column.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    (RESULTS / "published_column.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwrote {RESULTS / 'published_column.json'}  "
          f"({len(NETWORK_READS)} files read off the network)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
