"""Does the diagnostic survive the zero counts it drops?

Every analysis so far keeps only what it can take the logarithm of: the barcodes
or variants whose numerator *and* denominator are both positive.  That is the
rule a logarithm of the ratio imposes by default, not the pipelines' own: they
keep every barcode, assign 1 to one with antibody reads and no control reads, 0
to the reverse, leave one with no reads undefined, and cap the published
``prob_escape`` column at one (``16_published_column.py``).  The Methods say
which rule the study uses.  It is still a choice about the
cases a reader is most likely to worry about, and it can bite in two places that
pull in opposite directions.

  On the diagnostic, requiring a positive numerator is truncation on the
  dependent variable.  At high depletion the retained barcodes are the survivors,
  so the regression of log numerator on log denominator is fitted on a selected
  subsample of the most antibody-resistant variants.  A pseudocount keeps every
  variant the library contains.

  On the head of a ranking, the variants that matter are the ones with antibody
  reads and no control reads.  Under the committed rule they cannot be ranked at
  all; with a pseudocount they rank high by construction.  Whether they
  replicate is a separate question, answered by ``15_top_of_list_recheck.py``.

This script is about the diagnostic and the replicate-test trend.  Each is
recomputed under alternative treatments of the zero counts, on the same files as
the committed artifacts:

  committed          barcodes with both counts positive, for the sweep
                     (``02_sweep_diagnostic.py`` regresses barcode by barcode);
                     variants summed over those barcodes, for the replicate test
  variant positive   variant totals over *every* barcode, then keep both positive
  pseudocount        variant totals over every barcode, drop only the variants
                     with no reads in either arm (which carry no information
                     about the ratio), and take logs of count + c for c of 1 and
                     0.5
  counts >= 10       the coupling among the well-measured variants only.  In the
                     replicate test a pair is correlated only over the variants
                     with at least ten counts in both arms of both libraries,
                     and a condition enters only if at least ``WELL_SHARED``
                     do and both of its files yield a coupling at that threshold

The committed treatment is recomputed first and compared with the committed
artifact, because a sensitivity analysis on a different set of files would
answer a different question.  The AAV2 A20 endpoint is examined under the
pseudocount of one only (the ``aav2`` block of the output), because that is the
one treatment that returns the substitutions the committed rule drops there.

    python analysis/14_zero_count_sensitivity.py

Outputs: analysis/results/zero_count_sensitivity.json, .txt
"""

from __future__ import annotations

import argparse
import importlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NETWORK_READS, RESULTS, dataset_tree, http, raw_url  # noqa: E402
from roster import is_primary_key  # noqa: E402

import numpy as np
import pandas as pd
from scipy import stats

import aav  # noqa: E402

#: The committed pairing rules, imported rather than copied, so that the pairs
#: re-read here are the pairs the committed artifact was built from.
replicate = importlib.import_module("03_replicate_test")
grouped = importlib.import_module("08_grouped_statistics")

COUNTS = ["antibody_count", "no-antibody_count"]
PSEUDOCOUNTS = (1.0, 0.5)
#: both counts at least this many for the "well measured" subset
WELL_MEASURED = 10
#: a replicate pair is correlated on the well-counted subset only while this
#: many of its variants clear the threshold in both arms of both libraries
WELL_SHARED = 100
#: the count bins of Figure 1a, in counts per barcode
BIN_EDGES = (1, 10, 32, 100, 316, np.inf)


def treatment_name(pseudocount: float) -> str:
    return "pseudocount_1" if pseudocount == 1 else "pseudocount_half"


# ------------------------------------------------------------------ loaders
def variant_tables(text: str) -> tuple:
    """One selection as (barcodes, variant totals, committed variant table).

    The totals sum every barcode of a variant, zero counts included; the
    committed table sums only the barcodes that are themselves double-positive.
    Wild-type barcodes have no substitution to group by and drop out of both.
    """
    frame = pd.read_csv(io.StringIO(text)).dropna(subset=COUNTS)
    everything = frame.groupby("aa_substitutions")[COUNTS].sum()
    positive = frame[(frame["antibody_count"] > 0) & (frame["no-antibody_count"] > 0)]
    positive = positive.groupby("aa_substitutions")[COUNTS].sum()
    return frame, everything, positive[(positive > 0).all(axis=1)]


def measure(numerator: np.ndarray, denominator: np.ndarray) -> dict | None:
    """The diagnostic on one pair of already-logarithmed arms."""
    if len(numerator) < 30:
        return None
    slope, _, r, _, _ = stats.linregress(denominator, numerator)
    ratio = numerator - denominator
    return {
        "n": int(len(numerator)),
        "r2": round(float(r ** 2), 3),
        "slope": round(float(slope), 3),
        "var_removed_pct": round(float(100 * (1 - ratio.var() / numerator.var())), 1),
        "spearman": round(float(stats.spearmanr(numerator, denominator).statistic), 3),
    }


def treatments(everything: pd.DataFrame) -> dict:
    """The diagnostic under each way of handling the zero counts."""
    a = everything["antibody_count"].to_numpy(float)
    p = everything["no-antibody_count"].to_numpy(float)
    both = (a > 0) & (p > 0)
    # a variant with no reads in either arm carries no information about the ratio
    either = (a > 0) | (p > 0)
    well = (a >= WELL_MEASURED) & (p >= WELL_MEASURED)
    out = {"variant_positive": measure(np.log(a[both]), np.log(p[both]))}
    for pseudocount in PSEUDOCOUNTS:
        out[treatment_name(pseudocount)] = measure(np.log(a[either] + pseudocount),
                                                   np.log(p[either] + pseudocount))
    out["counts_ge_10"] = measure(np.log(a[well]), np.log(p[well]))
    return out


def zero_structure(everything: pd.DataFrame) -> dict:
    """Where the variants of one selection sit with respect to the two arms."""
    a = everything["antibody_count"].to_numpy(float)
    p = everything["no-antibody_count"].to_numpy(float)
    return {
        "n_variants": int(len(a)),
        "frac_both_positive": round(float(((a > 0) & (p > 0)).mean()), 3),
        "frac_numerator_zero": round(float(((a == 0) & (p > 0)).mean()), 3),
        "frac_denominator_zero": round(float(((a > 0) & (p == 0)).mean()), 3),
        "frac_both_zero": round(float(((a == 0) & (p == 0)).mean()), 3),
    }


def barcode_positive(frame: pd.DataFrame) -> dict:
    """The committed sweep rule: regress barcode by barcode, both counts positive."""
    usable = frame[(frame["antibody_count"] > 0) & (frame["no-antibody_count"] > 0)]
    log_a = np.log(usable["antibody_count"].to_numpy(float))
    log_p = np.log(usable["no-antibody_count"].to_numpy(float))
    slope, _, r, _, _ = stats.linregress(log_p, log_a)
    return {
        "n": int(len(usable)),
        "r2": round(float(r ** 2), 3),
        "slope": round(float(slope), 3),
        "var_removed_pct": round(float(100 * (1 - (log_a - log_p).var() / log_a.var())), 1),
        "median_antibody_count": float(usable["antibody_count"].median()),
    }


def coupling(positive: pd.DataFrame) -> float:
    """The committed replicate-test R2, on the committed variant table."""
    log_a = np.log(positive["antibody_count"].to_numpy(float))
    log_p = np.log(positive["no-antibody_count"].to_numpy(float))
    _, _, r, _, _ = stats.linregress(log_p, log_a)
    return round(float(r ** 2), 3)


# ------------------------------------------------------------------ summary
def summarise(rows: list, treatment: str) -> dict:
    """The sweep's headline quantities, for one treatment.

    Everything the manuscript quotes about the 51 conditions is here -- the range
    of R2, the crossing, the slope -- so each treatment can be read against the
    committed one number for number.  Conditions the treatment cannot measure
    (too few well-counted variants) drop out and are counted.
    """
    inside = [row for row in rows if row["treatments"][treatment] is not None]
    r2 = np.array([row["treatments"][treatment]["r2"] for row in inside], float)
    slope = np.array([row["treatments"][treatment]["slope"] for row in inside], float)
    removed = np.array([row["treatments"][treatment]["var_removed_pct"] for row in inside], float)
    reference = np.array([row["treatments"]["committed"]["r2"] for row in inside], float)
    fit_slope, intercept, _, _, _ = stats.linregress(r2, removed)
    crossing = float(-intercept / fit_slope)
    return {
        "n": int(len(inside)),
        "r2_min": round(float(r2.min()), 3),
        "r2_median": round(float(np.median(r2)), 3),
        "r2_max": round(float(r2.max()), 3),
        "var_removed_min": round(float(removed.min()), 1),
        "var_removed_max": round(float(removed.max()), 1),
        "slope_median": round(float(np.median(slope)), 3),
        "n_slope_within_0.1_of_one": int((np.abs(slope - 1) < 0.1).sum()),
        "crossing_r2": round(crossing, 3),
        "sign_agree": int(((r2 < crossing) == (removed < 0)).sum()),
        "rho_r2_var_removed": round(float(stats.spearmanr(r2, removed).statistic), 3),
        "rho_r2_slope": round(float(stats.spearmanr(r2, slope).statistic), 3),
        # whether the conditions keep their order: a treatment may move every
        # R2 and still separate the same conditions from each other
        "rho_rank_vs_committed": round(float(stats.spearmanr(r2, reference).statistic), 3),
    }


def binned(rows: list) -> dict:
    """Median R2 within the count bins of Figure 1a, per treatment.

    The bins are those of the committed median positive barcode count, so the
    x axis is the same for every treatment and only the y value changes.
    """
    counts = np.array([row["committed"]["median_antibody_count"] for row in rows], float)
    names = list(rows[0]["treatments"])
    table = {"edges": [float(edge) for edge in BIN_EDGES[:-1]], "n": [],
             **{name: [] for name in names}}
    for low, high in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
        within = [row for row, count in zip(rows, counts) if low <= count < high]
        table["n"].append(len(within))
        for name in names:
            values = [row["treatments"][name]["r2"] for row in within
                      if row["treatments"][name] is not None]
            table[name].append(round(float(np.median(values)), 3) if values else None)
    return table


# ------------------------------------------------------------------ sweep
def sweep() -> dict:
    committed = json.loads((RESULTS / "dms_sweep.json").read_text(encoding="utf-8"))
    rows, differences = [], []

    for record in committed:
        if not record.get("curve"):
            continue
        for point in record["curve"]:
            text = http(raw_url(record["repo"], point["file"])).decode("utf-8", errors="ignore")
            frame, everything, _ = variant_tables(text)
            mine = barcode_positive(frame)
            for key in ("r2", "slope", "var_removed_pct", "n"):
                differences.append(abs(mine[key] - point[key]))
            rows.append({
                "dataset": record["label"], "file": point["file"],
                "zero": zero_structure(everything),
                "committed": mine,
                "treatments": {"committed": {key: mine[key] for key in
                                             ("n", "r2", "slope", "var_removed_pct")},
                               **treatments(everything)},
            })

    positive = [row["zero"]["frac_both_positive"] for row in rows]
    return {
        "n_conditions": len(rows),
        "max_abs_difference_from_committed": round(float(max(differences)), 6),
        "zero_structure": {
            "frac_both_positive_median": round(float(np.median(positive)), 3),
            "frac_both_positive_range": [round(min(positive), 3), round(max(positive), 3)],
            "frac_numerator_zero_median": round(float(np.median(
                [row["zero"]["frac_numerator_zero"] for row in rows])), 3),
            "frac_denominator_zero_median": round(float(np.median(
                [row["zero"]["frac_denominator_zero"] for row in rows])), 3),
            "frac_denominator_zero_max": round(max(
                row["zero"]["frac_denominator_zero"] for row in rows), 3),
            "frac_both_zero_median": round(float(np.median(
                [row["zero"]["frac_both_zero"] for row in rows])), 3),
        },
        "summary": {name: summarise(rows, name) for name in rows[0]["treatments"]},
        "bins": binned(rows),
        "conditions": rows,
    }


def headline(sweep_result: dict, replicate_result: dict) -> dict:
    """The comparisons the manuscript draws between treatments, computed once.

    A range quoted in prose is a claim about a distribution, and a checker that
    looks for each number among the artifacts cannot tell a true minimum from a
    low-looking data point.  So the ranges are computed here and stored.
    """
    sweep_summary = sweep_result["summary"]
    replicate_summary = replicate_result["summary"]

    def span(values: dict) -> list:
        return [round(min(values.values()), 3), round(max(values.values()), 3)]

    def shift(pick) -> dict:
        conditions = sweep_result["conditions"]
        differences = [(row["treatments"]["pseudocount_1"]["r2"] - row["committed"]["r2"], row)
                       for row in conditions if row["treatments"]["pseudocount_1"] is not None]
        difference, row = pick(differences, key=lambda item: item[0])
        return {"dataset": row["dataset"], "file": row["file"].split("/")[-1],
                "committed_r2": row["committed"]["r2"],
                "pseudocount_r2": row["treatments"]["pseudocount_1"]["r2"],
                "median_count": row["committed"]["median_antibody_count"]}

    return {
        "frac_not_both_positive_median": round(
            1 - sweep_result["zero_structure"]["frac_both_positive_median"], 3),
        "crossing_r2_by_treatment": {name: entry["crossing_r2"]
                                     for name, entry in sweep_summary.items()},
        "crossing_r2_span": span({name: entry["crossing_r2"] for name, entry in sweep_summary.items()}),
        "pooled_rho_span": span({name: entry["pooled_rho"] for name, entry in replicate_summary.items()}),
        "dataset_rho_span": span({name: entry["dataset_rho"] for name, entry in replicate_summary.items()}),
        "permutation_p_max": max(entry["permutation_p"] for entry in replicate_summary.values()),
        "below_median_difference_span": span({name: entry["halves"]["below_median"]["difference_median"]
                                              for name, entry in replicate_summary.items()}),
        "above_median_difference_span": span({name: entry["halves"]["above_median"]["difference_median"]
                                              for name, entry in replicate_summary.items()}),
        "n_treatments_below_median_difference_negative": sum(
            entry["halves"]["below_median"]["difference_median"] < 0
            for entry in replicate_summary.values()),
        "largest_r2_drop_under_pseudocount": shift(min),
        "largest_r2_rise_under_pseudocount": shift(max),
    }


# ------------------------------------------------------- replicate test
def agreement(left: pd.DataFrame, right: pd.DataFrame, pseudocount: float | None) -> dict:
    """Cross-library agreement of the numerator and of the ratio, one treatment.

    ``pseudocount`` None keeps the variants positive in both arms of their own
    library and takes plain logs; a number keeps every variant with a read in
    either arm and takes logs of count + pseudocount.  The join is always on the
    variants both libraries can rank.
    """
    if pseudocount is None:
        left = left[(left > 0).all(axis=1)]
        right = right[(right > 0).all(axis=1)]
    else:
        left = left[(left > 0).any(axis=1)]
        right = right[(right > 0).any(axis=1)]
    joined = left.join(right, lsuffix="_A", rsuffix="_B", how="inner")
    shift = 0.0 if pseudocount is None else pseudocount
    numerator_a = np.log(joined["antibody_count_A"].to_numpy(float) + shift)
    numerator_b = np.log(joined["antibody_count_B"].to_numpy(float) + shift)
    denominator_a = np.log(joined["no-antibody_count_A"].to_numpy(float) + shift)
    denominator_b = np.log(joined["no-antibody_count_B"].to_numpy(float) + shift)
    numerator = float(stats.spearmanr(numerator_a, numerator_b).statistic)
    ratio = float(stats.spearmanr(numerator_a - denominator_a,
                                  numerator_b - denominator_b).statistic)
    return {"n_shared": int(len(joined)), "rho_numerator": round(numerator, 3),
            "rho_ratio": round(ratio, 3), "delta_rho": round(ratio - numerator, 3)}


def grouped_statistics(rows: list, treatment: str) -> dict:
    """The replicate-test trend at the three levels the design supports.

    A condition the treatment cannot measure (too few variants clear the
    well-counted threshold) is left out and counted.
    """
    rows = [row for row in rows if row["treatments"][treatment] is not None]
    r2 = np.array([row["treatments"][treatment]["r2"] for row in rows], float)
    numerator = np.array([row["treatments"][treatment]["rho_numerator"] for row in rows], float)
    ratio = np.array([row["treatments"][treatment]["rho_ratio"] for row in rows], float)
    difference = ratio - numerator
    labels = [row["dataset"] for row in rows]
    names = sorted(set(labels))

    pooled_rho, pooled_p = grouped.spearman(r2, difference)
    dataset_r2 = np.array([np.median([value for value, label in zip(r2, labels)
                                      if label == name]) for name in names])
    dataset_difference = np.array([np.median([value for value, label in zip(difference, labels)
                                              if label == name]) for name in names])
    rho, _ = grouped.spearman(dataset_r2, dataset_difference)
    # the same seeded permutation null as the committed grouped statistics
    rng = np.random.default_rng(0)
    count = 0
    for _ in range(grouped.N_PERMUTATION):
        shuffled = rng.permutation(dataset_difference)
        if abs(float(np.corrcoef(grouped.rankdata(dataset_r2),
                                 grouped.rankdata(shuffled))[0, 1])) >= abs(rho):
            count += 1
    permutation_p = (count + 1) / (grouped.N_PERMUTATION + 1)

    halves = {}
    middle = float(np.median(r2))
    for name, inside in (("below_median", r2 < middle), ("above_median", r2 >= middle)):
        test = stats.wilcoxon(ratio[inside], numerator[inside])
        halves[name] = {
            "n": int(inside.sum()),
            "numerator_median": round(float(np.median(numerator[inside])), 3),
            "ratio_median": round(float(np.median(ratio[inside])), 3),
            "difference_median": round(float(np.median(difference[inside])), 3),
            "paired_p": float(test.pvalue),
        }
    return {
        "pooled_rho": round(pooled_rho, 3), "pooled_p": pooled_p, "n_conditions": len(rows),
        "dataset_rho": round(rho, 3), "permutation_p": round(permutation_p, 6),
        "n_datasets": len(names),
        "fixed_effects": grouped.fixed_effects(r2, difference, labels),
        "median_r2": round(middle, 3),
        "halves": halves,
    }


def replicate_test(conditions: int, per_library: int) -> dict:
    committed = json.loads((RESULTS / "replicate_multi.json").read_text(encoding="utf-8"))
    reference = {(row["dataset"], row["condition"]): row for row in committed}
    rows, differences, seen = [], [], set()
    cache: dict[str, tuple] = {}

    def selection(repo: str, path: str) -> tuple:
        if path not in cache:
            text = http(raw_url(repo, path)).decode("utf-8", errors="ignore")
            frame, everything, positive = variant_tables(text)
            # depletion: the share of the library's barcodes the antibody removed
            variants = frame[frame["aa_substitutions"].notna()]
            depleted = float((variants["antibody_count"] == 0).mean())
            cache[path] = (everything, positive, treatments(everything), depleted)
        return cache[path]

    for reference_row in committed:
        label, condition = reference_row["dataset"], reference_row["condition"]
        if not is_primary_key(label, condition):
            continue
        repo = dict(replicate.datasets()).get(label)
        if repo is None:
            continue
        path_a, path_b = reference_row.get("file_A"), reference_row.get("file_B")
        if not path_a or not path_b:
            continue
        loaded = {}
        for path in (path_a, path_b):
            everything, positive, variants, depleted = selection(repo, path)
            loaded[path] = (everything, positive, variants, depleted)
        everything_a, positive_a, variants_a, depleted_a = loaded[path_a]
        everything_b, positive_b, variants_b, depleted_b = loaded[path_b]

        baseline = agreement(positive_a, positive_b, None)
        if baseline["n_shared"] < 400:            # the committed size floor
            continue
        key = (label, condition)
        seen.add(key)
        r2 = round((coupling(positive_a) + coupling(positive_b)) / 2, 3)
        if key in reference:
            for mine, theirs in (("rho_numerator", "rho_numerator"),
                                 ("rho_ratio", "rho_ratio"), ("n_shared", "n_shared")):
                differences.append(abs(baseline[mine] - reference[key][theirs]))
            differences.append(abs(r2 - reference[key]["r2"]))

        def mean_r2(name: str) -> float:
            return round((variants_a[name]["r2"] + variants_b[name]["r2"]) / 2, 3)

        ours = {"committed": {**baseline, "r2": r2},
                "variant_positive": {**agreement(everything_a, everything_b, None),
                                     "r2": mean_r2("variant_positive")}}
        for pseudocount in PSEUDOCOUNTS:
            name = treatment_name(pseudocount)
            ours[name] = {**agreement(everything_a, everything_b, pseudocount),
                          "r2": mean_r2(name)}
        # well counted: a condition enters only while enough of its variants
        # clear the threshold in both arms of both libraries to correlate
        well = agreement(everything_a[(everything_a >= WELL_MEASURED).all(axis=1)],
                         everything_b[(everything_b >= WELL_MEASURED).all(axis=1)], None)
        measured = variants_a["counts_ge_10"] and variants_b["counts_ge_10"]
        ours["counts_ge_10"] = (
            {**well, "r2": mean_r2("counts_ge_10")}
            if measured and well["n_shared"] >= WELL_SHARED else None)
        rows.append({"dataset": label, "condition": condition,
                     "file_A": path_a.split("/")[-1], "file_B": path_b.split("/")[-1],
                     "depleted_A": round(depleted_a, 3), "depleted_B": round(depleted_b, 3),
                     "depletion_gap": round(abs(depleted_a - depleted_b), 3),
                     "treatments": ours})

    # the canonical primary roster has 66 antibody/serum conditions after
    # de-duplication; every selected row has numerator agreement >= 0.05
    usable = [row for row in rows
              if reference[(row["dataset"], row["condition"])]["kept"] is not None]
    # how much depletion the committed matching rule leaves between the two files
    gaps = np.array([row["depletion_gap"] for row in usable])
    return {
        "n_conditions_read": len(rows),
        "n_committed_rows": len(committed),
        "committed_rows_found": len(seen),
        "n_conditions_analysed": len(usable),
        "max_abs_difference_from_committed": round(float(max(differences)), 6),
        "pairing": {
            "median_depletion_gap": round(float(np.median(gaps)), 3),
            "max_depletion_gap": round(float(gaps.max()), 3),
            "n_depletion_gap_above_0.15": int((gaps > 0.15).sum()),
            "n_depletion_gap_above_0.25": int((gaps > 0.25).sum()),
        },
        "summary": {name: grouped_statistics(usable, name) for name in usable[0]["treatments"]},
        "conditions": rows,
    }


# ------------------------------------------------------------------ AAV2
def aav2() -> dict:
    """The A20 endpoint on raw counts, so the dropped substitutions can be counted.

    The committed analysis works in frequencies and keeps the substitutions with
    a positive value in both A20 selections and in the packaging library.  The
    raw counts are in the same files, so the same rows can be re-read with a
    pseudocount instead.
    """
    frequency = aav.antibody_frequency()
    counts = pd.read_csv(aav.DATA / "aav_antibody_all.csv.gz",
                         index_col=list(range(0, 11)), low_memory=False)
    counts = counts.groupby(level=aav.INDEX).sum()
    packaging = pd.read_csv(aav.DATA / "aav_packaging_all.csv.gz",
                            header=[0, 1, 2, 3, 4, 5],
                            index_col=list(range(0, 11)), low_memory=False)
    packaging = packaging.drop(labels=[c for c in aav.BAD_REPS if c in packaging.columns], axis=1)
    packaging = packaging.T.groupby(level=[0, 1, 2]).sum().T
    packaging = packaging.xs(("Rep", "4"), level=["promoter", "virus_rep"], axis=1)
    packaging_counts = packaging.groupby(level=aav.INDEX).sum().sum(axis=1)
    packaging_frequency = packaging_counts / np.nansum(packaging_counts)

    frame = pd.DataFrame({
        "freq1": frequency.iloc[:, 0], "freq2": frequency.iloc[:, 1],
        "count1": counts.iloc[:, 0], "count2": counts.iloc[:, 1],
        "P_freq": packaging_frequency, "P_count": packaging_counts,
    }).reset_index()
    frame = frame[(frame["lib_type"] == "sub") & (frame["aa"].isin(list("ACDEFGHIKLMNPQRSTVWY")))]
    frame["abs_pos"] = frame["abs_pos"].astype(float)
    frame = frame[frame["abs_pos"] == frame["abs_pos"].round()]
    columns = ["freq1", "freq2", "count1", "count2", "P_freq", "P_count"]
    frame = frame.dropna(subset=columns)
    frame = frame[(frame["count1"] + frame["count2"] > 0) | (frame["P_count"] > 0)]

    mean_count = (frame["count1"] + frame["count2"]).to_numpy(float) / 2
    committed = ((frame["freq1"] > 0) & (frame["freq2"] > 0) & (frame["P_freq"] > 0)).to_numpy()

    def endpoint(mask: np.ndarray, shift: float) -> dict:
        # shift 0 is the committed analysis, which takes the logarithm of the
        # arithmetic mean of the two replicate frequencies; a positive shift is
        # the same rows in counts
        columns = ("freq1", "freq2", "P_freq") if shift == 0 else ("count1", "count2", "P_count")
        first, second = (np.log(frame[name].to_numpy(float)[mask] + shift) for name in columns[:2])
        denominator = np.log(frame[columns[2]].to_numpy(float)[mask] + shift)
        numerator = np.log((frame[columns[0]].to_numpy(float)[mask]
                            + frame[columns[1]].to_numpy(float)[mask]) / 2 + shift)
        slope, _, r, _, _ = stats.linregress(denominator, numerator)
        # the variance the division removes is taken, as in the committed
        # analysis, from the first replicate's ratio rather than the mean's
        return {
            "n": int(mask.sum()),
            "r2": round(float(r ** 2), 3),
            "slope": round(float(slope), 4),
            "var_removed_pct": round(float(100 * (1 - (first - denominator).var()
                                                   / first.var())), 1),
            "replicate_rho_numerator": round(float(stats.spearmanr(first, second).statistic), 3),
            "replicate_rho_ratio": round(float(stats.spearmanr(first - denominator,
                                                               second - denominator).statistic), 3),
        }

    return {
        "n_substitutions": int(len(frame)),
        "frac_both_positive": round(float(committed.mean()), 3),
        "frac_denominator_zero": round(float(((mean_count > 0) & (frame["P_count"] == 0)).mean()), 3),
        "frac_numerator_zero": round(float(((mean_count == 0) & (frame["P_count"] > 0)).mean()), 3),
        "frac_both_zero": round(float(((mean_count == 0) & (frame["P_count"] == 0)).mean()), 3),
        "treatments": {"committed": endpoint(committed, 0.0),
                       "pseudocount_1": endpoint(np.ones(len(frame), bool), 1.0)},
    }


# ------------------------------------------------------------------ main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # The defaults are the ones the committed replicate artifact was produced
    # with; a different value would re-pair the conditions.
    parser.add_argument("--conditions", type=int, default=6,
                        help="conditions tested per dataset (default 6)")
    parser.add_argument("--per", type=int, default=2,
                        help="concentration files fetched per library (default 2)")
    args = parser.parse_args()

    out = []

    def emit(line=""):
        print(line, flush=True)
        out.append(line)

    emit("=" * 100)
    emit("Does the diagnostic survive the zero counts it drops?")
    emit("=" * 100)
    emit()

    emit("--- the sweep: each treatment against the committed one ---")
    sweep_result = sweep()
    emit(f"  committed rule reproduced for {sweep_result['n_conditions']} conditions; "
         f"largest difference from the committed artifact "
         f"{sweep_result['max_abs_difference_from_committed']}")
    zeros = sweep_result["zero_structure"]
    low, high = zeros["frac_both_positive_range"]
    emit(f"  of each selection's variants: both counts positive in a median "
         f"{zeros['frac_both_positive_median']} (range {low} to {high}); numerator zero "
         f"in a median {zeros['frac_numerator_zero_median']}; denominator zero in a median "
         f"{zeros['frac_denominator_zero_median']} (at most {zeros['frac_denominator_zero_max']})")
    emit()
    emit(f"  {'treatment':<18}{'n':>4}{'R2 min':>8}{'median':>8}{'max':>7}{'slope':>7}{'b~1':>5}"
         f"{'cross':>7}{'sign':>8}{'rho(vr)':>9}{'rank':>7}")
    for name, entry in sweep_result["summary"].items():
        emit(f"  {name:<18}{entry['n']:>4}{entry['r2_min']:>8}{entry['r2_median']:>8}"
             f"{entry['r2_max']:>7}{entry['slope_median']:>7}"
             f"{entry['n_slope_within_0.1_of_one']:>5}{entry['crossing_r2']:>7}"
             f"{entry['sign_agree']:>4}/{entry['n']}{entry['rho_r2_var_removed']:>9}"
             f"{entry['rho_rank_vs_committed']:>7}")
    emit("  (b~1: slopes within 0.1 of one; cross: R2 where the variance change changes "
         "sign; sign: conditions whose sign the crossing predicts; rho(vr): Spearman of R2 "
         "against variance removed; rank: Spearman of R2 against the committed R2)")
    emit()
    emit("  median R2 by count bin, committed median positive barcode count:")
    for name, values in sweep_result["bins"].items():
        if name not in ("edges", "n"):
            emit(f"    {name:<18}" + "  ".join(f"{value:>6}" for value in values))
    emit(f"    {'n per bin':<18}" + "  ".join(f"{value:>6}" for value in sweep_result["bins"]["n"]))
    emit()

    emit("--- the replicate test: the same conditions, each treatment ---")
    replicate_result = replicate_test(args.conditions, args.per)
    emit(f"  {replicate_result['n_committed_rows']} committed rows, "
         f"{replicate_result['committed_rows_found']} found and re-read, "
         f"{replicate_result['n_conditions_analysed']} analysed; largest difference "
         f"{replicate_result['max_abs_difference_from_committed']}")
    emit()
    emit(f"  {'treatment':<18}{'pooled':>8}{'p':>10}{'dataset':>9}{'perm p':>9}"
         f"{'FE slope':>10}{'low half':>10}{'high half':>11}")
    for name, entry in replicate_result["summary"].items():
        halves = entry["halves"]
        emit(f"  {name:<18}{entry['pooled_rho']:>+8}{entry['pooled_p']:>10.0e}"
             f"{entry['dataset_rho']:>+9}{entry['permutation_p']:>9.1e}"
             f"{entry['fixed_effects']['slope']:>+10}"
             f"{halves['below_median']['difference_median']:>+10}"
             f"{halves['above_median']['difference_median']:>+11}")
    emit("  (low / high half: median of ratio agreement minus numerator agreement "
         "within the half, split at the treatment's own median R2)")
    pairing = replicate_result["pairing"]
    emit(f"  depletion left between the paired files by the committed matching rule "
         f"(closest median count): median gap {pairing['median_depletion_gap']}, at most "
         f"{pairing['max_depletion_gap']}; {pairing['n_depletion_gap_above_0.15']} of "
         f"{replicate_result['n_conditions_analysed']} conditions with a gap above 0.15 and "
         f"{pairing['n_depletion_gap_above_0.25']} above 0.25")
    emit()

    emit("--- the AAV2 A20 endpoint ---")
    aav_result = aav2()
    emit(f"  {aav_result['n_substitutions']:,} substitutions with a read in any arm; "
         f"a share of {aav_result['frac_both_positive']} positive in all three; "
         f"denominator zero {aav_result['frac_denominator_zero']}, numerator zero "
         f"{aav_result['frac_numerator_zero']}, both zero {aav_result['frac_both_zero']}")
    for name, entry in aav_result["treatments"].items():
        emit(f"  {name:<18} n {entry['n']:>6,}  R2 {entry['r2']:.3f}  slope {entry['slope']:+.3f}"
             f"  removed {entry['var_removed_pct']:.0f}%  replicate rho numerator "
             f"{entry['replicate_rho_numerator']:+.3f} -> ratio {entry['replicate_rho_ratio']:+.3f}")
    emit()

    head = headline(sweep_result, replicate_result)
    emit("--- between treatments ---")
    emit(f"  crossing R2 by treatment: " + "  ".join(
        f"{name} {value}" for name, value in head["crossing_r2_by_treatment"].items())
        + f"  (span {head['crossing_r2_span'][0]} to {head['crossing_r2_span'][1]})")
    emit(f"  replicate trend, pooled rho {head['pooled_rho_span'][0]} to {head['pooled_rho_span'][1]}, "
         f"dataset rho {head['dataset_rho_span'][0]} to {head['dataset_rho_span'][1]}, "
         f"permutation p at most {head['permutation_p_max']}")
    emit(f"  low half, ratio minus numerator: {head['below_median_difference_span'][0]} to "
         f"{head['below_median_difference_span'][1]}, negative in "
         f"{head['n_treatments_below_median_difference_negative']} of {len(replicate_result['summary'])} "
         f"treatments; high half {head['above_median_difference_span'][0]} to "
         f"{head['above_median_difference_span'][1]}")
    for label in ("largest_r2_drop_under_pseudocount", "largest_r2_rise_under_pseudocount"):
        entry = head[label]
        emit(f"  {label}: {entry['committed_r2']} to {entry['pseudocount_r2']} "
             f"({entry['dataset']}, {entry['file']}, median count {entry['median_count']})")
    emit()

    payload = {"sweep": sweep_result, "replicate": replicate_result, "aav2": aav_result,
               "headline": head,
               "files_read_off_network": len(NETWORK_READS)}
    (RESULTS / "zero_count_sensitivity.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    (RESULTS / "zero_count_sensitivity.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwrote {RESULTS / 'zero_count_sensitivity.json'}  "
          f"({len(NETWORK_READS)} files read off the network)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
