"""Tables for the ratio-diagnostic paper, generated from the saved analyses.

Supplementary tables are numbered in the order the manuscript first cites them,
which is what a submission requires and is not the order they are computed in.
This list is in that order, so it doubles as the check that the numbering still
matches the text:

Table 1  per-repository summary of the primary replicate test
Table 2  the AAV2 A20 endpoint against its own numerator, with the packaging
          fitness of the positions each rule selects

Table S1  every concentration point in the sweep (per barcode)
Table S2  the AAV2 thermostability series, a control in which only the numerator
          changes (the challenge temperature) while the denominator is fixed
Table S3  the sweep under five treatments of zero counts
Table S4  what the published escape columns hold, per library and per dataset,
          with the totals over each set and the cap share of the head
Table S5  the dataset inventory
Table S6  every condition of the primary replicate test: the de-duplicated
          antibody and serum selections (66 rows, 19 repositories) that
          analysis/roster.py selects from the screened roster
Table S7  the replicate-test trend at the three levels of structure the design
          supports, plus leave-one-family-out, the closely matched pairs, and
          R^2 set against the library's depletion
Table S8  the replicate test under five treatments of zero counts
Table S9  which coupling drives the cost: paired, cross-library, and the excess
Table S10 the control-substitution placebo on the AAV2 endpoint
Table S11 the fitted escape estimates against the raw ratios they come from
Table S12 the fitted value of each library against the raw values of its own
          concentration files
Table S13 the top of a ranking by raw count ratio, each library over its own
          published variants, for the default pair of files and for the pairs
          matched on depletion
Table S14 the same comparison on the variants both libraries can measure
Table S15 head agreement by list length, by rule for the ratio, and by pair of
          files
Table S16 the position-level ranking, against the variant-level result

The thermostability series was computed ad hoc while investigating an anomaly
and never written down, so it is recomputed here from the source counts rather
than transcribed.  Every remedy for the head is recomputed from the re-check
artifact rather than typed: the first version of Table S10 carried strings that
no script had produced.

    python manuscript/make_tables.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
LIT = HERE.parent / "analysis" / "results"
VAL = HERE.parent / "data" / "aav"
TABLES = HERE / "tables"
TABLES.mkdir(exist_ok=True)

INDEX = ["abs_pos", "aa", "wt_bc", "lib_type"]
BAD_REPS = [("CMV", "virus", "1", "a", "count", "GEN00105095"),
            ("CMV", "virus", "2", "a", "count", "GEN00105096"),
            ("Rep", "virus", "4", "c", "count", "GEN00105094"),
            ("Rep", "virus", "3", "c", "count", "GEN00105093")]

#: how each zero-count treatment treats the counts, in words
TREATMENTS = {
    "committed": "the default rule: barcodes with both counts positive",
    "variant_positive": "counts summed to the variant; variants with both sums positive",
    "pseudocount_1": "every variant with a read in either arm; 1 added to each count",
    "pseudocount_half": "every variant with a read in either arm; 0.5 added to each count",
    "counts_ge_10": "variants with at least ten counts in both arms",
}

#: the JSON keys of the treatments, as the manuscript and its captions name them
TREATMENT_NAMES = {
    "committed": "default",
    "variant_positive": "variant-positive",
    "pseudocount_1": "pseudocount 1",
    "pseudocount_half": "pseudocount 0.5",
    "counts_ge_10": "well-counted",
}

#: the depth block of the re-check reports the rules by these keys
PAIRS = {"first_file": "first concentration file", "matched": "matched on depletion"}


def load(name: str):
    return json.loads((LIT / f"{name}.json").read_text(encoding="utf-8"))


def full_dataset_labels() -> dict:
    """The replicate test's dataset label as stored -> the same label uncut.

    ``03_replicate_test.py`` cuts each label at 30 characters so that its
    transcript fits on a line, and every downstream artifact carries the cut
    form ("SARS-CoV-2 XBB.1.5 spike infan").  The full name is the repository
    name with its separators turned into spaces, which the finder's inventory
    still holds, so the tables and figures can show it without an artifact
    being re-run.  A label that was never cut maps to itself.
    """
    mapping = {}
    for hit in load("multilibrary_scan"):
        repo = hit["repo"] if "/" in hit["repo"] else f"dms-vep/{hit['repo']}"
        name = repo.replace("dms-vep/", "").replace("_DMS", "").replace("_", " ")
        mapping[name[:30]] = name
    return mapping


def tidy(frame: pd.DataFrame) -> pd.DataFrame:
    """Numbers as a reader expects them, on a copy made for the CSV only.

    A count that shares a column with a missing value arrives as 51.0, and
    pandas prints each cell to its own shortest form, so one column shows 0.65
    beside 0.674.  Every float column is printed to the precision of its most
    precise cell and a column of whole numbers as integers.  A column with more
    than six decimals is left alone: that is float arithmetic rather than a
    rounded value, and rounding it here would hide the fact.
    """
    out = frame.copy()
    for column in out.columns:
        values = out[column]
        if not pd.api.types.is_float_dtype(values):
            continue
        present = values.dropna()
        if present.empty:
            continue

        def decimals(value: float) -> int:
            text = repr(float(value))
            return 0 if "e" in text else len(text.split(".")[1])

        if np.all(np.equal(np.mod(present, 1), 0)):
            places = 0
        else:
            places = max(decimals(value) for value in present)
            if places > 6:
                continue
        out[column] = values.map(
            lambda value: "" if pd.isna(value) else f"{value:.{places}f}")
    return out


def thermostability_series() -> pd.DataFrame:
    """R2 and variance removed as the challenge temperature rises.

    The denominator (packaging) is the same for every row; only the numerator --
    the library recovered after a heat challenge -- changes.  Any change in the
    diagnostic is therefore attributable to the numerator alone, with no
    difference in virus, assay, library or laboratory to confound it.
    """
    packaging = pd.read_csv(VAL / "aav_packaging_all.csv.gz",
                            header=[0, 1, 2, 3, 4, 5],
                            index_col=list(range(0, 11)), low_memory=False)
    packaging = packaging.drop(labels=[c for c in BAD_REPS if c in packaging.columns],
                               axis=1)
    denominator = packaging.xs(("Rep", "4"), level=["promoter", "virus_rep"],
                               axis=1, drop_level=False).groupby(
        level=INDEX).sum().sum(axis=1)
    denominator = denominator / np.nansum(denominator)

    thermo = pd.read_csv(VAL / "aav_thermostability_all.csv.gz",
                         header=[0, 1, 2], index_col=list(range(0, 11)),
                         low_memory=False)
    thermo = thermo.xs("Rep2", level=0, axis=1)
    thermo = thermo.groupby(level=INDEX).sum()
    thermo = thermo.apply(lambda column: column / np.nansum(column))

    rows = []
    for temperature in sorted({column[0] for column in thermo.columns}, key=int):
        columns = [column for column in thermo.columns if column[0] == temperature]
        if len(columns) < 2:
            continue
        first, second = thermo[columns[0]], thermo[columns[1]]
        keep = (first > 0) & (second > 0) & (denominator > 0)
        if keep.sum() < 200:
            continue
        log_first = np.log(first[keep])
        log_second = np.log(second[keep])
        log_denominator = np.log(denominator[keep])
        _, _, r, _, _ = stats.linregress(log_denominator,
                                         (log_first + log_second) / 2)
        removed = 100 * (1 - (log_first - log_denominator).var() / log_first.var())
        rows.append({
            "temperature C": int(temperature),
            "substitutions": int(keep.sum()),
            "R2": round(float(r ** 2), 3),
            "variance removed": round(float(removed), 1),
            "rho numerator": round(float(
                stats.spearmanr(log_first, log_second).statistic), 3),
            "rho ratio": round(float(stats.spearmanr(
                log_first - log_denominator, log_second - log_denominator).statistic), 3),
        })
    return pd.DataFrame(rows)


def zero_count_sweep(zero: dict) -> pd.DataFrame:
    """The sweep's headline quantities under each treatment, with the count bins.

    The bins are appended to the same row so that the two effects of a
    pseudocount -- the crossing moves, and R2 itself moves in opposite
    directions in depleted and in well-counted selections -- are read together.
    """
    edges = zero["sweep"]["bins"]["edges"]
    labels = [f"R2 at {low:g} to {high:g}" for low, high in zip(edges[:-1], edges[1:])]
    labels.append(f"R2 above {edges[-1]:g}")
    rows = []
    for name, entry in zero["sweep"]["summary"].items():
        row = {
            "treatment": TREATMENT_NAMES[name], "rule": TREATMENTS[name],
            "conditions": entry["n"],
            "R2 min": entry["r2_min"], "R2 median": entry["r2_median"], "R2 max": entry["r2_max"],
            "variance removed min": entry["var_removed_min"],
            "variance removed max": entry["var_removed_max"],
            "median slope": entry["slope_median"],
            "slopes within 0.1 of one": entry["n_slope_within_0.1_of_one"],
            "crossing R2": entry["crossing_r2"],
            "sign predicted": f"{entry['sign_agree']} of {entry['n']}",
            "rho of R2 with variance removed": entry["rho_r2_var_removed"],
            "rho with the default R2": entry["rho_rank_vs_committed"],
        }
        row.update({label: f"{value:.3f}" for label, value in zip(labels, zero["sweep"]["bins"][name])})
        rows.append(row)
    # The last row counts the conditions per bin and sits in the *R²* columns,
    # so it is written as integers here; left to the CSV writer it would print
    # beside "0.068" as "12.000".
    rows.append({"treatment": "conditions per bin", "rule": "",
                 **{label: str(n) for label, n in zip(labels, zero["sweep"]["bins"]["n"])}})
    return pd.DataFrame(rows)


def published_column(published: dict) -> pd.DataFrame:
    """Per RSV library and per sweep dataset: what prob_escape holds.

    Four rows follow the per-library ones: the same quantities over all the
    files of each set, and -- for the head that the default rule ranks -- the
    barcodes of the top-25 variants by raw count ratio against every other
    double-positive barcode.  The manuscript quotes both, and before these rows
    existed a reader could not find either in the table.
    """
    block = published["published_column"]
    head = block["head_by_raw_ratio"]

    def yes(values):
        values = [value for value in values if value is not None]
        if not values:
            return "--"
        return "yes" if all(values) else "no"

    def flag(value) -> str:
        return "--" if value is None else ("yes" if value else "no")

    def totals(label: str, entry: dict) -> dict:
        return {
            "library or dataset": label,
            "files": entry["n_files"],
            "double-positive barcodes": entry["double_positive_barcodes"],
            "at the cap, median share": round(float(entry["at_cap_share_median"]), 3),
            "at the cap, minimum": round(float(entry["at_cap_share_min"]), 3),
            "at the cap, maximum": round(float(entry["at_cap_share_max"]), 3),
            "capped at 1 in every file": flag(entry["cap_is_min_of_uncensored_and_one_in_every_file"]),
            "constant to rounding, minimum share": entry["scale_constant_share_min"],
            "no control reads assigned 1": flag(entry["no_control_assigned_one_everywhere"]),
            "no antibody reads assigned 0": flag(entry["no_antibody_assigned_zero_everywhere"]),
            "no reads left undefined": flag(entry["no_reads_undefined_everywhere"]),
            "control count, median": "",
        }

    def summarise(label, rows):
        return {
            "library or dataset": label,
            "files": len(rows),
            "double-positive barcodes": sum(row["double_positive"] for row in rows),
            "at the cap, median share": round(float(np.median([row["at_cap_share"] for row in rows])), 3),
            "at the cap, minimum": min(row["at_cap_share"] for row in rows),
            "at the cap, maximum": max(row["at_cap_share"] for row in rows),
            "capped at 1 in every file": yes(row["cap_is_min_of_uncensored_and_one"] for row in rows),
            "constant to rounding, minimum share": min(row["scale_constant_share"] for row in rows),
            "no control reads assigned 1": yes(row["no_control_value_one"] for row in rows),
            "no antibody reads assigned 0": yes(row["no_antibody_value_zero"] for row in rows),
            "no reads left undefined": yes(row["no_reads_undefined"] for row in rows),
            "control count, median": "",
        }

    rows = []
    rsv = block["rsv"]["rows"]
    for antibody, library in sorted({(row["antibody"], row["library"]) for row in rsv}):
        rows.append(summarise(f"{antibody}, library {library}",
                              [row for row in rsv if (row["antibody"], row["library"]) == (antibody, library)]))
    for dataset in sorted({row["dataset"] for row in block["sweep"]["rows"]}):
        rows.append(summarise(dataset, [row for row in block["sweep"]["rows"]
                                        if row["dataset"] == dataset]))
    rows.append(totals("all RSV files", block["rsv"]))
    rows.append(totals("all sweep files", block["sweep"]))

    def head_row(label: str, share: float, share_min, control_count: float) -> dict:
        # missing cells stay missing rather than becoming empty strings: a
        # column of strings is printed as typed, and "1.0000" would come out "1.0"
        row = {column: np.nan for column in rows[0]}
        row.update({"library or dataset": label, "files": head["n_files"],
                    "at the cap, median share": round(float(share), 3),
                    "at the cap, minimum": "" if share_min == "" else round(float(share_min), 3),
                    "control count, median": int(control_count)})
        return row

    rows.append(head_row(
        f"RSV: barcodes of the top 25 variants by raw count ratio (entirely at the cap in "
        f"{head['n_files_head_entirely_at_cap']} of {head['n_files']} files)",
        head["top_at_cap_share_median"], head["top_at_cap_share_min"],
        head["top_control_count_median_of_medians"]))
    rows.append(head_row("RSV: every other double-positive barcode",
                         head["others_at_cap_share_median"], "",
                         head["others_control_count_median_of_medians"]))
    return pd.DataFrame(rows)


def zero_count_replicate(zero: dict) -> pd.DataFrame:
    """The replicate trend under each treatment, at the three levels and by half."""
    rows = []
    for name, entry in zero["replicate"]["summary"].items():
        low, high = entry["halves"]["below_median"], entry["halves"]["above_median"]
        fixed = entry["fixed_effects"]
        rows.append({
            "treatment": TREATMENT_NAMES[name], "rule": TREATMENTS[name],
            "conditions": entry["n_conditions"],
            "pooled rho": entry["pooled_rho"], "pooled p": f"{entry['pooled_p']:.1e}",
            "dataset rho": entry["dataset_rho"],
            "permutation p": f"{entry['permutation_p']:.1e}",
            "within-dataset slope": fixed["slope"], "slope SE": fixed["se"],
            "low half, median R2": entry["median_r2"],
            "low half, numerator rho": low["numerator_median"],
            "low half, ratio rho": low["ratio_median"],
            "low half, difference": low["difference_median"],
            "low half, p": f"{low['paired_p']:.1e}",
            "high half, numerator rho": high["numerator_median"],
            "high half, ratio rho": high["ratio_median"],
            "high half, difference": high["difference_median"],
            "high half, p": f"{high['paired_p']:.1e}",
        })
    return pd.DataFrame(rows)


def fitted_against_raw(published: dict) -> pd.DataFrame:
    """One row per library: its fitted value against the raw values of its files."""
    rows = published["fitted_against_raw"]["rows"]
    out = []
    for antibody, library in sorted({(row["antibody"], row["library"]) for row in rows}):
        mine = [row for row in rows if (row["antibody"], row["library"]) == (antibody, library)]
        ratio = [row["spearman_fitted_log_ratio"] for row in mine]
        out.append({
            "antibody": antibody, "library": library, "concentration files": len(mine),
            "variants, median": int(np.median([row["n"] for row in mine])),
            "rho with log ratio, min": min(ratio),
            "rho with log ratio, median": round(float(np.median(ratio)), 3),
            "rho with log ratio, max": max(ratio),
            "rho with log numerator, median": round(float(np.median(
                [row["spearman_fitted_log_numerator"] for row in mine])), 3),
            "top 25 shared with raw ratio, min": min(row["top25_overlap_fitted_ratio"] for row in mine),
            "top 25 shared with raw ratio, max": max(row["top25_overlap_fitted_ratio"] for row in mine),
            "top 25 shared with raw numerator, max": max(row["top25_overlap_fitted_numerator"] for row in mine),
        })
    return pd.DataFrame(out)


def top_of_list(recheck: dict, definition: str) -> pd.DataFrame:
    """Per antibody, for the default pair and for the pairs matched on depletion."""
    share = {"own": "own_top25_share_A", "shared": "shared_top25_share_A"}[definition]
    rows = []
    for record in recheck["antibodies"]:
        for pair, label in PAIRS.items():
            head = record["pairs"][pair]["depth"]["25"]
            strength = (record["strength"][pair] if pair == "first_file"
                        else record["pairs"]["matched"]["strength"])
            point = head["ratio"][definition]
            rows.append({
                "antibody": record["antibody"],
                "file pair": label,
                "pairs": 1 if pair == "first_file" else len(record["matched_pairs"]),
                "depletion gap": strength["depletion_gap"],
                "expected overlap": point["expected"] if point else None,
                "ratio": point["overlap"] if point else None,
                "numerator": head["numerator"][definition]["overlap"],
                "fitted": head["fitted"][definition]["overlap"],
                "tied at the fitted cut": head["fitted"][definition]["tied_at_cut"],
                "denominator of the ratio's top 25, % of the median":
                    round(100 * record["pairs"][pair]["denominators"][share], 1),
            })
    return pd.DataFrame(rows)


def head_by_depth(recheck: dict) -> pd.DataFrame:
    """Pooled head agreement by list length, by rule and by pair of files.

    Every number is the summary the re-check computed over the ten antibodies;
    nothing is typed, so a change in the re-check moves the table.
    """
    rows = []
    for pair, label in PAIRS.items():
        summary = recheck["summary"][pair]
        for definition in ("own", "shared"):
            entry = summary[definition]
            # list length: the expected overlap is that of the top-25 summary,
            # the only depth for which the summary stores it
            for k, by_ranking in entry["depth"].items():
                for name, point in by_ranking.items():
                    rows.append({
                        "block": "list length", "universe": definition, "file pair": label,
                        "ranking or rule": name, "list length": int(k),
                        "antibodies": point["n"], "median overlap": point["median"],
                        "with any overlap": point["n_any"],
                        # stored for the top 25 only, the one depth the summary
                        # keeps an expectation for; the pooled multiple beside it
                        # is computed at every depth
                        "expected overlap, median (top 25)": (
                            entry[name]["median_expected"] if k == "25" else "--"),
                        "pooled multiple of expected": point["pooled_fold"],
                    })
            for rule, point in entry["remedies"].items():
                rows.append({
                    "block": "rule for the ratio", "universe": definition, "file pair": label,
                    "ranking or rule": rule, "list length": 25,
                    "antibodies": point["n"], "median overlap": point["median"],
                    "with any overlap": point["n_any"],
                    "expected overlap, median (top 25)": point["median_expected"],
                    "pooled multiple of expected": point["pooled_fold"],
                })
    return pd.DataFrame(rows)


def main() -> int:
    replication = load("replicate_multi")
    sweep = [dict(point, dataset=record["label"])
             for record in load("dms_sweep") if record.get("curve") for point in record["curve"]]
    inventory = load("multilibrary_scan")
    names = full_dataset_labels()
    aav = load("escape_ratio_artifact")
    zero = load("zero_count_sensitivity")
    published = load("published_column")
    recheck = load("top_of_list_recheck")

    usable = [row for row in replication if row["kept"] is not None]
    grouped = load("grouped_statistics")

    # ---- Table 1 -------------------------------------------------------
    summary = []
    for label in sorted({row["dataset"] for row in usable}):
        sub = [row for row in usable if row["dataset"] == label]
        r2 = np.array([row["r2"] for row in sub])
        numerator = np.array([row["rho_numerator"] for row in sub])
        ratio = np.array([row["rho_ratio"] for row in sub])
        # No per-dataset p-value: with 1-6 conditions per dataset these tests are
        # underpowered by construction, and printing them invites the reader to
        # read either significance or its absence into a sample this small.  The
        # inference is carried by the pooled test in the text.
        low, high = float(np.min(r2)), float(np.max(r2))
        summary.append({
            "dataset": names.get(label, label),
            "conditions": len(sub),
            "R2 median": round(float(np.median(r2)), 3),
            # one value, not "0.93-0.93", where a dataset has a single condition
            "R2 range": f"{low:.2f}" if low == high else f"{low:.2f}–{high:.2f}",
            "numerator rho": round(float(np.median(numerator)), 3),
            "ratio rho": round(float(np.median(ratio)), 3),
            "delta rho": round(float(np.median(ratio - numerator)), 3),
        })
    table1 = pd.DataFrame(summary).sort_values("R2 median", ascending=False)

    # ---- Table 2 -------------------------------------------------------
    overlap = aav["overlap"]
    packaging = aav["packaging_fitness"]
    aav_zero = zero["aav2"]["treatments"]["pseudocount_1"]
    table2 = pd.DataFrame([
        {"quantity": "substitutions analysed", "value": f"{aav['n_substitutions']:,}"},
        {"quantity": "numerator–denominator R2", "value": f"{aav['shared_variance']:.3f}"},
        {"quantity": "log–log slope", "value": f"{aav['exponent_A_on_P']:.3f} ± {aav['exponent_stderr']:.4f}"},
        {"quantity": "variance removed by the division", "value": f"{aav['variance_removed_pct']:.1f} %"},
        {"quantity": "replicate ρ, numerator", "value": f"{aav['replicate_spearman_antibody']:.3f}"},
        {"quantity": "replicate ρ, ratio", "value": f"{aav['replicate_spearman_escape']:.3f}"},
        {"quantity": "change from the division, Δρ",
         "value": f"{aav['replicate_spearman_escape'] - aav['replicate_spearman_antibody']:+.3f}"},
        {"quantity": "disagreement share, numerator", "value": f"{aav['disagreement_share_pct_antibody']:.1f} %"},
        {"quantity": "disagreement share, ratio", "value": f"{aav['disagreement_share_pct_escape']:.1f} %"},
        {"quantity": "top-25 overlap, fitted exponent", "value": f"{overlap['definition_vs_estimated_exponent']}/25"},
        {"quantity": "top-25 overlap, numerator alone", "value": f"{overlap['definition_vs_antibody_alone']}/25"},
        {"quantity": "top-25 overlap, packaging-filtered", "value": f"{overlap['definition_vs_packaging_filtered']}/25"},
        {"quantity": "within-position ρ, ratio vs numerator", "value": f"{aav['within_site_rho_ratio_vs_numerator']:+.3f}"},
        {"quantity": "packaging fitness, top 25 by the ratio",
         "value": f"{packaging['definition']:.3f} ({packaging['definition_over_exposed']:.2f}x exposed)"},
        {"quantity": "packaging fitness, top 25 by the numerator alone",
         "value": f"{packaging['antibody_alone']:.3f} ({packaging['antibody_alone_over_exposed']:.2f}x exposed)"},
        {"quantity": "packaging fitness, top 25 with the denominator above its median",
         "value": f"{packaging['packaging_filtered']:.3f} ({packaging['packaging_filtered_over_exposed']:.2f}x exposed)"},
        {"quantity": "packaging fitness, exposed positions (baseline)",
         "value": f"{packaging['exposed_positions']:.3f}"},
        {"quantity": "packaging fitness, every mapped position (baseline)",
         "value": f"{packaging['all_positions']:.3f}"},
        {"quantity": "with a pseudocount of one: substitutions analysed", "value": f"{aav_zero['n']:,}"},
        {"quantity": "with a pseudocount of one: R2", "value": f"{aav_zero['r2']:.3f}"},
        {"quantity": "with a pseudocount of one: replicate ρ, ratio", "value": f"{aav_zero['replicate_rho_ratio']:.3f}"},
    ])

    # ---- supplementary tables, in the order the text first cites them ---
    # Header labels are space-separated English rather than the artifact's key
    # names: the renderer wraps on word boundaries, so "numerator_rho" broke
    # mid-token in the rendered table where "numerator rho" does not.
    table_s1 = pd.DataFrame([{
        "dataset": row["dataset"],
        # the suffix every row shares is stripped: alone it made each row wrap
        # over five lines in the rendered table
        "selection": Path(row["file"]).name.replace("_prob_escape.csv", ""),
        # barcodes, not variants: the sweep is computed barcode by barcode
        "barcodes": row["n"],
        "median count": row["median_antibody_count"],
        "zero fraction": row["fraction_antibody_zero"],
        "R2": row["r2"], "slope": row["slope"], "spearman": row["spearman"],
        "variance removed": row["var_removed_pct"],
    } for row in sweep]).sort_values(["dataset", "median count"])

    table_s2 = thermostability_series()

    table_s3 = zero_count_sweep(zero)

    table_s4 = published_column(published)

    table_s5 = pd.DataFrame(inventory).rename(columns={
        "repo": "repository", "libraries": "libraries",
        "n_shared_conditions": "conditions in two libraries"})
    table_s5["libraries"] = table_s5["libraries"].apply(lambda x: ", ".join(x))
    table_s5 = table_s5.drop(columns=["examples"])

    table_s6 = pd.DataFrame([{
        "dataset": names.get(row["dataset"], row["dataset"]), "condition": row["condition"],
        "variants": row["n_shared"], "R2": row["r2"],
        "variance removed": row["var_removed"],
        "numerator rho": row["rho_numerator"], "ratio rho": row["rho_ratio"],
        # the change the division makes, recomputed rather than read so that an
        # artifact written before the column existed still tabulates correctly
        "delta rho": round(row["rho_ratio"] - row["rho_numerator"], 3),
        "kept": row["kept"] if row["kept"] is not None else "excluded",
    } for row in replication]).sort_values(["dataset", "R2"], ascending=[True, False])

    # The grouped test of the same trend, so that the three levels of structure
    # (pooled, dataset, within-dataset) sit side by side rather than in prose.
    def figure(value):
        return "--" if value is None else f"{value:+.3f}"

    rows_s7 = [
        ("pooled, all conditions",
         grouped["pooled"]["delta_rho"]["n"],
         grouped["pooled"]["delta_rho"]["rho"],
         grouped["pooled"]["delta_rho"]["p"],
         "conditions are not independent draws"),
        ("dataset level (medians)",
         grouped["dataset_level"]["delta_rho"]["n"],
         grouped["dataset_level"]["delta_rho"]["rho"],
         grouped["dataset_level"]["delta_rho"]["permutation_p"],
         "one point per dataset, permutation null"),
        ("within dataset (fixed effects)",
         grouped["n_datasets"],
         grouped["fixed_effects"]["delta_rho"]["slope"],
         grouped["fixed_effects"]["delta_rho"]["p"],
         "slope on R2 with a free intercept per dataset"),
        ("cluster bootstrap (datasets)",
         grouped["cluster_bootstrap"]["delta_rho"]["n_bootstrap"],
         grouped["pooled"]["delta_rho"]["rho"],
         None,
         f"95% CI {grouped['cluster_bootstrap']['delta_rho']['ci_low']:+.3f} "
         f"to {grouped['cluster_bootstrap']['delta_rho']['ci_high']:+.3f}"),
        ("partial correlation (numerator agreement)",
         grouped["n_conditions"],
         grouped["partial_correlation"]["delta_rho"]["rho"],
         grouped["partial_correlation"]["delta_rho"]["p"],
         f"the same for the ratio-of-correlations version is "
         f"{grouped['partial_correlation']['kept']['rho']:+.3f} "
         f"(p = {grouped['partial_correlation']['kept']['p']:.2f})"),
        ("without SARS-CoV-2",
         grouped["without_sars_cov_2"]["n_conditions"],
         grouped["without_sars_cov_2"]["pooled_rho"],
         grouped["without_sars_cov_2"]["pooled_p"],
         f"all other families; within-dataset slope "
         f"{grouped['without_sars_cov_2']['within_dataset_slope']:+.3f} "
         f"(p = {grouped['without_sars_cov_2']['within_dataset_p']:.1e}) on the "
         f"same subset, so the trend is not a single-virus result"),
    ]
    for family, entry in sorted(grouped["by_family"].items()):
        rows_s7.append((
            f"without {family}",
            entry["n_remaining"], entry["pooled_rho"], None,
            f"{entry['removed']} condition(s) removed; one family removed at a "
            f"time so the dependence on any single one is visible"))
    # The trend against the pairing and against the library's depletion.  The
    # file pairs are matched on median count, not depletion, and R^2 falls as a
    # library is more depleted, so either could be what the trend tracks.
    strength = load("depletion_and_strength")
    for key, label in (("gap_le_0.15", "paired files within 0.15 in depletion"),
                       ("gap_le_0.10", "paired files within 0.10 in depletion")):
        entry = strength["restricted"][key]
        # 1 of 20,000 draws prints as 0.0000 at four decimals, which reads as zero
        perm = entry["dataset_level"]["permutation_p"]
        rows_s7.append((
            label, entry["n_conditions"], entry["pooled"]["rho"], entry["pooled"]["p"],
            f"of {entry['n_repositories']} repositories; repository-level rho "
            f"{entry['dataset_level']['rho']:+.3f} (permutation p = "
            f"{perm:.1e}); within-dataset slope "
            f"{entry['within']['slope']:+.3f} (p = {entry['within']['p']:.1e})"))
    given = strength["partial"]
    rows_s7.append((
        "R2 with the library's depletion removed", strength["n_conditions"],
        given["delta_rho_vs_r2_given_level"]["rho"], given["delta_rho_vs_r2_given_level"]["p"],
        f"partial correlation; the depletion with R2 removed gives "
        f"{given['delta_rho_vs_level_given_r2']['rho']:+.3f} "
        f"(p = {given['delta_rho_vs_level_given_r2']['p']:.2f}), so R2 is not a "
        f"stand-in for depletion"))
    table_s7 = pd.DataFrame(
        [{"analysis": name, "n": n, "statistic": figure(stat),
          "p": ("--" if p is None else f"{p:.1e}"), "note": note}
         for name, n, stat, p, note in rows_s7])

    table_s8 = zero_count_replicate(zero)

    # Which coupling drives the cost.  Each condition yields three: coupling to
    # the numerator's own library's control, to the other library's, and the
    # excess between them.  All three are tabulated with their predictive power
    # at the levels the design supports, because the prose draws a conclusion
    # about which one is the real signal and that should be checkable.
    excess = load("excess_coupling")
    table_s9 = pd.DataFrame([
        {"predictor": "paired coupling (numerator vs its own control)",
         "median": excess["median_paired"],
         "pooled rho": excess["predictors"]["paired coupling"]["rho"],
         "dataset rho": excess["detail"]["paired coupling"]["dataset_level_rho"],
         "within-dataset slope": excess["detail"]["paired coupling"]["within_dataset_slope"],
         "note": "the manuscript's diagnostic"},
        {"predictor": "cross coupling (numerator vs the other library's control)",
         "median": excess["median_cross"],
         "pooled rho": excess["predictors"]["cross coupling"]["rho"],
         "dataset rho": excess["detail"]["cross coupling"]["dataset_level_rho"],
         "within-dataset slope": excess["detail"]["cross coupling"]["within_dataset_slope"],
         "note": "indistinguishable from the diagnostic, so the shared-biology part is what it tracks"},
        {"predictor": "excess (paired minus cross)",
         "median": excess["median_excess"],
         "pooled rho": excess["predictors"]["excess coupling"]["rho"],
         "dataset rho": excess["detail"]["excess coupling"]["dataset_level_rho"],
         "within-dataset slope": excess["detail"]["excess coupling"]["within_dataset_slope"],
         "note": "the library-specific part; weakest of the three"},
    ])
    table_s9_note = (
        f"Paired coupling exceeded cross coupling in {excess['paired_gt_cross']['n']} "
        f"of {excess['paired_gt_cross']['of']} conditions "
        f"(paired Wilcoxon p = {excess['paired_gt_cross']['wilcoxon_p']:.1e}), and the "
        f"excess was a median {excess['excess_share_of_paired']['median']:.2f} of the "
        f"paired value, so library-specific coupling is present throughout rather "
        f"than being what separates the costly conditions from the rest. "
        f"Cluster bootstrap over {excess['n_datasets']} datasets: the paired-minus-cross "
        f"difference in |rho| is {excess['bootstrap_paired_minus_cross']['median']:+.3f} "
        f"(95% CI {excess['bootstrap_paired_minus_cross']['ci_low']:+.3f} to "
        f"{excess['bootstrap_paired_minus_cross']['ci_high']:+.3f}), i.e. the two are "
        f"indistinguishable; the excess-minus-paired difference is "
        f"{excess['bootstrap_excess_minus_paired']['median']:+.3f} "
        f"(95% CI {excess['bootstrap_excess_minus_paired']['ci_low']:+.3f} to "
        f"{excess['bootstrap_excess_minus_paired']['ci_high']:+.3f})."
    )

    substitution = load("control_substitution")
    table_s10 = pd.DataFrame([{
        "estimator": row["estimator"],
        "replicate rho": row["replicate_rho"],
        "confound rho": row["confound_rho"],
        "exposed positions": row["n_exposed"],
    } for row in substitution["arms"]])
    table_s10_note = (
        "On the AAV2 A20 endpoint, substituting an independently measured "
        "packaging fitness for the paired control raises cross-replicate "
        f"agreement from {substitution['arms'][0]['replicate_rho']:.3f} to "
        f"{substitution['arms'][1]['replicate_rho']:.3f}, but a shuffled copy and a "
        f"Gaussian vector of matched variance reach "
        f"{substitution['arms'][2]['replicate_rho']:.3f} and "
        f"{substitution['arms'][3]['replicate_rho']:.3f}. The candidate is the "
        f"ordinary ratio plus a term common to both replicates "
        f"(max algebraic error {substitution['algebra_max_error']:.1e}), so the gain "
        f"is that shared addition rather than a better correction. Confound is "
        f"measured against the other independent fitness, which no estimator here "
        f"uses; the ratio's own position-level score retains "
        f"{substitution['arms'][0]['confound_rho']:.3f} of it."
    )

    fitted = load("fitted_escape")
    table_s11 = pd.DataFrame([{
        "antibody": row["antibody"], "mutations": row["n"],
        "raw ratio": row["raw_ratio"],
        "fitted escape": row["fitted"],
        "numerator": row["numerator"],
    } for row in fitted if "raw_ratio" in row]).sort_values("fitted escape")

    table_s12 = fitted_against_raw(published)

    # The head, recomputed from the files rather than typed.  Eleven columns did
    # not fit the page in the first version, so the two universes are two tables.
    table_s13 = top_of_list(recheck, "own")
    table_s14 = top_of_list(recheck, "shared")
    table_s15 = head_by_depth(recheck)

    # The last repair tried: rank positions rather than variants, and check by
    # recall against the structural regions the distributing paper annotates.
    # The published fitted values are the positive control -- if they did not
    # concentrate in the annotated region the test would not discriminate and a
    # low recall for the raw-count scores would prove nothing.
    positions = load("position_ranking")
    panel_rows = []
    for row in positions["rsv_panel"]:
        if row.get("recall_position_A") is None:
            continue
        panel_rows.append({
            "antibody": row["antibody"],
            "annotated region": row["region"],
            "region sites": row.get("epitope_positions"),
            "baseline": row["baseline"],
            "recall, positions": round(float(np.nanmean(
                [row["recall_position_A"], row["recall_position_B"]])), 2),
            "recall, counts": round(float(np.nanmean(
                [row["recall_variant_A"], row["recall_variant_B"]])), 2),
            "recall, published": round(float(np.nanmean(
                [row["recall_published_A"], row["recall_published_B"]])), 2),
            "replicate, variants k=25": row["variant_25"],
            "replicate, positions k=10": row["position_10"],
            "replicate, counts k=10": row["numerator_position_10"],
            "replicate, published k=10": row["fitted_position_10"],
        })
    table_s16 = pd.DataFrame(panel_rows)
    base = float(np.median([r["baseline"] for r in panel_rows]))
    pos_recall = float(np.median([r["recall, positions"] for r in panel_rows]))
    cnt_recall = float(np.median([r["recall, counts"] for r in panel_rows]))
    pub_recall = float(np.median([r["recall, published"] for r in panel_rows]))
    medians = positions["rsv_medians"]
    cross = positions["cross_dataset_median"]
    cross_rows = [r for r in positions["cross_dataset"]
                  if r.get("position_10") is not None
                  and r.get("variant_10") is not None]
    n_reproducible = sum(r.get("position_10") is not None for r in positions["rsv_panel"])
    table_s16_note = (
        f"Recall medians over the {len(panel_rows)} antibodies with a clean region "
        f"assignment; reproducibility medians over the {n_reproducible} with both "
        f"libraries, which do not need a clean region. Recall is the fraction of "
        f"each top-10 that lies in the antibody's annotated structural region, "
        f"against a baseline of {base:.3f} -- the region's share of the measured "
        f"positions -- so 1.0x baseline is what an uninformative ranking scores. "
        f"The published fitted values recover the epitope at "
        f"{pub_recall / base:.1f}x baseline, which establishes that the test "
        f"discriminates; the raw counts do not ({cnt_recall / base:.1f}x) and "
        f"neither does ranking positions ({pos_recall / base:.1f}x). Aggregating "
        f"does restore reproducibility at this resolution -- positions replicate "
        f"at {medians['position_10']:.2f}x chance where variants reach "
        f"{medians['variant_25']:.2f}x -- but what it recovers is not the epitope, "
        f"and across the other {len(cross_rows)} datasets the position-level score "
        f"is ahead in only "
        f"{sum(1 for r in cross_rows if r['position_10'] > r['variant_10'])} "
        f"of them (medians {cross['variant_10']:.2f}x against "
        f"{cross['position_10']:.2f}x), so it is not a general replacement. The "
        f"three columns of replicate values are not at the same resolution, which "
        f"is the point: at the variant level the ratio's head carries nothing "
        f"({medians['variant_25']:.2f}x), at the position level aggregating the "
        f"counts recovers more ({medians['numerator_position_10']:.2f}x) than "
        f"aggregating the ratio does ({medians['position_10']:.2f}x), so the "
        f"reproducibility that returns with aggregation belongs to the counts "
        f"rather than to the division. The fitted value replicates highest "
        f"({medians['fitted_position_10']:.2f}x) and is the only one of the four "
        f"that recalls the annotated epitope."
    )

    written = {
        "table1": table1, "table2": table2,
        **{f"tableS{number}": frame for number, frame in enumerate(
            [table_s1, table_s2, table_s3, table_s4, table_s5, table_s6, table_s7,
             table_s8, table_s9, table_s10, table_s11, table_s12, table_s13,
             table_s14, table_s15, table_s16], start=1)},
    }
    for name, frame in written.items():
        tidy(frame).to_csv(TABLES / f"{name}.csv", index=False)
        print(f"wrote {name}.csv  ({len(frame)} rows)")

    # the notes live beside the tables rather than inside them: they are
    # paragraphs of the argument, not cell values
    for number, note in ((9, table_s9_note), (10, table_s10_note), (16, table_s16_note)):
        (TABLES / f"tableS{number}.note.txt").write_text(note + "\n", encoding="utf-8")

    # a table from an earlier numbering would otherwise sit beside the new ones
    # and read as current
    keep = {f"{name}.csv" for name in written} | {"tableS9.note.txt", "tableS10.note.txt",
                                                   "tableS16.note.txt"}
    for path in TABLES.iterdir():
        if path.name.startswith("table") and path.name not in keep:
            path.unlink()
            print(f"removed stale {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
