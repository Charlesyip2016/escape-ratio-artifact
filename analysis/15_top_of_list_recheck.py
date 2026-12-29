"""Re-check the top of an escape map on the terms a reader will check it.

``05_top_candidates.py`` finds that the top 25 of an RSV escape ranking share
nothing between two independently constructed libraries, and that the numerator
shares a little.  Five things about that comparison were left implicit, and each
one changes a number a reader can recompute from the committed artifact:

  the chance level    05 divides 25^2 by the number of variants the two
                      libraries *share*.  That is the right denominator when both
                      lists are drawn from the shared set, but the headline lists
                      are drawn from each library's own published variants, so
                      their chance level is lower -- and it differs per antibody
                      with the coverage of the two libraries.

  the universe        Each library is ranked over the variants it publishes
                      ("own": the map as a user receives it) or over the variants
                      both libraries can measure ("shared": one identical set,
                      which is where a variant measurable in only one library is
                      no longer allowed into the list).  05 reports the first in
                      the manuscript and the second only in its JSON.  Both are
                      reported here, side by side, and every ranking -- the
                      pipeline's fitted value included -- is drawn from the same
                      universe.

  ties                25th place is cut with ``nlargest``, which breaks ties by
                      row order.  The tie block at the cut is reported, and the
                      overlap is bounded from below by the variants strictly above
                      the cut in both libraries and from above by every variant
                      tied with it.

  selection strength   05 takes the first concentration file of each library.
                      The replicate test matches the two libraries on measured
                      selection strength first, because a weakly selected library
                      against a strongly selected one measures the mismatch.  So
                      every quantity is computed twice: for the committed pair of
                      files, and over every pairing of concentration files whose
                      *depletion* -- the share of the library's barcodes with no
                      antibody reads -- differs by at most 0.15, taking the median
                      over those pairs.  Depletion rather than the replicate
                      test's median count, because the median count does not
                      track depletion here: the residual gaps that rule leaves
                      are tabulated as well.

  the zero counts     With a pseudocount the variants that have antibody reads
                      and no control reads can be ranked.  Whether *their* heads
                      replicate is the first question a reader will ask of a rule
                      that drops them, and how many of them a pseudocount puts
                      into the top 25 is the second.

Every remedy tabulated in the manuscript is recomputed here rather than typed,
and the committed overlaps are reproduced from the committed pair first, so that
the re-check is known to be on the same files.

    python analysis/15_top_of_list_recheck.py

Outputs: analysis/results/top_of_list_recheck.json, .txt
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NETWORK_READS, RESULTS, dataset_tree, http, raw_url  # noqa: E402

import numpy as np
import pandas as pd
from scipy import stats

REPO = "dms-vep/RSV_Long_F_DMS"
TOP = 25
DEPTHS = (10, 25, 50, 100)
COUNTS = ["antibody_count", "no-antibody_count"]
RANKINGS = ("ratio", "numerator", "fitted")
#: the two files' depletion further apart than this is a mismatch in strength
STRENGTH_GAP = 0.15


# ------------------------------------------------------------------ loading
def load(path: str) -> dict:
    """One concentration file: variant totals, the committed table, its strength."""
    text = http(raw_url(REPO, path)).decode("utf-8", errors="ignore")
    frame = pd.read_csv(io.StringIO(text)).dropna(subset=COUNTS)
    everything = frame.groupby("aa_substitutions")[COUNTS].sum().sort_index()
    positive = frame[(frame["antibody_count"] > 0) & (frame["no-antibody_count"] > 0)]
    positive = positive.groupby("aa_substitutions")[COUNTS].sum()
    positive = positive[(positive > 0).all(axis=1)].sort_index()
    variants = frame[frame["aa_substitutions"].notna()]
    return {
        "everything": everything, "positive": positive,
        "zero_fraction": round(float((variants["antibody_count"] == 0).mean()), 3),
        # the quantity the committed matching rule compares
        "median_count": float(positive["antibody_count"].median()),
    }


# -------------------------------------------------------------------- heads
def head(values: pd.Series, k: int) -> dict | None:
    """The top k of a ranking, with the tie structure at the cut.

    ``chosen`` is what ``nlargest`` returns once the table is in index order,
    which is how the committed script cut it.  ``strict`` is certainly in any
    top k and ``extended`` is possibly in one, so the truth under any
    tie-breaking lies between them.  None when the universe is smaller than k.
    """
    ordered = values.sort_values(ascending=False, kind="mergesort")
    if len(ordered) < k:
        return None
    cut = ordered.iloc[k - 1]
    above = set(ordered.index[ordered > cut])
    tied = set(ordered.index[ordered == cut])
    return {"chosen": set(ordered.index[:k]), "strict": above,
            "extended": above | tied, "tied_at_cut": len(tied)}


def meet(one: dict, two: dict) -> dict:
    return {"overlap": len(one["chosen"] & two["chosen"]),
            "strict": len(one["strict"] & two["strict"]),
            "extended": len(one["extended"] & two["extended"]),
            "tied_at_cut": max(one["tied_at_cut"], two["tied_at_cut"])}


def compare(left: dict, right: dict, k: int) -> dict:
    """Each ranking's head agreement at depth k, under both definitions.

    ``left`` and ``right`` map a ranking name to its values over that library's
    own universe.  The expected overlap is k^2 times the shared share of the
    second list's universe, as a fraction of the first list's: for the shared
    definition both universes are the shared set and it reduces to k^2 / n.
    """
    out = {}
    for name in left:
        one, two = left[name].dropna(), right[name].dropna()
        shared = one.index.intersection(two.index)
        own_a, own_b = head(one, k), head(two, k)
        if own_a is None or own_b is None:
            out[name] = {"own": None, "shared": None}
            continue
        shared_a, shared_b = head(one.loc[shared], k), head(two.loc[shared], k)
        out[name] = {
            "own": {**meet(own_a, own_b),
                    "expected": round(k * k * len(shared) / (len(one) * len(two)), 3),
                    "universe_A": int(len(one)), "universe_B": int(len(two))},
            "shared": ({**meet(shared_a, shared_b), "expected": round(k * k / len(shared), 3),
                        "universe": int(len(shared))}
                       if shared_a is not None and shared_b is not None else None),
        }
    return out


def rankings(table: pd.DataFrame, fitted: pd.Series | None = None) -> dict:
    """The ratio, the numerator and -- where a column is given -- the fitted value."""
    out = {"ratio": np.log(table["antibody_count"] / table["no-antibody_count"]),
           "numerator": np.log(table["antibody_count"])}
    if fitted is not None:
        out["fitted"] = fitted.reindex(table.index)
    return out


def ratio_head(one: pd.DataFrame, two: pd.DataFrame, k: int = TOP,
               pseudocount: float = 0) -> dict:
    """The ratio's head agreement between two tables, at one depth."""
    values = [np.log(table["antibody_count"] + pseudocount)
              - np.log(table["no-antibody_count"] + pseudocount)
              for table in (one, two)]
    return compare({"ratio": values[0]}, {"ratio": values[1]}, k)["ratio"]


def strength(first: dict, second: dict, path_a: str, path_b: str) -> dict:
    """What the two files of a pair measured, so the match can be judged."""
    return {
        "file_A": Path(path_a).name.replace("_prob_escape.csv", ""),
        "file_B": Path(path_b).name.replace("_prob_escape.csv", ""),
        "depleted_A": first["zero_fraction"], "depleted_B": second["zero_fraction"],
        "depletion_gap": round(abs(first["zero_fraction"] - second["zero_fraction"]), 3),
        "median_count_A": first["median_count"], "median_count_B": second["median_count"],
        "log10_count_gap": round(float(abs(np.log10(first["median_count"] + 1)
                                          - np.log10(second["median_count"] + 1))), 3),
    }


# ---------------------------------------------------------------- one pair
def analyse_pair(first: dict, second: dict, fitted_a: pd.Series, fitted_b: pd.Series,
                 published: set) -> dict:
    """Everything the re-check reports, for one pair of concentration files."""
    own = [side["positive"].loc[side["positive"].index.isin(published)]
           for side in (first, second)]
    own_a, own_b = own
    shared = own_a.index.intersection(own_b.index)

    # depth keys are strings because they are strings once written to JSON, and
    # the per-antibody transcript and the cross-antibody summary read them alike
    values = [rankings(own_a, fitted_a), rankings(own_b, fitted_b)]
    depth = {str(k): compare(values[0], values[1], k) for k in DEPTHS}

    log_ratio_a = np.log(own_a["antibody_count"] / own_a["no-antibody_count"])
    top_own = head(log_ratio_a, TOP)["chosen"]
    top_shared = head(log_ratio_a.loc[shared], TOP)["chosen"]
    denominator = own_a["no-antibody_count"]
    denominator_b = own_b["no-antibody_count"]

    # the variants with a read in either arm: unrankable without a pseudocount
    any_read = [side["everything"].loc[(side["everything"] > 0).any(axis=1)
                                       & side["everything"].index.isin(published)]
                for side in (first, second)]
    upper = [float(table["no-antibody_count"].quantile(0.75)) for table in own]
    middle = [float(table["no-antibody_count"].median()) for table in own]
    remedies = {
        "as published": ratio_head(own_a, own_b),
        "without the publication filter": ratio_head(first["positive"], second["positive"]),
        "denominator at or above its median":
            ratio_head(own_a[denominator >= middle[0]], own_b[denominator_b >= middle[1]]),
        "denominator at or above its 75th percentile":
            ratio_head(own_a[denominator >= upper[0]], own_b[denominator_b >= upper[1]]),
        "top 100": ratio_head(own_a, own_b, k=100),
        "pseudocount, zero counts included": ratio_head(*any_read, pseudocount=1),
    }
    pseudocount_top = head(np.log((any_read[0]["antibody_count"] + 1)
                                  / (any_read[0]["no-antibody_count"] + 1)), TOP)["chosen"]

    # the committed script's fitted-value universe, for the reproduction check:
    # its shared list is drawn from the mutations fitted in both libraries
    both_fitted = (fitted_a.dropna().index.intersection(fitted_b.dropna().index)
                   .intersection(shared))
    own_a_fitted, own_b_fitted = head(fitted_a.dropna(), TOP), head(fitted_b.dropna(), TOP)
    shared_fitted = (head(fitted_a.loc[both_fitted], TOP), head(fitted_b.loc[both_fitted], TOP))
    committed_fitted = {
        "own": len(own_a_fitted["chosen"] & own_b_fitted["chosen"])
        if own_a_fitted and own_b_fitted else None,
        "shared": len(shared_fitted[0]["chosen"] & shared_fitted[1]["chosen"])
        if shared_fitted[0] and shared_fitted[1] else None,
    }

    return {
        "depth": depth,
        "remedies": remedies,
        "universes": {
            "own_A": int(len(own_a)), "own_B": int(len(own_b)), "shared": int(len(shared)),
            "shared_share_of_A": round(len(shared) / len(own_a), 3),
            "shared_share_of_B": round(len(shared) / len(own_b), 3),
            "any_read_A": int(len(any_read[0])), "any_read_B": int(len(any_read[1])),
            "fitted_defined_in_A": int(values[0]["fitted"].notna().sum()),
            "fitted_defined_in_B": int(values[1]["fitted"].notna().sum()),
        },
        "denominators": {
            "own_top25_median_A": float(denominator.loc[list(top_own)].median()),
            "own_universe_median_A": float(middle[0]),
            "own_universe_median_B": float(middle[1]),
            "shared_top25_median_A": float(denominator.loc[list(top_shared)].median()),
            "shared_top25_median_B": float(denominator_b.loc[list(top_shared)].median()),
            "shared_universe_median_A": float(denominator.loc[shared].median()),
            "shared_universe_median_B": float(denominator_b.loc[shared].median()),
            # how far below the universe the head is measured, as a share
            "own_top25_share_A": round(float(denominator.loc[list(top_own)].median() / middle[0]), 4),
            "shared_top25_share_A": round(float(
                denominator.loc[list(top_shared)].median() / denominator.loc[shared].median()), 4),
            "pseudocount_top25_with_zero_denominator_A":
                int((any_read[0].loc[list(pseudocount_top), "no-antibody_count"] == 0).sum()),
        },
        "committed_fitted_overlap": committed_fitted,
    }


# ---------------------------------------------------------------- summary
def pooled(overlaps: list, expected: list) -> float:
    """Total overlap as a multiple of the total expected overlap."""
    return round(float(sum(overlaps) / sum(expected)), 1)


def median_leaves(items: list) -> dict:
    """The per-leaf median over several analyses of the same structure.

    Used for the matched pairs: an antibody has several pairs of concentration
    files at matched depletion, and one arbitrary pair would make the answer
    depend on the choice.  Text leaves become the list of their values; a leaf
    that is None in every pair stays None.
    """
    out = {}
    for key in items[0]:
        values = [item[key] for item in items if item.get(key) is not None]
        if any(isinstance(value, dict) for value in values):
            out[key] = median_leaves([value for value in values if isinstance(value, dict)])
        elif any(isinstance(value, str) for value in values):
            out[key] = [value for value in values if isinstance(value, str)]
        elif any(isinstance(value, (list, tuple)) for value in values):
            out[key] = values
        elif values and all(isinstance(value, (int, np.integer)) and not isinstance(value, bool)
                            for value in values):
            out[key] = int(round(float(np.median(values))))
        else:
            out[key] = round(float(np.median(values)), 3) if values else None
    return out


def summarise(rows: list, pair: str) -> dict:
    """Across antibodies, for one kind of file pair.

    A ranking that some antibody's universe was too small to cut (a top 100 of
    89 fitted variants) drops out of that statistic and is counted.
    """
    summary = {}
    for definition in ("own", "shared"):
        entry = {}
        for name in RANKINGS:
            points = [row["pairs"][pair]["depth"]["25"][name][definition] for row in rows]
            points = [point for point in points if point is not None]
            overlap = [point["overlap"] for point in points]
            expected = [point["expected"] for point in points]
            entry[name] = {
                "values": overlap, "n": len(points),
                "median": float(np.median(overlap)), "max": int(max(overlap)),
                "n_any": int(sum(value > 0 for value in overlap)),
                "median_expected": round(float(np.median(expected)), 3),
                "pooled_fold": pooled(overlap, expected),
                "strict_total": int(sum(point["strict"] for point in points)),
                "extended_total": int(sum(point["extended"] for point in points)),
                "max_tied_at_cut": int(max(point["tied_at_cut"] for point in points)),
            }
        differences = (np.array(entry["numerator"]["values"])
                       - np.array(entry["ratio"]["values"]))
        entry["wilcoxon_numerator_vs_ratio_p"] = (
            float(stats.wilcoxon(differences).pvalue) if differences.size and (differences != 0).any()
            else None)
        entry["depth"] = {str(k): {} for k in DEPTHS}
        for k in DEPTHS:
            for name in RANKINGS:
                points = [row["pairs"][pair]["depth"][str(k)][name][definition] for row in rows]
                points = [point for point in points if point is not None]
                overlap = [point["overlap"] for point in points]
                entry["depth"][str(k)][name] = {
                    "n": len(points), "pooled_fold": pooled(overlap, [p["expected"] for p in points]),
                    "median": float(np.median(overlap)),
                    "n_any": int(sum(value > 0 for value in overlap)),
                }
        entry["remedies"] = {}
        for remedy in rows[0]["pairs"][pair]["remedies"]:
            points = [row["pairs"][pair]["remedies"][remedy][definition] for row in rows]
            points = [point for point in points if point is not None]
            overlap = [point["overlap"] for point in points]
            entry["remedies"][remedy] = {
                "values": overlap, "n": len(points), "median": float(np.median(overlap)),
                "n_any": int(sum(value > 0 for value in overlap)),
                "median_expected": round(float(np.median([p["expected"] for p in points])), 3),
                "pooled_fold": pooled(overlap, [p["expected"] for p in points]),
            }
        summary[definition] = entry

    def gap_of(row: dict, rule: str) -> float:
        item = (row["pairs"]["matched"]["strength"] if rule == "matched"
                else row["strength"][rule])
        return item["depletion_gap"]

    for rule in ("first_file", "matched_by_count", "matched"):
        gaps = np.array([gap_of(row, rule) for row in rows])
        summary.setdefault("selection_strength", {})[rule] = {
            "median_depletion_gap": round(float(np.median(gaps)), 3),
            "max_depletion_gap": round(float(gaps.max()), 3),
            "n_depletion_gap_above_0.15": int((gaps > STRENGTH_GAP).sum()),
        }
    return summary


#: an overlap at least this large is counted as a head that the rule recovers.
#: The expected overlap is below 0.1 everywhere and the next-largest observed
#: value is 1, so any threshold from 2 to 6 names the same antibodies.
RESTORES = 6


def headline(rows: list) -> dict:
    """The counts the manuscript states about the head, computed once.

    Each is a statement about a set of antibodies rather than about one number,
    so each is computed here and stored rather than counted off a table.
    """
    def overlaps(pair: str, remedy: str | None, ranking: str | None, definition: str) -> dict:
        out = {}
        for row in rows:
            record = row["pairs"][pair]
            point = (record["remedies"][remedy] if remedy else record["depth"]["25"][ranking])[definition]
            out[row["antibody"]] = None if point is None else point["overlap"]
        return out

    def span(values: list) -> list:
        inside = [value for value in values if value is not None]
        return [min(inside), max(inside)]

    denominator_rule = "denominator at or above its median"
    pseudocount_rule = "pseudocount, zero counts included"
    without_control = {row["antibody"]: row["pairs"]["matched"]["denominators"]
                       ["pseudocount_top25_with_zero_denominator_A"] for row in rows}
    restored = overlaps("matched", denominator_rule, None, "own")
    fitted_first = [row["pairs"]["first_file"]["depth"]["25"]["fitted"]["own"] for row in rows]
    return {
        "n_antibodies": len(rows),
        "ratio_own_zero_for_every_antibody": {
            pair: all(value == 0 for value in overlaps(pair, None, "ratio", "own").values())
            for pair in ("first_file", "matched")},
        "ratio_shared_max": {pair: max(overlaps(pair, None, "ratio", "shared").values())
                             for pair in ("first_file", "matched")},
        "numerator_own_median": {pair: float(np.median(list(overlaps(pair, None, "numerator", "own").values())))
                                 for pair in ("first_file", "matched")},
        "numerator_own_max": {pair: max(overlaps(pair, None, "numerator", "own").values())
                              for pair in ("first_file", "matched")},
        "numerator_own_n_any": {pair: sum(value > 0 for value in overlaps(pair, None, "numerator", "own").values())
                                for pair in ("first_file", "matched")},
        "fitted_own_median": {pair: float(np.median([point["overlap"] for point in fitted_first
                                                     if point is not None])) for pair in ("first_file",)},
        "fitted_own_max": max(point["overlap"] for point in fitted_first if point is not None),
        "fitted_own_n_any": sum(point["overlap"] > 0 for point in fitted_first if point is not None),
        "fitted_largest_tie_block_own": max(point["tied_at_cut"] for point in fitted_first if point is not None),
        "ratio_largest_tie_block_own": max(
            row["pairs"][pair]["depth"]["25"]["ratio"]["own"]["tied_at_cut"]
            for row in rows for pair in ("first_file", "matched")),
        "denominator_rule_restores_own_matched": restored,
        "n_antibodies_denominator_rule_restores_own_matched": sum(
            value is not None and value >= RESTORES for value in restored.values()),
        "denominator_rule_restores_threshold": RESTORES,
        "denominator_rule_own_matched_max_among_the_rest": max(
            value for value in restored.values() if value < RESTORES),
        "denominator_rule_shared_matched": overlaps("matched", denominator_rule, None, "shared"),
        "pseudocount_own_n_any": {pair: sum(value > 0 for value in overlaps(pair, pseudocount_rule, None, "own").values())
                                  for pair in ("first_file", "matched")},
        "pseudocount_shared_n_any": {pair: sum(value > 0 for value in overlaps(pair, pseudocount_rule, None, "shared").values())
                                     for pair in ("first_file", "matched")},
        "pseudocount_head_without_control_reads_matched": without_control,
        "n_antibodies_pseudocount_head_entirely_without_control_reads": sum(
            value == TOP for value in without_control.values()),
        "own_top25_denominator_share_span_matched": span(
            [row["pairs"]["matched"]["denominators"]["own_top25_share_A"] for row in rows]),
        "shared_top25_denominator_share_span_matched": span(
            [row["pairs"]["matched"]["denominators"]["shared_top25_share_A"] for row in rows]),
    }


# ---------------------------------------------------------------- main
def main() -> int:
    out, rows, differences = [], [], []

    def emit(line=""):
        print(line, flush=True)
        out.append(line)

    def show(point: dict | None) -> str:
        if point is None:
            return "  -- (exp   --, ties --)"
        return f"{point['overlap']:>3} (exp {point['expected']:.2f}, ties {point['tied_at_cut']:>2})"

    all_paths = dataset_tree(REPO)
    prob_escape = [path for path in all_paths if path.endswith("_prob_escape.csv")]
    averages = sorted(path for path in all_paths
                      if "/averages/" in path and path.endswith("_mut_effect.csv"))
    committed = {row["antibody"]: row for row in json.loads(
        (RESULTS / "top_candidates.json").read_text(encoding="utf-8"))}

    emit("=" * 118)
    emit("The top of an escape map, re-checked: chance level, universe, ties, selection strength, zero counts")
    emit("=" * 118)
    emit()

    for path in averages:
        antibody = Path(path).name.replace("_mut_effect.csv", "")
        if "icXX" in antibody or "-Fab" in antibody:
            continue
        table = pd.read_csv(io.StringIO(http(raw_url(REPO, path)).decode("utf-8", errors="ignore")))
        published = set(table.loc[table["frac_models"] == 1.0, "mutation"])
        columns = [column for column in table.columns if column.startswith("RSV-F-Lib")]
        left = next((column for column in columns if "-LibA-" in column), None)
        right = next((column for column in columns if "-LibB-" in column), None)
        if not left or not right:
            continue
        files = {column: sorted(item for item in prob_escape
                                if item.split("/")[-1].startswith(f"{column}-"))
                 for column in (left, right)}
        if not files[left] or not files[right]:
            continue
        loaded = {item: load(item) for item in files[left] + files[right]}

        def closest(rule) -> tuple:
            best, best_gap = None, None
            for item_a in files[left]:
                for item_b in files[right]:
                    gap = rule(loaded[item_a], loaded[item_b])
                    if best_gap is None or gap < best_gap:
                        best, best_gap = (item_a, item_b), gap
            return best

        def depletion_gap(item_a: str, item_b: str) -> float:
            return abs(loaded[item_a]["zero_fraction"] - loaded[item_b]["zero_fraction"])

        # every pairing of one file from each library whose depletion is within
        # STRENGTH_GAP, so that the answer does not rest on one arbitrary pair;
        # the single closest pair only when none qualifies.  The replicate
        # test's rule (closest median count) is recorded for reference.
        every_pair = [(item_a, item_b) for item_a in files[left] for item_b in files[right]]
        matched_pairs = [pair for pair in every_pair if depletion_gap(*pair) <= STRENGTH_GAP]
        if not matched_pairs:
            matched_pairs = [closest(depletion_gap)]
        rules = {
            "first_file": (files[left][0], files[right][0]),
            "matched_by_count": closest(lambda one, two: abs(
                np.log10(one["median_count"] + 1) - np.log10(two["median_count"] + 1))),
        }
        fitted = table.set_index("mutation")
        record = {
            "antibody": antibody,
            "n_concentration_files": [len(files[left]), len(files[right])],
            "strength": {rule: strength(loaded[item_a], loaded[item_b], item_a, item_b)
                         for rule, (item_a, item_b) in rules.items()},
            "matched_pairs": [[Path(item_a).name.replace("_prob_escape.csv", ""),
                               Path(item_b).name.replace("_prob_escape.csv", "")]
                              for item_a, item_b in matched_pairs],
            "pairs": {},
        }
        analyses = [analyse_pair(loaded[item_a], loaded[item_b],
                                 fitted[left], fitted[right], published)
                    for item_a, item_b in matched_pairs]
        record["pairs"]["matched"] = median_leaves(analyses)
        record["pairs"]["matched"]["strength"] = median_leaves(
            [strength(loaded[item_a], loaded[item_b], item_a, item_b)
             for item_a, item_b in matched_pairs])
        record["matched_depletion"] = [[loaded[item_a]["zero_fraction"],
                                        loaded[item_b]["zero_fraction"]]
                                       for item_a, item_b in matched_pairs]
        record["pairs"]["first_file"] = analyse_pair(
            loaded[rules["first_file"][0]], loaded[rules["first_file"][1]],
            fitted[left], fitted[right], published)

        # the committed overlaps, from the committed pair of files
        first = record["pairs"]["first_file"]
        reference = committed.get(antibody)
        if reference is not None:
            for mine, theirs in (
                    (first["depth"]["25"]["ratio"]["own"]["overlap"], reference["shared_top"]),
                    (first["depth"]["25"]["numerator"]["own"]["overlap"], reference["shared_top_numerator"]),
                    (first["depth"]["25"]["ratio"]["shared"]["overlap"], reference["shared_top_common_only"]),
                    (first["depth"]["25"]["numerator"]["shared"]["overlap"],
                     reference["shared_top_numerator_common_only"]),
                    (first["committed_fitted_overlap"]["own"], reference["shared_top_fitted"]),
                    (first["committed_fitted_overlap"]["shared"], reference["shared_top_fitted_common_only"]),
                    (first["depth"]["25"]["ratio"]["own"]["universe_A"], reference["variants"]),
                    (first["depth"]["25"]["ratio"]["shared"]["universe"], reference["shared_variants"]),
                    (round(first["denominators"]["own_top25_median_A"]
                           / first["denominators"]["own_universe_median_A"], 3),
                     round(reference["top25_median_denominator"]
                           / reference["dataset_median_denominator"], 3))):
                differences.append(abs(mine - theirs))
        rows.append(record)

        emit(f"--- {antibody} ---")
        for rule, item in record["strength"].items():
            emit(f"  {rule:<16} {item['file_A']:<34} depleted {item['depleted_A']:.3f} median {item['median_count_A']:>5.0f}"
                 f"  |  {item['file_B']:<34} depleted {item['depleted_B']:.3f} median {item['median_count_B']:>5.0f}")
        depleted_a = [pair[0] for pair in record["matched_depletion"]]
        depleted_b = [pair[1] for pair in record["matched_depletion"]]
        emit(f"  {'matched':<16} {len(record['matched_pairs'])} file pairs with depletion within "
             f"{STRENGTH_GAP}: library A {min(depleted_a):.3f} to {max(depleted_a):.3f}, "
             f"library B {min(depleted_b):.3f} to {max(depleted_b):.3f}")
        u = first["universes"]
        emit(f"  own universes {u['own_A']:,} and {u['own_B']:,}; shared {u['shared']:,} "
             f"({u['shared_share_of_A']} of A, {u['shared_share_of_B']} of B); with a read in "
             f"either arm {u['any_read_A']:,} and {u['any_read_B']:,}")
        for pair in ("first_file", "matched"):
            item = record["pairs"][pair]
            for definition in ("own", "shared"):
                cells = [f"{name[:3]} {show(item['depth']['25'][name][definition])}"
                         for name in RANKINGS]
                emit(f"    {pair:<11} {definition:<7} " + "   ".join(cells))
        d = record["pairs"]["matched"]["denominators"]
        emit(f"    matched pairs, median denominator of the ratio's top 25: own {d['own_top25_median_A']:.0f} "
             f"against a universe median of {d['own_universe_median_A']:.0f}; shared "
             f"{d['shared_top25_median_A']:.0f} against {d['shared_universe_median_A']:.0f}; with a "
             f"pseudocount {d['pseudocount_top25_with_zero_denominator_A']:.0f} of the top 25 have no control reads")
        emit()

    emit("=" * 118)
    for pair in ("first_file", "matched"):
        summary = summarise(rows, pair)
        emit(f"SUMMARY over {len(rows)} antibodies -- {pair} pair")
        for rule, point in summary["selection_strength"].items():
            emit(f"  depletion gap, {rule:<16} median {point['median_depletion_gap']}, at most "
                 f"{point['max_depletion_gap']}, {point['n_depletion_gap_above_0.15']} antibodies "
                 f"above {STRENGTH_GAP}")
        for definition in ("own", "shared"):
            entry = summary[definition]
            emit(f"  {definition}")
            for name in RANKINGS:
                point = entry[name]
                emit(f"    top 25, {name:<9} median {point['median']:.0f}/25, at most {point['max']}, "
                     f"{point['n_any']}/{point['n']} with any overlap, expected median "
                     f"{point['median_expected']:.2f}, pooled fold {point['pooled_fold']}; "
                     f"strict {point['strict_total']}, extended {point['extended_total']}, "
                     f"largest tie block {point['max_tied_at_cut']}")
            wilcoxon = entry["wilcoxon_numerator_vs_ratio_p"]
            emit(f"    numerator against ratio, paired Wilcoxon p = "
                 f"{'n/a' if wilcoxon is None else f'{wilcoxon:.3f}'}")
            emit("    pooled fold over chance by depth: " + "   ".join(
                f"k={k}: " + " ".join(f"{name[:3]} {entry['depth'][str(k)][name]['pooled_fold']}"
                                     for name in RANKINGS) for k in DEPTHS))
            for remedy, point in entry["remedies"].items():
                emit(f"    {remedy:<42} median {point['median']:.0f}, any {point['n_any']}/{point['n']}, "
                     f"expected median {point['median_expected']:.2f}, pooled fold {point['pooled_fold']}")
        emit()

    head = headline(rows)
    emit("HEADLINE, computed over the antibodies")
    emit(f"  ratio head 0 of 25 for every antibody, own universe: {head['ratio_own_zero_for_every_antibody']}; "
         f"largest shared-universe overlap {head['ratio_shared_max']}")
    emit(f"  numerator, own universe: median {head['numerator_own_median']}, at most {head['numerator_own_max']}, "
         f"with any overlap {head['numerator_own_n_any']}")
    emit(f"  fitted, own universe, committed pair: median {head['fitted_own_median']}, at most "
         f"{head['fitted_own_max']}, with any overlap {head['fitted_own_n_any']}, largest tie block "
         f"{head['fitted_largest_tie_block_own']}; ratio's largest tie block {head['ratio_largest_tie_block_own']}")
    emit(f"  denominator at or above its median, matched pairs, own universe: "
         f"{head['denominator_rule_restores_own_matched']}; recovered in "
         f"{head['n_antibodies_denominator_rule_restores_own_matched']} antibodies, at most "
         f"{head['denominator_rule_own_matched_max_among_the_rest']} in the others")
    emit(f"  pseudocount: any overlap, own {head['pseudocount_own_n_any']}, shared "
         f"{head['pseudocount_shared_n_any']}; top 25 without control reads "
         f"{head['pseudocount_head_without_control_reads_matched']}; all 25 in "
         f"{head['n_antibodies_pseudocount_head_entirely_without_control_reads']} antibodies")
    emit(f"  denominator of the ratio's top 25 as a share of the universe median, matched pairs: own "
         f"{head['own_top25_denominator_share_span_matched']}, shared {head['shared_top25_denominator_share_span_matched']}")
    emit()

    payload = {
        "top_k": TOP, "depths": list(DEPTHS),
        "n_antibodies": len(rows),
        "committed_reproduced": {
            "n_antibodies_in_committed": len(committed),
            "max_abs_difference": round(float(max(differences)), 6) if differences else None,
        },
        "headline": head,
        "summary": {pair: summarise(rows, pair) for pair in ("first_file", "matched")},
        "antibodies": rows,
        "files_read_off_network": len(NETWORK_READS),
    }
    (RESULTS / "top_of_list_recheck.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    (RESULTS / "top_of_list_recheck.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwrote {RESULTS / 'top_of_list_recheck.json'}  "
          f"({len(NETWORK_READS)} files read off the network)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
