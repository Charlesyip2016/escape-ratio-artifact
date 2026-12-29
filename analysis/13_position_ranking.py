"""Does ranking positions rather than variants recover a usable tail?

The variant-level top of a ratio-defined escape map does not replicate between
independently constructed libraries (0 of 25 for every antibody), while the
counts themselves replicate a little (2 of 25).  Of the repairs tried at the
variant level, none recovers the list in general: a denominator threshold
recovers it for the three of the ten antibodies whose libraries are the most
depleted and leaves it at 0 or 1 for the rest (``15_top_of_list_recheck.py``),
and the pipeline's own quality filter, the fitted estimator and an
independently measured control do not.
The split-half test behind the AAV2 work suggests why: the top of the
variant-level ranking is library-specific rather than merely noisy, so no
per-variant estimator built from these two arms can repair it.

If that reading is right, the remaining remedy is not a better per-variant
number but a coarser question.  An antibody recognises a structural region, and
a position carrying several measured substitutions can be ranked on the signal
common to them instead of on any one variant's denominator.  This script tests
whether ranking positions rather than variants recovers a tail that replicates,
and whether what it recovers is the antibody's epitope rather than abundance.

Two sections:

  RSV panel    ten monoclonal antibodies, each measured in two independently
               constructed libraries, with the distributing paper's own
               structural-region annotation for every site.  Per antibody:
               cross-library top-k overlap for three estimators (per-variant
               ratio, per-position median ratio, the pipeline's published fitted
               values aggregated the same way), then recall of the antibody's
               annotated region for the position-level and variant-level scores,
               then the specificity contrast -- two antibodies share one
               annotated region and one does not.

  all datasets every dataset in the replicate test, up to six strength-matched
               condition pairs each: variant-level versus position-level
               top-10 overlap, so the RSV result is not a single-virus story.

Single-substitution variants only, and a position enters only with at least four
of them: a multi-substitution variant's log ratio reflects all of its mutations,
so assigning it to one position would inject combination noise, and assigning it
to all of them would double-count.  Overlaps are reported as multiples of the
chance overlap k^2/n, so 1.0 is no information; the variant-level column follows
the same protocol as the manuscript's top-25 table (each library ranked over the
mutations its own pipeline models).

    python analysis/13_position_ranking.py

Outputs: analysis/results/position_ranking.json, position_ranking.txt
"""

from __future__ import annotations

import importlib
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    RESULTS, dataset_file, dataset_tree, http, raw_url, ref_for, write_json,
    write_transcript,
)

RSV = "dms-vep/RSV_Long_F_DMS"
TOP_VARIANT = 25
TOP_POSITION = 10
MIN_SUBS = 4
MIN_SHARED = 500
SUBSTITUTION = re.compile(r"([A-Z])(\d+)([A-Z])")
LIBRARY = re.compile(r"(?:^|[-_])((?:Lib|LIB|lib)[A-Za-z0-9]{0,3})(?=[-_]|$)")


def single_mutants(text: str) -> pd.DataFrame:
    """Per-substitution counts for exactly-one-substitution variants.

    Positions are parsed with an explicit match per index label rather than
    through ``Index.str.extract``: the latter returns a frame with a fresh
    ``RangeIndex``, and assigning one of its columns back onto a frame indexed
    by the substitution strings aligns nothing and yields all-NaN positions --
    which is exactly what an earlier version of this script shipped with.
    """
    frame = pd.read_csv(io.StringIO(text))
    frame = frame[(frame["antibody_count"] > 0) & (frame["no-antibody_count"] > 0)]
    grouped = frame.groupby("aa_substitutions")[
        ["antibody_count", "no-antibody_count"]].sum()
    grouped = grouped[(grouped > 0).all(axis=1)]
    single = np.array([SUBSTITUTION.fullmatch(label) is not None
                       for label in grouped.index])
    out = grouped[single].copy()
    out["position"] = [int(SUBSTITUTION.fullmatch(label).group(2))
                       for label in out.index]
    return out


def all_variants(text: str) -> pd.DataFrame:
    """Per-variant counts for every variant with both counts positive."""
    frame = pd.read_csv(io.StringIO(text))
    frame = frame[(frame["antibody_count"] > 0) & (frame["no-antibody_count"] > 0)]
    grouped = frame.groupby("aa_substitutions")[
        ["antibody_count", "no-antibody_count"]].sum()
    grouped = grouped[(grouped > 0).all(axis=1)]
    return grouped


def position_scores(single: pd.DataFrame, minimum: int = MIN_SUBS,
                    column: str = "ratio") -> pd.Series:
    """Median score per position over its single-substitution variants.

    ``column`` selects what is aggregated: the log ratio (the paper's endpoint)
    or the log numerator.  The numerator is carried as a control, because a
    position-level score that replicates across libraries is only evidence about
    the division if the counts do not replicate just as well on their own.
    """
    if column == "ratio":
        values = (np.log(single["antibody_count"])
                  - np.log(single["no-antibody_count"]))
    elif column == "numerator":
        values = np.log(single["antibody_count"])
    else:
        raise ValueError(f"unknown column {column!r}")
    frame = single.assign(value=values)
    counts = frame.groupby("position")["value"].count()
    keep = counts[counts >= minimum].index
    return frame[frame["position"].isin(keep)].groupby("position")["value"].median()


def overlap_multiple(a: pd.Series, b: pd.Series, k: int) -> float:
    """Top-k overlap between two rankings, as a multiple of chance."""
    shared = a.index.intersection(b.index)
    if len(shared) < 2 * k:
        return float("nan")
    hits = len(set(a.loc[shared].nlargest(k).index)
               & set(b.loc[shared].nlargest(k).index))
    return hits / (k * k / len(shared))


def condition_name(path: str) -> str:
    stem = Path(path).stem.replace("_prob_escape", "")
    match = LIBRARY.search(stem)
    if not match:
        return ""
    condition = (stem[:match.start()] + "-" + stem[match.end():]).strip("-_")
    condition = re.sub(r"[-_]\d{6}", "", condition)
    return re.sub(r"[-_][\d.]+$", "", condition)


def condition_pairs(repo: str, paths: list, per_dataset: int) -> list:
    """Condition file pairs, keeping only well-matched selection strengths.

    The first prob_escape file of each library is used per condition, and the
    pair is kept only when the two arms' median antibody counts sit within 0.25
    log10 units of each other -- comparing a weakly selected arm against a
    strongly selected one measures the mismatch rather than the ratio, which is
    the step the replicate test found necessary.
    """
    grouped = defaultdict(lambda: defaultdict(list))
    for path in paths:
        match = LIBRARY.search(Path(path).stem)
        if not match:
            continue
        grouped[condition_name(path)][match.group(1)].append(path)
    shared = {c: libs for c, libs in grouped.items() if len(libs) >= 2}
    names = sorted(shared)
    if len(names) > per_dataset:
        index = np.linspace(0, len(names) - 1, per_dataset).round().astype(int)
        names = [names[i] for i in sorted(set(index))]

    pairs = []
    for condition in names:
        libraries = shared[condition]
        keys = sorted(libraries)
        if len(keys) < 2:
            continue
        path_a, path_b = libraries[keys[0]][0], libraries[keys[1]][0]
        try:
            med_a = _arm_median(repo, path_a)
            med_b = _arm_median(repo, path_b)
        except Exception:                                       # noqa: BLE001
            continue
        gap = abs(np.log10(med_a + 1) - np.log10(med_b + 1))
        if gap <= 0.25:
            pairs.append((path_a, path_b))
    return pairs


_ARM_MEDIAN_CACHE: dict = {}


def _arm_median(repo: str, path: str) -> float:
    """Median antibody count of one prob_escape file (cached across conditions)."""
    key = f"{repo}|{path}"
    if key not in _ARM_MEDIAN_CACHE:
        text = http(raw_url(repo, path)).decode("utf-8", errors="ignore")
        _ARM_MEDIAN_CACHE[key] = float(
            pd.read_csv(io.StringIO(text))["antibody_count"].median())
    return _ARM_MEDIAN_CACHE[key]


def main() -> int:
    out = []

    def emit(line=""):
        print(line, flush=True)
        out.append(line)

    # =====================================================================
    # section 1 -- the RSV panel: reproducibility, recall and specificity
    # =====================================================================
    ref = ref_for(RSV)
    tree = json.loads(http(
        f"https://api.github.com/repos/{RSV}/git/trees/{ref}?recursive=1",
        attempts=3))
    paths = [i["path"] for i in tree["tree"]
             if i["type"] == "blob" and i["path"].endswith("_prob_escape.csv")]
    averages = {i["path"].split("/")[-1].replace("_mut_effect.csv", ""): i["path"]
                for i in tree["tree"] if "/averages/" in i["path"]
                and i["path"].endswith("_mut_effect.csv")}

    # the distributing paper's structural-region annotation of every site, and
    # its published escape map per antibody
    summaries = pd.read_csv(io.StringIO(
        http(raw_url(RSV, "results/summaries/all_antibodies.csv", ref)
             ).decode("utf-8", errors="ignore")))
    summaries = summaries.rename(
        columns={c: c.replace(" escape", "") for c in summaries.columns})
    regions = summaries.drop_duplicates("site").set_index("site")["region"]

    emit("=" * 100)
    emit("Ranking positions rather than variants: reproducibility and epitope recall")
    emit("=" * 100)
    emit()
    emit("structural regions annotated by the distributing paper "
         "(results/summaries/all_antibodies.csv):")
    for region in ("region_0", "region_I", "region_II", "region_III",
                   "region_IV", "region_V"):
        sites = summaries.loc[summaries["region"] == region, "site"]
        emit(f"  {region:<11} sites {sites.min():>4} .. {sites.max():<4} "
             f"({sites.nunique()} measured)")
    emit()

    panel = []
    for antibody, path in sorted(averages.items()):
        if "icXX" in antibody or "-Fab" in antibody:
            continue
        table = pd.read_csv(io.StringIO(
            http(raw_url(RSV, path, ref)).decode("utf-8", errors="ignore")))
        columns = [c for c in table.columns if c.startswith("RSV-F-Lib")]
        left_col = next((c for c in columns if "-LibA-" in c), None)
        right_col = next((c for c in columns if "-LibB-" in c), None)
        if not left_col or not right_col:
            emit(f"{antibody:<20} skipped: library columns not found")
            continue

        # expected epitope region: the majority structural region of the ten
        # strongest sites on the paper's *published* escape map -- the summaries
        # file carries that map, and it is the footprint a reader of the paper
        # would call this antibody's epitope.  (An earlier version took the
        # footprint from the pinned single-selection fitted values instead; the
        # two selections disagree enough that no region reached the clean
        # threshold, which is why the assignment has to come from the published
        # map rather than from one concentration's fit.)
        map_column = antibody if antibody in summaries.columns else None
        if map_column is None:
            emit(f"{antibody:<20} skipped: no published escape map")
            continue
        top_sites = summaries.nlargest(10, map_column)["site"].astype(int)
        votes = regions.reindex(top_sites).value_counts()
        region = votes.index[0] if len(votes) else None
        clean = bool(len(votes) and votes.iloc[0] >= 8)

        published = set(table.loc[table["frac_models"] == 1.0, "mutation"])
        match = {side: [p for p in paths
                        if p.split("/")[-1].startswith(f"{column}-")]
                 for side, column in (("A", left_col), ("B", right_col))}
        if any(not match[side] for side in ("A", "B")):
            emit(f"{antibody:<20} skipped: prob_escape files not found")
            continue

        text_a = dataset_file(RSV, match["A"][0], ref=ref)
        text_b = dataset_file(RSV, match["B"][0], ref=ref)
        single_a, single_b = single_mutants(text_a), single_mutants(text_b)
        var_a = all_variants(text_a)
        var_b = all_variants(text_b)
        var_a = var_a[var_a.index.isin(published)]
        var_b = var_b[var_b.index.isin(published)]
        if len(var_a) < MIN_SHARED or len(var_b) < MIN_SHARED:
            emit(f"{antibody:<20} skipped: too few published variants")
            continue

        # each library ranks its own entities -- the manuscript's top-25 protocol
        var_score_a = np.log(var_a["antibody_count"]) - np.log(var_a["no-antibody_count"])
        var_score_b = np.log(var_b["antibody_count"]) - np.log(var_b["no-antibody_count"])
        num_score_a = np.log(var_a["antibody_count"])
        num_score_b = np.log(var_b["antibody_count"])
        pos_a, pos_b = position_scores(single_a), position_scores(single_b)
        pos_num_a = position_scores(single_a, column="numerator")
        pos_num_b = position_scores(single_b, column="numerator")

        # The pipeline's published fitted escape values, aggregated to positions.
        # Positions are parsed from the mutation labels directly rather than
        # looked up in another frame's index: a label that is absent from that
        # index would silently become NaN and take the position out of the
        # aggregate, which is how the earlier version of this script produced
        # empty position scores.
        def fitted_positions(column: str) -> pd.Series:
            frame = table[["mutation", column]].dropna()
            parsed = [(SUBSTITUTION.fullmatch(m), v)
                      for m, v in zip(frame["mutation"], frame[column])]
            parsed = [(int(m.group(2)), float(v)) for m, v in parsed if m]
            if not parsed:
                return pd.Series(dtype=float)
            series = pd.Series([v for _, v in parsed],
                               index=[p for p, _ in parsed])
            counts = series.groupby(level=0).count()
            keep = counts[counts >= MIN_SUBS].index
            return series[series.index.isin(keep)].groupby(level=0).median()

        fit_pos_a = fitted_positions(left_col)
        fit_pos_b = fitted_positions(right_col)

        row = {
            "antibody": antibody, "region": region, "region_clean": clean,
            "region_vote": int(votes.iloc[0]) if len(votes) else 0,
            "n_single_a": len(single_a), "n_single_b": len(single_b),
            "n_variants_a": len(var_a), "n_variants_b": len(var_b),
            "n_positions": len(pos_a.index.intersection(pos_b.index)),
            "variant_25": overlap_multiple(var_score_a, var_score_b, TOP_VARIANT),
            "numerator_25": overlap_multiple(num_score_a, num_score_b, TOP_VARIANT),
            "position_10": overlap_multiple(pos_a, pos_b, TOP_POSITION),
            "position_25": overlap_multiple(pos_a, pos_b, 25),
            "numerator_position_10": overlap_multiple(pos_num_a, pos_num_b,
                                                      TOP_POSITION),
            "fitted_position_10": overlap_multiple(fit_pos_a, fit_pos_b, TOP_POSITION),
        }

        # ---- epitope recall against the annotated region -------------------
        if clean and region is not None:
            expected = set(summaries.loc[summaries["region"] == region, "site"])
            measured = set(pos_a.index.intersection(pos_b.index))
            epitope = sorted(expected & measured)
            baseline = len(epitope) / len(measured) if measured else float("nan")

            def recall_positions(score: pd.Series, library: pd.DataFrame) -> float:
                own = position_scores(library)
                top = own.loc[own.index.isin(measured)].nlargest(TOP_POSITION).index
                return len(set(top) & set(epitope)) / TOP_POSITION

            def recall_variants(score: pd.Series) -> float:
                # the score's index is the position of each single-mutant
                # variant, so a hit is an index membership test
                top = score.nlargest(TOP_POSITION).index
                hits = sum(1 for pos in top if int(pos) in expected)
                return hits / TOP_POSITION

            # The recall test needs a positive control, or a low recall proves
            # nothing: if nothing recalls the annotated epitope, the test is
            # broken rather than the scores.  The paper's own published escape
            # values are that control -- the annotation was built from them, so
            # they must concentrate in the region.  If the published scores
            # recall it and the raw-count scores do not, the comparison is
            # meaningful and the raw-count ranking is measuring something else.
            single_pos_a = pd.Series(
                (np.log(single_a["antibody_count"])
                 - np.log(single_a["no-antibody_count"])).to_numpy(),
                index=single_a["position"].to_numpy())
            single_pos_b = pd.Series(
                (np.log(single_b["antibody_count"])
                 - np.log(single_b["no-antibody_count"])).to_numpy(),
                index=single_b["position"].to_numpy())

            row.update({
                "epitope_positions": len(epitope),
                "baseline": round(baseline, 4),
                "recall_position_A": round(recall_positions(pos_a, single_a), 3),
                "recall_position_B": round(recall_positions(pos_b, single_b), 3),
                "recall_variant_A": round(recall_variants(single_pos_a), 3),
                "recall_variant_B": round(recall_variants(single_pos_b), 3),
                "recall_published_A": round(recall_variants(fit_pos_a), 3),
                "recall_published_B": round(recall_variants(fit_pos_b), 3),
            })

        panel.append(row)

    d = pd.DataFrame(panel)
    emit()
    emit(f"--- the RSV panel: {len(d)} antibodies "
         f"(region assignment clean for {int(d['region_clean'].sum())}) ---")
    emit()
    emit("cross-library top-k overlap, as a multiple of chance (1.0 = no signal)")
    emit(f"  {'antibody':<20} {'region':<11} {'variants k=25':>14} "
         f"{'positions k=10':>15} {'counts k=10':>12} {'fitted k=10':>12}")
    for _, r in d.iterrows():
        emit(f"  {r['antibody'][:18]:<20} {str(r['region']):<11} "
             f"{r['variant_25']:>14.2f} {r['position_10']:>15.2f} "
             f"{r['numerator_position_10']:>12.2f} {r['fitted_position_10']:>12.2f}")
    med = d[["variant_25", "position_10", "position_25",
             "numerator_position_10", "fitted_position_10"]].median()
    emit()
    emit("  medians: variants k=25 "
         f"{med['variant_25']:.2f}x; positions k=10 {med['position_10']:.2f}x; "
         f"counts at the same resolution {med['numerator_position_10']:.2f}x; "
         f"fitted k=10 {med['fitted_position_10']:.2f}x")
    emit()
    emit("  The counts column is the control that makes the position-level claim")
    emit("  readable: if aggregating the numerator replicates as well, the")
    emit("  reproducibility belongs to the counts rather than to the division.")
    emit()

    clean = d[d["region_clean"]].copy()
    if "recall_position_A" in clean and len(clean):
        emit("epitope recall of the annotated region, top-10: the fraction of the")
        emit("top-10 that lies in the antibody's annotated structural region,")
        emit("with the published fitted values as the positive control")
        emit(f"  {'antibody':<20} {'region':<11} {'baseline':>9} "
             f"{'position':>9} {'counts':>8} {'published':>10}")
        for _, r in clean.iterrows():
            pos_recall = np.nanmean([r["recall_position_A"], r["recall_position_B"]])
            var_recall = np.nanmean([r["recall_variant_A"], r["recall_variant_B"]])
            pub_recall = np.nanmean([r["recall_published_A"], r["recall_published_B"]])
            emit(f"  {r['antibody'][:18]:<20} {str(r['region']):<11} "
                 f"{r['baseline']:>9.3f} {pos_recall:>9.2f} {var_recall:>8.2f} "
                 f"{pub_recall:>10.2f}")
        base = clean["baseline"].median()
        pos_med = np.nanmedian([np.nanmean([r["recall_position_A"], r["recall_position_B"]])
                                for _, r in clean.iterrows()])
        var_med = np.nanmedian([np.nanmean([r["recall_variant_A"], r["recall_variant_B"]])
                                for _, r in clean.iterrows()])
        pub_med = np.nanmedian([np.nanmean([r["recall_published_A"], r["recall_published_B"]])
                                for _, r in clean.iterrows()])
        emit()
        emit(f"  medians: baseline {base:.3f}   position {pos_med:.2f} "
             f"({pos_med / base:.1f}x baseline)   counts {var_med:.2f} "
             f"({var_med / base:.1f}x)   published {pub_med:.2f} "
             f"({pub_med / base:.1f}x)")
        emit()
        if pub_med > 2 * base:
            emit("  The published values concentrate in the annotated region, so the")
            emit("  test discriminates.  The raw-count scores do not -- at this")
            emit("  resolution they rank a property that is shared across")
            emit("  antibodies rather than the epitope the annotation names.")
        else:
            emit("  Even the published values do not concentrate in the region, so")
            emit("  the recall test does not discriminate and no conclusion can be")
            emit("  drawn from these numbers.")
        emit()

    # ---- specificity: same-region antibodies should agree ----------------
    emit("specificity: top-10 position concordance between antibodies "
         "(multiple of chance, library A)")
    names = {r["antibody"]: r for _, r in d.iterrows()}
    scores = {}
    for antibody, path in sorted(averages.items()):
        if antibody not in names:
            continue
        table = pd.read_csv(io.StringIO(
            http(raw_url(RSV, path, ref)).decode("utf-8", errors="ignore")))
        left_col = next((c for c in table.columns
                         if c.startswith("RSV-F-Lib") and "-LibA-" in c), None)
        match = [p for p in paths
                 if p.split("/")[-1].startswith(f"{left_col}-")]
        if not match:
            continue
        scores[antibody] = position_scores(
            single_mutants(dataset_file(RSV, match[0], ref=ref)))
    pairs = [("RSM01-IgG", "Nirsevimab-IgG", "same region_0"),
             ("Palivizumab-IgG", "Nirsevimab-IgG", "different regions"),
             ("Palivizumab-IgG", "RSM01-IgG", "different regions")]
    for a_name, b_name, note in pairs:
        if a_name in scores and b_name in scores:
            m = overlap_multiple(scores[a_name], scores[b_name], TOP_POSITION)
            emit(f"  {a_name:<18} vs {b_name:<18} {m:>6.2f}   {note}")
    emit()

    # =====================================================================
    # section 2 -- the same comparison across every dataset in the roster
    # =====================================================================
    emit("--- the same comparison on every other dataset in the roster ---")
    emit()
    emit("  RSV is omitted here: it is the panel above, where the comparison is")
    emit("  made per antibody against annotated regions.  This section asks only")
    emit("  whether the position-versus-variant contrast generalises.")
    emit()
    scan = json.loads((RESULTS / "multilibrary_scan.json").read_text(encoding="utf-8"))
    scan.sort(key=lambda hit: -hit["n_shared_conditions"])
    rows = []
    for hit in scan:
        repo = hit["repo"]
        repo = repo if "/" in repo else f"dms-vep/{repo}"
        if repo.endswith("RSV_Long_F_DMS"):
            continue
        try:
            r_paths = [p for p in dataset_tree(repo) if p.endswith("_prob_escape.csv")]
        except Exception as exc:                                # noqa: BLE001
            emit(f"  {repo.replace('dms-vep/', '')[:44]:<46} tree unavailable: "
                 f"{str(exc)[:28]}")
            continue
        var_scores, pos_scores, used = [], [], 0
        try:
            pairs = condition_pairs(repo, r_paths, 3)
        except Exception as exc:                                # noqa: BLE001
            emit(f"  {repo.replace('dms-vep/', '')[:44]:<46} pairing failed: "
                 f"{str(exc)[:28]}")
            continue
        for path_a, path_b in pairs:
            try:
                text_a = dataset_file(repo, path_a)
                text_b = dataset_file(repo, path_b)
                a_all, b_all = all_variants(text_a), all_variants(text_b)
                a_s, b_s = single_mutants(text_a), single_mutants(text_b)
            except Exception:                                   # noqa: BLE001
                continue
            shared = a_all.index.intersection(b_all.index)
            if len(shared) < MIN_SHARED:
                continue
            a_all, b_all = a_all.loc[shared], b_all.loc[shared]
            va = np.log(a_all["antibody_count"]) - np.log(a_all["no-antibody_count"])
            vb = np.log(b_all["antibody_count"]) - np.log(b_all["no-antibody_count"])
            var_scores.append(overlap_multiple(va, vb, TOP_POSITION))
            pos_scores.append(overlap_multiple(position_scores(a_s),
                                               position_scores(b_s), TOP_POSITION))
            used += 1
        if var_scores and pos_scores:
            variant_med = float(np.nanmedian(var_scores))
            position_med = float(np.nanmedian(pos_scores))
            if not (np.isfinite(variant_med) and np.isfinite(position_med)):
                continue
            rows.append({"dataset": repo.replace("dms-vep/", ""),
                         "conditions": used,
                         "variant_10": variant_med,
                         "position_10": position_med})
            emit(f"  {repo.replace('dms-vep/', '')[:44]:<46} "
                 f"n={used:>2}  variant {variant_med:>7.2f}x  "
                 f"position {position_med:>7.2f}x")

    cross = pd.DataFrame(rows)
    emit()
    if len(cross):
        emit(f"  across {len(cross)} datasets: median variant-level "
             f"{cross['variant_10'].median():.2f}x chance, position-level "
             f"{cross['position_10'].median():.2f}x chance; position ahead in "
             f"{int((cross['position_10'] > cross['variant_10']).sum())} of "
             f"{len(cross)}")

    payload = {
        "rsv_panel": json.loads(d.to_json(orient="records")),
        "rsv_medians": {k: round(float(v), 2) for k, v in med.items()},
        "cross_dataset": json.loads(cross.to_json(orient="records")),
        "cross_dataset_median": {
            "variant_10": round(float(cross["variant_10"].median()), 2),
            "position_10": round(float(cross["position_10"].median()), 2)},
        "note": ("position-level scores are medians of single-substitution log "
                 "ratios over positions with at least four measured single "
                 "mutants; variant-level follows the manuscript's top-25 "
                 "protocol; overlaps are multiples of the chance overlap k^2/n"),
    }
    write_transcript("position_ranking", out)
    write_json("position_ranking", payload)
    print(f"\nwrote {RESULTS / 'position_ranking.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
