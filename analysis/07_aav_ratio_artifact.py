"""The AAV2 A20 escape endpoint, taken apart into its two measurements.

The A20 endpoint is the field's reference for capsid escape -- it supplies the
AAV task of the FLIP benchmark and one of the assays in ProteinGym.  Its escape
measure is antibody-arm frequency divided by packaging frequency, the same
construction analysed across the other datasets here, and the dataset happens to
distribute two independent A20 selections, which makes the cost of the division
directly measurable rather than inferred.

Three things are computed:

  * the fraction of the numerator's variance the denominator explains, and how
    much of it the division removes;
  * what the division does to the disagreement between the two replicate
    selections -- because the denominator is common to both, that disagreement
    is algebraically identical before and after, so the division cannot reduce
    it;
  * how much of a top-25 candidate list is decided by the treatment of the
    denominator rather than by the measurement.

Outputs: results/escape_ratio_artifact.json, results/escape_ratio_artifact.txt
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aav  # noqa: E402
from common import emit, write_json, write_transcript  # noqa: E402

TOP_K = 25


def components() -> pd.DataFrame:
    """Per-substitution numerator, denominator and ratio, at the pipeline's level."""
    antibody = aav.antibody_frequency()
    packaging = aav.packaging_rep2_frequency()
    frame = pd.DataFrame({
        "A": antibody.mean(axis=1),
        "A_rep1": antibody.iloc[:, 0],
        "A_rep2": antibody.iloc[:, 1],
        "P": packaging.reindex(antibody.index),
    }).reset_index()
    frame = frame[(frame["lib_type"] == "sub")
                  & (frame["aa"].isin(list("ACDEFGHIKLMNPQRSTVWY")))]
    frame["abs_pos"] = frame["abs_pos"].astype(float)
    frame = frame[frame["abs_pos"] == frame["abs_pos"].round()]
    frame["vp1_pos"] = frame["abs_pos"].astype(int)
    frame = frame[["vp1_pos", "aa", "A", "A_rep1", "A_rep2", "P"]].dropna()
    frame = frame[(frame["A_rep1"] > 0) & (frame["A_rep2"] > 0) & (frame["P"] > 0)]
    # the published normalisation: ratio over the median ratio among wild-type
    # barcodes.  It is a positive constant, so it cannot change any ranking.
    frame["E"] = (frame["A"] / frame["P"])
    frame["E"] /= frame["E"].median()
    return frame.reset_index(drop=True)


def top_positions(frame: pd.DataFrame, by: str, k: int = TOP_K) -> list:
    median = frame.groupby("vp1_pos")[by].median()
    return list(median.sort_values(ascending=False).head(k).index)


def within_site_rho(frame: pd.DataFrame, x: str, y: str) -> tuple:
    values = [stats.spearmanr(g[x], g[y]).statistic
              for _, g in frame.groupby("vp1_pos")
              if len(g) >= 5 and g[x].nunique() > 1 and g[y].nunique() > 1]
    values = [v for v in values if np.isfinite(v)]
    return (float(np.mean(values)), len(values)) if values else (float("nan"), 0)


def main() -> int:
    out = []

    emit(out, "=" * 78)
    emit(out, "The AAV2 A20 escape endpoint")
    emit(out, "=" * 78)
    emit(out)

    frame = components()
    emit(out, f"substitutions with both measurements : {len(frame)}")
    emit(out, f"positions                             : {frame['vp1_pos'].nunique()}")
    emit(out)

    log_a = np.log(frame["A"])
    log_p = np.log(frame["P"])
    slope, _, r, _, stderr = stats.linregress(log_p, log_a)
    slope_e = stats.linregress(log_p, np.log(frame["E"])).slope

    emit(out, "the ratio, taken apart")
    emit(out, f"  log(antibody) on log(packaging) : slope {slope:.4f} +/- {stderr:.4f}, "
              f"R2 = {r ** 2:.3f}")
    emit(out, f"  log(escape)   on log(packaging) : slope {slope_e:+.4f}")
    emit(out, "  -> the definition forces slope 1, so escape is flat in packaging "
              "by construction")
    emit(out)

    # ---- what the division does to signal and to disagreement -----------
    la1, la2 = np.log(frame["A_rep1"]), np.log(frame["A_rep2"])
    le1, le2 = la1 - log_p, la2 - log_p
    var_a, var_e = float(la1.var()), float(le1.var())
    disagree_a = float((la1 - la2).var())
    disagree_e = float((le1 - le2).var())

    emit(out, "what the division does to signal and to disagreement")
    emit(out, f"  var log(antibody) {var_a:>8.3f}      var log(escape) {var_e:>8.3f}"
              f"   -> variance removed: {100 * (1 - var_e / var_a):.0f}%")
    emit(out, "  var of the difference between the two replicate selections:")
    emit(out, f"    antibody {disagree_a:>8.4f}      escape {disagree_e:>8.4f}"
              f"   -> identical: {np.isclose(disagree_a, disagree_e, rtol=1e-9)}")
    emit(out, "  (exact: the denominator cancels in the difference, so the division")
    emit(out, "   cannot reduce disagreement, whatever that disagreement represents)")
    emit(out, f"  Spearman between the replicates: antibody "
              f"{stats.spearmanr(la1, la2).statistic:+.3f} -> escape "
              f"{stats.spearmanr(le1, le2).statistic:+.3f}")
    emit(out, f"  disagreement share of variance: antibody "
              f"{100 * (disagree_a / 2) / var_a:.1f}%  ->  escape "
              f"{100 * (disagree_e / 2) / var_e:.1f}%")
    emit(out)

    # ---- candidate selection --------------------------------------------
    frame["E_free"] = np.log(frame["A"]) - slope * np.log(frame["P"])
    frame["E_def"] = np.log(frame["E"])
    solid = frame[frame["P"] >= frame["P"].median()]

    naive = top_positions(frame, "E_def")
    free = top_positions(frame, "E_free")
    solid_top = top_positions(solid, "E_def")
    raw_only = top_positions(frame, "A")

    def overlap(a, b):
        return len(set(a) & set(b))

    emit(out, f"top-{TOP_K} candidate positions, four selection rules")
    emit(out, f"  exponent estimated from the data          : "
              f"{overlap(naive, free)}/{TOP_K} shared with the definition")
    emit(out, f"  denominator above its median              : "
              f"{overlap(naive, solid_top)}/{TOP_K} shared")
    emit(out, f"  numerator alone, no division              : "
              f"{overlap(naive, raw_only)}/{TOP_K} shared")
    emit(out)

    exposure = aav.load_positions()
    fitness = exposure.set_index("vp1_pos")["fit_med"]

    def packaging_of(positions):
        values = fitness.reindex(positions).dropna()
        return (float(values.median()), len(values)) if len(values) else (float("nan"), 0)

    packaging = {}
    emit(out, "packaging fitness of the selected positions")
    for label, key, positions in (("definition", "definition", naive),
                                  ("estimated exponent", "estimated_exponent", free),
                                  ("packaging-filtered", "packaging_filtered", solid_top),
                                  ("antibody alone", "antibody_alone", raw_only)):
        value, n = packaging_of(positions)
        packaging[key] = round(value, 3)
        emit(out, f"  {label:<22} {value:.3f}   (n={n} of {TOP_K} sites mapped)")
    # The same quantity over positions nobody selected.  Without it the four
    # medians above cannot be read: a head is enriched or depleted in packaging
    # only relative to the positions it was drawn from.
    exposed = exposure[exposure["rSASA"] >= 0.25]
    packaging["all_positions"] = round(float(fitness.median()), 3)
    packaging["exposed_positions"] = round(float(exposed["fit_med"].median()), 3)
    for key in ("definition", "estimated_exponent", "packaging_filtered", "antibody_alone"):
        packaging[f"{key}_over_exposed"] = round(packaging[key] / packaging["exposed_positions"], 2)
    emit(out, "  for reference, every mapped position:")
    emit(out, f"  {'all positions':<22} {packaging['all_positions']:.3f}   "
              f"(n={int(fitness.notna().sum())})")
    emit(out, f"  {'exposed positions':<22} {packaging['exposed_positions']:.3f}   (n={len(exposed)})")
    emit(out)

    rho, sites = within_site_rho(frame, "E_def", "A")
    emit(out, "within-site substitution ranking: the ratio's order vs the numerator's")
    emit(out, f"  mean Spearman(E, antibody frequency) = {rho:+.3f}  over {sites} positions")
    emit(out)

    exposed_positions = exposure.merge(
        frame.groupby("vp1_pos")[["E_def", "A", "P"]].median().reset_index(),
        on="vp1_pos", how="inner")
    exposed_positions = exposed_positions[exposed_positions["rSASA"] >= 0.25]
    emit(out, f"against measured packaging fitness (exposed positions, n={len(exposed_positions)})")
    for label, column in (("the escape ratio", "E_def"), ("antibody frequency", "A")):
        rho_f, p_f = stats.spearmanr(exposed_positions[column], exposed_positions["fit_med"])
        emit(out, f"  {label:<22} rho {rho_f:+.3f}  (p={p_f:.1e})")
    emit(out)

    write_json("escape_ratio_artifact", {
        "n_substitutions": int(len(frame)),
        "n_positions": int(frame["vp1_pos"].nunique()),
        "exponent_A_on_P": round(float(slope), 4),
        "exponent_stderr": round(float(stderr), 4),
        "shared_variance": round(float(r ** 2), 4),
        "exponent_E_on_P": round(float(slope_e), 4),
        "var_log_antibody": round(var_a, 4),
        "var_log_escape": round(var_e, 4),
        "variance_removed_pct": round(100 * (1 - var_e / var_a), 1),
        "disagreement_antibody": round(disagree_a, 5),
        "disagreement_escape": round(disagree_e, 5),
        "replicate_spearman_antibody": round(float(
            stats.spearmanr(la1, la2).statistic), 3),
        "replicate_spearman_escape": round(float(
            stats.spearmanr(le1, le2).statistic), 3),
        "disagreement_share_pct_antibody": round(100 * (disagree_a / 2) / var_a, 1),
        "disagreement_share_pct_escape": round(100 * (disagree_e / 2) / var_e, 1),
        "overlap": {
            "definition_vs_estimated_exponent": overlap(naive, free),
            "definition_vs_packaging_filtered": overlap(naive, solid_top),
            "definition_vs_antibody_alone": overlap(naive, raw_only),
            "top_k": TOP_K,
        },
        "within_site_rho_ratio_vs_numerator": round(rho, 3),
        "within_site_positions": sites,
        "packaging_fitness": packaging,
    })
    write_transcript("escape_ratio_artifact", out)
    print("\nwrote results/escape_ratio_artifact.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
