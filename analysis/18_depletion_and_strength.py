"""Two robustness checks on the replicate test: the pairing, and selection strength.

The trend the manuscript reports -- the ratio loses more of its numerator's
cross-library agreement where numerator and denominator are more coupled -- is
computed on file pairs matched by median count, not by depletion, and R^2 is
itself a function of how strongly a library was selected.  That leaves two ways
in which the trend could be something other than what it is read as:

* a mismatch between the two paired files.  The ratio's zero structure depends
  on depletion, so a pair whose two files differ in depletion would show a
  depressed ratio agreement for a reason that has nothing to do with coupling;
* selection strength itself.  R^2 falls as depletion rises, so R^2 could be
  standing in for how strongly the library was selected rather than for the
  coupling of the two arms -- in which case "report the coupling" would be a
  laborious way of saying "report the selection strength".

Both are checked on the primary roster, from artifacts alone: the roster and
the statistics of ``08_grouped_statistics.py`` (``replicate_multi.json``,
``grouped_statistics.json``) and the per-condition depletion values that
``14_zero_count_sensitivity.py`` computes from the same files
(``zero_count_sensitivity.json``).  No concentration file is re-read.

Depletion is the share of a file's barcodes with no antibody reads.  The gap of
a condition is the difference between its two files; the level is their mean.
The statistics are 08's own functions, and the script first has to reproduce
08's numbers on the full roster before it reports anything about a subset.

The script refuses the network whatever the environment says.

    python analysis/18_depletion_and_strength.py

Outputs: analysis/results/depletion_and_strength.json, depletion_and_strength.txt
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS  # noqa: E402

# the definitions of 08, imported rather than copied, so that the trend here
# and the trend in the manuscript cannot differ by construction
grouped = importlib.import_module("08_grouped_statistics")
spearman, fixed_effects = grouped.spearman, grouped.fixed_effects

N_PERMUTATION = 20000
GAP_THRESHOLDS = {"gap_le_0.15": 0.15, "gap_le_0.10": 0.10}
#: how far a recomputed statistic may sit from the committed one; the roster
#: stores three decimals, so agreement to the third decimal is all that is meant
AGREEMENT = 0.0015


def fixed_effects_with(x, y, labels, covariates):
    """08's fixed-effects design with covariates after R^2: a slope per column."""
    base, _ = grouped.dataset_matrix(labels)
    design = np.column_stack([base, x] + [np.asarray(c, float) for c in covariates])
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ beta
    dof = len(y) - np.linalg.matrix_rank(design)
    variance = float(residual @ residual / dof)
    covariance = variance * np.linalg.pinv(design.T @ design)
    slopes = []
    for k in range(base.shape[1], len(beta)):
        se = float(np.sqrt(covariance[k, k]))
        t = float(beta[k] / se)
        slopes.append({"slope": round(float(beta[k]), 4), "se": round(se, 4),
                       "p": float(2 * stats.t.sf(abs(t), dof)), "dof": int(dof)})
    return slopes


def permutation_p(x, y, seed):
    """Two-sided permutation p of |Spearman|, as 08 computes it, with the count."""
    observed = abs(spearman(x, y)[0])
    y = np.asarray(y, float)
    ranks_x = rankdata(x)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(N_PERMUTATION):
        if abs(float(np.corrcoef(ranks_x, rankdata(rng.permutation(y)))[0, 1])) >= observed:
            count += 1
    return (count + 1) / (N_PERMUTATION + 1), count


def residualise(values, by):
    """What is left of ``values`` after a straight line in ``by`` is removed."""
    return values - np.polyval(np.polyfit(by, values, 1), by)


def rank_regression(y, predictors):
    """Slope of rank(y) on the ranks of each predictor, in units of its own rank."""
    ry = rankdata(y)
    design = np.column_stack([np.ones(len(ry))] + [rankdata(p) for p in predictors])
    beta, _, _, _ = np.linalg.lstsq(design, ry, rcond=None)
    return [round(float(beta[k + 1]) * np.std(rankdata(p), ddof=1) / np.std(ry, ddof=1), 3)
            for k, p in enumerate(predictors)]


def main() -> int:
    out = []

    def emit(line=""):
        print(line, flush=True)
        out.append(line)

    emit("=" * 96)
    emit("Does the pairing, or the selection strength, carry the replicate-test trend?")
    emit("=" * 96)
    emit()

    rows = json.loads((RESULTS / "replicate_multi.json").read_text(encoding="utf-8"))
    committed = json.loads((RESULTS / "grouped_statistics.json").read_text(encoding="utf-8"))
    stored = json.loads((RESULTS / "zero_count_sensitivity.json").read_text(encoding="utf-8"))
    depletion = {(c["dataset"], c["condition"]): c
                 for c in stored["replicate"]["conditions"]}

    joined, missing = [], []
    for row in rows:
        entry = depletion.get((row["dataset"], row["condition"]))
        if entry is None:
            missing.append({"dataset": row["dataset"], "condition": row["condition"]})
            continue
        joined.append((row, entry))
    if missing:
        emit(f"{len(missing)} condition(s) of the primary roster have no stored depletion "
             f"and are left out of everything below")
        for item in missing:
            emit(f"    {item['dataset']} / {item['condition']}")

    r2 = np.array([row["r2"] for row, _ in joined], float)
    numerator = np.array([row["rho_numerator"] for row, _ in joined], float)
    ratio = np.array([row["rho_ratio"] for row, _ in joined], float)
    drho = ratio - numerator                 # formed as 08 forms it
    labels = [row["dataset"] for row, _ in joined]
    gap = np.array([entry["depletion_gap"] for _, entry in joined], float)
    level = np.array([(entry["depleted_A"] + entry["depleted_B"]) / 2
                      for _, entry in joined], float)
    names = sorted(set(labels))

    # ---- the trend, as committed ------------------------------------------
    pooled_rho, pooled_p = spearman(r2, drho)

    def median_within(values, name, keep=None):
        return float(np.median([v for v, l, k in zip(values, labels, keep if keep is not None else [True] * len(labels))
                                if k and l == name]))

    dataset_r2 = np.array([median_within(r2, n) for n in names])
    dataset_drho = np.array([median_within(drho, n) for n in names])
    dataset_rho, _ = spearman(dataset_r2, dataset_drho)
    within = fixed_effects(r2, drho, labels)

    checks = {
        "pooled rho": (round(pooled_rho, 3), committed["pooled"]["delta_rho"]["rho"]),
        "dataset-level rho": (round(dataset_rho, 3), committed["dataset_level"]["delta_rho"]["rho"]),
        "within-dataset slope": (round(within["slope"], 4), committed["fixed_effects"]["delta_rho"]["slope"]),
    }
    reproduces = all(abs(mine - theirs) <= AGREEMENT for mine, theirs in checks.values())
    emit(f"{len(joined)} primary conditions across {len(names)} repositories; "
          f"depletion gap median {np.median(gap):.3f}, at most {gap.max():.3f}; "
          f"{int((gap > 0.15).sum())} above 0.15 and {int((gap > 0.25).sum())} above 0.25")
    emit(f"the trend as committed: pooled rho {pooled_rho:+.3f} (p = {pooled_p:.1e}); "
          f"repository level rho {dataset_rho:+.3f}; within-repository slope "
          f"{within['slope']:+.3f} (SE {within['se']:.3f}, p = {within['p']:.1e})")
    emit(f"reproduces 08: {reproduces} "
          f"({'; '.join(f'{name} {mine} against {theirs}' for name, (mine, theirs) in checks.items())})")
    if not reproduces:
        emit("STOP: the full roster does not reproduce grouped_statistics.json, so a subset cannot be read against it")
        return 1
    emit()

    def association(x, y):
        rho, p = spearman(x, y)
        return {"rho": round(rho, 3), "p": p}

    def roster(keep):
        """The trend on the conditions selected by ``keep``, at the three levels."""
        keep = np.asarray(keep, bool)
        present = sorted({label for label, k in zip(labels, keep) if k})
        lab = [label for label, k in zip(labels, keep) if k]
        dx = np.array([median_within(r2, n, keep) for n in present])
        dy = np.array([median_within(drho, n, keep) for n in present])
        group_rho, _ = spearman(dx, dy)
        perm_p, count = permutation_p(dx, dy, seed=1)
        fixed = fixed_effects(r2[keep], drho[keep], lab)
        pooled = association(r2[keep], drho[keep])
        return {"n_conditions": int(keep.sum()), "n_repositories": len(present),
                "pooled": pooled,
                "dataset_level": {"rho": round(group_rho, 3),
                                  "permutation_p": perm_p, "permutations_reaching": count},
                "within": {"slope": fixed["slope"], "se": fixed["se"], "p": fixed["p"]}}

    # ---- the pairing --------------------------------------------------------
    emit("1. the mismatch in depletion between the two paired files")
    gap_vs = {"r2": association(gap, r2), "delta_rho": association(gap, drho),
              "numerator_rho": association(gap, numerator)}
    for name, entry in gap_vs.items():
        emit(f"   gap against {name:<14} Spearman {entry['rho']:+.3f}  (p = {entry['p']:.1e})")
    emit()
    restricted = {"all": roster([True] * len(labels))}
    for key, threshold in GAP_THRESHOLDS.items():
        restricted[key] = roster(gap <= threshold)
    for key, entry in restricted.items():
        d, w = entry["dataset_level"], entry["within"]
        emit(f"   {key:<12} n = {entry['n_conditions']:>2} in {entry['n_repositories']:>2} repositories: "
             f"pooled rho {entry['pooled']['rho']:+.3f} (p = {entry['pooled']['p']:.1e}); "
             # the smallest p 20 000 draws can give is 5e-05, which ".4f" prints as zero
             f"repository level rho {d['rho']:+.3f} (permutation p = {d['permutation_p']:.1e}, "
             f"{d['permutations_reaching']} of {N_PERMUTATION} draws); "
             f"within-repository slope {w['slope']:+.3f} (SE {w['se']:.3f}, p = {w['p']:.1e})")
    with_gap = fixed_effects_with(r2, drho, labels, [gap])
    emit(f"   within repository, R^2 and the gap together: slope on R^2 {with_gap[0]['slope']:+.3f} "
         f"(p = {with_gap[0]['p']:.1e}), on the gap {with_gap[1]['slope']:+.3f} (p = {with_gap[1]['p']:.2f})")
    emit()

    # ---- selection strength -------------------------------------------------
    emit("2. is R^2 a stand-in for how strongly the library was selected?")
    level_vs = {"r2": association(level, r2), "delta_rho": association(level, drho),
                "numerator_rho": association(level, numerator), "ratio_rho": association(level, ratio)}
    for name, entry in level_vs.items():
        emit(f"   depletion level against {name:<14} Spearman {entry['rho']:+.3f}  (p = {entry['p']:.1e})")
    strength = {"r2": round(abs(pooled_rho), 3),
                "depletion_level": round(abs(level_vs["delta_rho"]["rho"]), 3)}
    partial = {
        "delta_rho_vs_r2_given_level": association(residualise(r2, level), residualise(drho, level)),
        "delta_rho_vs_level_given_r2": association(residualise(level, r2), residualise(drho, r2)),
    }
    emit(f"   |rho| against delta rho: R^2 {strength['r2']:.3f}, depletion level {strength['depletion_level']:.3f}")
    for name, entry in partial.items():
        emit(f"   {name:<30} Spearman {entry['rho']:+.3f}  (p = {entry['p']:.1e})")
    ranks = {"delta_rho": rank_regression(drho, [r2, level]),
             "numerator_rho": rank_regression(numerator, [r2, level]),
             "ratio_rho": rank_regression(ratio, [r2, level])}
    for name, (b_r2, b_level) in ranks.items():
        emit(f"   rank regression of {name:<14} on rank(R^2) and rank(level): "
             f"slopes {b_r2:+.3f} and {b_level:+.3f}, in units of the response's rank")
    within_with_level = {"delta_rho": fixed_effects_with(r2, drho, labels, [level]),
                         "numerator_rho": fixed_effects_with(r2, numerator, labels, [level]),
                         "ratio_rho": fixed_effects_with(r2, ratio, labels, [level])}
    for name, (b_r2, b_level) in within_with_level.items():
        emit(f"   within repository, {name:<14} on R^2 and the level together: "
             f"{b_r2['slope']:+.3f} (p = {b_r2['p']:.1e}) and {b_level['slope']:+.3f} (p = {b_level['p']:.2f})")
    # how alike the two predictors are once the repository is allowed for
    demeaned = []
    for name in names:
        take = np.array([label == name for label in labels])
        if take.sum() > 1:
            demeaned.append((r2[take] - r2[take].mean(), level[take] - level[take].mean()))
    within_correlation = float(np.corrcoef(np.concatenate([a for a, _ in demeaned]),
                                           np.concatenate([b for _, b in demeaned]))[0, 1])
    emit(f"   within repositories, R^2 against the level: correlation {within_correlation:+.3f}, "
          f"which is why the two cannot be separated there")
    emit()

    # ---- verdict ------------------------------------------------------------
    gap_harmless = (max(abs(entry["rho"]) for entry in gap_vs.values()) < 0.25
                    and all(entry["within"]["slope"] < 0 and entry["within"]["p"] < 0.01
                            for key, entry in restricted.items() if key != "all"))
    r2_carries = (partial["delta_rho_vs_r2_given_level"]["p"] < 0.001
                  and partial["delta_rho_vs_level_given_r2"]["p"] > 0.05)
    emit("  VERDICT")
    if gap_harmless:
        emit("  - the depletion mismatch between the paired files does not carry the trend:")
        emit("    it is unrelated to R^2 and to the outcome, and the trend holds on the")
        emit("    pairs that are closely matched.")
    else:
        emit("  - the depletion mismatch between the paired files is related to the trend")
        emit("    and the closely matched pairs should be read on their own.")
    if r2_carries:
        emit("  - R^2 is not a stand-in for selection strength: it tracks the cost more")
        emit("    closely than the library's depletion does, depletion adds nothing once")
        emit("    R^2 is allowed for, and R^2 still tracks the cost once depletion is.")
    else:
        emit("  - R^2 and the library's depletion cannot be told apart as predictors of")
        emit("    the cost; the recommendation should be worded accordingly.")
    emit("  Within a repository the two predictors are too alike to separate; the")
    emit("  second statement rests on the conditions as a whole.")

    payload = {
        "n_conditions": len(joined), "n_datasets": len(names), "missing_depletion": missing,
        "reproduces_grouped_statistics": reproduces,
        "committed": {"pooled_rho": round(pooled_rho, 3), "dataset_level_rho": round(dataset_rho, 3),
                      "within_slope": within["slope"], "within_se": within["se"]},
        "gap": {"median": round(float(np.median(gap)), 3), "max": round(float(gap.max()), 3),
                "n_above_0.15": int((gap > 0.15).sum()), "n_above_0.25": int((gap > 0.25).sum()),
                **gap_vs},
        "restricted": restricted,
        "within_with_gap": with_gap,
        "level": level_vs,
        "abs_rho_with_delta_rho": strength,
        "partial": partial,
        "rank_regression": ranks,
        "within_with_level": within_with_level,
        "within_repository_r2_level_correlation": round(within_correlation, 3),
        "verdict": {"gap_does_not_carry_the_trend": gap_harmless,
                    "r2_is_not_a_stand_in_for_selection_strength": r2_carries},
        "n_permutation": N_PERMUTATION,
    }
    (RESULTS / "depletion_and_strength.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    (RESULTS / "depletion_and_strength.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwrote {RESULTS / 'depletion_and_strength.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
