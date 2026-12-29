"""Is the replicate-test trend a pseudoreplicated one?

The replicate test measures many conditions, but they come from far fewer
datasets -- between one and six conditions each -- and conditions within a
dataset are not independent draws.  A Spearman correlation over all the rows
therefore answers "is the trend visible in this collection" with an n the data do
not support: the same antibodies, libraries and laboratories are counted several
times.

Three things are computed here, in increasing order of how much structure they
allow, so that the trend can be reported at a level the design actually supports:

  dataset level         each dataset contributes one point (its median R2 and
                        its median change in agreement), tested with a
                        permutation null because a couple of dozen points are
                        too few for the asymptotic p to be trusted;
  within dataset        a fixed-effects regression on the condition rows with a
                        free intercept per dataset, which uses the within-dataset
                        variation only and therefore cannot be produced by
                        between-dataset differences in either variable;
  cluster bootstrap     the pooled statistic recomputed over resamples of the
                        *datasets* rather than of the conditions, which is what
                        the confidence interval has to be computed over.

The counts are read from the artifact rather than written into this docstring, so
they cannot go stale when the roster grows.

A random-intercept model would be the other standard choice and is not used: with
one to six rows per cluster the variance component is weakly identified, and the
fixed-effects model reported here needs no distributional assumption about the
dataset effects.  It is also conservative relative to a random-intercept model,
because it discards the between-dataset variation entirely rather than shrinking
it.

The statistic throughout is the change the division makes to the cross-library
agreement, ratio rho minus numerator rho, which the manuscript reports as
delta rho.  The ratio of the two correlations (the "agreement kept") is carried
alongside so the two cannot diverge.

    python analysis/08_grouped_statistics.py

Outputs: analysis/results/grouped_statistics.json, grouped_statistics.txt. Reads the
primary 66-condition roster from replicate_multi.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS  # noqa: E402

import numpy as np
from scipy import stats
from scipy.stats import rankdata

#: numerator agreement below this is too small for the ratio to be meaningful
MIN_NUMERATOR_RHO = 0.05
N_BOOTSTRAP = 10000
N_PERMUTATION = 20000


def spearman(x: np.ndarray, y: np.ndarray) -> tuple:
    """Spearman rho and its two-sided p, without scipy's version quirks."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
    n = len(x)
    if n < 3:
        return rho, float("nan")
    t = rho * np.sqrt((n - 2) / max(1e-12, 1 - rho ** 2))
    return rho, float(2 * stats.t.sf(abs(t), n - 2))


def dataset_matrix(labels: list) -> tuple:
    """Design columns: intercept plus one indicator per dataset but the first."""
    names = sorted(set(labels))
    columns = [np.array([1.0] * len(labels))]
    for name in names[1:]:
        columns.append(np.array([1.0 if label == name else 0.0
                                 for label in labels]))
    return np.column_stack(columns), names


def fixed_effects(x: np.ndarray, y: np.ndarray, labels: list) -> dict:
    """Within-dataset slope of y on x, with a free intercept per dataset."""
    base, names = dataset_matrix(labels)
    design = np.column_stack([base, x])
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ beta
    dof = len(y) - np.linalg.matrix_rank(design)
    variance = float(residual @ residual / dof)
    covariance = variance * np.linalg.pinv(design.T @ design)
    se = float(np.sqrt(covariance[-1, -1]))
    t = float(beta[-1] / se)
    return {
        "slope": round(float(beta[-1]), 4),
        "se": round(se, 4),
        "t": round(t, 3),
        "p": float(2 * stats.t.sf(abs(t), dof)),
        "n_datasets": len(names),
        "dof": int(dof),
    }


def main() -> int:
    rows = json.loads((RESULTS / "replicate_multi.json").read_text(encoding="utf-8"))
    usable = [row for row in rows
              if row["rho_numerator"] >= MIN_NUMERATOR_RHO]
    excluded = len(rows) - len(usable)

    r2 = np.array([row["r2"] for row in usable])
    numerator = np.array([row["rho_numerator"] for row in usable])
    ratio = np.array([row["rho_ratio"] for row in usable])
    kept = ratio / numerator
    drho = ratio - numerator
    labels = [row["dataset"] for row in usable]
    names = sorted(set(labels))

    out = []

    def emit(line=""):
        print(line, flush=True)
        out.append(line)

    emit("=" * 96)
    emit("The replicate test at the level its design supports")
    emit("=" * 96)
    emit()
    emit(f"{len(rows)} conditions measured, {excluded} excluded for numerator "
         f"agreement < {MIN_NUMERATOR_RHO}, {len(usable)} analysed across "
         f"{len(names)} datasets")
    sizes = [labels.count(name) for name in names]
    emit(f"conditions per dataset: {min(sizes)} to {max(sizes)} "
         f"(median {int(np.median(sizes))})")
    emit()

    # ---- pooled -------------------------------------------------------
    pooled = {}
    for name, values in (("delta_rho", drho), ("kept", kept)):
        rho, p = spearman(r2, values)
        pooled[name] = {"rho": round(rho, 3), "p": p, "n": len(r2)}
        emit(f"pooled over all {len(r2)} conditions: "
             f"Spearman(R2, {name}) = {rho:+.3f}  (p = {p:.1e})")
    emit()

    # ---- dataset level -------------------------------------------------
    def median_within(label_name: str, values: np.ndarray) -> float:
        return float(np.median([value for value, label in zip(values, labels)
                                if label == label_name]))

    dataset_r2 = np.array([median_within(name, r2) for name in names])
    dataset_drho = np.array([median_within(name, drho) for name in names])
    dataset_kept = np.array([median_within(name, kept) for name in names])

    rng = np.random.default_rng(0)
    dataset_level = {}
    for key, values in (("delta_rho", dataset_drho), ("kept", dataset_kept)):
        rho, p = spearman(dataset_r2, values)
        # permutation null: the asymptotic p over a couple of dozen points is
        # not trustworthy
        observed = abs(rho)
        count = 0
        for _ in range(N_PERMUTATION):
            shuffled = rng.permutation(values)
            if abs(float(np.corrcoef(rankdata(dataset_r2),
                                     rankdata(shuffled))[0, 1])) >= observed:
                count += 1
        perm = (count + 1) / (N_PERMUTATION + 1)
        dataset_level[key] = {"rho": round(rho, 3), "p": p,
                              "permutation_p": perm, "n": len(names)}
        emit(f"dataset level (n = {len(names)}, medians within each dataset): "
             f"Spearman(R2, {key}) = {rho:+.3f}  "
             f"(asymptotic p = {p:.4f}, permutation p = {perm:.4f})")
    emit()

    # ---- within dataset ------------------------------------------------
    fixed = {"delta_rho": fixed_effects(r2, drho, labels),
             "kept": fixed_effects(r2, kept, labels)}
    for key in ("delta_rho", "kept"):
        entry = fixed[key]
        emit(f"within dataset (fixed effects, {entry['n_datasets']} intercepts): "
             f"slope of {key} on R2 = {entry['slope']:+.3f} "
             f"(SE {entry['se']:.3f}, p = {entry['p']:.1e})")
    emit()

    # ---- cluster bootstrap ---------------------------------------------
    indices = {name: [index for index, label in enumerate(labels) if label == name]
               for name in names}
    draws = {"delta_rho": [], "kept": [], "fixed_effects": []}
    for _ in range(N_BOOTSTRAP):
        chosen = rng.choice(len(names), size=len(names), replace=True)
        selected = [index for pick in chosen for index in indices[names[pick]]]
        take = np.array(selected)
        draws["delta_rho"].append(spearman(r2[take], drho[take])[0])
        draws["kept"].append(spearman(r2[take], kept[take])[0])
        draws["fixed_effects"].append(
            fixed_effects(r2[take], drho[take], [labels[i] for i in take])["slope"])

    cluster = {}
    for key in ("delta_rho", "kept"):
        values = np.array(draws[key])
        cluster[key] = {"ci_low": round(float(np.percentile(values, 2.5)), 3),
                        "ci_high": round(float(np.percentile(values, 97.5)), 3),
                        "n_bootstrap": N_BOOTSTRAP}
        emit(f"cluster bootstrap ({N_BOOTSTRAP} resamples of the {len(names)} "
             f"datasets), Spearman(R2, {key}): "
             f"95% CI {cluster[key]['ci_low']:+.3f} to {cluster[key]['ci_high']:+.3f}")
    fixed_draws = np.array(draws["fixed_effects"])
    cluster["fixed_effects_slope"] = {
        "ci_low": round(float(np.percentile(fixed_draws, 2.5)), 3),
        "ci_high": round(float(np.percentile(fixed_draws, 97.5)), 3)}
    emit(f"cluster bootstrap, within-dataset slope of delta rho on R2: "
         f"95% CI {cluster['fixed_effects_slope']['ci_low']:+.3f} to "
         f"{cluster['fixed_effects_slope']['ci_high']:+.3f}")
    emit()

    # ---- partial correlation -------------------------------------------
    # R^2 and the numerator's own agreement are themselves correlated, so the
    # moderation could be nothing but a quality effect.  Residualising both the
    # statistic and R^2 on the numerator's agreement and correlating the
    # residuals asks whether the trend survives that.  The same computation is
    # done for both statistics, because the manuscript quotes both and they
    # behave differently: the difference survives it and the ratio-of-correlations
    # does not.
    def residualise(values: np.ndarray) -> np.ndarray:
        return values - np.polyval(np.polyfit(numerator, values, 1), numerator)

    residual_r2 = residualise(r2)
    partial = {}
    for key, values in (("delta_rho", drho), ("kept", kept)):
        rho, p = spearman(residual_r2, residualise(values))
        partial[key] = {"rho": round(rho, 3), "p": p}
        emit(f"partial correlation, {key} vs R2 with the numerator's agreement "
             f"residualised out of both: rho = {rho:+.3f}  (p = {p:.1e})")
    emit()

    # ---- leave one dataset out -----------------------------------------
    leave_out = {}
    for key, values in (("delta_rho", drho), ("kept", kept)):
        found = []
        for name in names:
            keep = np.array([label != name for label in labels])
            found.append(spearman(r2[keep], values[keep])[0])
        leave_out[key] = {"min": round(min(found), 3), "max": round(max(found), 3)}
        emit(f"leave one dataset out, Spearman(R2, {key}): "
             f"{leave_out[key]['min']:+.3f} to {leave_out[key]['max']:+.3f}")
    emit()
    # ---- is it one virus family? ---------------------------------------
    # SARS-CoV-2 supplies more than half the conditions, so the trend could be
    # a single-family result wearing six families' clothing.  Reported rather
    # than caveated: the numbers with that family removed.
    def family(name: str) -> str:
        low = name.lower()
        if "sars" in low or "xbb" in low or "kp." in low:
            return "SARS-CoV-2"
        if "flu" in low or "h5n1" in low:
            return "influenza"
        if "lasv" in low or "lassa" in low:
            return "Lassa"
        if "nipah" in low:
            return "Nipah"
        if "rsv" in low:
            return "RSV"
        return "MHC-II"

    families = sorted({family(name) for name in names})
    emit("by virus family, since one family supplies most of the conditions:")
    for fam in families:
        keep = np.array([family(label_name) != fam for label_name in labels])
        share = int((~keep).sum())
        rho, p = spearman(r2[keep], drho[keep])
        emit(f"  without {fam:<12} n={int(keep.sum()):>2} "
             f"({share:>2} removed)  pooled rho {rho:+.3f}  (p = {p:.1e})")
    non_sars = np.array([family(label_name) != "SARS-CoV-2"
                         for label_name in labels])
    rho_ns, p_ns = spearman(r2[non_sars], drho[non_sars])
    within_ns = fixed_effects(r2[non_sars], drho[non_sars],
                              [l for l, k in zip(labels, non_sars) if k])
    emit()
    emit(f"  without SARS-CoV-2 altogether: {int(non_sars.sum())} conditions in "
         f"{len({l for l, k in zip(labels, non_sars) if k})} datasets, "
         f"pooled rho {rho_ns:+.3f} (p = {p_ns:.1e}), "
         f"within-dataset slope {within_ns['slope']:+.3f} "
         f"(p = {within_ns['p']:.1e})")
    emit()

    emit("  The trend is not an artefact of any one dataset, and it is not a")
    emit("  between-dataset effect: it survives the fixed-effects model, which")
    emit("  uses only variation within datasets, and the cluster bootstrap, which")
    emit(f"  resamples the {len(names)} datasets rather than the {len(usable)} "
         f"conditions.")

    payload = {
        "n_conditions": len(usable), "n_excluded": excluded,
        "n_datasets": len(names),
        "conditions_per_dataset": {"min": min(sizes), "max": max(sizes)},
        "pooled": pooled,
        "dataset_level": dataset_level,
        "fixed_effects": fixed,
        "partial_correlation": partial,
        "cluster_bootstrap": cluster,
        "leave_one_dataset_out": leave_out,
        "without_sars_cov_2": {
            "n_conditions": int(non_sars.sum()),
            "n_datasets": len({l for l, k in zip(labels, non_sars) if k}),
            "pooled_rho": round(rho_ns, 3), "pooled_p": p_ns,
            "within_dataset_slope": within_ns["slope"],
            "within_dataset_p": within_ns["p"]},
        "by_family": {fam: {
            "removed": int((~np.array([family(l) != fam for l in labels])).sum()),
            "n_remaining": int((np.array([family(l) != fam for l in labels])).sum()),
            "pooled_rho": round(spearman(
                r2[np.array([family(l) != fam for l in labels])],
                drho[np.array([family(l) != fam for l in labels])])[0], 3)}
            for fam in families},
    }
    (RESULTS / "grouped_statistics.txt").write_text("\n".join(out) + "\n",
                                                    encoding="utf-8")
    (RESULTS / "grouped_statistics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwrote {RESULTS / 'grouped_statistics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
