"""Would an independently measured control be a better denominator?

The diagnosis in this paper suggests a repair: the paired no-antibody arm comes
from the same library as the numerator, so it carries library-specific variance
that the division removes; estimate the control from an independent measurement
instead and the division should stop costing reproducibility without giving up
the deconfounding it exists for.

The AAV2 A20 endpoint can test that, because the dataset distributes two A20
selections and an independently measured packaging fitness (fitness_cmv, from a
different promoter library than the paired arm).  A second independently measured
fitness (fitness_rep) serves as the validation axis: it is not used by any
estimator here, so a correlation with it is not circular.

The result is negative, and the algebra says why.  Writing the candidate
estimator out:

    log A - log F  =  (log A - log P)  +  (log P - log F)
                         the ratio          identical in BOTH replicate scores

Any vector added to both replicates lifts their correlation regardless of what it
contains.  A shuffled copy of the same vector, and a Gaussian vector of matched
variance, therefore reproduce most of the apparent gain -- which is what the
placebo arms below measure.  This is also why the b-sweep in the manuscript
cannot be read as a trade-off curve: for b < 1 it adds (1-b) log P to both
replicates, so its reproducibility numbers are inflated by the same effect.

Reported because a negative result that closes off an obvious line is worth as
much as a positive one, and because the same artefact could mislead anyone
comparing estimators on a shared-denominator design.

    python analysis/12_aav_control_substitution.py

Outputs: analysis/results/control_substitution.json, control_substitution.txt
"""

from __future__ import annotations

import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RESULTS, emit, write_json, write_transcript  # noqa: E402

import numpy as np
import pandas as pd
from scipy import stats

import aav  # noqa: E402


def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 10:
        return float("nan")
    return float(stats.spearmanr(x[keep], y[keep]).statistic)


def frame() -> pd.DataFrame:
    """Both arms, the paired control, and both independent fitness measures."""
    antibody = aav.antibody_frequency()
    packaging = aav.packaging_rep2_frequency()
    work = pd.DataFrame({
        "A": antibody.mean(axis=1),
        "A1": antibody.iloc[:, 0],
        "A2": antibody.iloc[:, 1],
        "P": packaging.reindex(antibody.index),
    }).reset_index()
    work = work[(work["lib_type"] == "sub")
                & (work["aa"].isin(list("ACDEFGHIKLMNPQRSTVWY")))]
    work["vp1_pos"] = work["abs_pos"].astype(float)
    work = work[work["vp1_pos"] == work["vp1_pos"].round()]
    work["vp1_pos"] = work["vp1_pos"].astype(int)
    work = work[["vp1_pos", "aa", "A", "A1", "A2", "P"]].dropna()
    work = work[(work["A1"] > 0) & (work["A2"] > 0) & (work["P"] > 0)]

    fitness = pd.read_csv(DATA / "aav" / "fitness_packaging.csv")
    fitness = fitness.rename(columns={"mut_aa": "aa"})[
        ["vp1_pos", "aa", "fitness_cmv", "fitness_rep"]]
    work = work.merge(fitness, on=["vp1_pos", "aa"], how="left")

    positions = aav.load_positions()
    work = work.merge(positions[["vp1_pos", "rSASA"]], on="vp1_pos", how="left")
    return work


def axis(work: pd.DataFrame, e1, e2, validation: str) -> tuple:
    """(cross-replicate rho, confound against an independent fitness)."""
    rho_rep = spearman(e1, e2)
    per_pos = work.assign(e=(e1 + e2) / 2).groupby("vp1_pos").agg(
        e=("e", "median"), rSASA=("rSASA", "median"),
        val=(validation, "median")).dropna()
    exposed = per_pos[per_pos["rSASA"] >= 0.25]
    return rho_rep, spearman(exposed["e"], np.log(exposed["val"])), len(exposed)


def main() -> int:
    out = []
    work = frame()
    work = work[(work["fitness_cmv"] > 0) & (work["fitness_rep"] > 0)]
    emit(out, "=" * 92)
    emit(out, "Would an independently measured control be a better denominator?")
    emit(out, "=" * 92)
    emit(out)
    emit(out, f"substitutions with two arms, a paired control and both fitnesses: "
              f"{len(work):,}")

    a1 = np.log(work["A1"].to_numpy(float))
    a2 = np.log(work["A2"].to_numpy(float))
    log_p = np.log(work["P"].to_numpy(float))
    log_f = np.log(work["fitness_cmv"].to_numpy(float))
    ratio1, ratio2 = a1 - log_p, a2 - log_p
    d = log_p - log_f

    emit(out)
    emit(out, "the candidate estimator is the ratio plus a term common to both")
    emit(out, "replicates:  log A - log F  =  (log A - log P) + (log P - log F)")
    emit(out, f"  max |(ratio + d) - (log A - log F)| = "
              f"{np.max(np.abs((ratio1 + d) - (a1 - log_f))):.2e}")
    emit(out)

    rng = np.random.default_rng(0)
    # Each placebo vector is drawn ONCE and added to both replicate scores.  That
    # is the whole design of the placebo: the real term is common to the two
    # replicates, so the control for it has to be common too.  Drawing twice
    # would build two different vectors and measure something else entirely --
    # an easy slip, and one that flips the conclusion.
    shuffled = rng.permutation(d)
    gaussian = rng.normal(0, d.std(), len(d))
    arms = [
        ("ratio                    log A - log P", ratio1, ratio2),
        ("ratio + real d           = log A - log F", ratio1 + d, ratio2 + d),
        ("ratio + d shuffled", ratio1 + shuffled, ratio2 + shuffled),
        ("ratio + gaussian, matched variance", ratio1 + gaussian, ratio2 + gaussian),
    ]

    emit(out, f"  {'estimator':<38} {'replicate rho':>14} {'confound':>10}")
    rows = []
    for label, e1, e2 in arms:
        rho_rep, rho_conf, n = axis(work, e1, e2, "fitness_rep")
        rows.append({"estimator": label.strip(), "replicate_rho": round(rho_rep, 3),
                     "confound_rho": round(rho_conf, 3), "n_exposed": n})
        emit(out, f"  {label:<38} {rho_rep:>14.3f} {rho_conf:>10.3f}")

    # The placebo arms must stay highly correlated across replicates, because the
    # vector added to them is common.  If a slip ever makes them independent, the
    # comparison silently stops testing what it claims to test, so it is asserted
    # rather than eyeballed.
    placebo_reps = [r["replicate_rho"] for r in rows[2:]]
    assert all(r > 0.5 for r in placebo_reps), (
        f"placebo arms lost their common term: {placebo_reps} -- each placebo "
        f"vector must be added to both replicates, not drawn twice")
    emit(out)
    emit(out, "  Confound is measured against fitness_rep, which no estimator above")
    emit(out, "  uses.  A random vector of the same variance reproduces most of the")
    emit(out, "  apparent gain on both axes, so the gain is the shared addition, not")
    emit(out, "  a better correction.")

    # what the added term is made of
    emit(out)
    emit(out, "what the added term consists of:")
    for label, values in (("log P", log_p), ("log fitness_cmv", log_f),
                          ("log fitness_rep", np.log(work["fitness_rep"].to_numpy(float))),
                          ("escape signal, log A - log P", ratio1)):
        emit(out, f"  corr(log P - log F, {label:<28}) = {spearman(d, values):+.3f}")
    emit(out)
    emit(out, "  It is the difference of two estimates of the same quantity, so it is")
    emit(out, "  mostly their measurement error: non-biological variance that is")
    emit(out, "  identical in both replicates only because both were divided by the")
    emit(out, "  same thing.")

    payload = {
        "n_substitutions": int(len(work)),
        "algebra_max_error": float(np.max(np.abs((ratio1 + d) - (a1 - log_f)))),
        "arms": rows,
        "added_term_correlations": {
            "log_P": round(spearman(d, log_p), 3),
            "log_fitness_cmv": round(spearman(d, log_f), 3),
            "log_fitness_rep": round(spearman(
                d, np.log(work["fitness_rep"].to_numpy(float))), 3),
            "escape_signal": round(spearman(d, ratio1), 3),
        },
        "conclusion": ("an independent control is not a better denominator: the "
                       "estimator is the ratio plus a term common to both "
                       "replicates, and a random vector of matched variance "
                       "reproduces most of the apparent gain"),
    }
    write_transcript("control_substitution", out)
    write_json("control_substitution", payload)
    print(f"\nwrote {RESULTS / 'control_substitution.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
