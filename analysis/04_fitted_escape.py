"""Does the pipeline's own model recover what the raw ratio loses?

The replicate test (``03_replicate_test.py``) compares the agreement between two
independently constructed libraries of the *raw* ratio --- antibody count
divided by no-antibody count.  But the dms-vep pipelines do not publish that
ratio: they fit a neutralisation curve across antibody concentrations and report
a per-mutation escape value from the fit.  If that model recovers the agreement
the raw ratio loses, then the finding is about raw ratios only and the published
estimates are unaffected --- which would materially narrow the paper.

It is answerable, because each dataset publishes ``results/antibody_escape/
averages/<antibody>_mut_effect.csv`` with **one column per selection**, so the
fitted escape value of the same antibody in two libraries can be correlated
directly and compared against the raw ratio's agreement for the same pair.

Two outcomes matter and they are not symmetric:
  fitted > raw  -> the model repairs the loss; the paper must be scoped to raw ratios
  fitted ~ raw  -> the loss survives into what is actually published

Reported either way.

    python analysis/04_fitted_escape.py

Outputs: analysis/results/fitted_escape.json, analysis/results/fitted_escape.txt
"""

from __future__ import annotations

import io
import json
import re
from io import StringIO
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




def ratio_from_column(column: str, paths: list) -> pd.DataFrame:
    """Per-variant raw ratio for the selection named by an averages column.

    ``paths`` is passed in rather than fetched: the tree call is one API request
    against an unauthenticated limit of 60 per hour, and asking for it once per
    antibody would spend most of the budget on the same answer.
    """
    matches = [path for path in paths
               if path.split("/")[-1].startswith(f"{column}-")
               and path.split("/")[-1].endswith("_prob_escape.csv")]
    if not matches:
        return pd.DataFrame()
    text = http(raw_url(REPO, matches[0])).decode("utf-8", errors="ignore")
    frame = pd.read_csv(StringIO(text))
    frame = frame[(frame["antibody_count"] > 0) & (frame["no-antibody_count"] > 0)]
    grouped = frame.groupby("aa_substitutions")[
        ["antibody_count", "no-antibody_count"]].sum()
    grouped = grouped[(grouped > 0).all(axis=1)]
    grouped["ratio"] = np.log(grouped["antibody_count"] / grouped["no-antibody_count"])
    grouped["numerator"] = np.log(grouped["antibody_count"])
    return grouped


def main() -> int:
    out = []

    def emit(line=""):
        print(line, flush=True)
        out.append(line)

    emit("=" * 96)
    emit("Does the pipeline's fitted escape model recover what the raw ratio loses?")
    emit("=" * 96)
    emit()

    all_paths = dataset_tree(REPO)
    averages = [path for path in all_paths
                if "/averages/" in path and path.endswith("_mut_effect.csv")]
    prob_escape = [path for path in all_paths if path.endswith("_prob_escape.csv")]
    emit(f"antibodies with a fitted escape table: {len(averages)}")
    emit()
    emit(f"{'antibody':<14} {'mutations':>10} {'raw ratio':>11} "
         f"{'fitted':>9} {'numerator':>11}  verdict")

    rows = []
    for path in sorted(averages):
        antibody = Path(path).name.replace("_mut_effect.csv", "")
        try:
            table = pd.read_csv(io.StringIO(
                http(raw_url(REPO, path)).decode("utf-8", errors="ignore")))
        except Exception as exc:                                # noqa: BLE001
            emit(f"{antibody:<14}  {type(exc).__name__}: {str(exc)[:44]}")
            continue

        # The averages column name *is* the full selection identifier
        # (``RSV-F-LibA-260505-1A2-Fab``), and the corresponding files are that
        # name followed by a concentration.  Matching on it avoids a hand-written
        # abbreviation table -- the selection directories use ``Nir``/``NirFab``
        # where the tables use ``Nirsevimab``/``Nirsevimab-Fab``, and a mapping
        # like that goes silently wrong the moment a dataset adds an antibody.
        columns = [c for c in table.columns if c.startswith("RSV-F-Lib")]
        lib_a = next((c for c in columns if "-LibA-" in c), None)
        lib_b = next((c for c in columns if "-LibB-" in c), None)
        if not lib_a or not lib_b:
            continue

        fitted = table[["mutation", lib_a, lib_b]].dropna()
        if len(fitted) < 300:
            emit(f"{antibody:<14}  only {len(fitted)} fitted values")
            continue
        rho_fitted = float(stats.spearmanr(fitted[lib_a], fitted[lib_b]).statistic)

        # the same antibody's raw ratio, per library, joined on the substitution
        try:
            a = ratio_from_column(lib_a, prob_escape)
            b = ratio_from_column(lib_b, prob_escape)
        except Exception as exc:                            # noqa: BLE001
            emit(f"{antibody:<14} {len(fitted):>10,} {'--':>11} {rho_fitted:>9.3f} "
                 f"{'--':>11}  raw fetch failed")
            rows.append({'antibody': antibody, 'n': int(len(fitted)),
                         'fitted_only': round(rho_fitted, 3)})
            continue
        if a.empty or b.empty:
            emit(f"{antibody:<14} {len(fitted):>10,} {'--':>11} {rho_fitted:>9.3f} "
                 f"{'--':>11}  no raw match")
            continue
        joined = a.join(b, lsuffix="_A", rsuffix="_B", how="inner")
        # the averages table keys on a mutation string; rebuild it here
        joined = joined.reset_index()
        joined["mutation"] = joined["aa_substitutions"]
        paired = joined.merge(fitted, on="mutation", how="inner")
        if len(paired) < 200:
            emit(f"{antibody:<14} {len(fitted):>10,} {'--':>11} {rho_fitted:>9.3f} "
                 f"{'--':>11}  only {len(paired)} shared")
            continue
        rho_raw = float(stats.spearmanr(paired["ratio_A"], paired["ratio_B"]).statistic)
        rho_num = float(stats.spearmanr(paired["numerator_A"],
                                        paired["numerator_B"]).statistic)
        verdict = ("fitted recovers" if rho_fitted > rho_raw + 0.10
                   else "fitted no better" if rho_fitted < rho_raw + 0.03
                   else "partial")
        rows.append({"antibody": antibody, "n": int(len(paired)),
                     "raw_ratio": round(rho_raw, 3),
                     "fitted": round(rho_fitted, 3),
                     "numerator": round(rho_num, 3), "verdict": verdict})
        emit(f"{antibody:<14} {len(paired):>10,} {rho_raw:>11.3f} "
             f"{rho_fitted:>9.3f} {rho_num:>11.3f}  {verdict}")

    emit()
    if rows:
        raw = np.array([row["raw_ratio"] for row in rows])
        fit = np.array([row["fitted"] for row in rows])
        num = np.array([row["numerator"] for row in rows])
        gain = fit - raw
        test = stats.wilcoxon(fit, raw)
        emit(f"over {len(rows)} antibodies")
        emit(f"  raw ratio agreement   median {np.median(raw):+.3f}")
        emit(f"  fitted escape agree.  median {np.median(fit):+.3f}")
        emit(f"  numerator agreement   median {np.median(num):+.3f}")
        emit(f"  fitted minus raw      median {np.median(gain):+.3f}  "
             f"(paired Wilcoxon p = {test.pvalue:.1e})")
        emit()
        emit("  If the fitted values agreed substantially better, the loss would be an")
        emit("  artefact of using raw ratios and the published estimates would be safe.")

    (RESULTS / "fitted_escape.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    (RESULTS / "fitted_escape.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwrote {RESULTS / 'fitted_escape.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
