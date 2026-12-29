"""Does how you handle the denominator change which candidates you would pick?

The replicate test (``03_replicate_test.py``) shows that a ratio-defined escape
measure loses reproducibility in proportion to its numerator-denominator
correlation.  A loss of reproducibility matters only if it changes a decision,
and the decision a user of an escape map makes is which substitutions to
prioritise.  This asks that directly: rank the substitutions of a condition by
the measure as published, and again under three alternative treatments of the
denominator, and count how many of the top 25 survive.

The four rankings:

  published    log(antibody) - log(no antibody), as distributed
  numerator    log(antibody) alone, no division
  filtered     the ratio, restricted to variants whose denominator is above its
               median -- i.e. rank only where the denominator is worth dividing by
  exponent     log(antibody) - beta * log(no antibody), with beta estimated from
               the data instead of forced to 1

An overlap near 25 would mean the choice of denominator treatment is cosmetic.
Anything lower means the published list is partly a consequence of the
definition rather than of the measurement.

    python analysis/06_candidate_turnover.py

Outputs: analysis/results/candidate_turnover.json, analysis/results/candidate_turnover.txt
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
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

ORG = "dms-vep"
TOP = 25


def datasets() -> list:
    scan = RESULTS / "multilibrary_scan.json"
    if not scan.exists():
        raise SystemExit("multilibrary_scan.json missing; run find_multilibrary.py first")
    hits = json.loads(scan.read_text(encoding="utf-8"))
    hits.sort(key=lambda hit: -hit["n_shared_conditions"])
    out = []
    for hit in hits:
        repo = hit["repo"]
        if "/" not in repo:
            repo = f"{ORG}/{repo}"
        out.append((repo.replace(f"{ORG}/", "").replace("_DMS", "").replace("_", " ")[:28],
                    repo))
    return out




def rankings(text: str) -> dict:
    """Top-25 substitutions under each treatment of the denominator."""
    frame = pd.read_csv(StringIO(text))
    frame = frame[(frame["antibody_count"] > 0) & (frame["no-antibody_count"] > 0)]
    grouped = frame.groupby("aa_substitutions")[
        ["antibody_count", "no-antibody_count"]].sum()
    grouped = grouped[(grouped > 0).all(axis=1)]
    if len(grouped) < 200:
        return {}

    log_a = np.log(grouped["antibody_count"].to_numpy(float))
    log_p = np.log(grouped["no-antibody_count"].to_numpy(float))
    names = grouped.index.to_numpy()

    def top(values, mask=None):
        if mask is None:
            mask = np.ones(len(values), bool)
        index = np.where(mask)[0]
        if len(index) < TOP:
            return set()
        chosen = index[np.argsort(-values[index])[:TOP]]
        return set(names[chosen])

    beta = stats.linregress(log_p, log_a).slope
    median_p = np.median(log_p)
    return {
        "published": top(log_a - log_p),
        "numerator": top(log_a),
        "exponent": top(log_a - beta * log_p),
        "filtered": top(log_a - log_p, log_p >= median_p),
        "beta": round(float(beta), 3),
        "variants": int(len(grouped)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--conditions", type=int, default=3)
    args = parser.parse_args()

    out, rows = [], []

    def emit(line=""):
        print(line, flush=True)
        out.append(line)

    emit("=" * 96)
    emit("Does the denominator treatment change the top-25 candidate list?")
    emit("=" * 96)
    emit()
    emit(f"{'dataset':<30} {'variants':>9} {'numerator':>10} {'exponent':>9} "
         f"{'filtered':>9}  beta")

    for label, repo in datasets():
        try:
            paths = [path for path in dataset_tree(repo)
                     if path.endswith("_prob_escape.csv")]
        except Exception as exc:                                # noqa: BLE001
            emit(f"{label:<30}  tree unavailable: {str(exc)[:40]}")
            continue
        if not paths:
            continue

        # a few conditions, evenly spaced through the alphabetically sorted list
        picked = sorted(paths)
        if len(picked) > args.conditions:
            index = np.linspace(0, len(picked) - 1, args.conditions).round().astype(int)
            picked = [picked[i] for i in sorted(set(index))]

        per_dataset = []
        for path in picked:
            try:
                result = rankings(http(
                    raw_url(repo, path)
                ).decode("utf-8", errors="ignore"))
            except Exception:                                   # noqa: BLE001
                continue
            if not result:
                continue
            row = {
                "dataset": label, "file": Path(path).name,
                "variants": result["variants"], "beta": result["beta"],
                "shared_numerator": len(result["published"] & result["numerator"]),
                "shared_exponent": len(result["published"] & result["exponent"]),
                "shared_filtered": len(result["published"] & result["filtered"]),
            }
            per_dataset.append(row)
            rows.append(row)
            emit(f"{label[:28]:<30} {row['variants']:>9,} {row['shared_numerator']:>9}/25 "
                 f"{row['shared_exponent']:>8}/25 {row['shared_filtered']:>8}/25  "
                 f"{row['beta']:>5.2f}")

    emit()
    if rows:
        for key, name in (("shared_numerator", "numerator alone"),
                          ("shared_exponent", "fitted exponent"),
                          ("shared_filtered", "denominator-filtered")):
            values = np.array([row[key] for row in rows])
            emit(f"  {name:<22} median {np.median(values):>4.0f}/25   "
                 f"mean {values.mean():.1f}/25   "
                 f"({100 * (1 - values.mean() / TOP):.0f}% of the list replaced)")
        emit()
        emit("  AAV2 A20 (validation/19): 14/25, 20/25, 12/25 respectively")

    (RESULTS / "candidate_turnover.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    (RESULTS / "candidate_turnover.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwrote {RESULTS / 'candidate_turnover.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
