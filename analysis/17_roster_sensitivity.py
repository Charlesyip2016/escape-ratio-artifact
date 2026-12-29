"""Does the replicate-test trend depend on how the roster is counted?

An audit of the committed artifacts (2026-12-21) found three things about the
screened rows of the replicate test that the counts did not reflect:

1. A "dataset" is a repository.  Several repositories publish different
   antibody panels assayed on the *same two libraries*: the barcode sets of
   their Lib1 and Lib2 files are identical.  The 22 repositories are 9 library
   pairs, so the dataset-level statistics treat as independent a number of
   panels that share a library.
2. Two selections are published under two repositories each, as the same files:
   ``240216-A43-10.4`` (``..._VRC_mAbs`` and ``..._VRC_A43-10.4``) and
   ``230614-monomeric_ACE2`` (``..._spike_DMS`` and ``..._spike_DMS_infant_sera``).
3. The screen matches condition names, not what was selected.  Ten of the 77
   usable rows are ACE2 binding, pH stability, MHC-II binding or HA binding
   selections rather than antibody or serum escape.

The primary roster settles the second and third: it is the 66 de-duplicated
antibody and serum selections across 19 repositories (``roster.py``, applied by
``03_replicate_test.py``).  The clustering stays at the repository level, and
the trend is recomputed here at the level of the library pairs as well, so that
the size of that dependence is a number in an artifact rather than an impression.

This script recomputes the statistics of ``08_grouped_statistics.py`` under four
rosters -- the previous 77-condition roster, the same de-duplicated, the
antibody and serum selections before de-duplication, and the primary roster --
at the level of the repositories and at the level of the library pairs, from
``replicate_multi_all.json`` alone: no concentration file is re-read and
nothing else changes.

The library pairs rest on the barcode sets: two repositories that assayed the
same physical library carry the same barcodes, so the Jaccard similarity of the
barcode sets is compared across repositories for every library token.  That
comparison is made here whenever the file cache is warm and reported as not
made when it is cold; the grouping in ``LIBRARY_PAIRS`` is typed below either
way, and the transcript says whether the barcodes support it.  The selection
type is read from the folder each concentration file sits in; without the
pinned trees it falls back to the list established the same day, and says so
in its output.

Under the primary roster, grouped by repository, the statistics are those of
``08``: the two scripts share their definitions, form the two statistics the
same way and draw their permutations and resamples in the same order, so a
difference between them is a change in ``08`` and not a finding.

The script refuses the network whatever the environment says.  It recomputes
from the committed results and, for the two checks above, from the file cache.

    python analysis/17_roster_sensitivity.py

Outputs: analysis/results/roster_sensitivity.json, analysis/results/roster_sensitivity.txt
"""

from __future__ import annotations

import hashlib
import importlib
import itertools
import json
import os
import re
import sys
from collections import defaultdict
from io import StringIO
from pathlib import Path

#: recomputed from committed results; a cached file that is missing is a
#: finding to report, never a download to make
os.environ["ESCAPE_RATIO_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FILE_CACHE, RESULTS, dataset_tree, raw_url  # noqa: E402
from roster import is_primary_key, primary_rows  # noqa: E402

import numpy as np
import pandas as pd
from scipy import stats

#: the helpers of the script whose statistics this one recomputes, so that the
#: definitions cannot drift apart
GROUPED = importlib.import_module("08_grouped_statistics")
spearman, fixed_effects = GROUPED.spearman, GROUPED.fixed_effects
N_BOOTSTRAP, N_PERMUTATION = GROUPED.N_BOOTSTRAP, GROUPED.N_PERMUTATION

#: repository -> the library pair its Lib tokens belong to
LIBRARY_PAIRS = {
    "RSV_Long_F_DMS": "RSV Long F",
    "SARS-CoV-2_XBB.1.5_spike_DMS": "SARS-CoV-2 XBB.1.5 spike",
    "SARS-CoV-2_XBB.1.5_spike_DMS_infant_sera": "SARS-CoV-2 XBB.1.5 spike",
    "SARS-CoV-2_XBB.1.5_spike_DMS_NIH_Penn_mAbs": "SARS-CoV-2 XBB.1.5 spike",
    "SARS-CoV-2_XBB.1.5_spike_DMS_VRC_A43-10.4": "SARS-CoV-2 XBB.1.5 spike",
    "SARS-CoV-2_XBB.1.5_spike_DMS_VRC_mAbs": "SARS-CoV-2 XBB.1.5 spike",
    "SARS-CoV-2_XBB.1.5_spike_DMS_mAbs": "SARS-CoV-2 XBB.1.5 spike",
    "SARS-CoV-2_XBB.1.5_spike_DMS_Barnes_mAbs": "SARS-CoV-2 XBB.1.5 spike",
    "SARS-CoV-2_XBB.1.5_RBD_DMS": "SARS-CoV-2 XBB.1.5 RBD",
    "SARS-CoV-2_XBB.1.5_RBD_DMS_mAbs_Klein_Gruell": "SARS-CoV-2 XBB.1.5 RBD",
    "SARS-CoV-2_XBB.1.5_RBD_DMS_mAB-52": "SARS-CoV-2 XBB.1.5 RBD",
    "SARS-CoV-2_XBB.1.5_RBD_DMS_SC27": "SARS-CoV-2 XBB.1.5 RBD",
    "SARS-CoV-2_KP.3.1.1_spike_DMS": "SARS-CoV-2 KP.3.1.1 spike",
    "LASV_Josiah_GP_DMS": "LASV Josiah GP",
    "LASV_Josiah_GP_DMS_Scripps_mABs": "LASV Josiah GP",
    "Nipah_Malaysia_RBP_Minibinder_DMS": "Nipah Malaysia RBP",
    "Nipah_Malaysia_RBP_DMS_mAb_8G3": "Nipah Malaysia RBP",
    "Nipah_Malaysia_F_DMS": "Nipah Malaysia F",
    "Flu-H5N1-American-Wigeon-2021-HA-tufted-duck-MHCII-DMS": "Influenza H5 American Wigeon",
    "Flu_H5N1_American-Wigeon_2021_HA_DMS_cattle_Penn_sera": "Influenza H5 American Wigeon",
    "Flu_H5_American-Wigeon_South-Carolina_2021-H5N1_DMS": "Influenza H5 American Wigeon",
    "Tufted-duck-MHCII-DMS": "Tufted-duck MHC-II",
}

#: the conditions that are not antibody or serum selections, as read from the
#: folder each file sits in; used only when the pinned trees are not at hand
FALLBACK_NON_ANTIBODY = {
    "230614-monomeric_ACE2": "ACE2 binding",
    "250301-monomeric_ACE2": "ACE2 binding",
    "250517-monomeric_ACE2": "ACE2 binding",
    "230613-antibody-dimeric-ACE2": "ACE2 binding",
    "230822-pH": "stability",
    "231002-pH": "stability",
    "251218-duck_MHCII": "MHCII binding",
    "260107-duck_MHCII": "MHCII binding",
    "260529-H5": "HA binding",
}

LIBRARY = re.compile(r"(?:^|[-_])((?:Lib|LIB|lib)[A-Za-z0-9]{0,3})(?=[-_]|$)")


def p_text(p: float) -> str:
    """A p-value as the transcripts print it: two significant digits below 0.001."""
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"

#: the order and labels used for the four roster definitions
ROSTERS = (
    ("as previously analysed: all selection types", "the previous 77-condition roster"),
    ("de-duplicated: all selection types", "both duplicate copies removed"),
    ("antibody/serum: duplicate retained", "antibody and serum selections before de-duplication"),
    ("PRIMARY: de-duplicated antibody/serum", "the selected primary roster"),
)


def condition_of(path: str) -> str | None:
    """The condition name a file belongs to, as ``03_replicate_test.py`` derives it."""
    stem = Path(path).stem.replace("_prob_escape", "")
    match = LIBRARY.search(stem)
    if not match:
        return None
    condition = (stem[:match.start()] + "-" + stem[match.end():]).strip("-_")
    condition = re.sub(r"[-_]\d{6}", "", condition)
    return re.sub(r"[-_][\d.]+$", "", condition)


def non_antibody_conditions(repos: dict) -> tuple[dict, str]:
    """``{condition: what was selected}`` for every condition not under antibody_escape."""
    found: dict[str, set] = {}
    for repo in repos.values():
        folder_by_condition = defaultdict(set)
        for path in dataset_tree(repo):
            if not path.endswith("_prob_escape.csv"):
                continue
            condition = condition_of(path)
            if condition:
                folder_by_condition[condition].add(path.split("/by_selection/")[0].rsplit("/", 1)[-1])
        for condition, folders in folder_by_condition.items():
            if folders != {"antibody_escape"}:
                found.setdefault(condition, set()).update(folders)
    if not found:
        return dict(FALLBACK_NON_ANTIBODY), "fallback list (the pinned trees held nothing)"
    return ({condition: " and ".join(sorted(folders)) for condition, folders in found.items()},
            "pinned trees")


def cached_text(repo: str, path: str) -> str | None:
    """The cached bytes of one pinned file, or ``None`` if it was never fetched."""
    key = hashlib.sha256(raw_url(repo, path).encode("utf-8")).hexdigest()[:32] + ".bin"
    cached = FILE_CACHE / key
    return cached.read_bytes().decode("utf-8", errors="ignore") if cached.exists() else None


def library_identity(repos: dict) -> dict | None:
    """Do the repositories grouped in ``LIBRARY_PAIRS`` share the libraries themselves?

    Collects the barcodes of every cached ``prob_escape`` file under each
    repository and library token, and compares the sets across repositories:
    the same physical library gives a Jaccard similarity of one.  Returns
    ``None`` when the cache holds no such file.
    """
    barcodes: dict = defaultdict(lambda: defaultdict(set))
    for repo, name in repos.values():
        try:
            paths = dataset_tree(repo)
        except Exception:                                   # noqa: BLE001
            # The identity check is optional when the pinned tree cache is cold.
            return None
        for path in paths:
            if not path.endswith("_prob_escape.csv"):
                continue
            match = LIBRARY.search(Path(path).stem.replace("_prob_escape", ""))
            text = None if match is None else cached_text(repo, path)
            if text is None:
                continue
            barcodes[name][match.group(1).lower()] |= set(
                pd.read_csv(StringIO(text), usecols=["barcode"])["barcode"])
    if not barcodes:
        return None

    def similarity(a: str, b: str) -> float | None:
        """The best Jaccard over the library tokens both repositories hold."""
        shared = sorted(set(barcodes[a]) & set(barcodes[b]))
        scores = [len(barcodes[a][t] & barcodes[b][t]) / len(barcodes[a][t] | barcodes[b][t])
                  for t in shared]
        return max(scores) if scores else None

    members: dict = defaultdict(list)
    for _, name in repos.values():
        members[LIBRARY_PAIRS[name]].append(name)
    within = {pair: [[a, b, similarity(a, b)] for a, b in itertools.combinations(sorted(names), 2)]
              for pair, names in sorted(members.items())}
    compared = [(a, b, similarity(a, b))
                for a, b in itertools.combinations(sorted(barcodes), 2)]
    across = sorted([(a, b, score) for a, b, score in compared
                     if LIBRARY_PAIRS[a] != LIBRARY_PAIRS[b] and score is not None],
                    key=lambda entry: -entry[2])
    unassessed = [pair for pair, rows in within.items()
                  if any(score is None for _, _, score in rows)]
    return {
        "repositories_compared": len(barcodes),
        "within_pair_jaccard": within,
        "across_pair_jaccard": across,
        "highest_across_pair_jaccard": across[0] if across else None,
        "pairs_not_fully_compared": unassessed,
        "consistent_with_LIBRARY_PAIRS": bool(
            across and within and not unassessed and across[0][2] < 0.5),
    }


def roster_statistics(r2: np.ndarray, numerator: np.ndarray, ratio: np.ndarray, groups: list) -> dict:
    """The statistics of ``08`` for one roster and one way of grouping its rows.

    ``r2`` is the diagnostic and ``numerator`` and ``ratio`` the two agreements.
    The difference and the ratio of the two are formed here as ``08`` forms
    them, from the two columns and not from a stored third, and the
    permutations and the resamples are drawn in the same order.
    """
    kept = ratio / numerator
    drho = ratio - numerator
    group_names = sorted(set(groups))

    def median_within(values: np.ndarray) -> np.ndarray:
        return np.array([np.median([value for value, group in zip(values, groups)
                                    if group == name]) for name in group_names])

    g_r2 = median_within(r2)
    g_drho, g_kept = median_within(drho), median_within(kept)
    rho_group, p_group = spearman(g_r2, g_drho)
    rho_group_kept, p_group_kept = spearman(g_r2, g_kept)

    # permutation null: the asymptotic p over a couple of dozen points is not
    # trustworthy.  Both statistics are permuted, one after the other as in
    # ``08``, so that the resampler below starts from the same state of the
    # generator.
    rng = np.random.default_rng(0)
    exceed = {"delta_rho": 0, "kept": 0}
    for key, values, observed in (("delta_rho", g_drho, rho_group), ("kept", g_kept, rho_group_kept)):
        for _ in range(N_PERMUTATION):
            shuffled = rng.permutation(values)
            if abs(float(np.corrcoef(stats.rankdata(g_r2), stats.rankdata(shuffled))[0, 1])) >= abs(observed):
                exceed[key] += 1

    pooled_rho, pooled_p = spearman(r2, drho)
    pooled_rho_kept, pooled_p_kept = spearman(r2, kept)
    fixed = fixed_effects(r2, drho, groups)
    indices = {name: [index for index, group in enumerate(groups) if group == name]
               for name in group_names}
    draws_rho, draws_slope = [], []
    for _ in range(N_BOOTSTRAP):
        chosen = rng.choice(len(group_names), size=len(group_names), replace=True)
        take = np.array([index for pick in chosen for index in indices[group_names[pick]]])
        draws_rho.append(spearman(r2[take], drho[take])[0])
        draws_slope.append(fixed_effects(r2[take], drho[take], [groups[i] for i in take])["slope"])
    leave = [spearman(r2[[group != name for group in groups]],
                      drho[[group != name for group in groups]])[0] for name in group_names]

    cut = float(np.median(r2))
    low, high = r2 < cut, r2 >= cut
    residual = lambda values: values - np.polyval(np.polyfit(numerator, values, 1), numerator)  # noqa: E731
    partial, partial_p = spearman(residual(r2), residual(drho))
    weak = np.abs(ratio) < 0.05
    strong = r2 >= 0.60
    return {
        "n_conditions": int(len(r2)),
        "n_groups": len(group_names),
        "pooled_rho": round(pooled_rho, 3), "pooled_p": pooled_p,
        "group_rho": round(rho_group, 3), "group_p": p_group,
        "group_permutation_p": (exceed["delta_rho"] + 1) / (N_PERMUTATION + 1),
        # the ratio of the two agreements, the statistic the supplement carries
        "pooled_rho_kept": round(pooled_rho_kept, 3), "pooled_p_kept": pooled_p_kept,
        "group_rho_kept": round(rho_group_kept, 3), "group_p_kept": p_group_kept,
        "group_permutation_p_kept": (exceed["kept"] + 1) / (N_PERMUTATION + 1),
        "within_group_slope": fixed["slope"], "within_group_slope_se": fixed["se"],
        "within_group_p": fixed["p"],
        "cluster_bootstrap_rho_ci": [round(float(np.percentile(draws_rho, 2.5)), 3),
                                     round(float(np.percentile(draws_rho, 97.5)), 3)],
        "cluster_bootstrap_slope_ci": [round(float(np.percentile(draws_slope, 2.5)), 3),
                                       round(float(np.percentile(draws_slope, 97.5)), 3)],
        "leave_one_group_out_rho": [round(min(leave), 3), round(max(leave), 3)],
        "median_r2": round(cut, 3),
        "low_half": {"numerator_median": round(float(np.median(numerator[low])), 3),
                     "ratio_median": round(float(np.median(ratio[low])), 3),
                     "paired_p": float(stats.wilcoxon(ratio[low] - numerator[low]).pvalue)},
        "high_half": {"numerator_median": round(float(np.median(numerator[high])), 3),
                      "ratio_median": round(float(np.median(ratio[high])), 3),
                      "paired_p": float(stats.wilcoxon(ratio[high] - numerator[high]).pvalue)},
        "partial_rho": round(partial, 3), "partial_p": partial_p,
        "r2_above_0_60": {"n": int(strong.sum()), "kept_median": round(float(np.median(kept[strong])), 3)},
        "ratio_rho_below_0_05": {"n": int(weak.sum()),
                                 "numerator_rho_range": ([round(float(numerator[weak].min()), 3),
                                                          round(float(numerator[weak].max()), 3)]
                                                         if weak.any() else None)},
    }


def main() -> int:
    rows = json.loads((RESULTS / "replicate_multi_all.json").read_text(encoding="utf-8"))
    usable = [row for row in rows if row["rho_numerator"] >= GROUPED.MIN_NUMERATOR_RHO]

    # cut label -> repository, then repository -> library pair
    hits = json.loads((RESULTS / "multilibrary_scan.json").read_text(encoding="utf-8"))
    repos = {}
    for hit in hits:
        repo = hit["repo"] if "/" in hit["repo"] else f"dms-vep/{hit['repo']}"
        name = repo.split("/", 1)[1]
        repos[name.replace("_DMS", "").replace("_", " ")[:30]] = (repo, name)
    if len(repos) != len(hits):
        raise SystemExit("two repositories share a 30-character label; the roster "
                         "below could not be read")
    unpaired = sorted({repos[row["dataset"]][1] for row in usable} - set(LIBRARY_PAIRS))
    if unpaired:
        raise SystemExit(f"no library pair named for: {', '.join(unpaired)}")

    try:
        non_antibody, source = non_antibody_conditions(
            {label: repo for label, (repo, _) in repos.items()})
    except Exception as exc:                                   # noqa: BLE001
        non_antibody, source = dict(FALLBACK_NON_ANTIBODY), (
            f"fallback list (the pinned trees were not readable: {str(exc)[:60]})")
    is_antibody = lambda row: row["condition"] not in non_antibody  # noqa: E731
    present = sorted({row["condition"] for row in usable} & set(non_antibody))

    signature = lambda row: (row["condition"], row["n_shared"], row["r2"],  # noqa: E731
                             row["rho_numerator"], row["rho_ratio"])
    seen, deduplicated, duplicates = set(), [], []
    for row in usable:
        if signature(row) in seen:
            duplicates.append({"dataset": row["dataset"], "condition": row["condition"]})
        else:
            seen.add(signature(row))
            deduplicated.append(row)

    primary = primary_rows(usable)
    frames = {
        "as previously analysed: all selection types": usable,
        "de-duplicated: all selection types": deduplicated,
        "antibody/serum: duplicate retained": [row for row in usable if is_antibody(row)],
        "PRIMARY: de-duplicated antibody/serum": primary,
    }

    out = []

    def emit(line: str = "") -> None:
        print(line, flush=True)
        out.append(line)

    emit("=" * 96)
    emit("The replicate-test trend under four ways of counting the roster")
    emit("=" * 96)
    emit(f"selection types read from: {source}")
    emit(f"conditions that are not antibody or serum selections, of the {len(usable)}: "
         f"{len([row for row in usable if row['condition'] in non_antibody])}")
    for condition in present:
        emit(f"    {condition:<32} {non_antibody[condition]}")
    emit("second copies of selections published under two repositories:")
    for entry in duplicates:
        emit(f"    {entry['dataset']} / {entry['condition']}")
    pairs: dict[str, list] = {}
    for row in usable:
        pairs.setdefault(LIBRARY_PAIRS[repos[row["dataset"]][1]], []).append(row["dataset"])
    emit(f"{len(set(pairs))} library pairs over {len({repos[row['dataset']][1] for row in usable})} "
         f"repositories:")
    for pair, members in pairs.items():
        emit(f"    {pair:<28} {len(set(members))} repository label(s)")
    identity = library_identity(repos)
    if identity is None:
        emit("library identity: not checked; the file cache holds no prob_escape file")
    else:
        emit(f"library identity: barcode sets held for {identity['repositories_compared']} "
             f"of {len(repos)} repositories")
        for pair, rows in identity["within_pair_jaccard"].items():
            scores = [score for _, _, score in rows if score is not None]
            detail = (f"Jaccard {min(scores):.3f} to {max(scores):.3f} over {len(scores)} "
                      f"of {len(rows)} repository pairs" if scores
                      else "one repository; nothing to compare")
            emit(f"    {pair:<28} {detail}")
        highest = identity["highest_across_pair_jaccard"]
        if highest:
            emit(f"    highest Jaccard between two repositories placed in different pairs: "
                 f"{highest[2]:.3f} ({highest[0]} ~ {highest[1]})")
        emit(f"    the typed grouping "
             f"{'is' if identity['consistent_with_LIBRARY_PAIRS'] else 'is NOT'} supported "
             f"by the barcode sets")
    emit()

    payload = {
        "selection_type_source": source,
        "non_antibody_conditions": {condition: non_antibody[condition] for condition in present},
        "duplicates_removed": duplicates,
        "library_pairs": {pair: sorted(set(members)) for pair, members in pairs.items()},
        "library_identity": identity,
        "n_library_pairs": len(pairs),
        "rosters": {},
    }
    for name, description in ROSTERS:
        frame = frames[name]
        emit(f"--- {name}: {description} ---")
        emit(f"    {len(frame)} conditions")
        payload["rosters"][name] = {}
        r2 = np.array([row["r2"] for row in frame])
        numerator = np.array([row["rho_numerator"] for row in frame])
        ratio = np.array([row["rho_ratio"] for row in frame])
        for level, groups in (
                # the label 08 groups by, so that the groups sort in its order
                ("repository", [row["dataset"] for row in frame]),
                ("library pair", [LIBRARY_PAIRS[repos[row["dataset"]][1]] for row in frame])):
            found = roster_statistics(r2, numerator, ratio, groups)
            payload["rosters"][name][level] = found
            emit(f"    grouped by {level} ({found['n_groups']}):")
            emit(f"        pooled rho {found['pooled_rho']:+.3f} (p = {found['pooled_p']:.1e}); "
                 f"group level rho {found['group_rho']:+.3f} (permutation p = "
                 f"{found['group_permutation_p']:.1e})")
            emit(f"        within-group slope {found['within_group_slope']:+.3f} "
                 f"(SE {found['within_group_slope_se']:.3f}, p = {found['within_group_p']:.1e}); "
                 f"cluster bootstrap rho 95% CI "
                 f"{found['cluster_bootstrap_rho_ci'][0]:+.3f} to {found['cluster_bootstrap_rho_ci'][1]:+.3f}")
            emit(f"        leave one group out {found['leave_one_group_out_rho'][0]:+.3f} to "
                 f"{found['leave_one_group_out_rho'][1]:+.3f}; median split at R2 "
                 f"{found['median_r2']:.3f}: low half ratio "
                 f"{found['low_half']['ratio_median']:.3f} vs numerator "
                 f"{found['low_half']['numerator_median']:.3f}, high half ratio "
                 f"{found['high_half']['ratio_median']:.3f} vs numerator "
                 f"{found['high_half']['numerator_median']:.3f}; partial rho "
                 f"{found['partial_rho']:+.3f} (p = {found['partial_p']:.1e})")
            emit(f"        the ratio of the two agreements instead of their difference: "
                 f"pooled rho {found['pooled_rho_kept']:+.3f}, group level "
                 f"{found['group_rho_kept']:+.3f} (permutation p = "
                 f"{p_text(found['group_permutation_p_kept'])})")
        emit()

    # ---- what survives, counted rather than asserted ---------------------
    cells = [(name, level, found) for name, block in payload["rosters"].items()
             for level, found in block.items()]
    signs = {float(np.sign(found[key])) for _, _, found in cells
             for key in ("pooled_rho", "group_rho", "within_group_slope")}
    emit(f"  sign of the pooled, group-level and within-group statistic over "
         f"{3 * len(cells)} cells: "
         f"{'negative in all' if signs == {-1.0} else 'mixed, ' + str(sorted(signs))}")
    for label, key in (("pooled over conditions", "pooled_p"),
                       ("group level, permutation", "group_permutation_p"),
                       ("within group", "within_group_p")):
        weak = [f"{name}, by {level} (p = {p_text(found[key])})" for name, level, found in cells
                if not found[key] < 0.05]
        emit(f"  {label}: p < 0.05 in {len(cells) - len(weak)} of {len(cells)} cells"
             + ("" if not weak else "; not in: " + "; ".join(weak)))
    (RESULTS / "roster_sensitivity.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    (RESULTS / "roster_sensitivity.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {RESULTS / 'roster_sensitivity.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
