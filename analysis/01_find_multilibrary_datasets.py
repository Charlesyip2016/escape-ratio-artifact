"""Find datasets that measure the same selection in two independently built libraries.

The RSV replicate test rests on a structure that is
easy to take for granted: ``RSV-F-LibA-<date>-<antibody>`` and
``RSV-F-LibB-<date>-<antibody>`` are the *same antibody* measured in two
separately constructed, separately packaged libraries.  That is a genuine
replicate -- different barcodes, different library composition -- and it is what
makes "does the ratio keep what the numerator knew?" answerable at all.

One dataset cannot carry that argument.  This scans the whole ``dms-vep``
organisation for other repositories with the same shape: a library token in the
file names, and at least two libraries covering the same condition name.  The
condition name is all that is matched: most conditions are an antibody or a
serum, but a receptor (soluble ACE2), a pH challenge or an MHC-II binding
selection with the same structure is picked up in exactly the same way.

A hit is not automatically usable -- the two libraries also have to be at
comparable selection strength, which is checked afterwards -- so the output is a
shortlist to hand to the replicate test, not a result.  A hit is also a
*repository*, not necessarily a library pair: several repositories publish
different antibody panels assayed on the same two libraries.

    python analysis/01_find_multilibrary_datasets.py

Outputs: analysis/results/multilibrary_scan.json, analysis/results/multilibrary_scan.txt
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ORG, RESULTS, dataset_file, dataset_tree, full_repo, http, ref_for,
)

ORG = "dms-vep"

#: tokens that mark which library a run belongs to
LIBRARY = re.compile(r"(?:^|[-_])((?:Lib|LIB|lib)[A-Za-z0-9]{0,3})(?=[-_]|$)")




def repos() -> list:
    listing = json.loads(http(
        f"https://api.github.com/orgs/{ORG}/repos?per_page=100&sort=updated"))
    return [item["name"] for item in listing]


def selections(repo: str) -> list:
    """The ``prob_escape`` file paths in one repository, or [].

    This is the discovery step: it asks what repositories exist before any pin
    can apply, so an unpinned repository is listed at its default branch rather
    than refused.  The scan it produces is committed, and the analysis scripts
    that read it fetch at the pins, so the discovery result is frozen even
    though the discovery itself is live.
    """
    paths = dataset_tree(repo, required=False)
    return [path for path in paths if path.endswith("_prob_escape.csv")]


def parse(path: str) -> tuple:
    """``(library, condition)`` guessed from a file name, or ``(None, None)``."""
    stem = Path(path).stem.replace("_prob_escape", "")
    match = LIBRARY.search(stem)
    if not match:
        return None, None
    library = match.group(1)
    condition = (stem[:match.start()] + "-" + stem[match.end():]).strip("-_")
    # drop a trailing date and concentration so the same antibody lines up
    condition = re.sub(r"[-_]\d{6}", "", condition)
    condition = re.sub(r"[-_][\d.]+$", "", condition)
    return library, condition


def main() -> int:
    out = []

    def emit(line=""):
        print(line, flush=True)
        out.append(line)

    emit("=" * 92)
    emit("Which dms-vep datasets measure the same antibody in more than one library?")
    emit("=" * 92)
    emit()

    names = repos()
    emit(f"repositories: {len(names)}")
    emit()

    hits = []
    for index, repo in enumerate(names, start=1):
        try:
            paths = selections(repo)
        except Exception as exc:                                # noqa: BLE001
            emit(f"[{index:>2}/{len(names)}] {repo[:44]:<46} "
                 f"{type(exc).__name__}: {str(exc)[:36]}")
            continue
        if not paths:
            emit(f"[{index:>2}/{len(names)}] {repo[:44]:<46} no prob_escape files")
            continue

        by_condition = defaultdict(set)
        for path in paths:
            library, condition = parse(path)
            if library and condition:
                by_condition[condition].add(library)
        shared = {c: libs for c, libs in by_condition.items() if len(libs) >= 2}
        libraries = sorted({lib for libs in by_condition.values() for lib in libs})
        marker = "  <-- MULTI-LIBRARY" if shared else ""
        emit(f"[{index:>2}/{len(names)}] {repo[:44]:<46} files={len(paths):>4} "
             f"libraries={','.join(libraries)[:14]:<14} shared={len(shared):>3}{marker}")
        if shared:
            hits.append({"repo": repo, "libraries": libraries,
                         "n_shared_conditions": len(shared),
                         "examples": sorted(shared)[:4]})

    emit()
    emit("=" * 92)
    if hits:
        emit(f"{len(hits)} dataset(s) measure the same condition in two or more libraries:")
        emit()
        for hit in sorted(hits, key=lambda item: -item["n_shared_conditions"]):
            emit(f"  {hit['repo']}")
            emit(f"    libraries {', '.join(hit['libraries'])};  "
                 f"{hit['n_shared_conditions']} shared conditions")
            for example in hit["examples"]:
                emit(f"      e.g. {example[:70]}")
        emit()
        emit("  Next: run the replicate test against the top hit, matching selection")
        emit("  strength between its libraries the way replicate_test.py does.")
    else:
        emit("No dataset with a multi-library structure was found.")

    (RESULTS / "multilibrary_scan.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    (RESULTS / "multilibrary_scan.json").write_text(
        json.dumps(hits, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwrote {RESULTS / 'multilibrary_scan.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
