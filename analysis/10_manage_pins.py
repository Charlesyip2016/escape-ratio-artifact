"""Manage the commit pins the analyses fetch at.

The datasets are read from GitHub at run time, so without a pin a re-run reads
whatever those repositories hold at that moment.  ``pins.json`` fixes each one to
a commit, and every fetch goes through ``common.ref_for``, so the code reads the
revision the committed artifacts were produced from.

This script is how pins are created and refreshed, and it is deliberately
separate from the analyses: changing a pin changes what the analyses read, and
that must be a conscious act with the resulting artifact changes reviewed, not a
side effect of running them.

    python analysis/10_manage_pins.py --check      # does every dataset have a
                                                   # pin?  (offline, safe in CI)
    python analysis/10_manage_pins.py --verify     # do the pinned commits still
                                                   # resolve upstream?
    python analysis/10_manage_pins.py --add-missing  # pin new datasets, leave
                                                     # existing pins alone
    python analysis/10_manage_pins.py --update     # move every pin to the current
                                                   # default branch head

``--update`` rewrites pins.json.  It does not re-run the analyses, so after it the
committed artifacts are stale until the pipeline is run again and the diffs are
reviewed; the script says so on exit.

Outputs: analysis/pins.json (``--update`` only)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ORG, PINS_FILE, dataset_tree, full_repo, http, pin_of, unpinned,
)


def pinned_repositories() -> dict:
    payload = json.loads(PINS_FILE.read_text(encoding="utf-8"))
    return payload.get("repositories", {})


def referenced() -> set:
    """Every dms-vep repository the analysis scripts fetch from.

    Read out of the scripts rather than maintained as a second hand-written list:
    a repository added to a dataset roster and overlooked here would fetch
    unpinned, which is exactly the failure the pins exist to prevent.
    """
    needed = set()
    scan = Path(__file__).resolve().parent / "results" / "multilibrary_scan.json"
    if scan.exists():
        for hit in json.loads(scan.read_text(encoding="utf-8")):
            needed.add(full_repo(hit["repo"]))
    # Repository names appear in the scripts as string literals, but so does the
    # bare org prefix -- `repo.replace("dms-vep/", "")` is a prefix strip, not a
    # dataset -- and an f-string is a template, not a name.  Requiring the
    # candidate to look like a repository (at least one name character after the
    # prefix, and no brace or quote) keeps those out instead of reporting them as
    # missing pins.
    marker = f'"{ORG}/'
    name_characters = set(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
    for script in sorted((Path(__file__).resolve().parent).glob("*.py")):
        if script.name in ("common.py", "10_manage_pins.py"):
            continue
        for line in script.read_text(encoding="utf-8").splitlines():
            start = 0
            while True:
                start = line.find(marker, start)
                if start == -1:
                    break
                begin = start + 1
                try:
                    end = line.index('"', begin)
                except ValueError:
                    break
                candidate = line[begin:end]
                name = candidate[len(ORG) + 1:]
                if name and set(name) <= name_characters:
                    needed.add(candidate)
                start = max(end, begin + 1)
    return needed


def check() -> int:
    """Every dataset referenced by the analyses has a pin."""
    pins = pinned_repositories()
    needed = referenced()
    missing = sorted(name for name in needed if name not in pins)
    print(f"datasets referenced: {len(needed)}")
    print(f"pins present:        {len(pins)}")
    if missing:
        print("\nMISSING PINS -- these would raise at fetch time:")
        for name in missing:
            print(f"  {name}")
        return 1
    extra = sorted(name for name in pins if name not in needed)
    if extra:
        print("\npinned but no longer referenced (harmless, kept for stable "
              "re-runs):")
        for name in extra:
            print(f"  {name}")
    print("\nevery referenced dataset is pinned")
    return 0


def verify() -> int:
    """Each pinned commit still resolves to a tree upstream."""
    pins = pinned_repositories()
    print(f"{'repository':<56} {'commit':>12}  status")
    failures = 0
    for name, pin in sorted(pins.items()):
        commit = pin["commit"]
        try:
            paths = dataset_tree(name, ref=commit)
            print(f"{name:<56} {commit[:12]}  ok ({len(paths)} files)")
        except Exception as exc:                                # noqa: BLE001
            failures += 1
            print(f"{name:<56} {commit[:12]}  FAILED: {str(exc)[:40]}")
    print()
    if failures:
        print(f"{failures} pin(s) do not resolve; the repository may have been "
              f"rewritten or removed")
        return 1
    print("all pins resolve")
    return 0


def head_of(repo: str) -> dict:
    """The current head of a repository's *default* branch.

    ``/commits`` with no ref returns the default branch's head whatever it is
    named; ``/commits/main`` fails outright on the repositories whose default
    branch is ``master``.  Since the pin is a commit SHA, the branch name only
    matters here, when the pin is taken.
    """
    payload = json.loads(http(
        f"https://api.github.com/repos/{repo}/commits", attempts=3))
    newest = payload[0]
    return {"commit": newest["sha"],
            "date": newest["commit"]["committer"]["date"][:10]}


def update(only_missing: bool = False) -> int:
    """Pin every referenced dataset, optionally without moving existing pins.

    ``only_missing`` exists because the two operations have different meanings and
    very different costs.  Adding a pin for a dataset the analyses have started
    reading does not change any existing result, and costs one API request.
    Moving an existing pin changes what the analyses read, so it must be followed
    by a re-run and a diff review -- and it costs a request per repository.
    """
    pins = pinned_repositories()
    needed = sorted(referenced() | set(pins))
    print(f"{'repository':<56} {'was':>12}  {'now':>12}  date")
    changed = 0
    added = 0
    skipped = 0
    for name in needed:
        old = pins.get(name, {}).get("commit")
        if old and only_missing:
            skipped += 1
            continue
        old = old or "(none)"
        try:
            new_pin = head_of(name)
        except Exception as exc:                                # noqa: BLE001
            print(f"{name:<56} {old[:12] if old != '(none)' else '(none)':>12}  "
                  f"FAILED: {str(exc)[:44]}")
            continue
        new = new_pin["commit"]
        if name not in pins:
            added += 1
        elif new != old:
            changed += 1
        pins[name] = new_pin
        print(f"{name:<56} {old[:12] if old != '(none)' else '(none)':>12}  "
              f"{new[:12]:>12}  {new_pin['date']}")

    document = {
        "schema": 1,
        "organisation": ORG,
        "recorded": date.today().isoformat(),
        "note": ("Commit pins for every dataset the analyses read. The code "
                 "fetches at these revisions rather than at the default branch, "
                 "so a re-run reads the same bytes the committed artifacts were "
                 "produced from. Refresh deliberately with "
                 "analysis/10_manage_pins.py --update, and only when the "
                 "resulting changes to the artifacts have been reviewed."),
        "repositories": pins,
    }
    PINS_FILE.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    print(f"\n{added} pin(s) added, {changed} moved"
          + (f", {skipped} left alone" if skipped else "")
          + f"; wrote {PINS_FILE.name}")
    if added or changed:
        print("The committed results under analysis/results/ were produced at the "
              "old pins and are now stale.  Re-run the pipeline and review the "
              "diffs before committing.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true",
                       help="report datasets the analyses use but pins.json lacks")
    group.add_argument("--verify", action="store_true",
                       help="confirm every pinned commit still resolves upstream")
    group.add_argument("--update", action="store_true",
                       help="move every pin to the current default-branch head")
    group.add_argument("--add-missing", action="store_true",
                       help="pin datasets that have none, leaving existing pins "
                            "alone (cheap, and changes no existing result)")
    args = parser.parse_args()

    if unpinned():
        print("warning: ESCAPE_RATIO_UNPINNED is set; the analyses are reading "
              "the default branch, so this run is not reproducible", file=sys.stderr)

    if args.check:
        return check()
    if args.verify:
        return verify()
    if args.add_missing:
        return update(only_missing=True)
    return update()


if __name__ == "__main__":
    raise SystemExit(main())
