#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Flag numbers in the manuscript that no analysis artifact contains.

Why this exists
---------------
`make_figures.py` and `make_tables.py` read `../analysis/results/`, so a figure or
a table cannot disagree with the analysis.  **The prose is hand-written and that
guarantee does not reach it.**  That is not a theoretical gap: one sentence in the
AAV2 section carried a log-log slope and an *R*² that matched neither the table
directly beneath it nor the artifact, while every other number in the same
sentence matched exactly -- and it survived review because nothing checked.

A promise in a README is not a check.  This is the check.

What it does
------------
It extracts every number from the manuscript prose and asks, for each, whether
some analysis artifact holds a value it could plausibly have been rounded from.
A number that matches nothing is either (a) hand-typed and unbacked, or (b)
legitimately sourced from somewhere this script does not read.  It cannot tell
those apart, so it prints them for a human to triage rather than failing a build
-- a checker that cries wolf gets switched off.

Matching is by relative tolerance rather than by rounding to a fixed number of
decimals, because the prose rounds inconsistently: the same artifact value
appears as "0.790", as "79 %", and inside a sentence as "79 % of their variance".

What it cannot do
-----------------
It checks that a number **exists** somewhere in the artifacts, not that it is
the *right* number for the place it appears.  All of the following passed this
check while being wrong, and each failed differently:

* **a value copied from the wrong analysis.** The bogus slope 1.066 in the same
  sentence as the *R*² 0.810 above passed, because `escape_circularity.json`
  holds an unrelated `slope_ab_on_pack` of 1.0657 -- a different quantity that
  happens to sit within rounding distance.  (The *R*² 0.810 was caught.)
* **a statistic described by one of its own data points.** The abstract said the
  variance removed "ranges from −65 % to +91 %". The true range is −300 % to
  +91 %: −65 is simply the third-lowest of the conditions, and the artifact
  contains it, so the claim about a *range* was satisfied by a *point*.  This one
  has since been corrected in the abstract and in the results -- the pass below
  is the check confirming that, not a licence to trust it.
* **a claim about which of two statistics is the operative one.** The prose said
  a threshold of *R*² "determines" the sign of the division's effect.  Both *R*²
  and the log–log slope appear in the artifacts, so every number in the sentence
  matched, but the exact condition involves the slope: the division adds
  variance when it is below 0.5.  Passing here says nothing about that
  distinction.

A clean run means "nothing is unsourced", not "nothing is misplaced".  When a
sentence makes a claim *about* a distribution -- a range, an extreme, a count
above a threshold -- check the claim by computing it, not by finding a number.

Output: a report on stdout.  `--quiet` prints only the count.

Usage
-----
  python check_prose_numbers.py                  # against the working tree
  python check_prose_numbers.py --baseline HEAD  # against a git revision, to see
                                                 # whether a past version would
                                                 # have been caught
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "analysis" / "results"
TABLES = HERE / "tables"
MANUSCRIPT = HERE / "manuscript.md"

#: Relative tolerance for "could this artifact value have been rounded to that
#: prose value".  0.5 % is roughly three significant figures, which is the
#: coarsest rounding the manuscript actually uses for measured quantities.
TOL = 0.005

#: Absolute floor, so that values near zero are not matched to everything.
TOL_FLOOR = 5e-4

#: Blocks whose contents are generated rather than written.  Numbers inside them
#: are skipped: a figure caption is written text but sits between the markdown
#: brackets of a generated block, and table cells are not prose at all.
GENERATED = re.compile(r"!\[Figure[^\]]*\]\([^)]*\)|\[TABLE:[^\]]*\]")

#: Numbers that are structural rather than measured.  Years come from
#: references.json; the rest are conventions of the text.
STRUCTURAL = re.compile(r"^(19|20)\d{2}$")

#: Numbers that are legitimately external: dataset counts read off a paper, not
#: out of these artifacts.  Kept as an explicit list so that an unexplained
#: number cannot hide behind a broad exemption.
KNOWN_EXTERNAL = {
    51,    # selection conditions across the 11 sweep datasets
    11,    # datasets with a concentration sweep
    17,    # antibodies in the RSV dataset
    25,    # top-25 candidate lists
    100,   # the extended list length
    735,   # positions in the AAV2 scan
    518,   # residues in the homology model
}
# The roster counts (80 screened rows, 22 repositories, 77 usable, 66 primary
# conditions, 19 repositories) are no longer exempt: 03_replicate_test.py
# writes them to analysis/results/roster_counts.json, so they are checked like
# any other number.

#: Contexts the artifacts simply cannot speak to.  These are reported in their
#: own bucket rather than dropped: a number the checker cannot see is not a
#: number that has been verified, and quietly passing it would be the same
#: mistake as the README promise this script replaces.
NOT_CHECKABLE = (
    (re.compile(r"[×x]\s*10"), "scientific notation (p-values); the artifacts "
                               "store the statistics, not their p-values"),
    (re.compile(r"\bPython\b"), "software version"),
)

#: Numbers verified by recomputation from a committed artifact, but not stored
#: as a value anywhere this script reads.  Deliberately a short, explicit record
#: of *how* each was checked rather than a blanket exemption -- an unexplained
#: number must not be able to hide here.
#:
#:   0.87   Spearman(challenge temperature, R^2) across the twelve rows of
#:          tableS4.csv -- negative, because R^2 falls as the temperature rises
#:   0.92   Spearman(R^2, substitutions) across the same rows, positive.
#:          Both are recomputed *from* a committed table rather than stored in
#:          it, because the table is a per-temperature series and these are
#:          scalar summaries of it.  Signed, because the sign is the finding.
DERIVED = {-0.87, 0.92}


def numbers_in(obj) -> set:
    """Every finite number anywhere in a nested JSON structure."""
    found = set()

    def walk(node):
        if isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
        elif isinstance(node, bool):
            return
        elif isinstance(node, (int, float)):
            found.add(float(node))

    walk(obj)
    return found


def artifact_values() -> set:
    """Numbers the analyses produced, expanded over the scale the prose uses."""
    raw = set()
    for path in sorted(RESULTS.glob("*.json")):
        try:
            raw |= numbers_in(json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError) as exc:
            print(f"  warning: could not read {path.name}: {exc}", file=sys.stderr)
    for path in sorted(TABLES.glob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.reader(handle):
                for cell in row:
                    try:
                        raw.add(float(cell.strip().replace(",", "")))
                    except ValueError:
                        continue

    # The prose reports the same quantity on three scales: as a fraction, as a
    # percentage, and occasionally as a fold change.
    expanded = set()
    for value in raw:
        expanded.update((value, value / 100.0, value * 100.0))
    return expanded


def matches(value: float, artifacts: set) -> bool:
    for candidate in artifacts:
        if abs(value - candidate) <= max(TOL * abs(candidate), TOL_FLOOR):
            return True
    return False


def prose_numbers(text: str) -> list:
    """(value, line number, line, reason) for every number in the prose.

    ``reason`` is set when the surrounding text puts the number in a category
    the artifacts cannot speak to -- it is not an exemption, only a note that
    the number has not been checked by this script.
    """
    strikes = [m.span() for m in GENERATED.finditer(text)]
    lines = text.splitlines()
    out = []
    for lineno, line in enumerate(lines, start=1):
        # skip lines that are part of a generated figure/table block
        offset = sum(len(l) + 1 for l in lines[:lineno - 1])
        if any(start <= offset <= end for start, end in strikes):
            continue
        if line.lstrip().startswith(("#", ">", "|", "```")):
            continue
        # A leading minus (U+2212 or ASCII) is part of the number, not punctuation:
        # the manuscript reports signed quantities -- Δρ, a change in correlation,
        # the fraction of variance removed -- and reading "−0.562" as "+0.562"
        # would let a sign error through, which is exactly the class of mistake
        # this script exists to catch.
        for match in re.finditer(r"(?<![\w.])([-\u2212]?\d+(?:\.\d+)?)(?![\w])", line):
            try:
                value = float(match.group(1).replace("\u2212", "-"))
            except ValueError:
                continue
            if STRUCTURAL.match(match.group(1)):
                continue
            around = line[max(0, match.start() - 14):match.end() + 14]
            reason = next((why for pattern, why in NOT_CHECKABLE
                           if pattern.search(around)), None)
            out.append((value, lineno, line.strip(), reason))
    return out


def manuscript_text(revision: str) -> str:
    if not revision:
        return MANUSCRIPT.read_text(encoding="utf-8")
    try:
        return subprocess.run(
            ["git", "show", f"{revision}:manuscript/manuscript.md"],
            cwd=str(HERE.parent), capture_output=True, text=True,
            check=True, encoding="utf-8").stdout
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"FATAL: git show {revision}:manuscript/manuscript.md "
                         f"failed: {exc.stderr.strip()}")


def main() -> int:
    # The manuscript carries Greek letters, superscripts and en-dashes, and the
    # Windows console defaults to a code page that cannot encode them; without
    # this the report dies part-way through printing the very lines it exists to
    # show.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", default="",
                    help="a git revision to check instead of the working tree, "
                         "e.g. HEAD -- to see whether that version would have been "
                         "caught")
    ap.add_argument("--quiet", action="store_true", help="print only the count")
    args = ap.parse_args()

    text = manuscript_text(args.baseline)
    artifacts = artifact_values()

    unmatched, unchecked = [], []
    for value, lineno, line, reason in prose_numbers(text):
        if value in KNOWN_EXTERNAL or value in DERIVED:
            continue
        if reason:
            unchecked.append((lineno, value, reason, line))
        elif not matches(value, artifacts):
            unmatched.append((lineno, value, line))

    if args.quiet:
        print(len(unmatched))
        return 0

    where = f"git {args.baseline}" if args.baseline else str(MANUSCRIPT)
    print(f"source            : {where}")
    print(f"artifact values   : {len(artifacts):,} (expanded over x100 and /100)")
    print(f"unmatched         : {len(unmatched)}")
    print(f"not checkable     : {len(unchecked)}")
    print()

    if unmatched:
        print("UNMATCHED -- no artifact holds a value this could have been rounded")
        print("from.  Either it was typed by hand and is unbacked, or it comes from")
        print("a source this script does not read.  Triage rather than assume:")
        print()
        seen = set()
        for lineno, value, line in unmatched:
            if (lineno, value) in seen:
                continue
            seen.add((lineno, value))
            snippet = line if len(line) <= 140 else line[:137] + "..."
            print(f"  line {lineno:>4}  {value:>12g}   {snippet}")
        print()
    elif not unchecked:
        print("every prose number is backed by an artifact.")
        return 0

    if unchecked:
        print("NOT CHECKABLE -- the artifacts cannot speak to these.  Listed so they")
        print("are visibly unverified rather than silently passed:")
        print()
        seen = set()
        for lineno, value, reason, _line in unchecked:
            if (lineno, value) in seen:
                continue
            seen.add((lineno, value))
            print(f"  line {lineno:>4}  {value:>12g}   {reason}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
