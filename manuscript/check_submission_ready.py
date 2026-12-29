#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Flag anything in the manuscript that must not reach a submission.

Why this exists
---------------
`check_prose_numbers.py` verifies that the numbers in the prose are backed by an
artifact.  It says nothing about whether the manuscript is *finished*.  A
placeholder passes it, because `[affiliation]` is not a number -- and a
placeholder is exactly the kind of thing that survives to a submission, since
nobody re-reads the front matter once the science is done.

The repository already takes the position that a promise is not a check: the
guarantee that figures cannot disagree with the analysis is a script, not a
sentence in a README.  The same applies here.  "Remember to fill in the
affiliation" is a promise; this is the check.

What it looks for
-----------------
* **Placeholders** -- bracketed text that is not a citation, a table block or a
  markdown link, and the usual todo markers.
* **Missing required sections** -- the parts of a submission that are easy to
  forget because they carry no science: contributions, competing interests,
  funding, data and code availability.
* **Empty sections** -- a heading with no body, which reads as an oversight
  rather than a decision.
* **Keywords** -- a line under the abstract.  Journals ask for them in the
  manuscript or in the submission form, and nothing else in the pipeline would
  notice their absence.
* **Local file references** -- a file name or a path in the prose.  A reader
  has none of these files, and the ones that reached a draft pointed into
  other people's repositories.  Column names of a public table pass: they
  identify a variable, not a file.

What it cannot do
-----------------
It cannot tell a deliberate omission from an accidental one.  A section body
that is present but says "not applicable" passes, which is correct: that is a
decision the author has made in writing, and the author is the only one who can.

Usage
-----
  python check_submission_ready.py     # exits non-zero if anything is found
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANUSCRIPT = HERE / "manuscript.md"

#: Bracketed text that is legitimately part of the manuscript markup and must
#: not be mistaken for a placeholder.
MARKUP = (
    re.compile(r"^\[@[^\]]+\]$"),          # citation
    re.compile(r"^\[TABLE:[^\]]+\]$"),     # table block
    re.compile(r"^!\[[^\]]+\]\([^)]+\)$"),  # figure
)

#: Text that is a placeholder whenever it appears in brackets.
PLACEHOLDERS = re.compile(
    r"\[(affiliation|repository URL|TODO|TBD|XXX|FIXME"
    r"|to be completed[^\]]*|insert [^\]]*|your [^\]]*)\]",
    re.IGNORECASE,
)

#: Sections a submission needs, as (heading text, why).
REQUIRED = [
    ("Abstract", "the manuscript has no abstract"),
    ("Author contributions", "who did what is a submission requirement"),
    ("Competing interests", "a submission requirement, even when there are none"),
    ("Funding", "a submission requirement, even when there is none"),
    ("Data availability", "a submission requirement"),
    ("Code availability", "a submission requirement"),
]

#: The keywords line: a label at the start of a line, then terms separated by
#: semicolons or commas.
KEYWORDS = re.compile(r"^\**Keywords?\**\s*[:.]\s*(.+)$", re.IGNORECASE)

#: A code span with a slash or an extension, a bare token with a data or code
#: extension, or a path under one of the working tree's folders.
DATA_FILE = re.compile(
    r"`[^`\n]*(?:/|\.[A-Za-z0-9]{1,5})`"
    r"|\b[\w.*+-]*(?:/[\w.*+-]+)*\.(?:csv|tsv|txt|json|gz|zip|py|ipynb|xls|xlsx|pdb|cif|npy|parquet)\b"
    r"|\b(?:results|analysis|summaries|manuscript|tables|figures|scripts|data)/",
    re.IGNORECASE,
)


def find_placeholders(text: str) -> list:
    """(line number, what was found) for every placeholder."""
    found = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        # skip lines that are entirely markup
        if any(pattern.match(stripped) for pattern in MARKUP):
            continue
        for match in PLACEHOLDERS.finditer(line):
            found.append((lineno, match.group(0), line.strip()))
    return found


def find_keywords(text: str) -> list:
    """The keyword terms, in order; an empty list when the manuscript has none."""
    for line in text.splitlines():
        match = KEYWORDS.match(line.strip())
        if match:
            return [term.strip() for term in re.split(r"[;,]", match.group(1)) if term.strip()]
    return []


def find_local_files(text: str) -> list:
    """(line number, what was found, the line) for every file name or path in the prose."""
    found = []
    prose = text.split("\n## References", 1)[0]    # a data citation may name its file
    for lineno, line in enumerate(prose.splitlines(), start=1):
        # skip lines that are entirely markup: a figure embed names its own file
        if any(pattern.match(line.strip()) for pattern in MARKUP):
            continue
        for match in DATA_FILE.finditer(line):
            found.append((lineno, match.group(0), line.strip()))
    return found


def section_bodies(text: str) -> dict:
    """Heading text -> body text, for every `##` level heading."""
    bodies = {}
    current = None
    buffer = []
    for line in text.splitlines():
        if line.startswith("## ") or line.startswith("# "):
            if current is not None:
                bodies[current] = "\n".join(buffer).strip()
            current = line.lstrip("# ").strip()
            buffer = []
        elif current is not None:
            buffer.append(line)
    if current is not None:
        bodies[current] = "\n".join(buffer).strip()
    return bodies


def main() -> int:
    if not MANUSCRIPT.exists():
        print(f"FATAL: {MANUSCRIPT} not found", file=sys.stderr)
        return 2
    text = MANUSCRIPT.read_text(encoding="utf-8")

    placeholders = find_placeholders(text)
    bodies = section_bodies(text)
    keywords = find_keywords(text)
    local_files = find_local_files(text)

    missing = [(name, why) for name, why in REQUIRED
               if not any(h.lower().startswith(name.lower())
                          for h in bodies)]
    empty = [name for name, body in bodies.items()
             if not body and name not in ("References",)]

    problems = (len(placeholders) + len(missing) + len(empty)
                + (0 if len(keywords) >= 3 else 1) + len(local_files))

    print(f"source   : {MANUSCRIPT}")
    print(f"sections : {len(bodies)}")
    print(f"keywords : {len(keywords)}" + (f" ({'; '.join(keywords)})" if keywords else ""))
    print()

    if placeholders:
        print("PLACEHOLDERS -- these would reach a submission unchanged:")
        for lineno, what, line in placeholders:
            print(f"  line {lineno:<4} {what}")
            print(f"       {line[:96]}")
        print()

    if local_files:
        print("LOCAL FILES -- a file name or path in the prose; the reader cannot open it:")
        for lineno, what, line in local_files:
            print(f"  line {lineno:<4} {what}")
            print(f"       {line[:96]}")
        print()

    if len(keywords) < 3:
        print("KEYWORDS -- no keywords line with at least three terms:")
        print("  a line of the form 'Keywords: term; term; ...' after the abstract")
        print()

    if missing:
        print("MISSING SECTIONS:")
        for name, why in missing:
            print(f"  {name:<24} {why}")
        print()

    if empty:
        print("EMPTY SECTIONS -- a heading with no body:")
        for name in empty:
            print(f"  {name}")
        print()

    if problems:
        print(f"{problems} item(s) to resolve before submission")
        return 1

    print("nothing outstanding: no placeholders, no local file names, keywords present, "
          "all required sections present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
