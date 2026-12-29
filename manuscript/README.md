# Manuscript

`manuscript.md` is the source of truth. Citations are `[@key]` into
`references.json`, figures are `![Figure N | caption](figures/figureN.png)`, and
tables are `[TABLE:tableN | caption]` against `tables/tableN.csv`.

Supplementary material is numbered in the order the text first cites it, and
the builder adds the S: the markdown says `Supplementary Table 3`, the caption
prints `Table S3.` The current order is Figure S1 (the sweep, dataset by
dataset), S2 (the zero-count sensitivity) and S3 (the distribution of *R*²
across the replicate-test conditions); and Table S1 (the sweep), S2 (the AAV2
thermostability series), S3 (the sweep under five treatments of zero counts), S4
(what the published `prob_escape` column holds), S5 (the dataset inventory), S6
(every replicate-test condition), S7 (the grouped statistics, with the closely
matched pairs and *R*² set against the library's depletion), S8 (the replicate
test under five treatments of zero counts), S9 (paired, cross and excess
coupling), S10 (the control-substitution placebo), S11 (the fitted estimates
against the raw ratio), S12 (the fitted value against the raw values of its own
files), S13 to S15 (the head comparison: own universe, shared universe, and by
list length, rule and pair of files) and S16 (the position-level ranking). The
docstring of `make_tables.py` holds the same list and is the check that the
numbering still matches the text. A `tableSN.note.txt` beside a table is for
the reader of the repository; the builder does not render it.

The document follows the usual biomedical order: main text, Data availability,
Code availability, Author contributions, Competing interests, Funding,
References, and then Supplementary Material. The builder writes the numbered
reference list under the `## References` heading, wherever the source puts it,
numbering each citation by first appearance; the supplement starts on a new page.
The replicate-test tables (1, S6 to S9) are built on the primary roster, the 66
de-duplicated antibody and serum conditions in 19 repositories that
`analysis/roster.py` defines.

```bash
python make_figures.py     # reads ../analysis/results/, writes figures/
python make_tables.py      # reads ../analysis/results/, writes tables/
python make_graphical_abstract.py   # writes figures/graphical_abstract.{png,pdf}
python check_prose_numbers.py   # flags prose numbers no artifact backs
python check_submission_ready.py  # flags placeholders, missing sections, missing keywords, file names
npm --prefix .. install    # once, installs the root docx dependency
node build_paper.js        # writes manuscript.docx
powershell -File render_pdf.ps1     # writes manuscript.pdf (WPS, else Word)
```

The figures and tables read `../analysis/results/` and nothing else, so they
cannot disagree with the analysis. **The prose is hand-written and that
guarantee does not reach it** — `check_prose_numbers.py` is the check that does,
and the sections on the graphical abstract and the renderer below describe what
it can and cannot catch.

## Pre-submission checks

Two scripts, both of which exit non-zero so they can gate a release:

| script | what it gates |
|---|---|
| `check_prose_numbers.py` | every number in the prose is backed by an artifact |
| `check_submission_ready.py` | no placeholders, no missing or empty required sections, a keywords line, no file name or path in the prose |

`check_submission_ready.py` exists because the two checks cover different
failures. A placeholder is not a number, so it passed the first one — and front
matter is what nobody re-reads once the science is finished. It also requires a
keywords line under the abstract and refuses any file name or path in the
prose: a reader cannot open `results/summaries/all_antibodies.csv`, which was a
path into another group's repository. Column names of a public table
(`fitness_cmv`) pass, because they identify a variable rather than a file. It
now reports nothing outstanding: the repository URL, the last placeholder, was
filled on 2026-12-29 with https://github.com/Charlesyip2016/escape-ratio-artifact.

## The graphical abstract

`figures/graphical_abstract.{png,pdf}` — two stacked panels **sharing one x axis**,
because that is the paper's argument: the same quantity drives both what the
division does to the measurement and what it costs in reproducibility. Above
them, one line says what the measurement is; below, one line of code says what
to do about it.

Like the figures and tables, **nothing in it is typed**. The sign change is
computed from the sweep, and the AAV2 A20 marker is derived from
`escape_ratio_artifact.json` — its own *R*², and the change the division makes to
its replicate correlation — rather than transcribed from figure 2, so it cannot
drift away from the numbers the text quotes.

The blue/red pair is the palette's diverging poles and was run through the
dataviz validator rather than eyeballed: CVD separation ΔE 25.5 (deutan) / 30.7
(tritan), normal-vision ΔE 29.8, both above the 3:1 contrast floor. Each regime
is also directly labelled, so identity never rests on colour alone.

The two regime labels say what the panel measures — how much of the numerator
the division removes — and not what the division is worth: the small advantage
the ratio shows on the low-*R*² side depends on the treatment of zero counts,
and the panel cannot see what the high side removes. The annotation names the
default rule that the crossing belongs to, because under the other rules the
crossing lies anywhere between 0.257 and 0.558 (Supplementary Table 3).

The bottom panel plots Δρ, the ratio's cross-library agreement minus its
numerator's, rather than the ratio of the two. A difference is bounded and stays
finite when the numerator's agreement is small, and it is the statistic the
manuscript's inference rests on; the ratio version is in the supplement.

Figures and tables are generated from the saved analyses, so they cannot
disagree with them. **The prose is hand-written, and that guarantee does not
extend to it** — which is where the numbers that did go stale went. A sentence
in the AAV2 section carried an *R*² and a log–log slope that matched neither the
table directly beneath it nor the artifact. More recently the abstract's
statement of the variance-removed *range* was satisfied by a single data point
(−65 % is the third-lowest of 46 conditions, not the minimum), and the text said
*R*² "determines" the sign of the division's effect when the exact condition
also involves the log–log slope. All three passed every check the repository had.

The general fix is a check that greps the prose for the values the artifacts
hold, rather than a promise that it cannot drift. **That check is
`check_prose_numbers.py`** — it extracts every number from the prose and reports
the ones no artifact holds a value for. Run it before any release:

```bash
python check_prose_numbers.py                  # the working tree
python check_prose_numbers.py --baseline HEAD  # did that revision have the bug?
```

It is a *flagging* tool, not a proof. Read its docstring for what it cannot see:
it verifies a number exists somewhere in the artifacts, not that it is the right
number for the place it appears. Run against the committed revision it catches
the *R*² 0.810 above; it does not catch the 1.066 in the same sentence, because
an unrelated artifact happens to hold 1.0657, and it does not catch a claim
*about* a distribution that one of its own points satisfies.

Two kinds of text it does not read at all, and both have let an error through:

* **A token that carries a power of ten** — `p = 2.5 × 10⁻⁹` — is skipped whole,
  so a statistic printed beside a p-value is never checked. The manuscript
  carried `p = 3 × 10⁻⁹` where the artifact holds 2.5e-09, and the gate passed.
* **The caption of every figure and table**, because a caption quotes the block
  it belongs to. The first caption of Table S15 said the ratio's overlap stayed
  within about twofold of chance at every list length, which holds over each
  library's own variants and not of the shared universe at a list of 10.

Check both by hand against the table the sentence cites. A claim of the form
"for every antibody" or "only three of the ten" is likewise invisible to the
gate, since its numbers each exist; the per-antibody values behind those claims
are in the tables.

## The renderer

`build_paper.js` supports the small subset of markdown the manuscript uses:
headings, paragraphs, bullets, `*italic*`, `` `code` `` (file names and
identifiers, set in a monospace font), figure and table blocks, citations, and
display equations — a line written as `$$...$$`, centred, with the same
`*italic*` markup for symbols as the prose. It does **not** support bold, or
code blocks — those markers are passed through literally. An asterisk or a
backtick only formats when it is paired on the same
line: `*_prob_escape.csv` on its own printed a literal asterisk in the PDF until
it was written as `` `*_prob_escape.csv` ``. Check for stray `**`, `*` and
backticks in the rendered document if you add text.

A table caption is kept with the first row of its table, the header row of a
table repeats on every page a long table runs over, and a negative number is
printed with the minus sign the prose uses. The CSVs keep an ASCII hyphen in
every numeric cell so that each stays machine-readable.

Column widths are set by what each column has to hold on one line — every word
of its header and every number of its body — and the width left over goes to
the columns with the longest cells. Three settings are tried until that holds:
8.5 pt, 8 pt, and a landscape page. At present Table S4 is the one set at 8 pt,
and Tables S3 and S8, with nineteen and eighteen columns, are the two on
landscape pages (pages 28 and 34); the build prints the setting it chose for
each table, and says so loudly if none holds. Equal widths, or widths
proportional to the longest cell, put a nine-column table at about 0.7 inches a
column, narrower than the word "numerator": WPS then breaks the word in the
middle, and in an eighteen-column table it breaks the numbers as well, so that
0.556 prints as 0.55 over 6.

## Converting to PDF

```powershell
powershell -File render_pdf.ps1                 # WPS, falling back to Word
powershell -File render_pdf.ps1 -Engine wps     # WPS only
powershell -File render_pdf.ps1 -Engine word    # Word only
```

Two engines, tried in order:

1. **WPS Office**, through its own command-line converter (`clitool/wpscli.exe
   word2pdf`). This is the default when it is installed. It renders this
   manuscript, 40 pages with the supplement, in about five seconds, and it is
   the engine that works on this machine. The install root is read from the
   registry, not hardcoded, because the path embeds a version number.
2. **Microsoft Word**, through COM, as a fallback.

Word's fallback runs the export in a child process with a wall-clock limit,
because its PDF export can hang. A hung COM call cannot be interrupted from its
own thread, and an earlier version of this script -- calling the export directly
and relying on `try/finally` -- leaked one process per attempt, each spinning a
full CPU core. Word is therefore torn down by PID rather than by `Quit()`, which
is another COM call into the same wedged server.

**Why the fallback is needed at all:** every Word export here began hanging
forever, including for a blank one-word document, while Word itself stayed
responsive. The Application event log showed `Office Subscription licensing
exception: Error Code: 0x305`, so the cause was Word's own activation. Repairing
the Office activation fixes it; Word's own *Save as PDF* is affected by the same
fault, so it is not a workaround. The command to check for that event is in the
script header.

**Rendering is not typographically identical between the two.** WPS and Word
disagree slightly on pagination and on how a long table header wraps, so a PDF
produced by one is not byte-identical to the other. Both were checked to carry
the same text, tables and figures; the WPS output is the committed one.

`manuscript.pdf` is regenerated from `manuscript.docx`, and the .docx is
gitignored (it is a build product), so a change to the manuscript text or figures
must be followed by both `node build_paper.js` and the render script — the
committed PDF is the only rendered artifact under version control.
