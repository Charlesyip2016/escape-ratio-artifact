# The numerator–denominator relationship diagnoses the reproducibility cost of ratio-defined antibody-escape measurements

Analysis code and manuscript for a study of how antibody-escape phenotypes are
measured in deep mutational scanning.

## The claim

Escape is almost always reported as a ratio: a variant's frequency in an
antibody-selected condition divided by its frequency in a no-antibody control.
The control is well motivated — variants differ enormously in how well they are
expressed, packaged and recovered — but what the division does to the
measurement depends on how strongly the two conditions are related, and that
quantity is not reported.

Measuring it across published datasets shows:

- **The shared variance varies by three orders of magnitude** (numerator–denominator *R*² from 0.001 to 0.911 over 51 conditions in 11 datasets) and is set by the count quality of the numerator: below about a hundred counts the denominator's share is unmeasurable, above it a stable two-thirds.
- **The division adds variance below an *R*² of about 0.38** and removes up to 91 % above it, so "divide by the control" is not uniformly a correction. That crossing belongs to the study's rule for zero counts (barcodes with both counts positive); under four other rules it lies between 0.257 and 0.558, so it is a property of the rule and not of the diagnostic. *R*² is a diagnostic rather than the mechanism: the fraction removed is *R*²(2*b* − 1)/*b*², so it equals *R*² only when the log–log regression slope *b* is one, and the division adds variance exactly when *b* < 0.5.
- **The change the division makes to reproducibility falls as *R*² rises**, measured as Δρ (ratio ρ − numerator ρ): ρ = −0.770, p = 4 × 10⁻¹⁴ over 66 conditions in 19 repositories in which the same antibody or serum selection was made in two independently constructed libraries. Conditions cluster within repositories, so the trend is also reported at the level the design supports: repository-level ρ = −0.851 (permutation p = 5 × 10⁻⁵), within-repository slope −0.725 (p = 8 × 10⁻¹⁰), cluster bootstrap 95 % CI −0.86 to −0.63. The trend is the same under every treatment of zero counts (pooled ρ from −0.816 to −0.723). The advantage the ratio shows in the low-*R*² half is not: +0.073 under the default rule, −0.078 to −0.084 under a pseudocount.
- **The pipelines' own curve-fitting estimator does not recover it** (17 antibodies: fitted escape agrees across libraries at 0.111 against 0.417 for the counts, an improvement of 0.019 that is not distinguishable from zero).
- **The head of a published escape map does not transfer**: the top-25 escaped variants share 0 of 25 between two independent libraries for every one of ten antibodies over the variants each library publishes, and a median of 0 of 25 (at most 3 of 25) over the variants both share, at the committed pair of files and with the libraries matched on depletion, while the same variants ranked by the antibody counts alone share 2 of 25 (median; up to 13 of 25). The head is where the published column's cap acts: that column is the count ratio capped at one, and the barcodes of the ratio's top 25 sit at the cap. The counts carry a little reproducibility at the head; the division removes it.
- **No variant-level remedy works in general.** Requiring an adequate control count recovers the head for three of the ten antibodies (11, 10 and 6 of 25) and leaves it at 0 or 1 for the other seven; a pseudocount recovers nothing once the libraries are matched on depletion; the pipelines' quality filter, the fitted estimator and an independently measured control do not recover it either. Aggregating to structural positions does restore reproducibility at that resolution, but the counts aggregate better than the ratio does (10.1x against 5.0x chance), so what returns with aggregation is not the division. A recall test against the RSV dataset's annotated structural regions shows what the raw-count scores recover is not the epitope (0.4–0.7x baseline).
- **The published fitted value is the only estimator whose top positions recover the epitope** (57 % of its top ten in the antibody's annotated region, against a 14 % baseline), and it does so as a weaker cross-library measurement than the counts. So a user of a high-*R*² map is not left with nothing — what survives is regional, not an ordering of individual variants. Reported rather than papered over; see `analysis/results/` and the manuscript's Tables S9, S10 and S13 to S16.

The AAV2 A20 endpoint, which supplies the AAV task of the FLIP benchmark, sits in
the costly regime (*R*² = 0.79; 78 % of the numerator's variance removed by the
division).

Those counts follow from the audit of 2026-12-21. The screen found 22
repositories — 9 pairs of libraries, some assayed with several antibody panels
— and 80 rows. Three rows fail the numerator-agreement check, ten of the
remainder are not antibody or serum selections, and one repeats a selection
published under a second repository label. The primary analysis keeps the 66
antibody and serum rows that remain, in 19 repositories, which are 8 library
pairs. Between groups the trend is ρ = −0.851 over the repositories
(p = 5 × 10⁻⁵) and −0.810 over the library pairs (p = 0.024); on the full
77-row roster it was −0.820 and −0.650 (p = 0.068).
[`analysis/README.md`](analysis/README.md) has the detail, and
`analysis/17_roster_sensitivity.py` computes each roster. Two further checks
(`analysis/18_depletion_and_strength.py`) ask what else the trend could be
riding on. The depletion mismatch left between the paired files does not carry
it: on the 57 conditions whose files differ by at most 0.15 the pooled ρ is
−0.759 and the within-repository slope −0.667. Nor is *R*² a stand-in for how
depleted the library is, though the two are closely related (ρ = −0.778): *R²*
tracks the change more closely than depletion does (|ρ| 0.770 against 0.590),
with *R*² accounted for depletion adds nothing (partial ρ −0.012) and with
depletion accounted for *R*² still tracks it (partial ρ −0.581).

One thing this analysis does **not** establish is that the variance the division
removes is signal rather than the packaging and expression dependence the control
exists to remove. What is measured is portability between independently
constructed libraries, which can be assessed without deciding which variance is
nuisance.

## Reproducing

**Start with the notebook.** [`reproduce.ipynb`](reproduce.ipynb) walks the
paper's claims one at a time, prints each number beside the file it comes from,
and then regenerates every figure and table. It runs top to bottom on a fresh
clone with **nothing downloaded** — everything it reads is committed under
`analysis/results/`.

```bash
pip install -r requirements.txt
jupyter lab reproduce.ipynb        # or: jupyter notebook reproduce.ipynb
```

To rebuild the results from the original public data instead, run the analysis
scripts in order:

```bash
# escape datasets: read from the repositories that publish them, at the
# commits recorded in analysis/pins.json
python analysis/01_find_multilibrary_datasets.py    # which datasets have the multi-library structure
python analysis/02_sweep_diagnostic.py              # the concentration sweep (Figure 1)
python analysis/03_replicate_test.py                # the replicate test (Figure 2)
python analysis/04_fitted_escape.py                 # does the pipeline's estimator recover the loss
python analysis/05_top_candidates.py                # does the top of the map replicate, against the numerator and the fitted value
python analysis/06_candidate_turnover.py            # does the denominator change the candidate list
python analysis/07_aav_ratio_artifact.py            # the AAV2 A20 case study (Figure 3, Table 2)
python analysis/08_grouped_statistics.py            # the replicate trend at dataset and within-dataset level
python analysis/11_excess_coupling.py               # is the cost driven by coupling, or by sharing a library
python analysis/12_aav_control_substitution.py      # would an independent control be a better denominator
python analysis/13_position_ranking.py              # does ranking positions rather than variants help
python analysis/14_zero_count_sensitivity.py        # five treatments of zero counts, in the sweep and the replicate test
python analysis/15_top_of_list_recheck.py           # is the 0-of-25 head overlap an artefact; which rule recovers the head
python analysis/16_published_column.py              # what the published prob_escape column holds
python analysis/17_roster_sensitivity.py            # the replicate trend under four ways of counting the roster (offline)
python analysis/18_depletion_and_strength.py       # the trend against the pairing and the library's depletion (offline)

# figures, tables and the manuscript
python manuscript/make_figures.py
python manuscript/make_tables.py
python manuscript/make_graphical_abstract.py
npm install && node manuscript/build_paper.js       # writes manuscript.docx
powershell -File manuscript/render_pdf.ps1          # writes manuscript.pdf (WPS, or Word)
```

`02`, `03`, `04` and `05` read several hundred files from GitHub and take tens
of minutes on a slow link; the others are quick. Results from the runs the
manuscript was written against are committed under `analysis/results/`, so the
figures and tables can be regenerated without re-running the downloads.

`14`, `15` and `16` re-read the same pinned files as the committed artifacts.
Once the cache is warm, run them with `ESCAPE_RATIO_OFFLINE=1`: a file that is
not already on disk is then an error rather than a download, so a miss means
the selection drifted rather than that the network was down. `17` refuses the
network on its own: it recomputes the replicate-test statistics from the
committed results.

### What is and is not guaranteed

Each analysis script writes a `.json` and a `.txt` into `analysis/results/`, and
the figures and tables are generated from those files and from nothing else — so
**a figure or a table cannot disagree with the analysis.**

**The prose is written by hand and that guarantee does not reach it.** Three
errors in the draft are the reason `manuscript/check_prose_numbers.py` exists: it
extracts every number from the prose and reports the ones no artifact holds a
value for. Run it before any release. Read its docstring for what it cannot see —
it verifies a number *exists*, not that it is the right number for the place it
appears, so a claim *about* a distribution that one of its own data points
satisfies will pass. It also skips two kinds of text entirely: any token that
carries a power of ten, so a statistic printed beside a p-value is not checked,
and the caption of every figure and table. Both are checked by hand against the
table the sentence cites; `manuscript/README.md` records one error of each kind
that got through.

`manuscript/check_submission_ready.py` covers the other half of being finished:
it flags placeholders and missing or empty required sections. A placeholder is
not a number, so it passes the numbers check — and the front matter is what
nobody re-reads once the science is done. Both scripts exit non-zero, so both can
gate a release.

### Reproducibility of the source data

The escape datasets are not vendored; they are read from the `dms-vep`
repositories at run time. To keep that from making the analysis a moving target,
every fetch is made at a commit recorded in `analysis/pins.json` — never at the
default branch. A re-run therefore reads the same bytes the committed artifacts
were produced from, and a disagreement means the code changed rather than the
data moving underneath it.

```bash
python analysis/10_manage_pins.py --check    # is every referenced dataset pinned?  (offline)
python analysis/10_manage_pins.py --verify   # do the pinned commits still resolve upstream?
python analysis/10_manage_pins.py --update   # move the pins; then re-run and review the diffs
```

`--update` is deliberately not part of the pipeline: moving a pin changes what
the analyses read, so it is a decision with the artifact diffs reviewed, not a
side effect of running the scripts. Setting `ESCAPE_RATIO_UNPINNED=1` fetches
the default branch instead, which is for checking whether upstream has moved and
produces results that must not be committed.

The AAV2 inputs are exempt because they are vendored under `data/aav/` (see
[`data/README.md`](data/README.md)); their provenance is fixed by being in this
repository.

## Layout

```
reproduce.ipynb    start here: every claim, beside the file it comes from
analysis/          the analysis scripts, in the order they are meant to be run
  common.py        shared helpers (pinned fetching, dataset access, diagnostics)
  pins.json        the commit each dataset is read at
  10_manage_pins.py           checks, verifies and updates those pins
  aav.py           access to the AAV2 scan, vendored so the case study stands alone
  results/         every number the manuscript cites, as JSON and as transcripts
data/aav/          the AAV2 inputs (see data/README.md for provenance)
manuscript/        manuscript.md and the pipeline that renders it
  make_figures.py             the main figures and Supplementary Figures S1 to S3
  make_tables.py              Tables 1 and 2 and Supplementary Tables S1 to S16
  make_graphical_abstract.py  the graphical abstract
  check_prose_numbers.py      flags prose numbers no artifact backs
  check_submission_ready.py   flags placeholders and missing sections
  build_paper.js              renders manuscript.docx
  render_pdf.ps1              renders manuscript.pdf from the .docx (WPS, else Word)
  figures/         generated PNGs and PDFs
  tables/          generated CSVs
```

## Data

The escape datasets are read directly from the repositories that publish them,
so this repository does not vendor or mirror anyone else's release. The AAV2
inputs are vendored because the source repository distributes processed tables
rather than raw reads, and re-downloading them on every run would make the case
study depend on a third party staying available. Provenance and licences are in
[`data/README.md`](data/README.md).

## What this repository does not contain

The AAV capsid design tool that the A20 case study grew out of is a separate
project and is not part of this paper; a reader looking for it should not expect
to find it here.

## Citation

See [`CITATION.cff`](CITATION.cff).

## Licence

Code is MIT; the manuscript text and figures are CC BY 4.0. See
[`LICENSE`](LICENSE).
