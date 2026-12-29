# Analysis

Run in order. Each script writes `results/<name>.json` and `results/<name>.txt`;
the manuscript pipeline reads only those files.

| Script | Question it answers |
|---|---|
| `01_find_multilibrary_datasets.py` | Which published repositories made the same selection in two independently constructed libraries — an antibody or a serum in most cases? Only those can support a reproducibility test. The screen looks for a library token in the file names plus the same condition appearing under two libraries — not merely the presence of "Lib" in a filename. It matches the condition name and nothing else, so a receptor, a pH challenge or an MHC-II binding selection with the same structure is picked up too. |
| `02_sweep_diagnostic.py` | How much of the numerator's variance does the denominator explain, and how does that vary with selection strength? Computed barcode by barcode, the level at which the pipeline publishes `prob_escape`. |
| `03_replicate_test.py` | Does the ratio keep what its numerator knew? Compares, for the same selection in two libraries, the agreement of the ratio with the agreement of the numerator. Computed at the variant level, after the pipeline's averaging. Writes every screened row to `replicate_multi_all.json` and the primary roster — the de-duplicated antibody and serum selections, 66 conditions across 19 repositories, chosen by the rules in `roster.py` — to `replicate_multi.json`; `roster_counts.json` records how one becomes the other. One repository counts as one dataset; see the fourth point below. |
| `04_fitted_escape.py` | Does the pipeline's own curve-fitted escape estimate recover the loss? |
| `05_top_candidates.py` | Does the top of a published escape map replicate between libraries, and what sits there? |
| `06_candidate_turnover.py` | Does the treatment of the denominator change which top-25 candidates you would pick? |
| `07_aav_ratio_artifact.py` | The AAV2 A20 endpoint taken apart into its two measurements, including what the division does to the disagreement between its two replicate selections, and the packaging fitness of the positions each rule selects. |
| `08_grouped_statistics.py` | Is the replicate-test trend a pseudoreplicated one? Pooled over conditions, one point per repository, within repositories, with the numerator's agreement partialled out, and with one virus family removed at a time — all on the primary roster. |
| `10_manage_pins.py` | Creates, checks and refreshes `pins.json`, the commit each dataset is read at. Kept apart from the analyses on purpose: moving a pin changes what they read. |
| `11_excess_coupling.py` | Does *excess* coupling — the library-specific part — predict the cost, or is coupling itself enough? On the primary roster. |
| `12_aav_control_substitution.py` | Would an independently measured control be a better denominator? Placebo arms on the AAV2 A20 endpoint. |
| `13_position_ranking.py` | Does ranking positions rather than variants recover a usable tail, and does what it recovers recall the annotated epitope? |
| `14_zero_count_sensitivity.py` | Do the diagnostic and the replicate-test trend survive the zero counts the default rule drops? The sweep and the replicate test under five treatments of zero counts; the replicate test on the 66 primary pairs, re-read from the files the committed run used. |
| `15_top_of_list_recheck.py` | Is the 0-of-25 head overlap an artefact — of the universe ranked, of ties at the cut, of unmatched selection strength, of list length — and which rule for the ratio recovers the head, for which antibodies? |
| `16_published_column.py` | What does the published `prob_escape` column hold? The cap at one, the constant behind the uncensored ratio, and how the pipeline's fitted value relates to the raw ratio of its own files. |
| `17_roster_sensitivity.py` | Does the replicate-test trend depend on how the roster is counted? The statistics of `08` under four rosters — the previous 77-row one, the same de-duplicated, the antibody and serum rows before de-duplication, and the primary roster — each grouped by repository and by library pair. On the primary roster, grouped by repository, it reproduces `08` to the last digit. Reads `replicate_multi_all.json` and the file cache, and refuses the network. |
| `18_depletion_and_strength.py` | Is the trend riding on the pairing, or on how depleted the library is? The file pairs are matched on median count, not depletion, and *R*² falls as a library is more depleted. The trend is recomputed on the conditions whose two files differ in depletion by at most 0.15 and 0.10 and with the difference as a covariate; and *R*² is set against the mean depletion of the two files as a predictor, by partial correlation, on ranks and within repository. It has to reproduce `08` on the full roster before it reports a subset. Reads artifacts only and refuses the network. |

`common.py` holds the shared HTTP-with-retries helper, dataset access and the
offline switch described under *Results*. `roster.py` holds the primary-roster
rules shared by `03` and `17`. `aav.py` holds the AAV2 data access,
vendored so the case study runs without the separate AAV design tool the work
grew out of.

## Four things worth knowing before reading the results

**Selection strength has to be matched, or the comparison measures the
mismatch.** Two libraries of the same antibody at very different antibody
concentrations are not replicates of each other. Script `03` selects, for each
condition, the pair of files whose median counts are closest in log space.

**The obvious reading of a bad answer can be wrong.** Finding that the top-ranked
escaped variants have small denominators is *not* by itself evidence of a
problem: a variant rare in the input library and strongly enriched by antibody
selection is what a good escaper looks like. The two explanations are separated
by replication, which is why `05` exists and why `02` alone is not enough.

**A zero count is information, and the default rule drops it.** `02`–`06` keep
a count only when both counts are positive — a barcode in `02`, a variant with
both summed counts positive in the others. In the sweep that removes a median of
42.2 % of the barcodes of a file (13.5 % with no antibody reads, 4.2 % with no
control reads, 16.8 % with neither). That is
the rule a logarithm of the ratio imposes, not the pipelines' own: they keep
every barcode, assign 1 to one with antibody reads and no
control reads, 0 to the reverse, leave one with no reads undefined, and cap the
published column at one. Scripts `14` to `16` exist because of that gap. `14`
repeats the sweep and the replicate test under five treatments of zero counts;
`15` redoes the head comparison on the default rule and on matched pairs of
files; `16` reads every `prob_escape.csv` and establishes what the column is.
The sweep in `02` and `14` is at the barcode level, the replicate test and the
head comparison at the variant level — the two are not mixed within an artifact.

**A dataset in the roster is a repository, and the primary roster is a choice.**
An audit of 2026-12-21 found three things about the screened rows, and the
author decided how each is handled; `03` applies the decision and
`17_roster_sensitivity.py` measures what each part of it is worth, from
`replicate_multi_all.json` alone. The numbers below are its. (a) Several
repositories publish different antibody panels assayed on the same two libraries
— the barcode sets are identical, 0.908 for the Nipah RBP pair — so the 22
repositories are 9 library pairs, and the 19 of the primary roster are 8. The
clustering statistics stay at the repository level: on the primary roster the
repository-level correlation is ρ = −0.851 (permutation p = 5 × 10⁻⁵); grouped by
library pair instead it is −0.810 (p = 0.024), with a within-pair slope of
−0.576 (p = 8 × 10⁻¹¹). On the previous 77-row roster the pair-level
correlation was −0.650 (p = 0.068), which is why the roster matters. (b) One
antibody selection, `240216-A43-10.4`, was published under two repositories and
entered twice; the second copy is dropped. (c) Ten of the 77 usable rows are not
antibody or serum selections but ACE2 binding, pH stability, MHC-II binding or
HA binding; they are kept out. That leaves 66 conditions across 19 repositories:
pooled ρ −0.770, repository-level ρ −0.851, within-repository slope −0.725. The
sign of the pooled, group-level and within-group statistic is negative in all
24 cells of `17`; the group-level permutation test is below 0.05 in 6 of the 8
cells and not in the two all-selection rosters grouped by library pair.

## Results

`results/` holds the outputs the manuscript was written against. They are
committed so that the figures and tables can be regenerated without re-running
the downloads, which take roughly half an hour.

`14`, `15` and `16` re-read the same pinned files as the committed artifacts.
Once the cache is warm, run them with `ESCAPE_RATIO_OFFLINE=1` (`common.py`
then refuses the network): a file that is not already on disk is an error rather
than a download, so a miss means the selection drifted rather than that the
network was down. Each of the three records in its artifact how many files the
run read off the network; a re-run should say zero.

`17` reads `replicate_multi_all.json` and, to establish what was selected in each
condition and which repositories share a library, the pinned trees and the file
cache. It refuses the network whatever the environment says, and says in its
transcript when the cache was too cold to make either check.

`18` reads `replicate_multi.json`, `grouped_statistics.json` and the
per-condition depletion that `14` stored from the same files. It re-reads no
concentration file, so it runs in seconds, and it stops if the full roster does
not reproduce `08`: a subset can only be read against a trend that is the same
trend.
