# Data

## Escape datasets (pinned, not vendored)

The escape datasets analysed here are read from the repositories that publish
them rather than copied into this repository. They live in the `dms-vep` GitHub
organisation; each publishes, per selection, a file containing the numerator, the
denominator and the derived escape value.

Vendoring them would mean mirroring someone else's release and keeping it in step
with theirs. What this repository does instead is **pin** them: `pins.json`
records the commit each dataset is read at, and every fetch resolves through it,
so the analyses read the same bytes whenever they run.

| | |
|---|---|
| `../analysis/pins.json` | the commit each dataset is read at |
| `../analysis/10_manage_pins.py --check` | is every referenced dataset pinned? (offline) |
| `../analysis/10_manage_pins.py --verify` | do the pinned commits still resolve upstream? |
| `../analysis/10_manage_pins.py --update` | move the pins (then re-run and review the diffs) |

`--update` is deliberately not part of the pipeline: moving a pin changes what the
analyses read, so the artifact diffs have to be reviewed rather than discovered.

Setting `ESCAPE_RATIO_UNPINNED=1` fetches the default branch instead. That is for
asking whether upstream has moved; the results are not reproducible and must not
be committed.

## AAV2 inputs (vendored)

These are here because the source repository distributes processed tables rather
than raw sequencing reads, and because the case study should not break if a
third party moves a file. Being in this repository is what fixes their
provenance, so they need no entry in `pins.json`.

| File | Origin |
|---|---|
| `aav_antibody_all.csv.gz` | `churchlab/AAV_fitness_landscape`, `data/dataframes/` |
| `aav_packaging_all.csv.gz` | same |
| `aav_thermostability_all.csv.gz` | same |
| `AAV_protein_alignment.phy` | same, `data/meta/` — the paper's 18-serotype protein alignment |
| `1LP3.pdb` | RCSB PDB — the AAV2 capsid structure |

The deep mutational scan these tables come from is Ogden et al., *Science* 366,
1139–1143 (2019), and the underlying sequencing data are GEO series GSE139657.

The sample titles in GSE139657 are what establish that `aav_antibody_all.csv.gz`
contains two *independent A20 selections* — `antibody_A20_AAV_rep_1` and
`antibody_A20_AAV_rep_2` — which is what makes the replicate analysis of the A20
endpoint possible at all. The CSV itself does not label them; both columns are
named `count`, so pandas renames the second.

### Derived files

| File | How it was produced |
|---|---|
| `numbering_map.csv` | Maps the PDB numbering of 1LP3 (80–598) onto VP1 numbering (217–735) by exact substring match of the structural construct in the DMS wild-type sequence, with every mapped position checked against the DMS wild type. |
| `fitness_packaging.csv` | The packaging fitness of each substitution in the scan, from the same source repository. |
| `escape_fitness.csv` | The A20 escape selection of each substitution, computed as antibody frequency over packaging frequency, wild-type normalised. |
| `residue_sasa.csv` | Per-residue solvent accessibility of 1LP3 chain A, computed with FreeSASA. |

### A note on the structure

`1LP3.pdb` is a real AAV2 capsid. The AAV9 structure (3UX1) is sometimes labelled
AAV2 in circulation; the two are distinguishable by sequence identity (about
80 % between serotypes, 100 % within one) and the analyses here use 1LP3
throughout.
