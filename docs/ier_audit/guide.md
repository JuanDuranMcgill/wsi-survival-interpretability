# The ier_audit guide

This guide is for people who want to audit their own model. It explains what the audit needs, how to prepare it,
what each of the six tests asks, and how to read the report. The [tutorial](tutorial.md) shows a full run on the
paper's data.

## What the audit needs

Every table has one row per patient and a `patient_id` column. Tables can be CSV or Parquet. A patient may be missing
from a feature or clinical table (a slide that failed, say), and the report warns about it. But no table may name a
patient who has no outcome.

**Outcomes** hold `time`, `event` (1 for an event, 0 for censored) and, if your cohort mixes groups such as cancer
types, `group`. With a group, every comparison between patients is made within a group.

**Risk scores** hold `risk`, the model's score for patients it was not trained on, such as out-of-bag or
cross-validated predictions. A higher score means an earlier event. With a `round` column, the scores are averaged per
patient.

**Coalition tables** feed check I. They tell the audit what the model does when tissue types are hidden. For each
training round, save one `.npz` file with the patients held out in that round:

- `patient_ids`, the n patients;
- `tissue_types`, the R tissue types;
- `coalition_risks`, a table of 2^R rows and n columns;
- `weights`, the weight the model gives each tissue type, if it has such weights. Leave the key out otherwise.

Each row of `coalition_risks` keeps some tissue types and hides the others. With two tissue types, tumour and
stroma, the table has four rows:

| Row | Bits | Tissue kept | Example risk for one patient |
|---|---|---|---|
| 0 | 00 | none | 0.0 |
| 1 | 01 | tumour | 0.6 |
| 2 | 10 | stroma | 0.2 |
| 3 | 11 | tumour and stroma, the model's usual score | 0.7 |

The numbers are made up. Write the row number in binary, and bit r (counted from the right, starting at 0) says
whether tissue type r is kept.

The audit turns such a table into Shapley values. A tissue type's Shapley value is the average change in the risk
score when it is added, over every combination of the others. Here tumour gets (0.6 + 0.5) / 2 = 0.55 and stroma
(0.2 + 0.1) / 2 = 0.15, and the two add up to the full score minus the empty one.

**Feature tables** feed check E, and check R when you mark them. Each is one family of named features. In the config,
`primary: true` makes a family count for check E's grade; other families are reported beside it. `explain_with`
joins a family with another for check E's second test, as the paper joined cell counts with tissue arrangement.
`control` names a feature known to be protective, such as immune cells in the tumour; the report says whether its
hazard ratio is below 1. `use_in_r: true` makes the family an arm of check R.

**The clinical table** feeds check R. Number columns are used as they are, and other columns are one-hot encoded.

## The config

Print the example config into a file, change its paths and settings, and run the audit with it.

```
ier-audit example-config > audit.yaml
ier-audit run audit.yaml --out ier_audit_out
```

Here is the example config. Paths are relative to the config file.

```yaml
# ier-audit run audit.yaml --out ier_audit_out
# Paths are relative to this file. Tables are CSV or Parquet with a patient_id column.

outcomes: outcomes.csv          # patient_id, time, event (1 = event, 0 = censored), optional group (e.g. cancer type)
risk: risk.csv                  # patient_id, risk (held-out); with a round column, averaged per patient

# Check I: one .npz per held-out round with arrays patient_ids (n), tissue_types (R), coalition_risks (2**R x n;
# row m = risks with the tissue types whose bit is set in m kept, bit r = tissue type r) and, if the model states
# them, weights (R). Leave out to skip check I.
rounds: rounds/round_*.npz

# Check E (and R's image arms): one table per family of named features.
families:
  - name: tissue                # tissue arrangement
    path: families/tissue.csv
    primary: true               # graded; alpha 0.05 is split over the primary families
    use_in_r: true              # also an arm of check R
  - name: hovernet              # cell counts
    path: families/hovernet.csv
    primary: true
    explain_with: tissue        # second question: fitted on these features together with tissue arrangement
    control: immune_density_tumour   # optional positive control, expected protective (HR < 1)
  - name: histoatlas
    path: families/histoatlas.csv
    primary: false              # reported beside the grade, same alpha

# Check R: clinical variables (numbers kept, other columns one-hot).
clinical: clinical.csv

# Any of the paper's defaults can be changed here; every change is listed in the report.
settings: {}
#  med3pa_runs: 200
#  cutoffs: [0.5, 0.7, 0.8, 0.9]
#  i_boot_B: 1000
```

## Building the coalition tables from your model

How to hide a tissue type depends on the model. In a multiple-instance model you can drop that type's tiles from the
bag. In a model that summarises each tissue type separately, you can set that summary to zero. Write a function that
scores patients with only some tissue types kept, and `coalition_table_from_function` calls it once per combination.

```python
import numpy as np
from ier_audit.inputs import coalition_table_from_function

types = ["tumour", "stroma", "immune"]

def score(patient_ids, kept):
    """Your model's risk for these patients, using only the tissue types in `kept`.
    my_model and held_out_ids below stand for your own model and patients."""
    return np.array([my_model.risk(p, tissue_types=kept) for p in patient_ids])

table = coalition_table_from_function(score, held_out_ids, types)
np.savez("rounds/round_000.npz", patient_ids=np.array(held_out_ids), tissue_types=np.array(types),
         coalition_risks=table, weights=np.array([0.5, 0.3, 0.2]))
```

With R tissue types the model is scored 2^R times per round, so 32 times for five types.

## The six tests

Each test gives a verdict for each of its settings. A row is graded Pass when every setting passes, Partly when some
do, and Fail when none do. The rules are the paper's and never change; the settings that differ from the paper's are
listed in the report.

**I, weights match use.** For each tissue type, the audit measures its share of what the model uses, that is, its share
of the size of the Shapley values of each patient's risk score, averaged over patients. The test passes when the
tissue weights and these shares rank the tissue types alike, with a Spearman correlation above 0 and an exact one-sided
permutation p below 0.05. With five tissue types only a correlation of 0.9 or more can pass. A model without tissue
weights skips this test.

**I, use matches outcome.** The audit also computes Shapley values on the C-index instead of the risk score. The
C-index measures how well the risk scores order the patients' outcomes, so these Shapley values say how much each
tissue type adds to ranking patients correctly. The test passes when the Spearman correlation between them and the shares of use is
above 0 and its 95% patient-bootstrap interval excludes 0.

**E, linked to outcome.** Each feature of a family goes into its own Cox model of the outcome, stratified by group (each
group keeps its own baseline risk), and the p-values are corrected with Benjamini-Hochberg within the family. A family passes when at least one feature
has a corrected q below its alpha, which is 0.05 split over the primary families. The row is graded on the primary
families.

**E, explains the risk.** A random forest predicts the risk score from a family's features, or from a family joined
with its `explain_with` family. The test passes when its R² on held-out patients is above the 95th percentile of the
same fit on risk scores shuffled within group.

**R, errors predictable.** Each patient gets an error, the share of their comparable pairs, within group, that the
model orders wrongly. At each cut-off, patients at or above that percentile of error count as ranked wrongly. On a
discovery set, MED3pa learns to pick them out from the arm's predictors (the clinical table or a feature family). The
test passes when its AUROC on the evaluation set is above 0.5 with p below 0.05 / 16. The 16 is a Bonferroni
correction over the 16 tests of the paper's first study (2 cancers, 2 predictor sets, 4 cut-offs), kept unchanged in
Study 2. Each cut-off and arm is one setting.

**R, differs in flagged groups.** MED3pa also names groups of patients, for example "age above 70 and stage 3". A
setting passes when at least one group found in at least 5% of runs has a C-index whose 95% bootstrap interval
excludes the C-index of all evaluation patients.

Beside each check R setting the report gives the same test on risk scores shuffled within group, a model with no
skill. It shows how often chance alone would pass, and it never changes the grade.

## Defaults

| Setting | Default | Meaning |
|---|---|---|
| `r_alpha` | 0.05 | Check R's significance level, split over `r_n_tests` tests. |
| `r_n_tests` | 16 | How many tests check R's significance level is split over: the 16 of the paper's first study. |
| `e_alpha_total` | 0.05 | Check E's significance level, split equally over the primary families. |
| `cutoffs` | 0.5, 0.7, 0.8, 0.9 | Check R's error cut-offs, as percentiles: a patient at or above one counts as ranked wrongly. One setting per cut-off and arm. |
| `med3pa_runs` | 200 | MED3pa runs per check R setting. |
| `test_size` | 0.3 | Check R: share of the discovery patients MED3pa holds out to test its error model. |
| `ref_size` | 0.25 | Check R: share of the remaining discovery patients MED3pa keeps as its reference set. |
| `disc_frac` | 0.6 | Check R: share of patients in the discovery set; the rest are the evaluation set. |
| `split_seed` | 20260908 | Seed of check R's discovery split and of check E's forest split. |
| `n_null` | 20 | Risk-score shuffles: check E's second test compares with this many fits on shuffled scores, and check R's comparison with shuffled scores uses this many. |
| `n_null_med3pa` | 3 | Check R: how many of those shuffles also go through MED3pa, for the groups test. |
| `null_med3pa_runs` | 20 | MED3pa runs per such shuffle. |
| `min_run_share` | 0.05 | Check R: a group counts when MED3pa finds it in at least this share of runs. |
| `group_boot` | 1000 | Check R: bootstrap resamples for each group's C-index interval. |
| `n_trees` | 500 | Check E: trees in the random forest of the second test. |
| `e_test_size` | 0.3 | Check E: share of patients held out to score that forest. |
| `e_null_seed` | 0 | Check E: seed of the risk-score shuffles. |
| `i_boot_B` | 1000 | Check I: patient bootstrap resamples for the second test's interval. |
| `i_boot_seed` | 20261112 | Check I: seed of that bootstrap. |
| `min_present` | 0.5 | A feature is used only when at least this share of patients have a value for it. |

Change any of them under `settings:` in the config. The report lists every change.

## Reading the report

`audit_report.md` opens with the number of patients, events and groups. Then comes one row per test: the check, the
test, its grade, its key number (a correlation, a count of features, an R² or an AUROC range) and how many settings
passed. The notes under the table hold what the grade leaves out: features dropped for missing values, the positive
control, families outside the grade, and the comparison with shuffled risk scores. Then come the settings changed
from the paper's, and any warnings about the inputs.

`audit_report.json` holds every number: the rows, the settings, a SHA-256 hash of each input, and the full results
of each check under `check_i`, `check_e` and `check_r`. When check R runs, `audit_report.partial.json` is written
first with checks I and E, so a crash during check R loses nothing else.

## Run times

Checks I and E take minutes. Check R takes hours. At the paper's settings, each arm (the clinical table or one
feature family) took 10 to 15 hours on our workstation for the paper's 6,705 patients with a risk score. Lower
`med3pa_runs` and use fewer `cutoffs` for a first look; the tutorial's quick config does this.
