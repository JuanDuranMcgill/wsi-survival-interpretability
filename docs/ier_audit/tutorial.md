# Tutorial: rerun the audit of the paper's Study 2

In Study 2 of the paper, a survival model was trained on whole-slide images of TCGA patients with one of 17
carcinomas, and then audited. This tutorial runs that audit again from the released per-patient numbers. You need
neither the slides nor the model. A quick run takes about an hour and checks that everything works; the full run
gives the paper's six grades.

## 1. Install

Check R needs Python 3.12 or newer.

```
pip install "ier-audit[med3pa] @ git+https://github.com/JuanDuranMcgill/wsi-survival-interpretability"
```

## 2. Download the data

```
ier-audit download-example ier_example
```

This downloads about 9 MB from Zenodo, checks every file and unpacks them into
`ier_example/ier_audit_example_study2/`. Its `DATA_README.md` describes every file and column. (Until the data is
published on Zenodo, this command only says so and stops; this step works once it is.)

The folder holds the outcomes, the model's held-out risk scores, one coalition table per training round, three
feature tables, a clinical table, and two configs. The feature tables are tissue arrangement, cell counts from
HoVer-Net (a model that finds and types cell nuclei), and HistoAtlas (a public table of whole-slide features). `config.yaml` uses the paper's settings. `config_quick.yaml` keeps checks I and E exact and makes check R
smaller: 20 MED3pa runs instead of 200, and the median error cut-off only.

## 3. The quick run

```
ier-audit run ier_example/ier_audit_example_study2/config_quick.yaml --out quick_out
```

It prints the report and writes `quick_out/audit_report.md` and `quick_out/audit_report.json`. Checks I and E take a
few minutes; check R, with three arms (the clinical table, tissue arrangement and HistoAtlas), takes the rest of the
hour. The report lists the four check R settings you changed.

## Expected results

Checks I and E give exactly the paper's numbers, in both runs. The last column says where each number sits in
`audit_report.json`.

| Test | Number | Value | In `audit_report.json` |
|---|---|---|---|
| I, weights match use | Spearman correlation | 0.90 | `check_i.faithful.rho` |
| I, weights match use | permutation p | 0.042 | `check_i.faithful.p` |
| I, use matches outcome | Spearman correlation | 0.70 | `check_i.prognostic.rho` |
| I, use matches outcome | 95% interval, low end | 0.50 | `check_i.prognostic.ci95.0` |
| I, use matches outcome | 95% interval, high end | 1.00 | `check_i.prognostic.ci95.1` |
| E, linked to outcome | tissue arrangement: features tested | 23 | `check_e.linked.tissue.n_tested` |
| E, linked to outcome | tissue arrangement: features linked | 11 | `check_e.linked.tissue.n_linked` |
| E, linked to outcome | HoVer-Net: features tested | 10 | `check_e.linked.hovernet.n_tested` |
| E, linked to outcome | HoVer-Net: features linked | 5 | `check_e.linked.hovernet.n_linked` |
| E, linked to outcome | HistoAtlas (not graded): features tested | 37 | `check_e.linked.histoatlas.n_tested` |
| E, linked to outcome | HistoAtlas (not graded): features linked | 11 | `check_e.linked.histoatlas.n_linked` |
| E, explains the risk | HoVer-Net with tissue arrangement: held-out R² | 0.29 | `check_e.explains.hovernet+tissue.test_r2` |
| E, explains the risk | the same on shuffled scores, 95th percentile | -0.01 | `check_e.explains.hovernet+tissue.null_r2_p95` |
| E, explains the risk | HistoAtlas: held-out R² | 0.26 | `check_e.explains.histoatlas.test_r2` |
| E, explains the risk | the same on shuffled scores, 95th percentile | -0.01 | `check_e.explains.histoatlas.null_r2_p95` |

All four rows of checks I and E pass. Check R's numbers in the quick run are not the paper's, because it uses fewer
MED3pa runs and one cut-off. On our workstation the quick run took 57 minutes, and both check R tests passed in all
three of its settings (the median cut-off for each arm), with AUROCs from 0.59 to 0.61.

## The full run

```
ier-audit run ier_example/ier_audit_example_study2/config.yaml --out full_out
```

This uses the paper's settings: four error cut-offs (the 50th, 70th, 80th and 90th percentiles) for each of the three
arms, 200 MED3pa runs each. On our workstation each arm took 10 to 15 hours, so plan for about two days. The report
gives the paper's grades.

| Test | Grade |
|---|---|
| I, weights match use | Pass |
| I, use matches outcome | Pass |
| E, linked to outcome (primary families) | Pass |
| E, explains the risk | Pass |
| R, errors predictable | Pass |
| R, differs in flagged groups | Partly |

Check R has 12 settings (4 cut-offs for each of 3 arms). The first test passes in all 12, so it is graded Pass. The
second passes in 7 of the 12, so it is graded Partly.

## Next

To audit your own model, see the [guide](guide.md).
