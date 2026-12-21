# The IER audit of whole-slide survival models

This repository holds the code of the paper "Towards Trustworthy Explanations of Whole-Slide Image Survival Models:
The IER Audit" (Duran, Saieg, St-Jean, Enger and Vallières; manuscript in preparation). It also holds `ier_audit`, a
Python package that runs the paper's audit on any survival model built on whole-slide images.

A model of this kind reads a patient's tissue slide and gives a risk score. Its explanations say which tissue types
drive that score. The audit asks whether those explanations can be trusted, with three checks.

- **I, interpretability.** Does the model use each tissue type as much as its weights say, and does what it uses
  match what predicts the outcome?
- **E, explainability.** Are features a pathologist can name, such as tissue arrangement and cell counts, linked to
  the outcome, and do they explain the risk scores?
- **R, reliability.** Can the patients the model ranks wrongly be picked out in advance, and does the model work
  differently for them?

Each check has two tests, so the report has six rows. Each row is graded Pass, Partly or Fail with the paper's rules,
which the [guide](docs/ier_audit/guide.md) explains.

## Audit your own model

The package needs Python 3.10 or newer. Check R uses MED3pa, a method that learns which patients a model is likely
to get wrong and describes them as groups. MED3pa needs Python 3.12 or newer; on older Python the audit runs checks
I and E and says that check R was skipped.

```
pip install "ier-audit[med3pa] @ git+https://github.com/JuanDuranMcgill/wsi-survival-interpretability"
```

The audit reads tables with one row per patient (CSV or Parquet, with a `patient_id` column).

| Input | What it holds | Used by |
|---|---|---|
| Outcomes | Follow-up time, event (1) or censoring (0), and an optional group such as the cancer type | All checks |
| Risk scores | The model's risk score for each patient, from patients it was not trained on | All checks |
| Coalition tables | One file per training round: the risk score with every combination of tissue types hidden, and the model's tissue weights if it has them (the guide shows an example) | I |
| Feature tables | One table per family of named features, such as tissue arrangement or cell counts | E, and R if you ask |
| Clinical table | Clinical variables such as age and stage | R |

Print the example config, change its paths to your files, and run the audit.

```
ier-audit example-config > audit.yaml
ier-audit run audit.yaml --out ier_audit_out
```

The run writes `audit_report.md`, the six graded rows, and `audit_report.json`, every number behind them. The
[guide](docs/ier_audit/guide.md) explains each input, how to build the coalition tables from your model, the six
tests and their rules, the settings, and how to read the report.

## Reproduce the paper

The [tutorial](docs/ier_audit/tutorial.md) downloads the per-patient numbers of the paper's Study 2 (TCGA, 17
carcinoma types) and runs the audit on them: first a quick run of about an hour, then the full run, which gives the
paper's grades. The scripts behind the paper's other results are in `analysis/`. The pipeline of the paper's first
study is described in [docs/STUDY1_PIPELINE.md](docs/STUDY1_PIPELINE.md).

## Folders

| Folder | What is in it |
|---|---|
| `ier_audit/` | The audit package |
| `tests/` | Tests of the package (`tests/ier_audit_tests/`) and of the paper's analysis code |
| `docs/` | The guide and tutorial, and the paper's working notes |
| `analysis/` | The paper's analysis scripts; `analysis/pancan/` is Study 2 |
| `preprocessing/` | Tiling, tissue labels and tile embeddings for the slides |
| `model/` | Study 1's survival models |
| `results/` | Summary results behind the paper's numbers |
| `paper_figures/`, `visualization/` | The paper's figures and the scripts that draw them |
| `scripts/` | Export of the paper's inputs for the package, and the example-data bundle |
| `slurm/`, `envs/` | Job scripts and environment notes for the computing clusters used |

## How to cite

Please cite the paper. Citation files, and DOIs for the package and for the example data, come with the first
release.

## Licence

The code is under the MIT licence ([LICENSE](LICENSE)). The example data on Zenodo has its own licence, CC BY-NC 4.0,
described in its `DATA_README.md`.
