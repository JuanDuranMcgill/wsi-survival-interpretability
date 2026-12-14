# Design: the `ier_audit` package (2026-12-14)

Status: written 2026-12-14, waiting for Juan's approval. Decisions marked **(Juan)** were his; **(call)** marks a choice made here that he can
overturn.

## Intent

The paper (AIIM, "Towards Trustworthy WSI Survival Analysis") says the IER audit "can be run on other survival models
for whole-slide images" given four inputs (Section "Running the audit on other models"), and that "the code for every
check is released". Today that claim is weak: the audit is research scripts, 19 of the 31 in `analysis/pancan/` have
our machines' paths written in (`/data/processed/juan/...`, `/home/sorkwos/...`), modules are glued with `sys.path`
edits, and the repo has no `pyproject.toml`. A reviewer who tries it on their own model gets stuck. The goal is a tool
another research group can install and run on its own model, on TCGA or on its own hospital's slides, and a release the
paper can cite.

Who it is for: researchers who have trained a whole-slide survival model (multiple-instance or tissue-type based) and
want to know whether its explanations hold up before claiming clinical use. They have a GPU and can request UNI-2 access
on Hugging Face **(Juan: "they should have a gpu. and request uni 2. thats fair")**.

## Goals

1. An installable Python package `ier_audit` (pip, from this repo) that runs checks I, E and R with the paper's pass
   rules and writes a report: per test pass / partly / fail with the numbers behind it (the layout of the paper's
   at-a-glance figure), as JSON plus a short readable summary.
2. Users bring what only they can produce: held-out risk scores, outcomes, and for check I the model's scores with
   tissue types hidden. **(Juan: option A)**
3. The tool computes the two primary biomarker families from slides, for any hospital's slides: tissue arrangement (the
   23 frozen features) and HoVer-Net cell counts (the 10 frozen features). One command, slides in, biomarker table out.
   **(Juan: "A plus biomarkers")**
4. A tutorial on public TCGA data that runs the full audit end to end and reproduces the paper's Study 2 verdicts.
5. The paper's numbers and the tool come from the same code: the package lives in this repo and regression tests check
   it against the paper's frozen results. **(Juan: approach 1)**
6. A tagged release with a Zenodo DOI, cited in the paper's Data availability statement.

## Non-goals

- Training or wrapping users' models. The audit needs only their outputs (and a scoring function for check I).
- HistoPLUS as a required step: it needs Owkin's approval, so it is an optional extra.
- HistoAtlas: it is a published table for TCGA slides only and cannot be computed on new slides. Users with TCGA slides
  can pass it in as an ordinary feature table.
- The texture (PyRadiomics) family: it failed in both studies and is not part of the recommended audit. Users can still
  pass any feature table to check E.
- A graphical interface or a web service.

## Anti-goals (would make this a failure even if it runs)

- Pass rules that differ from the paper's, or defaults that can be loosened silently. Any changed setting is written
  into the report.
- A package whose numbers drift from the paper's (Section "Reproducibility" below).
- Shipping gated weights (UNI-2, HistoPLUS) or patient-level data inside the repo.

## Inputs (what the user provides)

The four inputs the paper lists, as tables keyed by a patient id:

| Input | Needed by | Form |
|---|---|---|
| Held-out risk score per patient | I, E, R | `patient_id, risk` (optionally `round` for repeated held-out rounds; averaged per patient) |
| Outcome per patient | I, E, R | `patient_id, time, event`, optional `group` (e.g. cancer type) so that patients are compared only within a group, as in Study 2 |
| Features | E (and R's image arm) | one table per family, `patient_id` + named feature columns; families flagged primary or further |
| Clinical variables | R | `patient_id` + columns (age, sex, stage, grade, group); numeric or categorical |
| Scores with tissue types hidden | I only | either a coalition table per round (one risk per patient for each of the 2^R combinations of kept tissue types, plus the model's stated weight per tissue type), or a Python function `score(patient_ids, kept_tissue_types) -> risks` from which the tool builds that table |

The coalition-table form is what our own code already produces (`round_###_local.npz`: `coalition_risks` 2^R x n,
`phi_local` R x n; `analysis/pancan/check_i.py`), so the two current models (ours and ABMIL) fit without change.

## The checks (behaviour as in the paper; implementation moved, not rewritten)

- **Check I.** Exact Shapley values from the coalition table (`region_shapley.shapley_from_table`), each patient's
  share of what the model uses, the outcome-based Shapley values with the C-index as payoff (within group when groups
  are given), the patient bootstrap (`patient_bootstrap_shapley.run_cohort`), and the two questions with the rules of
  `analysis/pancan/verdicts.py` (`faithful`: rho > 0 and exact permutation p < 0.05; `prognostic`: rho > 0 and the
  bootstrap 95% interval excludes zero).
- **Check E.** First question: per feature a Cox model against the outcome (stratified by group when given),
  Benjamini-Hochberg within each family, features on fewer than half of the patients dropped, median fill, z-score; a
  family passes if any q < alpha, with alpha = 0.05 split over the primary families (0.025 for two), as in the paper.
  Second question: the surrogate forest (500 trees, 30% held out) to the risk score, against 20 shuffles of the risk
  within group, pass if above the 95th percentile (`check_e.surrogate`, `check_e_cell.explains`). Optional positive
  control: a named feature with an expected direction.
- **Check R.** Patient error from comparable pairs (within group), MED3pa profiles at the four cut-offs (median, 70th,
  80th, 90th) over 200 runs on a fixed 60/40 discovery/evaluation split, the no-skill reference of 20 shuffled risks,
  and the two rules (`r_predictable`: AUROC > 0.5 with permutation p < 0.05/16; `r_differs`: a group in at least 5% of
  runs whose bootstrap C-index interval excludes the overall value). Depends on `med3pa==1.0.4` (external package,
  `analysis/blca_clinical_linear_med3pa.py` wraps it).

## Biomarker extraction (slides in, table out)

One command, GPU, for the two primary families:
1. Tiling (256-pixel tiles at level 0, Otsu tissue mask, as `preprocessing/beast_runner/pancan_runner.py`) and UNI-2-h
   embeddings (user's own Hugging Face access).
2. Tissue map with our classifier head (`analysis/tissue/train_eval.load_classifier`, weights already in the repo:
   `results/pancan/tissue_classifier_weights_stroma.npz`; numpy only).
3. Tissue arrangement, the 23 frozen features (`analysis/pancan/info_kinds.slide_feature_dict`).
4. HoVer-Net cell counts in sampled windows, the 10 frozen features (`analysis/pancan/cells.py`,
   `cells_run.hovernet_cells` through TIAToolbox), batch size set from the GPU's memory (as `hv_batch`).
5. Optional: HistoPLUS cells (17 features) for users with access.
Output: one row per slide, plus a per-slide log of failures; resumable.

## Report

`audit_report.json` (every number, every setting, package version, input hashes) and `audit_report.md` (the at-a-glance
grid: pass / partly / fail per test with its key number). **(call)**

## Reproducibility against the paper

Regression tests run the package on the paper's Study 2 inputs (risk scores, coalition tables, biomarker tables) and
compare with the frozen results in `results/pancan/` (verdicts exactly, numbers to the printed precision). A small
synthetic dataset covers the fast unit tests. The paper's own scripts are later reduced to thin callers of the package.

## Approaches considered

1. **Package inside this repo, paper scripts become its users (chosen, Juan).** One code base, so the paper's numbers
   and the tool cannot drift; one tagged release carries the DOI. Cost: the repo keeps the paper's name and research
   clutter around the package.
2. A separate clean `ier-audit` repo. Tidiest for outsiders, but two copies of the statistics, and the paper's results
   would come from the other copy. Left for the later library paper.
3. Only removing hard-coded paths and adding a config file. Quickest, but still research scripts.

## Constraints

- Python 3.10+; CPU for the checks; GPU (CUDA) for extraction; memory-based batch sizes.
- Licences: UNI-2-h is gated (Mahmood Lab); HoVer-Net PanNuke weights come through TIAToolbox under their own licence;
  HistoPLUS is gated (Owkin); HistoAtlas is CC BY-NC. None are redistributed.
- No patient-level data in git (project rule). Example data for the tutorial is released separately (see open points).
- The current code imports torch, lifelines, MED3pa and openslide at module level in places; the package keeps heavy
  dependencies behind optional extras (`ier_audit[extract]`, `ier_audit[med3pa]`) so `pip install ier_audit` stays light.
  **(call)**

## Left to the builder

Internal module layout; how the MED3pa wrapper is isolated; the config format for the command line (YAML or TOML);
the synthetic test data; CI; documentation format. One known subtlety to keep as in the paper: `patient_error`
counts a pair as comparable only when one time is strictly shorter, while `cindex_within` also counts equal times
with a censored partner.

## Answers to the builder check (2026-12-14)

All marked **(call)**; Juan can overturn any of them.

- **Grades per row.** Each test is decided per setting by the frozen rules of `analysis/pancan/verdicts.py`. A row is
  Pass when every setting passes, Partly when some do, Fail when none do: the rule stated in the caption of the paper's
  at-a-glance figure. The no-skill reference (shuffled risk scores) is reported beside each check R setting and never
  changes the grade, as declared in `docs/PANCAN_AUDIT_NOTES.md` ("the pass rules are unchanged"). Check E's first
  question is graded on the primary families (the paper's figure since 2026-12-14); further families are reported
  beside.
- **Check R settings.** Default arms: clinical variables, plus each feature family the user names for R (the
  extraction command offers tissue arrangement). Defaults are the paper's: cut-offs at the median and 70th, 80th and 90th
  percentiles, 200 MED3pa runs, 60/40 split with seed 20260908, alpha 0.05/16 for predictability. Every setting that
  differs from these defaults is listed in the report.
- **Reference run.** The paper's Study 2 main model, `runs_audit/stroma/ours/full_rw1e-2` (the glance figure's "7 of 12"
  comes from it).
- **Study 1.** The package implements Study 2's procedure only. Study 1's scripts stay as they are, as the record of
  the paper's Study 1; the regression tests target Study 2.
- **Attention models and check I.** The first question (weights against what the model uses) runs only for models that
  state a weight per tissue type, as in the paper (Study 2 did not run it for ABMIL "because ABMIL has no tissue-type
  weights"). The second question (what the model uses against the outcome) runs for any model that gives a coalition
  table. The extraction command writes the tile-level tissue map (tile coordinates and one of the five tissue types per
  tile, documented format), so users can hide tissue types in their own model with our map.
- **Check E second question.** As in Study 2: one forest per set, each cell family joined with tissue arrangement, any
  other family alone; graded (held-out R2 above the 95th percentile of 20 within-group shuffles) and reported as its own
  row. Further families use the same alpha as the primary ones (0.025 for two primary families), as the paper did for
  HistoPLUS and HistoAtlas.
- **Tutorial.** Starts from released per-patient inputs for the 6,937 Study 2 patients (risk scores, coalition tables,
  biomarker tables) and reproduces the Study 2 grades; a second short section runs the extraction on two public TCGA
  slides to show slides in, table out. Regression tests download the same released inputs.

## Decided by Juan (2026-12-14)

1. **Example data on Zenodo** (with its own DOI, cited in the paper). Per-patient risk scores, coalition tables and
   biomarker tables for the Study 2 patients; HistoAtlas-derived columns keep HistoAtlas's CC BY-NC licence, the rest
   CC BY 4.0 **(call)**. Nothing per-patient goes in git.
2. **Code licence: MIT.** (To check with McGill or the lab whether they require another licence.)
