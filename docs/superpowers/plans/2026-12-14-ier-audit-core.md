# ier_audit core (checks I, E, R and the report) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An installable `ier_audit` package in this repo that runs the paper's checks I, E and R on a user's
held-out risk scores, outcomes, coalition tables and feature tables, and writes a graded report.

**Architecture:** A top-level `ier_audit/` package beside `analysis/`. The model-independent code already used for
the paper (Shapley from a coalition table, the patient bootstrap, within-group C-index, Cox + Benjamini-Hochberg, the
surrogate forest, the MED3pa runner, the frozen rules) is moved into it unchanged in behaviour, with no machine paths;
equivalence tests pin it to the existing functions. `analysis/pancan/verdicts.py` becomes a re-export so the paper's
scripts keep working. This is plan 1 of 3: plan 2 is the slides-to-biomarkers command (`ier_audit[extract]`), plan 3
the Zenodo data release, tutorial and DOI.

**Tech Stack:** Python 3.10+, numpy, pandas, scipy, scikit-learn, lifelines, PyYAML; optional `med3pa==1.0.4`;
pytest.

**Spec:** `docs/superpowers/specs/2026-12-14-ier-audit-package-design.md`

## Global Constraints

- Package import name `ier_audit`, distribution name `ier-audit`, version `0.1.0`, licence MIT, `python_requires >=3.10`.
- Pass rules are the paper's frozen rules (`analysis/pancan/verdicts.py`); every setting that differs from the defaults
  is listed in the report.
- Defaults (copied from the paper's code): Bonferroni divisor 16 and alpha 0.05 for check R predictability; check E
  alpha 0.05 split over the primary families (0.025 for two); check R cut-offs 0.5, 0.7, 0.8, 0.9; 200 MED3pa runs;
  test size 0.3, reference size 0.25, discovery fraction 0.6, split seed 20260908; 20 no-skill shuffles, MED3pa on 3
  of them with 20 runs each; recurring group = at least 5% of runs; group C-index bootstrap 1,000; surrogate forest 500
  trees, 30% held out, 20 shuffles, null seed 0; check I patient bootstrap B = 1,000, seed 20261112; features present on
  fewer than half of the patients dropped.
- Row grades: Pass when every setting passes, Partly when some do, Fail when none do. The no-skill reference is reported
  beside check R and never changes a grade.
- Heavy dependencies stay optional: `pip install ier-audit` must not need torch, MED3pa or openslide.
- No patient-level data in git. The Study 2 reference inputs live outside the repo (env var `IER_AUDIT_REFERENCE_DIR`).
- The paper's scripts in `analysis/` must keep working on the Beast (env audit): run their existing tests after each
  task that touches them.
- Test command: `python -m pytest tests/ier_audit -q` from the repo root.

## Review Focus

1. Patient ids that do not match across the risk, outcome, feature and coalition tables: a clear error naming how many
   ids are missing from which table, never a silent inner join. Test in Task 4.
2. A group with a single patient or no event (no comparable pair inside it): the C-index and patient error ignore it,
   and the report lists such groups. Test in Task 3.
3. A feature column that is all missing or constant: dropped before the Cox fits and listed in the report. Test in
   Task 6.
4. A coalition table whose shape is not 2^R x n, or a tissue-type list in another order than the table's bits: a
   validation error that states the bit order (bit r set = tissue type r kept). Test in Task 4.
5. MED3pa not installed: check R is reported as "not run: install ier-audit[med3pa]" and checks I and E still run.
   Test in Task 8.

---

### Task 1: Package skeleton

**Files:**
- Create: `pyproject.toml`, `LICENSE`, `ier_audit/__init__.py`, `tests/ier_audit/__init__.py`,
  `tests/ier_audit/test_package.py`

**Interfaces:**
- Produces: `ier_audit.__version__ == "0.1.0"`.

- [ ] **Step 1: Write the failing test**

```python
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10: tomli is in the dev extra
    import tomli as tomllib
def test_package_imports_with_version():
    import ier_audit
    assert ier_audit.__version__ == "0.1.0"
def test_only_ier_audit_is_packaged():
    cfg = tomllib.load(open("pyproject.toml", "rb"))
    assert cfg["project"]["name"] == "ier-audit"
    assert cfg["project"]["license"]["text"] == "MIT"
    assert cfg["tool"]["setuptools"]["packages"]["find"]["include"] == ["ier_audit*"]
    assert "med3pa==1.0.4" in cfg["project"]["optional-dependencies"]["med3pa"]
```

- [ ] **Step 2: Run it and see it fail** — `python -m pytest tests/ier_audit/test_package.py -q` → ModuleNotFoundError.
- [ ] **Step 3: Write `pyproject.toml`** (setuptools; dependencies numpy, pandas, scipy, scikit-learn, lifelines,
  pyyaml; extras `med3pa = ["med3pa==1.0.4"]`, `dev = ["pytest", "tomli; python_version < '3.11'"]`; console script `ier-audit = "ier_audit.cli:main"`),
  `LICENSE` (MIT, "Copyright (c) 2026 Juan Felipe Duran"), and `ier_audit/__init__.py` with `__version__`.
- [ ] **Step 4: Run it and see it pass**; also `pip install -e .` succeeds and `python -c "import analysis"` is not
  affected.
- [ ] **Step 5: Commit** — `git commit -m "ier_audit: package skeleton (MIT, 0.1.0)"`.

### Task 2: Frozen rules and grades

**Files:**
- Create: `ier_audit/rules.py`, `tests/ier_audit/test_rules.py`
- Modify: `analysis/pancan/verdicts.py` (becomes `from ier_audit.rules import *` plus its existing names)

**Interfaces:**
- Produces: `DEFAULTS: dict` (every value in Global Constraints, keys `r_alpha, r_n_tests, e_alpha_total,
  cutoffs, med3pa_runs, test_size, ref_size, disc_frac, split_seed, n_null, n_null_med3pa, null_med3pa_runs,
  min_run_share, group_boot, n_trees, e_test_size, e_null_seed, i_boot_B, i_boot_seed, min_present`);
  `faithful(weights, local_share, alpha=0.05) -> dict`, `prognostic(rho, ci95) -> bool`,
  `family_passes(q, alpha) -> bool`, `r_predictable(auroc, perm_p, n_tests=16, alpha=0.05) -> bool`,
  `r_differs(profiles, cohort_c, min_run_share=0.05) -> bool`, `explains(r2, null_r2) -> bool`,
  `grade(verdicts: list[bool]) -> Literal["pass","partly","fail"]`, `changed_settings(settings: dict) -> dict`.

- [ ] **Step 1: Write the failing tests**

```python
from ier_audit.rules import DEFAULTS, faithful, grade, r_predictable, family_passes, changed_settings
def test_faithful_with_five_types_needs_rho_090():
    assert faithful([5, 4, 3, 2, 1], [5, 4, 3, 1, 2])["pass"]          # rho 0.9, p 5/120
    assert not faithful([5, 4, 3, 2, 1], [5, 4, 2, 1, 3])["pass"]      # rho 0.8
def test_bonferroni_over_16():
    assert r_predictable(0.6, 0.05 / 16 - 1e-9) and not r_predictable(0.6, 0.05 / 16 + 1e-9)
def test_grades():
    assert grade([True, True]) == "pass" and grade([True, False]) == "partly" and grade([False]) == "fail"
def test_family_alpha_split():
    assert family_passes([0.02, 0.9], 0.025) and not family_passes([0.03], 0.025)
def test_changed_settings_lists_only_differences():
    assert changed_settings({**DEFAULTS, "med3pa_runs": 50}) == {"med3pa_runs": {"default": 200, "used": 50}}
def test_paper_scripts_still_import_the_rules():
    from analysis.pancan import verdicts
    assert verdicts.r_predictable is r_predictable
```

- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement** by moving the bodies of `verdicts.py` unchanged; add `DEFAULTS`, `family_passes`,
  `explains` (= `check_e_cell.explains`), `grade`, `changed_settings`.
- [ ] **Step 4: Run** `python -m pytest tests/ier_audit/test_rules.py tests/test_pancan_verdicts.py -q` → all pass.
- [ ] **Step 5: Commit** — `"ier_audit: frozen rules, defaults and row grades"`.

### Task 3: Statistics (C-index, patient error, Benjamini-Hochberg)

**Files:**
- Create: `ier_audit/stats.py`, `tests/ier_audit/test_stats.py`

**Interfaces:**
- Produces: `comparable(times, events, groups=None) -> np.ndarray (n,n) float32` (as
  `patient_bootstrap_shapley.comparable`, times same-group when groups given), `cindex(times, events, risk,
  groups=None) -> float`, `patient_error(times, events, risk, groups=None) -> tuple[np.ndarray, np.ndarray]`
  (error, number of comparable pairs; as `metrics.patient_error_within`), `bh_fdr(p) -> np.ndarray`,
  `groups_without_pairs(times, events, groups) -> list[str]`.

- [ ] **Step 1: Write the failing tests** — `cindex` equals `analysis.pancan.metrics.cindex_within` and
  `patient_error` equals `patient_error_within` on 3 random seeds (n = 60, 3 groups); `bh_fdr` equals
  `analysis.pathomic_vs_survival.bh_fdr`; a hand case `cindex([1,2,3],[1,1,0],[3,2,1]) == 1.0`; a group with one
  patient is listed by `groups_without_pairs` and does not change `cindex` (Review Focus 2).
- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement** by porting the existing bodies (keep the strict `ti < tj` rule of `patient_error` and the
  tie rule of `comparable` exactly as they are).
- [ ] **Step 4: Run** → pass.
- [ ] **Step 5: Commit** — `"ier_audit: C-index, patient error and BH, equal to the paper's"`.

### Task 4: Inputs and validation

**Files:**
- Create: `ier_audit/inputs.py`, `tests/ier_audit/test_inputs.py`, `tests/ier_audit/synthetic.py` (fixture builder)

**Interfaces:**
- Consumes: none.
- Produces: dataclasses `Outcomes(patient_id, time, event, group=None)`, `Risk(patient_id, risk)`,
  `CoalitionRound(tissue_types: list[str], patient_ids: np.ndarray, coalition_risks: np.ndarray (2**R, n),
  weights: np.ndarray | None)`, `FeatureFamily(name: str, table: pd.DataFrame, primary: bool, use_in_r: bool)`,
  `AuditInputs(outcomes, risk, rounds: list[CoalitionRound] = [], families: list[FeatureFamily] = [],
  clinical: pd.DataFrame | None = None)`; `AuditInputs.validate() -> list[str]` (warnings) raising `InputError`;
  `coalition_table_from_function(score, patient_ids, tissue_types) -> np.ndarray` (calls
  `score(patient_ids, kept_tissue_types: list[str])` for each of the 2^R masks, bit r set = type r kept);
  `load_inputs(config: dict, base_dir: Path) -> AuditInputs` (CSV/Parquet tables, coalition rounds as `.npz` with keys
  `patient_ids, coalition_risks, tissue_types, weights`).
  `synthetic.make_inputs(n=200, R=4, groups=2, seed=0, planted=0) -> AuditInputs` (tissue type `planted` drives both
  risk and outcome).

- [ ] **Step 1: Write the failing tests** — risk ids missing from outcomes raise `InputError` whose message names the
  count and the table (Review Focus 1); events not in {0,1} raise; a coalition table of shape (2**R-1, n) raises with
  "bit r set = tissue type r kept" in the message (Review Focus 4); `coalition_table_from_function` with a score that
  sums kept types' values reproduces a known 8 x n table for R = 3; `make_inputs` validates with no warnings.
- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → pass.
- [ ] **Step 5: Commit** — `"ier_audit: inputs, validation and synthetic fixture"`.

### Task 5: Check I

**Files:**
- Create: `ier_audit/check_i.py`, `tests/ier_audit/test_check_i.py`

**Interfaces:**
- Consumes: `stats.comparable`, `rules.faithful/prognostic/grade`, `inputs.CoalitionRound/Outcomes`, `DEFAULTS`.
- Produces: `shapley_from_table(v, R)`, `interaction_from_table(v, R)` (moved from `analysis/region_shapley.py`),
  `run_check_i(rounds, outcomes, B=1000, seed=20261112, chunk=250) -> dict` with keys `tissue_types, weights_mean,
  local_share_mean, shapley_cindex_mean, faithful {rho, p, pass}` (None when no round has weights),
  `prognostic {rho, ci95, pass}`, `n_rounds, n_patients`.

- [ ] **Step 1: Write the failing tests** — Shapley efficiency: `shapley_from_table(v, R).sum(0) == v[-1] - v[0]`;
  equality with `analysis.region_shapley.shapley_from_table` on a random table; on `make_inputs(planted=1)` the
  planted type ranks first on local share and on the outcome Shapley, and `prognostic["pass"]`; with
  `weights=None` the result has `faithful is None`; the bootstrap point estimate and CI equal those of
  `analysis.patient_bootstrap_shapley.run_cohort` on the same synthetic rounds written to a temp dir (port fidelity),
  including the `np.round(risks / 1e-8) * 1e-8` step and the same-group pair restriction of `check_i_bootstrap.py`.
- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement** by porting `round_stats`, `correlations` and the bootstrap loop of `run_cohort`, taking
  rounds from memory instead of files; local share = `|phi| / max(sum |phi|, 1e-12)` with each patient's risk as
  payoff; outcome payoff = `cindex` per coalition within group.
- [ ] **Step 4: Run** → pass.
- [ ] **Step 5: Commit** — `"ier_audit: check I (exact Shapley, patient bootstrap)"`.

### Task 6: Check E

**Files:**
- Create: `ier_audit/check_e.py`, `tests/ier_audit/test_check_e.py`

**Interfaces:**
- Consumes: `stats.bh_fdr`, `rules.family_passes/explains/grade`, `inputs.FeatureFamily/Outcomes/Risk`, `DEFAULTS`.
- Produces: `prepare(table, min_present=0.5) -> tuple[pd.DataFrame, list[str]]` (kept z-scored table, dropped names),
  `linked_to_outcome(family, outcomes, alpha) -> dict` (patients, events, dropped, features [feature, hr, p, q],
  n_linked, pass, control {feature, hr, protective} or None), `explains_risk(table, risk, outcomes, n_trees=500,
  n_null=20, seed=0) -> dict` (patients, n_features, test_r2, null_r2_p95, null_r2, pass, top_10_features),
  `run_check_e(families, risk, outcomes, alpha_total=0.05, controls: dict | None = None) -> dict` (per family results;
  explain sets: every non-primary-tissue family joined with the family named `tissue` when present, others alone).

- [ ] **Step 1: Write the failing tests** — a feature equal to the planted log-hazard gets q < 0.025 and a noise family
  does not pass; an all-missing and a constant column are dropped and listed (Review Focus 3); `explains_risk` on a
  table that determines the risk gives `pass` and `test_r2 > null_r2_p95`; equality of `linked_to_outcome` with
  `analysis.pancan.check_e.cox_per_feature` and of `explains_risk` with `check_e.surrogate` + the null loop of
  `check_e_cell.explains_run` on synthetic data; alpha per family = `alpha_total / n_primary`.
- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement** by porting `keep_present`, `_z`, `cox_per_feature` (lifelines, strata = group) and
  `surrogate` (`RandomForestRegressor`, `train_test_split(test_size=0.3, random_state=20260908)`).
- [ ] **Step 4: Run** → pass.
- [ ] **Step 5: Commit** — `"ier_audit: check E (outcome link, explains the risk)"`.

### Task 7: Check R

**Files:**
- Create: `ier_audit/_med3pa.py` (port of `run_single_med3pa`, `aggregate_profiles`, `apply_profile_to_X` from
  `analysis/blca_clinical_linear_med3pa.py`, without module-level paths), `ier_audit/check_r.py`,
  `tests/ier_audit/test_check_r.py`

**Interfaces:**
- Consumes: `stats.patient_error/cindex`, `rules.r_predictable/r_differs/grade`, `DEFAULTS`.
- Produces: `clinical_matrix_tcga(table) -> pd.DataFrame` (port of `check_r_core.clinical_matrix`),
  `encode(table) -> pd.DataFrame` (numeric pass-through, one-hot categoricals, median fill + missing indicator),
  `run_setting(arm, cutoff, X, risk, outcomes, settings, outdir) -> dict` (as `check_r.r_check`),
  `no_skill(arm, cutoff, X, risk, outcomes, settings, outdir) -> dict` (as `check_r.null_control`),
  `run_check_r(predictor_sets: dict[str, pd.DataFrame], risk, outcomes, settings=DEFAULTS, outdir=Path) -> dict`
  (per arm and cut-off: auroc, p, predictable, profiles, differs, no_skill; plus `grades` for the two rows).
  Raises `MissingDependency` when `med3pa` is not importable.

- [ ] **Step 1: Write the failing tests** (marked `skipif med3pa missing`, except the first) — without med3pa,
  `run_check_r` raises `MissingDependency`; with 3 MED3pa runs and 2 shuffles on `make_inputs(n=300)` the result has
  4 cut-offs per arm and keys as above; `clinical_matrix_tcga` equals `check_r_core.clinical_matrix` on a small TCGA-like
  table; the discovery/evaluation split equals `profile_metrics.discovery_eval_split(frac=0.6, seed=20260908)`.
- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement** by porting `r_check` and `null_control` (risk shuffled within group, `null_risk`),
  keeping `MED3PA_PARAMS` and the split constants.
- [ ] **Step 4: Run** → pass (with `pip install -e .[med3pa]`).
- [ ] **Step 5: Commit** — `"ier_audit: check R (MED3pa, no-skill reference)"`.

### Task 8: Audit runner and report

**Files:**
- Create: `ier_audit/audit.py`, `ier_audit/report.py`, `tests/ier_audit/test_audit.py`

**Interfaces:**
- Consumes: Tasks 2 to 7.
- Produces: `run_audit(inputs: AuditInputs, settings: dict = DEFAULTS, outdir: Path = Path("ier_audit_out")) -> Report`;
  `Report.rows -> list[dict]` (check, test, grade, key number, settings counted), the rows being: I weights match use;
  I use matches outcome; E linked to outcome (primary families); E explains the risk; R errors predictable; R differs
  in flagged groups; `Report.to_json(path)` (all results, `ier_audit.__version__`, `changed_settings`, input sha256),
  `Report.to_markdown(path)` (the grid).

- [ ] **Step 1: Write the failing tests** — on `make_inputs(planted=1)` with check R at 3 runs: 6 rows, I rows pass;
  without med3pa the R rows read "not run: install ier-audit[med3pa]" and the I and E rows are present (Review Focus
  5); a changed setting appears in `to_json()["changed_settings"]`; the markdown contains one line per row with
  "Pass", "Partly" or "Fail".
- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → pass.
- [ ] **Step 5: Commit** — `"ier_audit: audit runner and report"`.

### Task 9: Command line

**Files:**
- Create: `ier_audit/cli.py`, `tests/ier_audit/test_cli.py`, `ier_audit/example_config.yaml`

**Interfaces:**
- Consumes: `inputs.load_inputs`, `audit.run_audit`.
- Produces: `main(argv=None) -> int`; `ier-audit run CONFIG.yaml [--out DIR]`; `ier-audit example-config` prints the
  example config. Config keys: `outcomes, risk, rounds (glob of .npz), families (list of {name, path, primary,
  use_in_r}), clinical, settings (overrides)`.

- [ ] **Step 1: Write the failing test** — writing the synthetic inputs to a temp dir with a config and running
  `main(["run", cfg, "--out", tmp])` returns 0 and creates `audit_report.json` and `audit_report.md`.
- [ ] **Step 2: Run and see it fail.**
- [ ] **Step 3: Implement** (argparse, `yaml.safe_load`).
- [ ] **Step 4: Run** → pass.
- [ ] **Step 5: Commit** — `"ier_audit: command line"`.

### Task 10: Reference test against the paper's Study 2

**Files:**
- Create: `scripts/export_reference_inputs.py` (runs on the Beast, env audit; writes the Study 2 main model's inputs to
  a directory outside git), `results/pancan/reference_study2.json` (expected aggregate values, copied from the run's
  `shapley/check_i.json`, `check_r_{clinical,tissue,histoatlas}.json` and the check E result files),
  `tests/ier_audit/test_reference_study2.py`

**Interfaces:**
- Consumes: everything above; env var `IER_AUDIT_REFERENCE_DIR`.
- Produces: the exported directory layout `outcomes.csv, risk.csv, rounds/round_###.npz, families/{tissue,hovernet,
  histoplus,histoatlas}.csv, clinical.csv, explored_patients.txt, config.yaml`, read by `load_inputs`.

- [ ] **Step 1: Write the test** (skipped unless `IER_AUDIT_REFERENCE_DIR` is set) — run the audit on the exported
  inputs of `runs_audit/stroma/ours/full_rw1e-2` and assert: check I faithful rho 0.90, p 0.042 and prognostic rho
  0.70 with the bootstrap interval of `check_i.json`; check E linked counts HoVer-Net 5/10, HistoPLUS 8/17,
  HistoAtlas 11/37, tissue equal to `check_e_tissue.json["secondary_all"]` (the package has no notion of explored
  patients), and tissue 10/23 when the export's `explored_patients.txt` is removed from the tissue table before a second
  call to `linked_to_outcome`; explains R2 0.29/0.28/0.26 (2 decimals); check R
  AUROC per arm and cut-off equal to `check_r_*.json` to 3 decimals; grades pass, pass, pass, pass, pass, partly.
- [ ] **Step 2: Export** on the Beast: `python -I scripts/export_reference_inputs.py
  /data/processed/juan/pancan/runs_audit/stroma/ours/full_rw1e-2 /data/scratch/juan/ier_reference`.
- [ ] **Step 3: Run** `IER_AUDIT_REFERENCE_DIR=/data/scratch/juan/ier_reference python -m pytest
  tests/ier_audit/test_reference_study2.py -q` on the Beast → pass. If a number differs, find the cause before
  changing anything; never change a rule to match.
- [ ] **Step 4: Commit** — `"ier_audit: reference test against Study 2"`.
