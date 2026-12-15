# ier_audit release (readable repo, example data, tutorial, DOI) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Someone who has never seen this repo can install `ier_audit`, download the Study 2 example data from
Zenodo, reproduce the paper's grades with a tutorial, run the audit on their own model, and cite the tool and the
data by DOI.

**Architecture:** Plan 3 of 3. Plan 1 (audit core) is built on branch `ier-audit-core`; plan 2 (slides to biomarkers)
is not written, so the tutorial covers the audit only and plan 2 adds the extraction section. This plan hardens the
package for outside users, adds CI, a data bundle built on the Beast, a download command, the docs, and the citation
files. Every login, upload, push, tag and publish is Juan's step and waits for his explicit OK. Out of scope: turning the paper's scripts into thin callers of the package (the spec's "later").

**Tech Stack:** Python 3.10+ (standard library `urllib`, `hashlib`, `zipfile`), pytest, GitHub Actions, Zenodo
(web upload by Juan), CITATION.cff.

**Spec:** `docs/superpowers/specs/2026-12-14-ier-audit-package-design.md` (sections Tutorial, Decided by Juan,
Constraints). Plan 1: `docs/superpowers/plans/2026-12-14-ier-audit-core.md`; its ledger (rulings and the deferred
minors this plan picks up): `.superpowers/sdd/2026-12-14-ier-audit-core/progress.md`.

## Decisions for Juan before Tasks 5 to 10

**ON HOLD (Juan, 2026-12-15):** the repo may move to the MEDomics lab's GitHub with Martin. Make no big changes and no release decisions until that is settled. Decisions 1 to 3 below stand; decision 4 (where the release lives) is provisional and depends on the move.

1. **Data licence. Decided by Juan, 2026-12-15: CC BY-NC 4.0 for the whole bundle.** The spec's call was CC BY 4.0, with HistoAtlas columns under CC BY-NC. Since then I found that
   every per-patient number in the bundle comes from gated models with non-commercial terms: risk scores and tissue
   features from UNI-2-h embeddings, HoVer-Net cell counts from PanNuke-trained weights (CC BY-NC-SA data), HistoPLUS
   from Owkin. **Recommendation: one licence, CC BY-NC 4.0, for the whole bundle**, and ask the lab whether that is
   enough.
2. **Families in the bundle. Decided 2026-12-15: HistoPLUS left out.** HoVer-Net stays in: its PanNuke-trained weights are CC BY-NC-SA 4.0 (TIAToolbox), which allows non-commercial sharing, so `families/hovernet.csv` is released under CC BY-NC-SA 4.0 (share-alike) and the rest under CC BY-NC 4.0; DATA_README states the licence per file. Its access terms (CC BY-NC-ND 4.0, and the Hugging Face form: "derivatives, which include ... datasets created from the HistoPLUS model") forbid sharing a table of its outputs without Owkin's permission. Earlier recommendation, kept for the record: **Recommendation: tissue, HoVer-Net and HistoAtlas; leave HistoPLUS out** unless
   Owkin's terms allow sharing its outputs. The six grades do not change without it: check E's first row is graded on
   the primary families (tissue, HoVer-Net), and the "explains" row passes on the two remaining sets.
3. **Authors: decided 2026-12-15, same as the paper (Overleaf author block, in order):** Juan Felipe Duran (corresponding; Medical Physics Unit, Department of Oncology, McGill University, and Lady Davis Institute for Medical Research, Jewish General Hospital), Mauro Saieg (Department of Pathology, McGill University), Guillaume St-Jean (Department of Pathology and Microbiology, Faculty of Veterinary Medicine, Université de Montréal), Shirin A. Enger (Medical Physics Unit, McGill, and Lady Davis Institute), Martin Vallières (Medical Physics Unit, McGill). ORCIDs are not in the paper; leave them out unless Juan gives them.
4. **Where the release lives. Decided by Juan, 2026-12-15: tag `v0.1.0` on `main`, once the paper branch (`pancan-audit`, with `ier-audit-release` merged into it) is merged into `main`.** The repo's default branch is `main`, and the paper's work is on `pancan-audit`.
   **Recommendation:** merge `ier-audit-core` into `pancan-audit` now, and tag `v0.1.0` on `main` once the paper
   branch reaches `main`. That way visitors see the new README.
5. **The untracked files. Decided 2026-12-15: `hcmp2.sh` deleted, `outputs/` ignored.** Was: delete them, keep them untracked, or add them to `.gitignore`.

## Global Constraints

- Juan does every login and every outward step: Zenodo account and upload, reserving and publishing the DOI, GitHub
  settings, the Zenodo-GitHub link. Nothing is pushed, tagged or published without his explicit OK in chat.
- No patient-level data in git. The bundle is built on the Beast in `/data/scratch/juan/ier_example/` and leaves only
  through Juan's Zenodo upload.
- Pass rules and defaults stay as frozen (`ier_audit/rules.py`).
- Package: `ier_audit` 0.1.0, MIT, `requires-python >=3.10`. MED3pa 1.0.4 needs Python 3.12 or newer.
- Docs (README, guide, tutorial, data README) are written with the readable-writing skill, for a newcomer. Juan sees
  the README and tutorial drafts before they are committed.
- Every number in the docs is traced to `results/pancan/reference_study2.json` or a results file. Never invent one.
- Test command: `python -m pytest tests/ier_audit_tests -q` from the repo root.

## Review Focus

1. A user on Python 3.10 or 3.11 without torch installs the package and runs the light tests: imports work and the
   comparison tests skip. Test in Task 4 (CI matrix).
2. An interrupted or corrupted download: an error that names the file whose checksum is wrong, never a silent partial
   folder. Test in Task 7.
3. `pip install "ier-audit[med3pa]"` on Python 3.11 does not fail; the report says check R needs Python 3.12. Test in
   Task 1.
4. A config run from another working directory: paths resolve relative to the config file. Test in Task 2.
5. A long check R run gives no sign of life and loses everything on a late crash: progress lines per setting, and the
   I and E results are written before check R starts. Test in Task 3.

---

### Task 1: Release basics (versions in the report, MED3pa marker, .gitignore)

**Files:**
- Modify: `ier_audit/report.py`, `ier_audit/check_r.py`, `pyproject.toml`, `.gitignore`
- Create: `docs/ier_audit/reference_environment.txt`
- Test: `tests/ier_audit_tests/test_release_basics.py`

**Interfaces:**
- Produces: `report.environment() -> dict` (python, ier_audit, numpy, pandas, scipy, scikit-learn, lifelines,
  pyyaml, med3pa; None for a package that is not installed); key `environment` in `audit_report.json`.

- [ ] **Step 1: Write the failing tests.** `to_json()["environment"]` has those keys, and `ier_audit` equals
  `__version__`. The `med3pa` extra in pyproject is `"med3pa==1.0.4; python_version >= '3.12'"`. With `has_med3pa`
  patched to False on Python < 3.12, the R note contains "needs Python 3.12".
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.** Use `importlib.metadata.version`. Add `ier_audit.egg-info/` and `ier_audit_out/` to
  `.gitignore`. In `reference_environment.txt`, record the Beast env versions used for the reference run: Python
  3.12.3, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, lifelines 0.30.0, med3pa 1.0.4, pyyaml 6.0.4.
- [ ] **Step 4: Run the tests and the whole suite. They pass.**
- [ ] **Step 5: Commit** "ier_audit: versions in the report, MED3pa only on Python 3.12+".

### Task 2: Bad configs and inputs fail in seconds, with a message

**Files:**
- Modify: `ier_audit/rules.py`, `ier_audit/audit.py`, `ier_audit/cli.py`, `ier_audit/inputs.py`
- Test: `tests/ier_audit_tests/test_fail_fast.py`

**Interfaces:**
- Produces: `rules.check_settings(settings: dict) -> dict`. It returns the full settings, defaults filled in, with
  `cutoffs` as a tuple. It raises `InputError` for an unknown key or a wrong type or range. Integers ≥ 1 for counts and
  seeds; floats strictly between 0 and 1 for sizes, alphas, `min_run_share`, `min_present` and each cut-off. `run_audit`
  and the CLI both call it before any computation.

- [ ] **Step 1: Write the failing tests** (from plan 1's deferred minors). Each case below raises `InputError` or gives
  exit code 2, and the message names the culprit:
  - `run_audit` with `med3pa_run=3`;
  - `med3pa_runs="two hundred"`;
  - `cutoffs: 0.5`;
  - a missing table file;
  - invalid YAML;
  - a config that is a list;
  - weights with a negative sum or a NaN;
  - a round file saved with `weights=None` (the message says to omit the weights key).
  Two cases must work: integer patient ids in a family or clinical table, which run end to end (ids become text); and
  `main(["run", "sub/audit.yaml"])` from another directory, with paths relative to the config file (Review Focus 4).
  Also: an unchanged `cutoffs` list passed through the API is not reported as changed.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.** In the CLI, catch `OSError`, `yaml.YAMLError` and `InputError`; print `ier-audit: <message>`
  to stderr and return 2. Weights must be finite and ≥ 0, with a positive sum.
- [ ] **Step 4: Run the tests and the whole suite. They pass.**
- [ ] **Step 5: Commit** "ier_audit: settings and inputs checked before anything runs".

### Task 3: Clear reports on long or partial runs

**Files:**
- Modify: `ier_audit/check_e.py`, `ier_audit/check_r.py`, `ier_audit/audit.py`, `ier_audit/report.py`, `ier_audit/stats.py`
- Test: `tests/ier_audit_tests/test_report_clarity.py`

**Interfaces:**
- Produces:
  - `stats.groups_without_pairs(times, events, groups, strict=False)`. With `strict=True` it uses patient error's rule:
    a strictly shorter time with an event.
  - `run_check_r(..., progress=print_to_stderr)` prints one line per setting, for example
    `check R: clinical, cut-off 0.5 (1 of 12)`.
  - `run_audit` writes `outdir/audit_report.partial.json` (checks I and E) before check R starts.

- [ ] **Step 1: Write the failing tests.**
  - **Unusable family.** A family whose features are all dropped, or that has no patient with a risk score, gets
    `{"not_tested": reason}` instead of a crash. The E row's settings column names it, for example
    `1 of 1 tested primary families; cells not tested: no usable features`. It is left out of the grade. The row is
    "not run" when no primary family is tested.
  - **Dropped features.** The markdown lists the dropped features per family.
  - **Groups without pairs.** The markdown lists groups with no pair under the strict rule, labelled "patients in these
    groups get no patient error".
  - **Progress.** With MED3pa faked as in `test_med3pa_settings_fresh_per_arm_carried_within_it`, stderr holds 4
    progress lines for one arm. The partial JSON exists and has the I and E results but no `check_r`.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests and the whole suite. They pass.**
- [ ] **Step 5: Commit** "ier_audit: progress, partial report, untestable families and dropped features shown".

### Task 4: Tests without torch, and CI

**Files:**
- Modify: `tests/ier_audit_tests/test_check_i.py`, `tests/ier_audit_tests/test_stats.py`, `pyproject.toml`
  (`dev` extra gets `pyyaml`)
- Create: `.github/workflows/ier-audit-tests.yml`

**Interfaces:**
- Produces: a light test job on Python 3.10, 3.11 and 3.12 without torch, and a comparison job on 3.11 with CPU torch.
  It runs on pushes and PRs that touch `ier_audit/**`, `tests/ier_audit_tests/**`, `analysis/**` or `pyproject.toml`.

- [ ] **Step 1: Move the imports of `analysis.region_shapley` and `analysis.patient_bootstrap_shapley`** into the tests
  that compare with the paper, behind `pytest.importorskip("torch")`.
- [ ] **Step 2: Verify the light path.** Make a fresh venv in the scratchpad with only `pip install -e .[dev]`.
  `python -m pytest tests/ier_audit_tests -q` passes; the comparison tests and the MED3pa and reference tests skip.
- [ ] **Step 3: Write the workflow.** Steps: `actions/setup-python`, then `pip install -e .[dev]`, then pytest. The
  comparison job also runs `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
- [ ] **Step 4: Check the workflow YAML parses** (`python -c "import yaml; yaml.safe_load(open(...))"`). It first runs on
  GitHub when Juan approves the push (Task 10).
- [ ] **Step 5: Commit** "ier_audit: tests run without torch; CI on 3.10 to 3.12".

### Task 5: Example data bundle (Beast)

Run only after Decisions 1 and 2.

**Files:**
- Create: `scripts/make_example_bundle.py`
- Test: `tests/ier_audit_tests/test_example_bundle.py`

**Interfaces:**
- Consumes: the export layout of plan 1 Task 10 (`/data/scratch/juan/ier_reference`).
- Produces: `make_bundle(ref_dir: Path, out_dir: Path, families: list[str], licence: str) -> Path`, which returns the
  zip. The folder `ier_audit_example_study2/` holds:
  - the exported files, with only the chosen families;
  - `config.yaml` (paper settings) and `config_quick.yaml`. The quick config keeps I and E at the paper settings and
    sets R to `med3pa_runs: 20`, `cutoffs: [0.5]`, `n_null: 5`, `n_null_med3pa: 1`, `null_med3pa_runs: 5`;
  - `DATA_README.md`: what each file and column is, sources (TCGA-CDR PFI, cohort, the paper), the licence, and how to
    cite;
  - `MANIFEST.sha256`, one line per file;
  - `ZENODO_METADATA.md` (next to the zip, not inside it): title, authors, description, licence, keywords and
    related identifiers, ready for Juan to paste into Zenodo in Task 6.

- [ ] **Step 1: Write the failing tests** on a synthetic export (`synthetic.write_inputs` plus an explored file):
  - every line of the manifest matches the file's sha256;
  - `config.yaml` and `config_quick.yaml` load with `load_inputs` and validate;
  - a family left out is absent from both the files and the configs, and from every `explain_with`;
  - the zip unpacks to the same files;
  - no column outside the documented ones appears;
  - patient ids are 12 characters (TCGA barcodes) in the real-data check of Step 4.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.** DATA_README follows the readable-writing skill.
- [ ] **Step 4: Run on the Beast:** `python -I scripts/make_example_bundle.py /data/scratch/juan/ier_reference
  /data/scratch/juan/ier_example --families tissue,hovernet,histoatlas --licence CC-BY-NC-4.0` (the flags follow Juan's
  decisions). Then run the tutorial check (Task 9, Step 1) on the unpacked folder before anything is uploaded.
- [ ] **Step 5: Commit** the script and test, never the bundle: "ier_audit: example data bundle".

### Task 6: Juan uploads the data to Zenodo (Juan's step)

- [ ] **Step 1: Copy the zip** from the Beast to the laptop, for example `C:/Users/sorkw/ier_example/` (scp, about
  15 MB).
- [ ] **Step 2: Juan creates the draft.** He signs in to zenodo.org and creates a new upload with the zip. He fills the
  metadata from the bundle's `ZENODO_METADATA.md` (Task 5 writes it): title, authors (Decision 3), description,
  licence (Decision 1), keywords, and related identifiers (the GitHub repo, the paper once it has a DOI). He clicks
  "Reserve DOI" and does not publish yet.
- [ ] **Step 3: Juan gives the record id and DOI in chat.** Publishing waits until Task 9 passes. A published Zenodo
  record cannot be deleted, only given a new version.

### Task 7: `ier-audit download-example`

**Files:**
- Create: `ier_audit/example_data.py`
- Modify: `ier_audit/cli.py`
- Test: `tests/ier_audit_tests/test_example_data.py`

**Interfaces:**
- Produces:
  - `RECORD_ID: str | None` (the id from Task 6) and `DOI: str | None`;
  - `fetch(dest: Path, record_id: str | None = RECORD_ID, api: str = "https://zenodo.org/api/records") -> Path`. It
    gets `{api}/{record_id}`, downloads each listed file, unzips the bundle, checks every line of `MANIFEST.sha256`,
    and returns the folder;
  - the command `ier-audit download-example DEST`.

- [ ] **Step 1: Write the failing tests.** Use a fake record served from a temp folder through `file://` URLs (urllib
  reads them):
  - a good bundle unpacks and returns the folder;
  - a changed byte raises `InputError` naming the file (Review Focus 2);
  - `RECORD_ID = None` gives "the example data is not released yet";
  - an unreachable host gives a message, not a traceback;
  - the CLI returns 0 and 2 for the same cases.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement** with `urllib.request` only (no new dependency); write to `dest/.partial` and rename when
  done.
- [ ] **Step 4: Run the tests and the whole suite. They pass.**
- [ ] **Step 5: Commit** "ier_audit: download-example command".

### Task 8: Docs (README, guide, tutorial)

**Files:**
- Modify: `README.md`. The old pipeline text moves unchanged to `docs/STUDY1_PIPELINE.md`.
- Create: `docs/ier_audit/guide.md`, `docs/ier_audit/tutorial.md`, `docs/STUDY1_PIPELINE.md`
- Test: `tests/ier_audit_tests/test_docs.py`

**Interfaces:**
- README order:
  1. What this repo is: the paper, plus the audit tool built from it.
  2. Audit your own model: install, the four inputs in one table, `ier-audit example-config`, `ier-audit run`, links.
  3. Reproduce the paper: links to the tutorial and docs.
  4. Folder guide: one line per top-level folder.
  5. How to cite.
  6. Licence.
- Guide:
  - the inputs, with the coalition table worked through for two tissue types (rows 0 to 3, bit r set = type r kept);
  - how to build a coalition table from a model with `coalition_table_from_function`;
  - what each of the six rows asks, and its rule in plain words;
  - the defaults table;
  - how to read the report;
  - run times (check R: about 17 hours per arm on the Beast at the paper's settings).
- Tutorial:
  - download the data;
  - quick run: I and E exact, R at quick settings, about an hour;
  - expected numbers from `reference_study2.json`;
  - full run and the expected grades (Pass, Pass, Pass, Pass, Pass, Partly).

- [ ] **Step 1: Write the failing doc tests.**
  - The guide's defaults table lists exactly the keys and values of `DEFAULTS`.
  - The YAML block in the guide equals the packaged `example_config.yaml`.
  - Every `ier-audit ...` command in the README, guide and tutorial parses with the CLI's argparse.
  - Every number in the tutorial's expected-results table equals `reference_study2.json` at the printed precision.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Draft the README and tutorial** with the readable-writing skill and show them to Juan. Commit only after
  his OK; apply his changes.
- [ ] **Step 4: Run the doc tests and the whole suite. They pass.**
- [ ] **Step 5: Commit** "ier_audit: README, guide and tutorial".

### Task 9: Tutorial check on the real bundle

**Files:**
- Create: `tests/ier_audit_tests/test_tutorial.py`

**Interfaces:**
- Consumes: env var `IER_AUDIT_EXAMPLE_DIR` (the unpacked bundle); `results/pancan/reference_study2.json`.

- [ ] **Step 1: Write the test, skipped unless `IER_AUDIT_EXAMPLE_DIR` is set.** `main(["run", config_quick.yaml,
  "--out", tmp])` returns 0. The I rows' key numbers equal the reference (rho 0.90, p 0.042; rho 0.70, 95% CI 0.50 to
  1.00). The E rows give the reference's counts for tissue and HoVer-Net (11/23, 5/10) and pass. The report lists the
  quick R settings as changed. Run it on the Beast against `/data/scratch/juan/ier_example/ier_audit_example_study2`.
- [ ] **Step 2: After Juan publishes the record (his OK),** run `ier-audit download-example /data/scratch/juan/ier_dl`
  on the Beast and the same test on the downloaded folder.
- [ ] **Step 3: Commit** "ier_audit: tutorial check against the released data".

### Task 10: Citation and release (Juan approves each outward step)

**Files:**
- Create: `CITATION.cff` (software and data, authors from Decision 3), `.zenodo.json` (metadata for the
  Zenodo-GitHub software record), `CHANGELOG.md` (0.1.0), `docs/ier_audit/RELEASE.md` (the checklist below)

- [ ] **Step 1: Write the files.** Check them: `cffconvert --validate` if available, otherwise parse the YAML and JSON.
  Commit "ier_audit: citation and release files".
- [ ] **Step 2: With Juan's OK,** push `ier-audit-core` and open a PR into `pancan-audit` (Decision 4). Read CI; fix
  failures in this branch.
- [ ] **Step 3: Juan's steps.** Enable the repo in Zenodo's GitHub settings (his login). When the branch reaches `main`,
  tag `v0.1.0` and make a GitHub release. Zenodo mints the software DOI.
- [ ] **Step 4: Put both DOIs** into README, CITATION.cff, `example_data.DOI` and the data record's related
  identifiers. Commit and push with his OK.
