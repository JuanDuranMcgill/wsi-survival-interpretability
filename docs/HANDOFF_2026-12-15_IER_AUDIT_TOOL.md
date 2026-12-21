# Handoff 2026-12-15: the `ier_audit` tool

Read this first when picking up the audit tool. For the paper itself, see the earlier handoffs.

## Update 2026-12-21 (later): the tool has its own repo, MEDomicsLab/ier-audit

Juan: "can we make one like that [MEDomicsLab/healthcare-agentic-kg], for this work? so that we can put that link in
the paper"; then "yes". **https://github.com/MEDomicsLab/ier-audit** (public, MIT, branch `main`, first commit
0324dd3) holds a clean copy: `ier_audit/`, `tests/ier_audit_tests/`, `docs/ier_audit/` (guide, tutorial),
`scripts/make_example_bundle.py`, `results/pancan/reference_study2.json`, a light CI workflow, its own README.
Local clone: `C:\Users\sorkw\projects\ier-audit`. Fresh install there: 88 passed, 33 skipped (the 14 comparisons
with the paper's code skip via `tests/ier_audit_tests/paper.py`; they still run here, a8d8a8d).
- **From now on, change the tool in MEDomicsLab/ier-audit**; this repo's `ier_audit/` is the copy it came from.
- The paper links to MEDomicsLab/ier-audit; its README links back to this repo's `pancan-audit` branch for the
  paper's code. Task 10 (release, software DOI) happens there; a lab GitHub admin must switch on Zenodo for it.
- Zenodo zip rebuilt with the new install link and the DOI (sha256 2144f6eec088ab40...); Juan swaps it into
  the draft (third zip; earlier ones are in `C:\Users\sorkw\ier_example\old\`).

## Update 2026-12-21: plan 3 Tasks 5, 7, 8 done; Task 9 half done; next is Juan's Zenodo step

Juan (2026-12-21): "Start 5-9 now". Task 10 (GitHub release, software DOI) still waits on the repo move. Commits on
`ier-audit-release`, not pushed: 68e9005 (Task 5), 13d6cc7 (Task 7), 195e93d (Task 8, Juan approved the drafts),
4d50652 (Task 9 step 1). Rulings in the ledger `.superpowers/sdd/2026-12-14-ier-audit-release/progress.md`.

- **Task 5, data bundle.** `scripts/make_example_bundle.py`. Built on the Beast: `/data/scratch/juan/ier_example/`
  (`ier_audit_example_study2.zip`, 8.9 MB, 30 files in MANIFEST.sha256; `ZENODO_METADATA.md` next to it). Families
  tissue, hovernet (CC BY-NC-SA 4.0), histoatlas; everything else CC BY-NC 4.0. DATA_README documents all 107 columns
  (from the code; HistoAtlas paraphrased from its dataset card). Code copy used: `/data/scratch/juan/ier_audit_dev3`
  (run scripts with `PYTHONPATH=$PWD`; the audit env has no installed ier_audit). Quick config keeps n_null at 20 so
  check E stays exact.
- **Task 7.** `ier-audit download-example DEST` (`ier_audit/example_data.py`). `RECORD_ID` and `DOI` are None until
  the record is published; then set them.
- **Task 8.** New README; old one moved to `docs/STUDY1_PIPELINE.md`; `docs/ier_audit/guide.md` and `tutorial.md`;
  `tests/ier_audit_tests/test_docs.py`. Check R takes 10 to 15 h per arm at paper settings (measured).
- **Task 9 step 1.** `tests/ier_audit_tests/test_tutorial.py` on the unzipped bundle on the Beast: 3 passed in 57 min.
  Checks I and E equal the paper; quick check R passes both tests at the median cut-off of each arm.
- **Next, in order:**
  1. Task 6 (Juan): zip and form text are in `C:\Users\sorkw\ier_example\`. Juan signs in to Zenodo, creates a
     Dataset upload with the zip, fills the form from ZENODO_METADATA.md, clicks "Reserve DOI", does NOT publish, and
     gives the record id and DOI.
  2. Done 2026-12-21: DOI reserved **10.5281/zenodo.25499773** (record 25499773, draft, not published). Bundle
     rebuilt with `--doi` (zip in `C:\Users\sorkw\ier_example\`, old one in `old\`); Juan replaces the zip in the draft.
  3. Juan publishes (his OK; a published record cannot be deleted). Then set `RECORD_ID`/`DOI` in
     `ier_audit/example_data.py`, run Task 9 step 2 (`ier-audit download-example /data/scratch/juan/ier_dl` on the
     Beast, then the tutorial test on it), mark Task 9 complete.
  4. Task 10 after the repo move is settled; the final whole-branch review of plan 3 comes after it. Juan
     (2026-12-21): the code will live as a branch in the MEDomics lab's GitHub (details with Martin). The release
     and the software DOI then come from there; the lab's GitHub admin has to switch on Zenodo for that repo.

## Where things stand

- **Plan 1 (audit core) is done and merged.** PR [#1](https://github.com/JuanDuranMcgill/wsi-survival-interpretability/pull/1),
  `ier-audit-core` into `pancan-audit`, merge commit `c9644fd`. The package is `ier_audit/` at the repo root. Its tests
  are in `tests/ier_audit_tests/`.
- **The tool reproduces the paper.** On the Study 2 main model (`runs_audit/stroma/ours/full_rw1e-2`) it gives the six
  grades Pass, Pass, Pass, Pass, Pass, Partly. Every check I, E and R number matches the paper (reference test,
  2026-12-15).
- **Plan 3 (release) is in progress** on branch `ier-audit-release` (from `pancan-audit`). Its plan is
  `docs/superpowers/plans/2026-12-14-ier-audit-release.md`, and its ledger is
  `.superpowers/sdd/2026-12-14-ier-audit-release/progress.md` (git-ignored, laptop only). A task with a
  `Task N: complete` line in the ledger is done; resume at the first one without it.
- **Plan 3 Tasks 1 to 4 are done** on `ier-audit-release`, committed but not pushed:
  - versions recorded in the report, and MED3pa installed only on Python 3.12 or newer;
  - bad configs and inputs fail in seconds, with a clear message;
  - progress lines during check R, a partial report saved before it starts, and families that can't be tested are
    named in the report;
  - tests that run without torch, and a GitHub CI workflow (`.github/workflows/ier-audit-tests.yml`) that first runs
    on GitHub when the branch is pushed.

  Laptop: 86 passed with torch, and 81 passed in a fresh install without torch. **Tasks 5 to 10 wait on the decisions
  below.** The final whole-branch review of plan 3 comes after Task 10.
- **Plan 2 (slides to biomarker tables) is not written.**
- **`main` does not have the tool.** GitHub shows `main` by default, and the paper work is on `pancan-audit`.

## Plan 3 is on hold

**ON HOLD (Juan, 2026-12-15):** the repo may move to the MEDomics lab's GitHub with Martin. Make no big changes and no release decisions until that is settled. Decisions 1 to 3 below stand; decision 4 (where the release lives) is provisional and depends on the move.

## Decisions so far (needed before plan 3 Tasks 5 to 10)

1. **Data licence: decided 2026-12-15, CC BY-NC 4.0** for the whole bundle (every per-patient number comes from
   gated models).
2. **HistoPLUS: decided 2026-12-15, left out of the bundle.** Owkin's terms (CC BY-NC-ND 4.0, and the gated form
   counts "datasets created from the HistoPLUS model" as derivatives) do not allow sharing its outputs. The paper
   may still report HistoPLUS results. The grades do not change without it. HoVer-Net stays in, with its file under CC BY-NC-SA 4.0
   (PanNuke-trained weights are BY-NC-SA, share-alike); the rest is CC BY-NC 4.0.
3. **Authors: decided 2026-12-15, same as the paper:** Duran (corresponding), Saieg, St-Jean, Enger, Vallières;
   affiliations as in the Overleaf author block (copied into plan 3). No ORCIDs unless Juan gives them.
4. **Release (provisional, see the hold above): tag `v0.1.0` on `main`** once `pancan-audit` (with this branch) is merged into
   `main`.
5. **Loose files: done 2026-12-15.** `hcmp2.sh` deleted, `outputs/` added to `.gitignore`.

Every upload, push, tag and publish is Juan's step and waits for his OK. Juan signs in to Zenodo himself.

## Where the data and results are

- **Beast** (`ssh medomics-beast`; if ssh times out, reopen the laptop Tailscale app first):
  - `/data/scratch/juan/ier_reference/` holds the exported Study 2 inputs: outcomes, risk, 20 coalition rounds, four
    families, clinical, `config.yaml`. It is per patient, so it never goes in git.
  - `/data/scratch/juan/ier_reference/audit_out/` holds the reference results: `check_r_{clinical,tissue,histoatlas}.json`,
    taking 10 to 15 h per arm, plus `audit_report.md` and `audit_report.json`. Do not rerun check R unless something
    changes.
  - `/data/scratch/juan/ier_audit_dev2/` is the code copy used for the last Beast tests. Its env is
    `/home/users/juan/envs/audit/bin/python` (Python 3.12, MED3pa 1.0.4).
- **Laptop test env:** MED3pa needs Python 3.12 and the laptop has 3.11, so check R is tested on the Beast only. To
  rebuild a venv: `python -m venv <dir>`, then `pip install -e .[dev] pyyaml`. Add `pip install torch --index-url
  https://download.pytorch.org/whl/cpu` for the tests that compare with the paper's code.
- **Plan 1 ledger** (rulings, the deferred minor issues plan 3 picks up): `.superpowers/sdd/2026-12-14-ier-audit-core/progress.md`
  (git-ignored).

## Things worth knowing

- **MED3pa run order.** MED3pa writes its tuned grid-search settings back into the settings dict it is given. Within an
  arm, a run therefore starts from what the earlier runs left, so the paper's check R groups depend on run order. The
  package copies the paper: fresh settings per arm, carried across that arm's runs (`check_r.fresh_med3pa_params`).
- **Patient counts.** The reference outcomes have 6,940 patients and 1,999 events, from cohort.csv. Three of those
  patients have no slide, so no check uses them. Only the report header counts them.

## Other loose ends

- **Paper slides.** `IER_audit_paper_slides.pptx` (repo root, uncommitted) is the deck about the paper, in the style of
  the 2026-12-03 progress-meeting template (OneDrive `ppt_folder/2026-12-03-ProgressMeeting.pptx`).
  - **Structure:** 31 slides. The cover uses Overleaf's title ("Towards Trustworthy Explanations of Whole-Slide Image
    Survival Models: The IER Audit"), then 15 main slides and "Thank you". **14 hidden backup slides** sit right
    after the main slide they explain (`BACKUP_AFTER` in the builder) and carry its section in the bottom bar
    (2 after "Two studies", 4 after each "…: the checks" slide for I and R, 3 for E, 1 after "Results at a glance").
    PowerPoint numbers hidden slides too, so the visible slide numbers jump. The template's PowerPoint sections
    (Cover, IER audit, WITNESS, JGH data, Two papers, End) are removed. One per method: the model, C-index, Shapley values, Spearman and the exact
    permutation test, the bootstrap, the check I stress tests, Cox and Benjamini-Hochberg, the families and positive
    control, the surrogate forest, patient error, MED3pa, AUROC, Bonferroni and the group C-index, the no-skill
    reference, and grading. They are for questions.
  - **Numbers:** every number on the slides is traced to the paper figures or the `results/pancan` files (checked
    2026-12-15).
  - **Rebuild:** `python paper_figures/build_audit_paper_slides.py` (uncommitted; needs python-pptx and Pillow) reads
    the template from OneDrive and crops the paper figures itself. It overwrites the deck, so edits made in PowerPoint
    are lost on a rebuild.
  - **Last pass (2026-12-15, evening):** all 31 slides viewed; no overflow. The backup-slide numbers were traced to
    `results/pancan` and the appendix: all match. Four fixes, made in both the deck and the builder: the cover date is
    now 2026/12/15; the grading slide no longer names the git tag `pancan-rules-frozen`, which does not exist (only
    the three `pancan-e-*-frozen` tags do); Study 1's "compartments" became "tissue types"; and the Study 1 event
    counts on the stress-test slide now say "For comparison". A copy of the deck before these fixes is in
    `outputs/slides_check/` (git-ignored).
  - **Backup slides rewritten (2026-12-16):** Juan found them vague. Each one now teaches its method to someone
    who has never used it: "In plain words", a worked example, a figure, and "In the audit" (the pass rule).
    Examples use our data where possible (the Study 2 kidney patient, the 5 tissue types' rankings, the 10
    HoVer-Net p-values, the kidney and stroma groups); the C-index, Shapley and patient-error slides use toy
    numbers, labelled as such. The 14 figures come from `paper_figures/build_backup_figs.py` (uncommitted) into
    `paper_figures/backup_figs/`, reading `results/pancan` and the appendix tables; run it before the deck
    builder. An outsider reader (sonnet) read all 14; its fixes are in. All 14 viewed, no overflow. The deck
    before this rewrite is `outputs/slides_check/deck_before_1216.pptx`.
  - **Study 1 vs Study 2 split (2026-12-16, later):** Juan asked that Study 1 and Study 2 be told apart everywhere.
    The deck now has 32 slides. New main slide "How each study assigns tissue types" (after "Two studies"): CONCH
    zero-shot prompts in Study 1 (8 or 9 types) against the UNI-2 classifier in Study 2 (5 types), with a tissue
    map from each study's case-study patient. The three "…: the checks" slides are rebuilt natively (no more crops
    of the Study 2 step panels): steps and pass rules for both studies on the left, a Study 1 / Study 2 table on the
    right (tissue types, 2^R combinations, held-out scores, families, predictors, settings, no-skill check). Every
    hidden slide's "In the audit" box has a Study 1 and a Study 2 column, and each figure says which study it shows.
    The per-study facts come from the appendix (Study 1 E rerun with the Study 2 families, lines 1613-1650; Study 1
    R: clinical or 30 stain-intensity features, 16 tests). Deck before this: `deck_before_1216b.pptx`.
- **`paper_figures/fig_events.pptx`** shows as modified. An earlier build overwrote it; its PDF and PNG are unchanged.
