# Check E, external family: HistoAtlas (frozen 2026-11-29)

Status: frozen before any survival outcome or model risk was computed with these features (git tag
`pancan-e-histoatlas-frozen`). Follows Juan's request to use HistoAtlas after Pierre-Antoine Bannier sent the public
table (2026-11-29). Same logic as the cell tier (`2026-11-27-check-e-cell-tier-design.md`), with features computed
by someone else.

## Why
HistoAtlas (Bannier, arXiv 2603.16587) gives 38 interpretable whole-slide features (HistoPLUS cells, tissue
compartments, bands around the tumour edge) for TCGA diagnostic slides. An independent, published feature set lets
check E ask whether our models' risk follows named biomarkers without relying only on our own pipeline, and its cell
densities cross-check ours.

## Data
`data.parquet` from huggingface.co/datasets/PABannier/HistoAtlas (CC BY-NC 4.0; 2,755,403 bytes, sha256 starts
9be3e4211f92896f, downloaded 2026-11-29), Zenodo 10.5281/zenodo.24014109 for the citation. 6,745 slides, 6,088 patients,
21 types; 51 features, each with a status (OK, NOT_COMPUTABLE, NOT_APPLICABLE, LOW_SUPPORT). Kept on the Beast only
(`/data/scratch/juan/histoatlas/`), as it is per patient.

## Frozen
- **Patients:** cohort patients whose slide is exactly HistoAtlas's: 5,521 of 6,940, 15 types (KIRC and KIRP absent;
  25 more patients have only a different slide and are left out).
- **Features:** the dataset card's five core categories (tissue composition, cell densities, nuclear morphology and
  kinetics, spatial organisation, spatial heterogeneity) without `tissue_coverage` (a slide property): 41
  (`check_e_histoatlas.FROZEN_HA`). The card's "additional features" (necrosis and contact features,
  artifact_fraction) are left out. A value counts only when its status is OK. Before freezing, the share missing per
  feature was looked at (no outcome): the three perinecrotic features are missing on every slide and are dropped by
  the rule below, leaving 38.
- **Prognostic test:** features present on fewer than half the patients dropped; median fill, z-score, Cox against PFI
  stratified by cancer type, Benjamini-Hochberg, passes if any q < 0.025. Positive control: intratumoral lymphocyte
  density protective (HR < 1). HistoAtlas itself published survival associations for many of these patients (other
  endpoints and adjustments), so this test is a check on our cohort and endpoint, not a discovery.
- **Explains test (the new question):** the run's out-of-bag risk from these features with the paper's surrogate
  forest (500 trees, 30% held out); passes if the held-out R2 is above the 95th percentile of 20 fits on risks
  shuffled within cancer type. Run on the models that pass check I on the full cohort.
- **Agreement:** Spearman between our cell tier's lymphocyte (HoVer-Net: immune) density in tumour and HistoAtlas's
  intratumoral lymphocyte density on the same slides, reported.
- **When:** `preprocessing/beast_runner/after_run_histoatlas.sh` (tmux afterha) waits for after_run's checks_a and
  cells stages, then runs the three parts.
