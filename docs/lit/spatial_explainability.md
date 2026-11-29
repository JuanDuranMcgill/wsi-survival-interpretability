# Spatial biomarkers as explanations (literature check, 2026-11-27)

Why: check E with the paper's pathomic (pyradiomics texture) features failed in bladder, breast and the first 1,789
pan-carcinoma patients, and the features are mostly hospital (docs/PANCAN_AUDIT_NOTES.md). Juan asked (2026-11-27)
for Morteza Rezanejad's work and similar work on spatial information as a better basis for explainability.
Authors and abstracts below were checked on Europe PMC (the publisher pages refuse automated reading); a web-search
summary that put Rezanejad on the Cancer Cell 2024 review and the Nature Medicine 2026 HEX paper was wrong.

## Morteza Rezanejad (McGill; with Logan Walsh and Kaleem Siddiqi)
- Sorin, Rezanejad et al., Nature 2023 (PMID 36725934): imaging mass cytometry of 416 lung adenocarcinomas, 1.6
  million cells; spatial analysis of immune lineages and activation states with clinical correlates including
  survival; deep learning predicts progression after surgery from one 1 mm2 core.
- Desharnais, Sorin, Rezanejad et al., Nat Commun 2025 (PMID 39905080): 102 NSCLC patients; cellular interactions
  and networks; macrophage aggregation patterns correlate with prognosis differently in LUAD and LUSC.
- Also: brain tumours (Karimi et al., Nature 2023, PMID 36725935), immunotherapy response and CXCL13 (Sorin et al.,
  J Immunother Cancer 2023), driver mutations and the spatial immune landscape (Hartner et al., Nat Commun 2025),
  and shape-based (medial-axis) measures (Rezanejad et al., IEEE TPAMI 2024).
- His spatial work uses multiplexed protein imaging (cell types from protein markers). On H&E the closest analogue is
  nuclei detection and classification, then the same neighbourhood and interaction analysis.

## H&E-based spatial biomarker frameworks
- PathPrism (Liang ... Kather, Cancer Cell 2026, PMID 42276049): encodes tissue architecture into pathologically
  informed spatial features; 7,000 colorectal cancer patients in 11 cohorts; hundreds of biomarkers predictive of
  survival, MSI, BRAF and TP53, and chemotherapy benefit in stage II/III.
- HistoAtlas (arXiv 2603.16587, 2026, preprint): 38 compartment-resolved features per slide (e.g. intratumoral and
  stromal lymphocyte density, tumour-stroma interface density, tumour front fraction, mitotic index), 6,745 TCGA
  diagnostic slides, 21 types; univariate Cox: intratumoral lymphocyte density pan-cancer HR 0.87 (adjusted p
  9.8e-4); 260 of 5,623 survival associations at FDR 0.05. Argues that foundation-model embeddings do not readily
  decompose into such features.
- Human-interpretable features (Diao et al., Nat Commun 2021): 607 cell- and tissue-level features, including
  spatial ones, predicting molecular phenotypes about as well as black-box models.
- Immune phenotypes from H&E (Lunit SCOPE IO): inflamed, excluded, desert, from TIL density in cancer vs stroma
  areas; studied as a tumour-agnostic biomarker. Pan-cancer TIL maps: Saltz et al. (Cell Rep 2018).
- HEX (Li ... Li R, Nature Medicine 2026, PMID 41491099): virtual spatial proteomics (40 markers) from H&E; six NSCLC
  cohorts, 2,298 patients; improved prognosis and immunotherapy prediction.

## HistoAtlas in detail (checked 2026-11-28 on histoatlas.com and github.com/HistoAtlas/HistoAtlas)
- Suggested by Pierre-Antoine Bannier (HistoPLUS second author, now left Owkin) on 2026-11-28; HistoPLUS access is
  approved by Antoine Olivier at Owkin.
- Methods page: 9,028 TCGA diagnostic FFPE slides (one per case) before exclusions; 24 cancer types after excluding
  KIRC, KIRP, KICH, DLBC, LAML, LGG, GBM, SKCM and PCPG (cell shapes outside HistoPLUS's training domain). The
  repository README and the preprint report 6,745 TCGA slides in 21 types plus 1,095 CPTAC slides in 5 types. Of our
  17 carcinoma types, 15 are covered (not KIRC, KIRP).
- Whole slides, not samples: cells from HistoPLUS on 224 px tiles at 0.25 um/px (0.5 where 40x is missing), 9 types
  used (tumour, lymphocytes, fibroblasts, plasmocytes, neutrophils, eosinophils, red blood cells, apoptotic bodies,
  mitotic figures; red cells excluded from densities); tissue from a CellViT-style model with a Phikon backbone
  trained on PanopTILs (cancerous epithelium, stroma, necrosis, normal epithelium, TILs, blood, ...), analysed at
  8 um/px. Features are computed in bands around the tumour edge: tumour front (50 um), tumour core, stroma near,
  stroma far (200 um), and a ring around necrosis.
- 38 features in 12 groups: tissue composition (2), topology (4), boundary contacts (1), absolute densities (6),
  immune geography (7), invasion (2), stromal features (3), granulocyte ratio (1), kinetics (3), heterogeneity (3),
  nearest-neighbour distance (1), nuclear morphology (5).
- Survival: Cox per feature, features standardised within cancer type, hospital (TSS) as a stratum, unadjusted and
  adjusted for age, sex and stage; Schoenfeld test, RMST when proportional hazards fail.
- Licence: code CC BY-NC 4.0; site terms allow academic non-commercial research and publication figures with
  citation. The per-slide feature table (`data/slide_level_features.parquet`, built from per-slide CSVs by
  `scripts/data/create_slide_level_parquet_features.py`) is an input of the analysis code. Correction 2026-11-29: the table
  IS public, as Pierre-Antoine pointed out: huggingface.co/datasets/PABannier/HistoAtlas (`data.parquet`, one row per
  slide, every feature value and its status; CC BY-NC 4.0) and Zenodo 10.5281/zenodo.24014109 (with the association
  tables; DOI to cite). I had searched the site and GitHub but not Hugging Face or Zenodo.
