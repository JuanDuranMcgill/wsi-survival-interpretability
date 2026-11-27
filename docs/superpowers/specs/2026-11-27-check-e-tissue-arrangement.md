# Check E, second family: interpretable tissue features (frozen 2026-11-27)

Status: frozen by Juan's decision of 2026-11-27 ("Yes, freeze them"), before the pre-processing run ends. Git tag
`pancan-e-tissue-frozen` marks this file and the code that computes and tests the features.

## Why a second family

Check E as in the paper tests H&E intensity and texture features (pyradiomics). They carried no survival signal in
bladder (0 of 851), breast (0 of 875) or the first 1,789 pan-carcinoma patients (0 of 312), and a median 42% of their
within-type variation is the hospital (`docs/PANCAN_AUDIT_NOTES.md`, "Why check E fails"). While looking for the
reason, 23 interpretable tissue features were run through check E's own test on 1,021 patients, and one passed
(immune_to_stroma, q 0.028). That was found after looking, so it is a lead, not a result. This file fixes the family,
the test and the patients in advance, so that the full cohort can confirm or refute it.

The paper's E family and its rule stay unchanged and are reported as before.

## The family (23 features, stroma-kept labels)

Computed per slide by `analysis/pancan/info_kinds.py` (`slide_feature_dict`), from the stroma-kept tissue labels,
the run's tile coordinates and UNI-2 embeddings:

- Composition: share_tumour, share_normal_epithelium, share_stroma, share_immune, share_fat, share_other,
  log_tissue_tiles.
- Arrangement (share of a tile's 8 neighbours that are of each class, among tumour, stroma, immune):
  tumour_to_tumour, tumour_to_stroma, tumour_to_immune, stroma_to_tumour, stroma_to_stroma, stroma_to_immune,
  immune_to_tumour, immune_to_stroma, immune_to_immune; tumour_pieces_per_100, largest_tumour_piece_share.
- Heterogeneity: spread_tumour, spread_stroma, spread_immune, regions_tumour, regions_tissue.

## The test

- Per feature: missing values filled with the median, z-scored, a univariate Cox model against PFI stratified by
  cancer type (`check_e.cox_per_feature`, the same function as check E).
- Benjamini-Hochberg over the 23 features.
- The family passes if any feature has q < 0.025: the paper's 0.05 split between the two E families, since this
  family was added after the first failed (Claude's call; Juan to check). Direction is reported, not required.

## The patients

- Primary (the verdict): every cohort patient with tissue labels once the run ends, except the 1,052 patients whose
  slides were in the exploration (list `/data/processed/juan/pancan/check_e_explored_patients.csv` on the Beast,
  sha256 b806a3d0749d4baf1a4bd3a5842565c19cfe85b648504b689b6385816d5cbe7e; the code refuses a changed list).
  About 5,900 patients.
- Secondary (reported, not the verdict): all patients.
- Slides processed on medomics-juan need their labels and features computed there or moved to the Beast first.

## Output

`analysis/pancan/check_e_interp.py` -> `results/pancan/check_e_tissue.json` (aggregates only).
