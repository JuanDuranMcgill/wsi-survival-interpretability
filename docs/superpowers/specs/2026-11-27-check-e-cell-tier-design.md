# Design: check E, cell tier (named cell-level spatial biomarkers)

Status: approved by Juan (2026-11-27, "Yes, design it"; "Yes, all four") and FROZEN the same day (git tag
`pancan-e-cell-frozen`), before any survival outcome was computed for these features. Literature:
`docs/lit/spatial_explainability.md`. The frozen definitions are in "Frozen" at the end; they replace the draft
choices above where they differ.

## Intent and why

Check E as in the paper "explains" a model with texture statistics, which carry no survival signal and mostly
measure the hospital (`docs/PANCAN_AUDIT_NOTES.md`). Pathologists explain tumours with cells and where they sit:
lymphocytes inside the tumour versus held in the stroma, macrophages, plasma cells, how crowded and how varied the
tumour nuclei are. Rezanejad and colleagues show such cell arrangements carry prognosis (multiplexed imaging); PathPrism
(7,000 colorectal patients) and HistoAtlas (6,745 TCGA slides, intratumoral lymphocyte density pan-cancer HR 0.87)
show it on H&E. The cell tier gives check E named biomarkers a pathologist recognises, and asks how much of the
model's risk they explain.

## Goals
1. Per slide, a fixed list of cell-level spatial features from H&E, from a published cell model.
2. Two pre-registered questions: (a) prognostic: does any feature relate to PFI within cancer type; (b) explanatory:
   how much of the model's risk do the named biomarkers (tissue tier + cell tier) explain, against a no-skill reference.
3. Frozen before outcomes are seen; computed on all 6,940 slides after the pre-processing run.

Non-goals: a new survival model; changing the paper's E family or rule; claiming the features are causal.
Anti-goals: tuning the feature list after seeing survival; features that mostly measure the hospital (reported:
share of each feature's within-type variation explained by site, as for the texture family).

## Approaches considered (cell model)
- **A. HistoPLUS (Owkin, 2025; chosen).** CellViT architecture on a pathology foundation model, 13 cell types (cancer
  cells, lymphocytes, plasmocytes, macrophages, neutrophils, eosinophils, fibroblasts, smooth muscle, endothelial,
  red blood cells, epithelial, mitotic figures, apoptotic bodies), 20x and 40x, inference at 0.25 um/px. Licence
  CC BY-NC-ND 4.0 (academic use allowed; the model is not modified or redistributed); weights on Hugging Face behind
  an access form Juan accepts himself. External F1 about 0.58 cancer cells, 0.57 lymphocytes, 0.51 plasmocytes.
  Speed: 20-40 min per whole resection slide on a T4.
- **B. HoVer-Net trained on PanNuke (TIAToolbox; fallback).** 5 classes (neoplastic, inflammatory, connective, dead,
  epithelial), CC BY-NC-SA 4.0, well established, slower. Used only if A cannot be installed or accessed.
- C. CellViT / CellViT++ (PanNuke classes; licence not clear for the weights): not used.

## Decisions (Claude's calls; Juan to check)
1. **Where cells are counted.** Whole slides are too slow (6,940 slides x 20-40 T4-minutes). Per slide, W windows of
   8 x 8 tiles (512 x 512 um at 40x) on the run's tile grid, each centred on a tumour tile drawn at random with a
   seed per slide, so each window holds tumour and the stroma around it (where pathologists score TILs). W is set by
   a speed pilot before freezing (target: the whole cohort in about 2 GPU-days; W = 8 gives 512 tiles per slide).
   20x slides use the model's 20x setting on the same physical window.
2. **Compartment of each cell.** The stroma-kept tissue label of the tile it falls in.
3. **Frozen feature list (17)**, densities per mm2 of tile area of that compartment in the windows:
   - lymphocytes in tumour; lymphocytes in stroma; immune exclusion = log((stroma + 1) / (tumour + 1)) of lymphocyte
     density; plasmocytes in stroma; macrophages in tumour; macrophages in stroma; neutrophils in all tissue;
     eosinophils in all tissue;
   - cancer-cell density in tumour; fibroblasts in stroma; mitotic figures per 1,000 cancer cells; apoptotic bodies
     per 1,000 cancer cells;
   - spatial: share of lymphocytes within 20 um of a cancer cell; median distance from a lymphocyte to its nearest
     cancer cell; share of macrophages within 20 um of a cancer cell;
   - nuclei: mean nuclear area of cancer cells; coefficient of variation of that area (pleomorphism).
   A feature present on fewer than 50% of slides is dropped by rule before testing (recorded).
4. **Prognostic test.** Per feature: median fill, z-score, univariate Cox against PFI stratified by cancer type
   (`check_e.cox_per_feature`), Benjamini-Hochberg over the cell family; passes if any q < 0.025 (as the tissue
   tier). Positive control declared now: lymphocyte density in tumour should come out protective (HR < 1); if it
   does not, the cell pipeline is reported as doubtful.
5. **Explanatory test.** The model's out-of-bag risk (as check R: best mean epoch, z-scored within round and type)
   regressed on the named biomarkers (tissue tier 23 + cell tier 17) with the paper's surrogate forest, 30% held out;
   held-out R2 compared with (i) a no-skill reference, the same fit on risks shuffled within type (20 shuffles), and
   (ii) the texture family's R2. Passes if the held-out R2 is above the no-skill 95th percentile. Reported with the
   permutation importance of each biomarker, so the explanation reads as "the model's risk follows TILs in the
   tumour, immune exclusion, ...". Run for the models that pass check I.
6. **Patients.** All cohort patients (none explored for this tier). Hospital share of each feature reported.
7. **Compute.** After the pre-processing ends (about Dec 1): Beast GPU on the slides kept on /data/storage and
   /data/scratch; the 1,500 slides processed on medomics-juan were deleted there after processing, so they are
   re-downloaded on the Beast (GDC about 30 MB/s, about 1.5 TB, about 14 h) or processed on medomics-juan after
   re-download there. Per slide only cell tables (centroid, class, nuclear area) are kept.

## Before freezing
- Juan accepts HistoPLUS's access terms on Hugging Face (his login).
- Speed pilot on 10 slides (GPU, about 30 min; with Juan's OK, it slows the pre-processing briefly) to set W, and a
  look at a few windows' cell maps for sanity. No survival data is read in the pilot.
- Code `analysis/pancan/cells.py` (windows, inference, cell tables, features) and `check_e_cell.py` (both tests),
  with tests; then the tag.

## Left to the builder
Batch sizes, file layout, the exact tumour-tile sampling seed, handling of slides with fewer than W tumour tiles
(fewer windows, recorded).

## Frozen (2026-11-27)

- **Model rule.** HistoPLUS if Owkin grants access to the weights by 2026-11-30 (23:59 Montreal time), otherwise
  HoVer-Net trained on PanNuke (TIAToolbox 2.1.3). Access was requested on 2026-11-27 and was still pending when this
  was frozen. Nothing about the features' survival association is looked at before the choice.
- **Windows.** 8 per slide, 512 x 512 um, centred on random tumour tiles (seed crc32 of the slide name; at most half
  overlapping): 8 x 8 run tiles at 40x, 4 x 4 at 20x. HoVer-Net works at 0.25 um/px (20x regions upsampled 2x).
- **Feature lists** (`analysis/pancan/cells.py`, `FROZEN_CELL`): HistoPLUS 17 as in decision 3; HoVer-Net 10
  (immune_density_tumour, immune_density_stroma, immune_exclusion, cancer_density_tumour, connective_density_stroma,
  dead_per_1000_cancer, immune_near_cancer_share, immune_to_cancer_median_distance, cancer_nuclear_area_mean,
  cancer_nuclear_area_cv). PanNuke's "inflammatory" class stands for all immune cells.
- **Tests** (`analysis/pancan/check_e_cell.py`): features present on fewer than half of the slides dropped; median
  fill, z-score, Cox stratified by cancer type, Benjamini-Hochberg, pass if any q < 0.025; positive control declared:
  lymphocytes (HoVer-Net: immune cells) in tumour protective (HR < 1). Explains: surrogate forest (500 trees, 30% held
  out) from tissue (23) + cell features to the run's out-of-bag risk; pass if held-out R2 is above the 95th
  percentile of 20 fits on risks shuffled within cancer type. Run on the models that pass check I.
- **Pilot (no survival data):** HoVer-Net on 10 slides found 5,800-22,800 nuclei in the windows; tumour nuclei 22-41
  um2. A padding bug in the outline areas (TIAToolbox 2.1 pads outlines with about +-32,768) was found and fixed in the
  pilot. The batched path (`cells_hv_fast.py`) gives the same nuclei as TIAToolbox's patch mode (16 patches; the same
  counts on all 10 slides) at about 30 s per slide on the shared GPU.
- **Production:** `analysis/pancan/cells_run.py`, after the pre-processing run. Its HoVer-Net path on a 40x and a 20x
  slide still needs a one-minute GPU check (Juan's OK); its HistoPLUS path stops itself if the cell coordinates do not
  fall on the inferred tiles.
- **Addendum, 2026-11-27 23:55 (before any survival association was computed).** The production path was checked on
  the GPU: a 40x slide (TCGA-55-8205: 15,375 nuclei against 15,404 in the pilot; it is resized from 0.252 to 0.25
  um/px as the rule says) and a true 20x slide (TCGA-HQ-A5NE, 0.5 um/px, 4 x 4 tiles: 10,279 nuclei). Of 3,508
  slides on the Beast, 160 are true 20x (mpp >= 0.4), 141 labelled 20x are really about 0.25 um/px, and 46 carry no
  mpp, so mpp is read from the slide first and from the magnification label only when missing
  (`cells_run.slide_mpp`). Tumour nuclei on the 20x slide measured 54 um2 against 22-41 on 40x slides, which may be a
  resolution effect of upsampling. Declared sensitivity analysis: both tests repeated without the true-20x slides
  (mpp >= 0.4); reported beside the main result, the verdicts stay those of the main analysis.
- **Rule applied, 2026-11-30 23:59:18 EST:** HistoPLUS access was still pending (Owkin: Antoine Olivier forwarded the
  request internally on 2026-12-01), so the cell tier's primary model is HoVer-Net (`cells_model_choice.txt`).
- **Declared secondary analysis (Juan, 2026-12-01), before any cell-tier outcome was computed:** if Owkin grants access
  later, `cells_run.py histoplus` runs on the same windows and both tests (`check_e_cell.py prognostic/explains
  histoplus`) are reported beside the HoVer-Net results, with the HistoPLUS list of 17 features, plus the agreement of
  HistoPLUS's lymphocyte density with HoVer-Net's immune density and with HistoAtlas's. The HoVer-Net results stay the
  primary verdict, as the frozen rule says.
- **HistoPLUS access and GPU test, 2026-12-02 (no survival data read).** Access was granted on 2026-12-02. (The earlier
  request had not reached Owkin-Bioptimus/histoplus; Juan requested again there.) Two fixes before the test passed:
  one pandas 3 call in HistoPLUS's own code (`drop(columns=..., axis=1)` to `drop(columns=...)`, same behaviour; local
  copy in third_party only, nothing redistributed), and the cell frame: HistoPLUS gives centroids and outlines per tile
  at the DeepZoom level, so `cells_run.histoplus_level0` moves them to level-0 pixels (the frame check in
  `histoplus_cells` caught this). Test, same windows as HoVer-Net: TCGA-55-8205 (40x) 10,714 cells in 20 s, cancer-cell
  nuclei median 42.5 um2, lymphocytes 17.4 um2; TCGA-HQ-A5NE (20x) 7,020 cells (HoVer-Net 10,279), cancer cells 5,137
  (HoVer-Net neoplastic 5,889).
- **HistoPLUS production fixes, 2026-12-03 (no survival data read).** Windows at the slide edge asked for DeepZoom
  tiles past the last one (fixed: clipped to the grid); slides with no tumour window give no cells, as in HoVer-Net; the
  batch is 4 tiles on a 16 GB GPU (medomics-juan), 16 on the Beast (same result). Slides whose pyramid has neither 0.25
  nor 0.5 um/px within HistoPLUS's own 20% tolerance (seen: 0.39 and 0.66 um/px) cannot run HistoPLUS: recorded
  (`<slide>.failed`), left out of the HistoPLUS secondary analysis only; HoVer-Net (primary) resamples and covers them.
- **Declared 2026-12-03, before any cell-tier outcome was computed:** HistoAtlas leaves out KIRC and KIRP because their
  cell shapes are outside HistoPLUS's training domain, so the HistoPLUS secondary analysis is also reported without
  KIRC and KIRP, beside the all-type result. The primary verdict (HoVer-Net) is unchanged.
