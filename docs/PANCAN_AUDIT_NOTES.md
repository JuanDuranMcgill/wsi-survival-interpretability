# Pan-carcinoma audit: what the dry runs taught us (2026-11-23)

Code: `analysis/pancan/` (plan `docs/superpowers/plans/2026-11-23-pancan-training-audit.md`). Everything below
was run on the 920 slides finished on 2026-11-23, on the Beast's CPU, while the preprocessing run used the GPU.
These are checks of the pipeline, not results: the cohort was incomplete and the runs were short.

## Check I depends on the number of compartments

The faithful test asks for an exact one-sided permutation p below 0.05 over the compartments. With the main labels
there are 4 compartments, so the smallest possible p is 1/24 = 0.042: only a perfect ranking of fusion weights
against risk-score Shapley shares passes. With the stroma-kept labels (5 compartments), a Spearman rho of 0.9 or
more passes (p = 5/120). This follows from the rule, not from data.

## Check R passes on a model with no skill

On the dry-run model (one round, 2 epochs, 282 out-of-bag patients, within-type C 0.504), "errors are predictable"
passed: AUROC 0.738 at q50 and 0.730 at q90, permutation p 0.0005. With the risk scores shuffled within each
cancer type (a model with no skill), the error classifier reached a mean AUROC of 0.674 (q50) and 0.695 (q90), and
60% (q50) and 40% (q90) of 10 shuffles passed. "Differs" passed in 0 of 2 (q50) and 1 of 2 (q90) shuffles. A
patient's error depends on how many comparable pairs the patient has, which follows cancer type and follow-up
time. `check_r.py` therefore reports this no-skill reference next to every verdict; the pass rules are unchanged
(Juan, 2026-11-23).

## The planted test cannot single out a compartment whose signal the others share

Planted outcome as in the paper (projection of each patient's mean stroma embedding on a random direction, oracle
within-type C 0.755), our model, stroma-kept labels, 5 hospital-held-out rounds of 30 epochs: the model learned it
(out-of-bag within-type C 0.639), but stroma ranked 4th by fusion weight and 3rd by Shapley value and local share
(Shapley +4.3 points, against tumour +5.0 and immune +4.4). Fusion weights stayed near 20% each. The same
projection of the other compartments correlates 0.58 to 0.68 with stroma's, so the other compartments really
carry the planted signal.

How much of a patient's stroma embedding is its own (cross-validated ridge R2 of the planted signal):

| Planted signal | From the other compartments | From stroma itself |
|---|---|---|
| Paper's (random direction) | 0.36 | 0.56 |
| Stroma-only, strongest direction after removing 10 PCs of each other compartment | 0.67 | 0.63 |
| Stroma-only, after removing 50 PCs (`planted.py make ... --specific`) | -0.02 | 0.16 |

A signal that lives only in stroma is barely learnable from 920 patients. The stroma-only planted test is ready
(`/data/processed/juan/pancan/planted/stroma_stroma_c75_specific.csv` on 920 slides; within-type oracle C 0.745)
and runs on the full cohort after the preprocessing ends, with its learnability checked first. That a slide's
compartments share most of their embedding variation is itself a finding about compartment-level attribution.

## Which kind of slide information predicts survival (exploratory)

Juan asked (2026-11-23) whether information outside single tissue types is being missed. `analysis/pancan/info_kinds.py`
scores five kinds of slide information, each as a Cox model stratified by cancer type over the same 20
hospital-held-out rounds, on 1,052 finished slides (302 PFI events), stroma-kept labels
(`results/pancan/info_kinds_stroma.json`, `info_kinds_stroma_rounds.csv`). Within-type out-of-bag C-index, mean
(SD over rounds):

| Kind of information | Alone | Shapley share of the gain |
|---|---|---|
| Global (mean embedding of all tissue) | 0.584 (0.039) | +0.031 |
| Arrangement (which tissues touch, tumour pieces) | 0.545 (0.038) | +0.028 |
| Morphology (mean embedding per compartment) | 0.571 (0.045) | +0.019 |
| Composition (tissue shares) | 0.535 (0.036) | +0.011 |
| Heterogeneity (spread within tissue, 1 mm region differences) | 0.517 (0.027) | +0.001 |
| All five | 0.590 (0.038) | |
| Clinical (age, sex, stage, grade) | 0.616 (0.037) | |
| Clinical plus all five | 0.624 (0.034) | |

Arrangement is weak alone but adds what the others lack: adding it to the other four raised the C-index by 0.024 on
average, in 18 of 20 rounds. The images added 0.008 to the clinical variables (better in 14 of 20 rounds).
Region-level heterogeneity added nothing here. Partial cohort; to be repeated on all slides.

## Why check E fails (2026-11-27)

`analysis/pancan/e_diagnostics.py` -> `results/pancan/check_e_diagnostics.json`, on the paper's model with weights at
1e-2 (1,789 patients, 508 events). Not a pipeline error: through check E's own Cox function the model's OOB risk
(HR 1.44 per SD) and stage (HR 1.58) come out at p < 1e-6, random noise at p 0.13, so features and outcomes are
matched. The pathomic features themselves carry nothing: of 312 tested, 10 have p < 0.05 and none p < 0.01, where
noise gives about 16 and 3 (smallest p 0.014). The paper's E found the same: 0 of 851 features in bladder and 0 of
875 in breast (`results/pathomic_vs_survival_{blca,brca}.json`).

Two reasons in the design. The features are H&E intensity and texture statistics, and the hospital explains a median
42% of their within-type variation (IQR 37-47%): they mostly measure staining and scanning. The paper's
90%-present rule also drops 504 of 840 features, every immune, fat and normal-epithelium feature; tested on the
patients who have them, none of those 488 passes either (smallest p 0.006).

Interpretable slide features behave differently. Of the 23 info_kinds features (tissue shares, which tissues touch
which, tumour pieces, spread), on the 1,021 patients that have them (287 events), one passes check E's rule:
immune_to_stroma, the share of immune tiles' neighbours that are stroma, HR 1.23 per SD, p 0.0012, q 0.028. Its
counterpart immune_to_tumour points the other way (HR 0.86, p 0.037). Immune cells kept in the stroma rather than
in the tumour go with worse progression-free survival, as in the known immune-excluded pattern. Exploratory and
found after looking; a confirmatory test needs the feature list frozen first and the full cohort.

## Check R, image-feature arm (declared 2026-12-02, before running it)

Check R's clinical arm on the full cohort (6,705 patients with OOB risk and clinical data; ours and experts_cal,
full_rw1e-2) passes the paper's rules at every quantile. Its AUROC is above the no-skill 95th percentile at q50 and
q70 for both models and at q80 for experts_cal (0.585 vs 0.584), not at q90 (ours 0.570 vs 0.602, experts_cal 0.580
vs 0.598). Declared after seeing this: the paper's second arm (image features as the predictors of where the model
errs) is run with the frozen check E families instead of the texture features:
- tissue: the 23 frozen tissue features, every patient that has them (the 1,052 explored patients are kept: they were
  explored for survival, not for model error);
- histoatlas: the frozen HistoAtlas features (present on at least half of the patients), exact-slide patients only
  (no KIRC, KIRP); errors and the no-skill null are computed on that same set.
Median fill and z-score as in check E. Everything else as the clinical arm: quantiles 0.5, 0.7, 0.8, 0.9; 200 MED3pa
runs; the same split seed; the no-skill reference with 20 shuffles. Pass rules unchanged. Reported beside the
clinical arm, which is not replaced. Code: `check_r_image_features.py`, `check_r.py --features <csv>`.

## Check E on the Study 1 patients with the biomarker families (declared 2026-12-13, before running it)

Study 1's check E used only texture features, while Study 2 used named biomarker families, so the two studies were
not tested the same way (Juan, 2026-12-13). This analysis gives Study 1 the Study 2 test, with Study 2's code and
rules unchanged. Nothing below was looked at with outcomes before this declaration; only feature coverage was counted.

- **Patients:** the Study 1 cohorts (`results/modelled_patients_{blca,brca}.txt`) that are in the Study 2 cohort with
  features: bladder 376 of 379, breast 1,055 of 1,060 (HistoPLUS 375 and 1,047; HistoAtlas 340 and 964). Each cancer
  is tested on its own. Outcome: PFI from the Study 2 cohort table (TCGA-CDR).
- **Families and features:** as in Study 2. Tissue arrangement (23) and HoVer-Net (10) are the primary families;
  HistoPLUS (17) and HistoAtlas (frozen 41) are the further families. The tissue-arrangement test leaves out the
  patients explored before that family was fixed (54 bladder, 160 breast) and reports all patients as secondary, as in
  Study 2.
- **First question (linked to outcome):** Study 2's rule. Features present on fewer than half of the slides dropped,
  median fill, z-score, univariate Cox against PFI (one cancer type, so no strata), Benjamini-Hochberg within the
  family, pass if any q < 0.025. Positive control: lymphocyte density in tumour (HoVer-Net: immune cells; HistoAtlas:
  intratumoral lymphocyte density) protective, hazard ratio below one.
- **Second question (explains the risk score):** Study 2's rule on each Study 1 model's out-of-bag risk score (our
  model: `oob_risk_{cancer}.npz`, `mean_risk`; ABMIL: `abmil_oob_risk_{cancer}.npz`). A 500-tree forest on the tissue
  features plus one cell family, or on HistoAtlas alone, R2 on 30% held out; pass if above the 95th percentile of 20
  fits on shuffled risk scores. Runs when the risk files are copied from Narval or Juan's Mac.
- Code: `analysis/pancan/check_e_study1.py`. Results: `results/pancan/check_e_study1_{prognostic,explains}.json`.
  Reported whatever they show; the pass rules are not changed.

## Whole slide as a sixth tissue type (side test, 2026-12-18/19)

Farhood suggested adding "the whole image as another tissue type alongside the others"; Juan: "lets run it".
`analysis/pancan/whole_bags.py` builds, per slide, a random sample of up to 1,024 tiles drawn from the five tissue
types in the slide's real proportions (from the bags, so the 'other' tiles, about 14% and mostly necrosis, are not in
it: their features for 1,499 slides are on medomics-juan only). `train.py --whole` adds it as the last compartment.
Same model and settings as the Study 2 model (runs_audit/stroma/ours/full_rw1e-2): 20 rounds, 30 epochs, region
weights at 1e-2. Run: runs_audit/stroma/ours/full_rw1e-2_whole; aggregates in results/pancan/whole_slide/.

| | Paper's model | + whole slide |
|---|---|---|
| Within-type OOB C (best mean epoch) | 0.625 | 0.625 |
| Weight % (tumour/normal/stroma/immune/fat/whole) | 31/17/23/16/13/- | 25/13/18/13/11/20 |
| Share of the risk score % | 40/11/27/13/9/- | 31/9/21/12/8/20 |
| Shapley on the C-index, pp | 5.3/0.4/5.0/0.8/1.0/- | 4.0/0.2/3.5/0.5/0.6/3.7 |
| Check I weights vs use | rho 0.90, p 0.042, pass | rho 0.89, p 0.017, pass |
| Check I use vs outcome | rho 0.70 [0.50, 1.00], pass | rho 0.77 [0.54, 0.94], pass |

Reading: the whole slide adds no prediction (same C-index); it takes about a fifth of the weight, of the risk score and
of the C-index credit, mostly from tumour and stroma, which it contains. Tumour and stroma remain the leading tissue
types and both check I questions still pass. Exploratory side test, not part of the frozen audit.
