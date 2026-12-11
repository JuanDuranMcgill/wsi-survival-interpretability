# Appendix audit (2026-12-10)

Source: `overleaf_now/appendix.tex` (2,497 lines), which matches the appendix of
`overleaf_now/manuscript_aim.tex` line for line. The main text is lines 1-1327 of the
manuscript. The manuscript was not edited.

How this was checked: every `\ref` in the main text and in the appendix was mapped to its
label, and every appendix section was read and compared with the main text and with the
other appendix sections. For the Study 2 gaps I also looked in `results/pancan/` and
`docs/` to see whether the numbers already exist. I did not open those result files to
check values.

Word counts below are rough (LaTeX source, tables included).

---

## 1. Short answer

**(a) What is necessary.** Almost everything holds something the paper relies on. The
main text reaches the appendix through six umbrella references: `app:methods`,
`app:results`, `app:case1`, `app:discussion1`, `app:reliabresults`/`tab:auroc` and
`app:pancan`, plus `tab:cohort` and `tab:findings`. Everything else is reached through
those. The real problem is repetition. The move put Study 1 in twice: "Methods in full"
repeats "Supplementary methods", and "Results in full" repeats "Supplementary results".
Only a few pieces are fully redundant (section 2, verdict "drop-candidate"). Merging
the duplicates would save roughly 2,000 words without losing any result.

**(b) Study 1 analyses with no Study 2 counterpart.** These make up most of the
appendix. The ones a reviewer will ask about first are the list of the 17 types with
per-type numbers, the features behind check "E", the tissue classifier's accuracy, the
flagged groups of check "R" and a clinical reference model (section 4).

**(c) Structure.** An overview section first, then A data and model, B check "I",
C check "E", D check "R", E the Study 1 walk-through and discussion, and F other. Each
check has a Study 1 part and a Study 2 part (section 5).

---

## 2. Section by section

"Main" = cited from the main text (lines 1-1327). "App" = cited from elsewhere in the
appendix. Line numbers are those of `appendix.tex` unless marked "main".

| # | Section (label) | Content | Study | Main | App | Overlap | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | **Methods in full** (`app:methods`) | Study 1 methods as they stood before the rewrite | 1 | Yes (main 342, 449) | No | Supplementary methods; main Methods | Keep the content, split it across A-D |
| 1a | Datasets + `tab:cohort` | Endpoint, inclusion, attrition, cohort table for BLCA/BRCA | 1 | `tab:cohort` yes (main 405) | Own | Main Data gives patients and events. The table's round rows repeat `app:training` | Keep, move to A.1, add a Study 2 table beside it |
| 1b | Preprocessing; "What a compartment name means"; "How decisively the labels were assigned" | Tiling, CONCH classes and prompt, pathologist review of labels (the only place with its results) | 1 | No | No (unlabelled) | "What a compartment name means" = main line 416. "How decisively" only points to `app:labels`. Magnification sentence repeats `app:magnification`. Pathologist review is repeated in the Study 1 limitations | Keep, move to A.2. The two short paragraphs are drop-candidates: nothing is lost, because the main text and `app:labels` say the same |
| 1c | Graph encoding and survival prediction; Training configuration; Out-of-bag predictions; Two versions of the model | Architecture (k-NN, diffusion, attention), fusion equation, OOB averaging, main model vs retrained models | 1 (architecture both) | No | No (unlabelled) | Equation = main `eq:fusion` word for word. Training pointer and OOB paragraph overlap `app:training`. "Two versions" is restated in main 472-474, in Results in full (Performance context), in Study 1 limitations (1390-1395) and in `app:training` | Keep, move to A.3 (the only architecture description; Study 2 points to it). Trim: cite `eq:fusion` instead of repeating it, and keep "two versions" here only |
| 1d | Baselines and confounder checks | Clinical-only Cox, risk + clinical Cox, site partial R², Kruskal-Wallis | 1 | Via `app:methods` (main 449) | No | None | Keep, move to A.4 |
| 1e | Interpretability (I): region fusion weights (7 paragraphs) | Weight averaging, exact Shapley, two controls, subsets, held-out hospitals, ABMIL, planted outcomes, epoch selection | 1 | No | No | `app:auditdetails` repeats the 20 rounds, the diffusion rerun, ABMIL coalition scoring and planted run 2. The sentence "run twice, same draws in different orders" appears three times (346-350, 1733-1741, 1611-1613). Epoch selection repeats `app:training` | Keep, move to B.1, merge `app:auditdetails` and `app:planted` into it |
| 1f | Explainability (E) | RF surrogate, clinical/pathomic sets, fidelity, three checks, top-30 subset for R | 1 | No | No | `app:explainsettings` repeats the three checks, and the top-30 selection appears twice (378-382, 1774-1785) | Keep, move to C.1, merge `app:explainsettings` |
| 1g | Reliability (R): MED3pa (3 paragraphs) | 16 tests, censoring-aware error, threshold and baseline, 60/40 split, in-profile C-index, pointer to conformal | 1 (adaptation general) | No | No | The "zero error for censored patients" argument appears twice (414-416, 1789-1793), and so do the 200 MED3pa runs on the discovery set. Main `sec:reliability` is the short version | Keep, move to D.1, merge `app:reliabdetails` and `app:thresholds` |
| 1h | Running the audit on another model | What the audit needs from a model | General | No | No | Main `sec:portability` says the same in more detail | **Drop-candidate.** Lost: one sentence, that only the planted test retrains the model and so needs its training code. It could go into `sec:portability` |
| 2 | **Results in full: bladder and breast cancer** (`app:results`) | Every Study 1 analysis | 1 | Yes (main 652, 716, 763, 786, 1208) | No | Supplementary results | Keep, split across A-D |
| 2a | Performance context and tissue labels (`sec:backbone`) | C-index, IPA, clinical Cox, HR of risk score, site partial R², sex, label confidence | 1 | No | Yes (8×) | IPA numbers repeated word for word in `app:calibration`. Sex repeats `app:calibration`. Label confidence repeats `app:labels`. Site numbers are also in main 697-699 and the Study 1 discussion | Keep, move to A.4. Trim the IPA, sex and label sentences to one line each, or fold `app:calibration` in here |
| 2b | Interpretability (`sec:res_interp`), opening | Weights near uniform, logit band, permutation null, cross-region attention | 1 | No | Yes (16×) | `app:weights` (`tab:weights`); main 703-706 | Keep, move to B.2 with `app:weights` |
| 2c | Exact Shapley values + `fig:weight_vs_shapley` + `tab:shapley` | Core Study 1 check "I": ρ values, patient bootstrap, rarity, model use, interactions, shuffled outcomes | 1 | No (main `fig:weights` points to `app:results`) | `tab:shapley` 4× | `fig:weight_vs_shapley` overlaps main `fig:weights` (same 20 models). The robustness sentence repeats `app:robust` and the bootstrap intervals repeat `tab:patboot` | Keep (core). The figure is the most expendable item: `tab:shapley` has the same numbers with intervals |
| 2d | Retraining with fewer compartments | Subset results | 1 | No | No | `app:subsets` repeats the nested-choice numbers word for word (−3.74, −1.99 [−4.13, +0.15], −0.79, −0.33) and the "three lowest keep most of the gain" point. The necrosis and adipose numbers are in `tab:subsets` | **Merge into `app:subsets`.** Nothing lost |
| 2e | Hospitals the model never saw | Held-out-site Shapley | 1 | No | No | Main 741-743 (summary); Study 1 discussion | Keep, move to B.2 |
| 2f | A standard attention model | ABMIL attention vs Shapley | 1 | No | No | Main 745-749 (summary) | Keep, move to B.2 |
| 2g | When the driving compartment is known + `tab:planted` | Planted-outcome results | 1 | No | `tab:planted` 2× | Complemented by `app:plantedlimits`; main 731-734 | Keep, move to B.2, put `app:plantedlimits` right after it |
| 2h | Explainability (`sec:res_explain`) + `fig:importance` | Surrogate ranking, fidelity, outcome test, permutation importance | 1 | No | Yes (4×) | `app:explaindetails` repeats q = 0.064/0.149, HR 0.78 p = 0.001, the 2.8/5.4 directions and the pathologist comments (their third appearance) | Keep, move to C.2, merge with `app:explaindetails`, each number once |
| 2i | Reliability (`sec:res_reliab`) | AUROC headline, 3 of 159 profiles | 1 | No | Yes (2×) | `app:reliabresults` holds the tables; main 790-798 | Keep, move to D.2, merge with `app:reliabresults` |
| 2j | Explainability and reliability on ABMIL (`sec:res_abmil_er`) | ABMIL E and R summary | 1 | No | **No** | `app:abmiler` (settings + `tab:abmiler`) covers the same | **Merge with `app:abmiler`** into D.4 |
| 3 | **One patient of Study 1** (`app:case1`, `fig:case1`) | BRCA patient walk-through | 1 | Yes (main 1054) | Own | None (Study 1 counterpart of main `sec:case`) | Keep, move to E.1 |
| 4 | **Discussion of Study 1 in full** (`app:discussion1`) | Old discussion | 1 | Yes (main 1140, 1226) | No | Main Discussion | Keep in trimmed form, E.2-E.3 |
| 4a | Principal findings + `tab:findings` | Hypothesis held in part; clinical increment; per-check summary table | 1 | `tab:findings` yes (main 352, now stale, see section 3) | Yes | Main Principal findings (1083-1099). `tab:findings` repeats Results in full, and main `tab:res_small` + `fig:glance` now do its job | Trim. `tab:findings` is a drop-candidate once the `tab:audit` caption points to `fig:glance`. Lost: a one-table verbal summary of Study 1 that also covers Brier and labels; every number in it is in Results in full. Keep the paragraph on what the risk score adds to clinical variables |
| 4b | Interpretability: what the weights do and do not show | Substitution, rarity, necrosis across hospitals, adipose vs DIMAF-X, site confound | 1 | No | No | Main 1134-1140 is a short version | Keep, move to E.2 (cut restated numbers) |
| 4c | Explainability and reliability | Surrogate explains the model; adipose = tumour-fat boundary; why predictable error does not mean different C-index | 1 + general | No | No | Main 1158-1166 (short) | Keep, move to E.2. The paragraph on why profiles and C-index can disagree is general; consider moving it to D or the main Discussion of check "R" |
| 4d | Clinical use and reporting; Recommendations; Relation to other tools | Clinical-use caveats, unblinded pathologist review, five reporting recommendations, other tools | 1 + general | No | No | **"Relation to other tools" repeats main 1186-1199 almost word for word.** The clinical-use paragraph partly overlaps main "Towards the clinic" | "Relation to other tools": **drop-candidate** (lost: its last two sentences on Study 1 cohort size). Recommendations: keep, move to F.1, update (section 3). Pathologist-blinding paragraph: move to E.3 |
| 4e | Limitations and future work; Future work | Study 1 limits: data size, 8-9 compartments, internal validation, CONCH labels, stain/site/magnification, analyses not set in advance, resolution, choices not varied | 1 | No | No | The data-size and internal-validation paragraphs overlap main 1201-1229. Future work lists "cohorts with several times more events", which Study 2 has now done | Keep the Study 1-specific limits in E.3 and merge `app:choices` into them. Trim data size. Move future work to F.3 and update it |
| 5 | **How decisively the tissue labels were assigned** (`app:labels`) | CONCH softmax confidence, near-ties, runner-up class | 1 | No | Yes (3×) | One-line summaries in 1b, 2a and `tab:findings` | Keep, move to A.2 |
| 6 | **Reading the profile thresholds** (`app:thresholds`) | How to read integer-coded and standardised rule cut-points | 1 | No | Yes (2×) | None | Merge into D.1 |
| 7 | **Conformal lower bounds on PFI time** (`app:conformal`) | Per-patient time bounds; coverage by stage; stage III-IV BRCA shortfall | 1 | **No (the main text never mentions conformal)** | Yes (3×: 1g, 4d, calibration) | None | Keep, it is not redundant. Move to D.5, or to the supplementary file. Lost if removed: the only per-patient time bound and the stage III-IV BRCA shortfall, which the Study 1 discussion and recommendations use |
| 8 | **Clinical variables** (`app:clinical`) | The 21 and 25 Study 1 variables | 1 | No | Yes (`tab:cohort` caption) | None | Keep, move to A.1, add the Study 2 list |
| 9 | **Runs** (`app:runs`, `tab:runs`) | Batch sizes, clusters, every Study 1 run | 1 | No | Yes (2×) | `app:training` points here | Keep, move to A.3, add Study 2 rows |
| 10 | **Semi-synthetic outcomes** (`app:planted`) | Planted-outcome formula | 1 (formula general) | No | Yes (3×) | 1e and `app:auditdetails` | Merge into B.1 |
| 11 | **Supplementary methods** (`app:suppmethods`) | Header | - | No | No | - | Dissolve |
| 11a | Training configuration and run details (`app:training`) | Completed rounds, schedule, sizes, epoch-selection note | 1 | No | Yes (4×) | 1c and the epoch-selection paragraph of 1e | Merge with 1c, move to A.3 |
| 11b | Shapley, ABMIL and planted-outcome details (`app:auditdetails`, `tab:patboot`) | Interval meaning, numerical checks, patient-level bootstrap, ABMIL exact scoring, IG baseline | 1 | No | Yes (5×) | 1e (20 rounds, diffusion run, ABMIL, planted) | Merge into B.1. The patient bootstrap and `tab:patboot` are unique |
| 11c | Explainability settings (`app:explainsettings`) | Forest sizes, effective directions, permutation design, outcome-test exclusions, top-30 subset | 1 | No | Yes (2×) | 1f | Merge into C.1 |
| 11d | Reliability profiling details (`app:reliabdetails`) | Comparable-pair counts, 5% recurrence rule, IPCW Brier | 1 | No | Yes (2×) | 1g | Merge into D.1 |
| 11e | Further limitations and choices not varied (`app:choices`) | Limits of planted test; choices not varied | 1 | No | Yes (1×) | 4e | Merge into E.3 |
| 12 | **Supplementary results** (`app:suppresults`) | Header | - | No | No | - | Dissolve |
| 12a | Calibration and sex (`app:calibration`) | Calibration slope, IPA, sex | 1 | No | Yes (3×) | IPA word for word in 2a | Keep, move to A.4 (merge with 2a) |
| 12b | Scan magnification (`app:magnification`) | Pixel size by site; magnification vs site effect | 1 | No | Yes (3×) | None | Keep, move to A.4 |
| 12c | Fusion weights over all rounds (`app:weights`, `fig:wsi_highlights`, `tab:weights`) | Main-model weights; slide overlays | 1 | No | Yes | 2b describes them | Keep `tab:weights` in B.2. `fig:wsi_highlights` can be cut (lost: an illustration of where the two top-weighted compartments sit) |
| 12d | Single-region ablation (`app:ablation`, `fig:weight_vs_ablation`) | Earlier separate deletion run; weight vs deletion; redundancy R² | 1 | No | Yes (5×) | The deletion column of `tab:shapley` (same idea, retrained models) and 2c's note on which effects reproduce | Trim, move to B.2. Keep a short deletion paragraph and the redundancy analysis (unique). The figure can be cut (lost: the earlier run's view, BLCA ρ = −0.69) |
| 12e | Robustness of the weight-Shapley comparison (`app:robust`) | Diffusion, masked removal, last epoch | 1 | No | Yes (2×) | The diffusion ρ = +1.00/+0.87 is also in 1c (140-143) | Keep, move to B.2 |
| 12f | Retraining on subsets (`app:subsets`, `tab:subsets`) | Subset retraining, nested choice | 1 | No | Yes (2×) | 2d | Keep, move to B.2, absorb 2d |
| 12g | Planted outcomes: limits (`app:plantedlimits`) | IG completeness, limits | 1 | No | Yes (1×) | None | Merge into B.2 after 2g |
| 12h | Explainability details (`app:explaindetails`, `fig:clinical_importance`) | Feature correlation, pathologist comments, outcome-test counts and null, negative permutation importance | 1 | No | Yes (5×) | 2h | Merge with 2h, move to C.2 |
| 12i | Reliability: all tests, confounds, profiles (`app:reliabresults`, `tab:auroc`, `tab:profiles`) | 16 AUROCs, confound checks, accuracy example, profile table | 1 | **Yes (main 812-813)** | Yes (4×) | 2i | Keep, move to D.2 |
| 12j | Explainability and reliability on ABMIL (`app:abmiler`, `tab:abmiler`) | ABMIL settings and comparison table | 1 | No | Yes (3×) | 2j | Merge with 2j, move to D.4 |
| 12k | Architecture directions (`app:future`) | Patient-specific weights, additive head, redundancy penalties | General (Study 1 examples) | No | Yes (2×) | None | Keep, move to F.2, trim |
| 12l | An additive head: pilot (`app:ga2m`) | Ten-round GA2M pilot | 1 | No | Yes (1×) | None | Keep, move to F.2 |
| 13 | **The seventeen carcinoma types: details** (`app:pancan`) | Study 2 cohort, labels, model, comparison, check changes, events subsets | 2 | Yes (main 342) | No | **Most of it restates the main Methods** (Data; preproc 412-415; encoding 432-435; evaluation 442-446; `sec:weights_methods`; E 508-547; R 586-591; events 593-597). New here: the "other" class; stroma includes vessels and muscle; one cancer type per batch; ABMIL trained the same way; hospitals held out stratified by type; one epoch for all checks, chosen on best mean C-index; eight 512 µm windows; q < 0.025; 5 rounds per subset, drawn within type | Keep, expand (section 4), split into the Study 2 halves of A-D |

---

## 3. Stale references and leftovers from the move

These came from moving text unchanged. None changes a result.

1. **`\ref{sec:encoding}` for the two model versions** (lines 224, 483, 532, 1395). Main
   `sec:encoding` no longer describes the main model and the retrained models. They are
   described in "Methods in full > Two versions of the model", which has no label. Add a
   label there and point to it.
2. **`\ref{sec:weights_methods}` for epoch-selection optimism** (line 1345). The main
   section does not discuss it; the "Epoch selection" paragraph of Methods in full does.
   Lines 191 and 565 also point to the main section for the full Shapley procedure, which
   is only in Methods in full.
3. **"the stricter remove-and-retrain test ... of the main text"** (line 1972). That test
   is now in the appendix.
4. **"the two compartments the Discussion uses as examples"** (line 1422). The main
   Discussion no longer does this; the Study 1 discussion does.
5. **"bears directly on the Discussion"** (line 2428). Same issue.
6. **Main `tab:audit` caption** (main 352) says `tab:findings` "summarises what each
   check found for our model". `tab:findings` covers Study 1 only; `fig:glance` now does
   this for both studies.
7. **Stray `\label{sec:bounds}`** (line 1170), inside a Discussion paragraph and never
   cited.
8. **Recommendations for reporting** (4d) say nothing about the no-skill reference,
   which the main text calls essential for check "R" (main 1161-1165). They also do not
   recommend readable biomarkers for check "E". Update them if they move to F.1.
9. **Future work** (4e) lists "cohorts with several times more events", which Study 2
   has now done.
10. Main `tab:audit` lists Study 1 tests for every check (permutation against uniform,
    ablation, masked removal, Brier, site test, classifier confidence). Several were not
    run in Study 2. Either report them for Study 2 or mark them as Study 1 tests.
11. Aside, in the main text: **Study 2 check "E" says the same thing twice.** Main
    887-896 and 903-910 repeat the counts (10 of 23, 5 of 10, 8 of 17, 11 of 37), the
    hazard ratios (0.90, 0.87) and the R² sentence.

---

## 4. Study 2 gaps

For each Study 1 analysis in the appendix: does Study 2 have an equivalent anywhere
(main text or `app:pancan`), would a reviewer expect one, and do the numbers already
exist in the repo? The last column only says whether a file exists; I did not check the
values in it.

| Study 1 analysis (where) | Study 2 equivalent? | Reviewer expects? | Already in repo? |
|---|---|---|---|
| Per-type cohort table (`tab:cohort`) | **No.** The 17 types are never named. Only totals are given (6,937 patients / 1,998 events; 6,705 / 1,874 analysed) | **Yes, certainly.** Also, BLCA and BRCA are 2 of the 17 (`results/pancan/manifest_by_type.csv`), and the paper never says so. Reviewers will ask how Study 2's bladder and breast patients relate to Study 1. A per-type C-index would answer that and link the two studies | `manifest_by_type.csv` (patients, events, sites per type). A per-type C-index would have to be computed from the OOB risks |
| Clinical variables (`app:clinical`) | No. The variables used by check "R" and the clinical reference model are not listed | Yes (easy) | `results/pancan/clinical_variables_check.csv` |
| Tissue label validation (1b pathologist review; `app:labels` confidence and near-ties) | **Partial.** One sentence says the classifier was tested on unseen hospitals and slides. No numbers, no confidence or near-tie figures, no pathologist review of Study 2 labels. The main text gives a number (0.52) only for CONCH, the classifier that was dropped | **Yes, high.** Every check rests on the labels | `docs/TISSUE_CLASSIFIER_RESULTS.md`, `results/pancan/tissue_classifier_tests.csv`: recall and precision per class on held-out sets. Per those notes, stroma narrowly missed its pre-set bar (BCSS recall 0.843 against 0.85, and on Brummer kidney) and was kept as its own class. If the numbers are reported, this needs to be stated |
| Training and run configuration (`app:training`, `tab:runs`) | **Partial:** 20 hospital-held-out rounds, 10× weight learning rate, one type per batch, best epoch the third of ten (in the Discussion). Missing: schedule, batch size, share of patients held out per round, the run list (main, slower rate, planted stroma, ABMIL, 12 subsets × 5 rounds, 20 no-skill shuffles). The epoch is chosen on the held-out C-index. Study 1 calls this "slightly optimistic" and checks the last epoch; Study 2 does neither | Yes. Epoch selection is a likely reviewer question | `results/pancan/site_rounds_summary.csv`; `audit_summary.json` (epoch per run) |
| Performance context: clinical-only Cox, risk + clinical, CIs (`sec:backbone`) | **No.** Only C = 0.636 (ours) and 0.644 (ABMIL), no interval. Yet the main Methods (main 446-449) say a clinical Cox model "serves as the reference" | **Yes, high.** In Study 1 the clinical model ranks better than the image model, so readers will ask the same of Study 2 | Partial-cohort numbers in `docs/PANCAN_AUDIT_NOTES.md`; no full-cohort result found |
| Source-site effect on the risk score (`sec:backbone`) | Partial: hospitals are held out by design, and texture features show a 42% site share. There is no partial R² of hospital on the risk score | Moderate | Not found |
| Magnification (`app:magnification`) | **No** | Moderate to high for the cell-count features (HoVer-Net on fixed 512 µm windows; scan resolution varies by TCGA site) | **Sensitivity runs exist but are not reported:** `results/pancan/check_e_cell_*_no20x.json` (also `*_nokidney.json`) |
| Calibration and sex (`app:calibration`) | No | Low to moderate. `tab:audit` lists Brier under performance context, so report it or mark it Study 1 only | Not found |
| Per-tissue weight / model use / Shapley table with intervals (`tab:shapley`, `tab:weights`) | Partial: `fig:weights_pancan` and the top-two numbers in the text. No table for all five types with intervals, and no deletion column | Moderate (easy to add) | From the run outputs (not checked) |
| Bootstrap for the second check-"I" question (`tab:patboot`) | Partial: the interval 0.50-1.00 is reported, but how it was resampled (patients within type? within held-out hospitals?) is not described | Moderate. It is the pass rule | `audit_summary.json` (`ci95`) |
| Planted-signal details (`app:planted`, `tab:planted`, `app:plantedlimits`) | **Partial: verdict only.** Missing: which construction was used (the paper's random direction, or the stroma-specific variant in `docs/PANCAN_AUDIT_NOTES.md`), the true risk's C-index, the model's C-index on the planted outcome, rounds, and the rank under each measure | **Yes.** The notes show the random-direction signal is largely shared with the other compartments, so readers need to know which version was used | Notes only |
| Other check-"I" controls: shuffled outcomes, rarity, subset retraining, masked removal, diffusion, last epoch (2c, `app:robust`, `app:subsets`) | Only the rerun at the slower learning rate. Held-out hospitals are built into the design | Low to moderate. A shuffled-outcome run would directly support "Why Study 2 passes" (that the weights now follow outcome). Otherwise, say in one sentence that these were not repeated | Not found |
| ABMIL (2f, 2j, `app:abmiler`) | **Minimal.** C = 0.644, and "ABMIL gave a similar picture" for check "R", with no numbers anywhere. There is no check "I" (attention vs Shapley) and no check "E" for ABMIL in Study 2 | Yes for the check "R" numbers (a claim with nothing behind it). Moderate for check "I", since Study 1 makes attention a headline | `audit_summary.json` has check "R" results for ABMIL and no check-"I" entry, so check "I" was probably not run |
| Check "E" feature lists with HR and q per family (`fig:importance`, `app:explaindetails`) | **Partial:** counts per family (`tab:res_pancan_e`), the immune-cell hazard ratios, and the 0.86-1.12 range in the case study. Missing: feature definitions (23 arrangement, 10 HoVer-Net, 17 HistoPLUS, 37 HistoAtlas) and, for each feature, HR, interval, q and direction. The surrogate ranking, step one of check "E", is not reported for Study 2 | **Yes, high.** "The slide shows biology a pathologist knows" rests on which features pass | `results/pancan/check_e_*_prognostic*.json`, `check_e_tissue.json` |
| Texture diagnostics (`app:explaindetails`, `app:explainsettings`) | Partial: 1,789 patients, 0 of 312 pass, 42% site share. Missing: why only 1,789 patients, and the 90%-present rule (per the notes it drops 504 of 840 features, including every immune, fat and normal-epithelium feature). Also the nominal p-values against noise | Moderate. A reviewer will ask why texture ran on about a quarter of the cohort | `results/pancan/check_e_diagnostics.json`; `docs/PANCAN_AUDIT_NOTES.md` |
| Check "R" AUROCs per cut-off with the no-skill reference (`tab:auroc`) | **Yes:** main `tab:res_pancan_r`. Missing compared with Study 1: intervals or permutation p, prevalence, discovery and evaluation sizes, number of shuffles (20), confound checks (follow-up, pairs, site) | Moderate | `audit_summary.json` |
| Flagged groups (`tab:profiles`, "3 of 159") | **Partial:** three groups are named in the text (KIRC 0.78, KIRP 0.77, stroma rarely bordering tumour 0.54). Missing: recurring profiles per setting, how many differ, and a table with n, prevalence, C-index and interval. Also not stated: the HistoAtlas arm leaves out KIRC and KIRP (per the notes). The "18 of 20 shuffles" figure in the Discussion has no table behind it | **Yes, high.** "7 of 12 settings" and the kidney and stroma groups are main claims | Check "R" outputs (`differs` flags in `audit_summary.json`) |
| Events curve per repeat (`fig:events`) | Partial: the figure shows check "I", and the text gives check "R" (clinical, median cut-off). Missing: a per-repeat table for every check, arm and cut-off, the C-index per subset, and whether check "E" was run on the subsets | Moderate | `results/pancan/curve_summary.csv`, `curve_subsets_counts.csv` |
| Pathologist review | No, for Study 2 | Moderate, since the check-"E" headline is about biology a pathologist can read | - |
| Conformal bounds (`app:conformal`) | No | Low (the main text does not mention it) | - |
| Patient walk-through | **Yes** (main `sec:case` is Study 2) | - | - |

**Ranked, most important first:**

1. Per-type cohort table naming the 17 types, with per-type C-index. State that BLCA and
   BRCA are among them.
2. Check "E" feature tables: definitions, and HR, q and direction for every feature in
   every family.
3. Tissue classifier validation: held-out recall and precision per class, and that stroma
   narrowly missed its pre-set bar.
4. Check "R" flagged-group table. State that the HistoAtlas arm leaves out the kidney
   types, and give the source of "18 of 20".
5. Clinical-only reference model with an interval on the C-index.
6. Training and run configuration, including that the epoch is chosen on the held-out
   C-index.
7. Planted-stroma construction and per-measure ranks.
8. ABMIL numbers in Study 2 (check "R" at least).
9. Magnification sensitivity for the cell features (the runs already exist).
10. Texture diagnostics (why 1,789 patients).

---

## 5. Proposed order

### Overview (new first appendix section)

One line per section, saying which study it covers. A skeleton (to be written up through
the paper-writing check):

- **A. Data, model and performance context.** Cohorts, tissue labels, the model and how
  it was trained, how well it predicts, and the cohort-size subsets, for both studies.
- **B. Check "I".** How the weights were tested, then the Study 1 and Study 2 results.
- **C. Check "E".** The surrogate and the features, then the Study 1 and Study 2 results.
- **D. Check "R".** How MED3pa was adapted, the Study 1 and Study 2 results, ABMIL, and
  the conformal bounds (Study 1).
- **E. Study 1 in full.** One patient through the audit, the discussion and the
  limitations of Study 1.
- **F. Other.** Recommendations for reporting, architecture directions, future work.

### A. Data, model and performance context (both studies)

| New | Study 1 part (from) | Study 2 part (from) |
|---|---|---|
| A.1 Cohorts and clinical variables | 1a Datasets + `tab:cohort`; 8 `app:clinical` | 13 "Cohort" + **new** per-type table + clinical variable list |
| A.2 Tissue labels | 1b Preprocessing (tiling, CONCH, pathologist review); 5 `app:labels` | 13 "Tissue labels" + **new** classifier validation |
| A.3 Model, training and runs | 1c architecture (equation by reference), OOB predictions, two versions; epoch-selection paragraph of 1e; 11a `app:training`; 9 `app:runs` | 13 "Model and training" + "Comparing patients fairly" + **new** Study 2 rows in the run table |
| A.4 Performance context | 1d baselines (methods); 2a results; 12a `app:calibration`; 12b `app:magnification` | **New:** clinical reference, site effect, magnification sensitivity |
| A.5 Cohort-size subsets | - | 13 "How many events" + **new** per-repeat table for all checks |

### B. Check "I"

| New | Content (from) |
|---|---|
| B.1 Methods | Study 1: 1e (Shapley, controls, subsets, hospitals, ABMIL, planted) + 11b `app:auditdetails` (+ `tab:patboot`) + 10 `app:planted`. Study 2: 13 "Changes to the checks" (check "I" part) + **new** planted-stroma construction and bootstrap method |
| B.2 Results, Study 1 | 2b opening + 12c `tab:weights` → 2c Shapley (`tab:shapley`) → 12e `app:robust` → 12d ablation, trimmed, with redundancy → 12f `app:subsets` (absorbing 2d) → 2e hospitals → 2f ABMIL attention → 2g planted (`tab:planted`) + 12g `app:plantedlimits` |
| B.3 Results, Study 2 | **New:** per-tissue table with intervals, planted details, slower-rate rerun |

### C. Check "E"

| New | Content (from) |
|---|---|
| C.1 Methods | Study 1: 1f + 11c `app:explainsettings`. Study 2: 13 check-"E" part + **new** feature definitions |
| C.2 Results, Study 1 | 2h (`fig:importance`) + 12h `app:explaindetails` (`fig:clinical_importance`) |
| C.3 Results, Study 2 | **New:** feature tables per family (HR, q, direction); texture diagnostics |

### D. Check "R"

| New | Content (from) |
|---|---|
| D.1 Methods | Study 1: 1g + 11d `app:reliabdetails` + 6 `app:thresholds`. Study 2: 13 check-"R" part + no-skill reference details |
| D.2 Results, Study 1 | 2i + 12i `app:reliabresults` (`tab:auroc`, `tab:profiles`) |
| D.3 Results, Study 2 | **New:** flagged-group table; AUROC details |
| D.4 ABMIL, checks "E" and "R" | 2j + 12j `app:abmiler` (`tab:abmiler`), plus Study 2 ABMIL numbers |
| D.5 Conformal bounds (Study 1) | 7 `app:conformal` |

### E. Study 1 walk-through and discussion

| New | Content (from) |
|---|---|
| E.1 One patient of Study 1 | 3 `app:case1` |
| E.2 Discussion of Study 1 | 4a trimmed (`tab:findings` optional), 4b, 4c, clinical-use paragraph of 4d |
| E.3 Limitations of Study 1 | 4e limitations + 11e `app:choices` + the pathologist-blinding paragraph of 4d |

### F. Other

| New | Content (from) |
|---|---|
| F.1 Recommendations for reporting | From 4d, updated for both studies (no-skill reference; readable biomarkers) |
| F.2 Architecture directions and the additive-head pilot | 12k `app:future` + 12l `app:ga2m` |
| F.3 Future work | Paragraph from 4e, updated |

### Removed or dissolved (with the author's OK)

- 1h "Running the audit on another model": its one extra sentence goes into main
  `sec:portability`.
- 4d "Relation to other tools": the main text repeats it.
- 2d "Retraining with fewer compartments": absorbed into `app:subsets`.
- 1b's two short paragraphs: the main text and `app:labels` cover them.
- Headers "Supplementary methods" and "Supplementary results": their subsections move
  into A-D.
- Optional: `tab:findings`, `fig:weight_vs_shapley`, `fig:wsi_highlights`,
  `fig:weight_vs_ablation`.

### Labels to keep or fix when moving

The main text cites `app:methods`, `app:results`, `app:case1`, `app:discussion1`,
`app:reliabresults`, `app:pancan`, `tab:cohort`, `tab:auroc` and `tab:findings`. If
`app:methods` and `app:results` stop being sections, either keep their labels on the
new A or B headings or change the main-text references. Main 652, 716, 763, 786 and
1208 would then point to the check-specific results (B.2, C.2, D.2), which makes them
more precise. Fix the stale references in section 3 at the same time.
