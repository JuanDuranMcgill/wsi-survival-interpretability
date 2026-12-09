# Paper storyline: the pan-carcinoma rewrite (draft for Juan, 2026-12-08)

A plan, not paper text. Nothing in Overleaf changes until Juan approves it. Backup: Overleaf project "BACKUP
2026-12-08 BLCA-BRCA version (do not edit)" and the history label "Before pan-carcinoma rewrite (2026-12-08)".

## The message in one sentence

A survival model's tissue explanations can look convincing and still be wrong; the IER audit tells the two apart,
and on 17 carcinoma types we show what it took for a model's explanations to pass most of the audit's checks.

## Act 1: a model that looks good fails (bladder and breast, the current paper, shortened)

- We designed a survival model that learns one number per tissue type, meant to show which tissue it relies on.
  We built the IER audit to test that claim and two other kinds of explanation. Check I asks whether the tissue
  numbers match what the model actually uses ("faithful") and whether they match survival ("prognostic"). Check E
  asks whether the image features used to explain the model's risk are themselves linked to survival. Check R asks
  whether we can tell in advance which patients the model predicts poorly, and whether it does worse in those groups.
- On TCGA bladder and breast cancer (163 and 139 progression events, that is, patients whose cancer progressed), the tissue numbers matched what the model used. What the
  model used did not reliably match outcome, and the other explanations failed too.
- The question this leaves: did the explanations fail because of the model, or because there were too few patients?

## Act 2: what it took to pass (17 carcinoma types, 6,937 patients, 1,998 events)

The same model and the same audit, with the pass rules fixed in code before the results were seen. Five things changed.

1. More events. On random subsets of the cohort, each size drawn 3 times, check I passes from about 600 events (2
   of 3 repeats, the pass rule) and in all 3 repeats at 1,200. It fails at 150 and 300.
2. Fair comparisons. Patients are compared only with patients of the same cancer type, and the hospitals used for
   testing are never seen in training.
3. Tissue numbers that can move. They now learn 10 times faster. On 1,853 patients this turned a fail into a pass;
   on the full cohort the model passes with either setting.
4. Features a pathologist can read, for check E. The paper's texture features carry no survival signal in any
   cohort: the hospital explains a median 42% of their variation within a cancer type, so much of what they measure is
   staining and scanning.
   Cell counts (from two independent cell-detection models) and tissue arrangement, both fixed before testing, are
   linked to survival. The cell features also explain about a quarter of the variation in the model's risk.
5. A no-skill reference for check R. A model with shuffled predictions passes "errors are predictable" in 30-75% of
   tries, so every result is compared with what such a model reaches.

What happened: our model passes check I, check E (cell and tissue features) and check R beyond the no-skill
reference. With image features as predictors it beats that reference at every cut-off (the error levels that define
a poorly predicted patient); with clinical variables, at the two lower cut-offs. All models
reach a similar accuracy (C-index about 0.64 within cancer type); they differ in whether their explanations pass the
audit, not in accuracy. Two other models show the same: ABMIL, a standard attention model with no tissue numbers,
passes checks E and R; calibrated tissue experts, built so that their tissue numbers equal what they use, also pass
check I.

## What stays honest

- The planted test (an artificial survival signal hidden in stroma): the model ranks stroma first and passes the
  prognostic test, but its tissue numbers still fail to match what it uses (faithful rho 0.30).
- With clinical variables, check R beats the no-skill reference only at the lower cut-offs.
- TCGA only; no external cohort.

## Discussion and take-home

Check a model's explanations with an audit like IER before trusting them. What it took here, as a recipe: about 600
or more events, comparisons within cancer type, held-out hospitals, interpretable features for check E, and a
no-skill reference for check R.

## Layout

Juan (2026-12-08): keep his style and narrative, make only the obvious changes, and run /humanize on changed text.
So the bladder and breast text stays where it is, as Act 1, with only the sentences that the new story contradicts
changed. Act 2 is added: a Methods subsection for the 17-type cohort and the changes listed above, a Results section
by check (I, E, R) plus the events curve, and new paragraphs in the Discussion. Abstract, highlights and the end of
the Introduction change to carry the two acts. Order of work: abstract first (sets the story), then highlights,
Introduction ending, Methods, Results, Discussion, Conclusion; one piece at a time, each shown before it is applied. The model that "works" is our own model trained on 17 types, so the change is clearly data and
evaluation, not a new architecture; the calibrated experts and ABMIL are supporting results.

## Sources

results/pancan/audit_summary.json and curve_summary.csv (I, R, curve); check_e_tissue.json, check_e_cell_*.json,
check_e_histoatlas_*.json (E); check_e_diagnostics.json and docs/PANCAN_AUDIT_NOTES.md (texture features, no-skill
reference); docs/HANDOFF_2026-11-24.md (1,853-patient runs, planted test). Cohort: 6,937 patients, 1,998 events.
Check R uses the 6,705 patients with an out-of-bag risk and clinical data (1,874 events); check E's feature tests
use 5,521 to 6,937 patients depending on the feature family.
