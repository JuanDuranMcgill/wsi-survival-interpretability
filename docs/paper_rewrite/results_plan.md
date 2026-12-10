# Results rewrite: plan (2026-12-10)

Juan: the Results are unreadable. Make a clear split between the models that fail (bladder and breast) and the model
that passes (17 carcinoma types). Numbers must be readable and compartmentalised. Plan first, then write it all, then
review together.

## Shape

Section 3 Results, two parts, same order inside each part: performance, check "I", check "E", check "R".

- Opening (3 sentences) + **new Figure 3, the audit at a glance**: a grid of pass/fail cells, five tests (rows) by
  bladder, breast, 17 carcinoma types (columns). The one picture that shows the failing models against the passing one.
- **3.1 Bladder and breast cancer: the models fail the audit.** Our model and ABMIL. **Table 3** holds the numbers
  (C-index, the two check "I" correlations, check "E" features tested/passing, check "R" AUROC and profiles).
  Text: 2-4 sentences per check, at most two numbers each. Keep the three existing zoom figures (one per check).
- **3.2 Seventeen carcinoma types: the model passes most checks.** **Table 4** holds the numbers (C-index; check "I";
  check "E" per feature family: patients, features passing, R^2 against no skill; check "R" AUROC against no skill per
  cut-off). Text as above, plus the planted stroma test (honest partial fail) and texture features (fail, hospital
  explains 42% of their variation).
- **3.3 How many events the audit needs** + **new Figure 5, the events curve**: repeats passing check "I" (0-3) against
  events (150, 300, 600, 1,200, full cohort), pass line at 2 of 3, bladder (163) and breast (139) marked.
  This joins the two parts: the bladder and breast cohorts sit where the curve still fails.

## Where the old text goes

The current Results move verbatim to a new appendix section "Results in full: bladder and breast cancer", keeping
their labels so every existing cross-reference still resolves. Moved there: weight table, Shapley table, planted
table, weight-vs-Shapley and importance figures. Nothing is deleted. A history label is set in Overleaf before the
change.

## Not in the main text

Calibrated experts (not in the Methods), learning-rate sensitivity details, ABMIL check "E" surrogate details,
conformal bounds. They stay in the appendices.

## Sources

Bladder and breast: the current Results text (copied before the change). 17 types: results/pancan/audit_summary.json,
curve_summary.csv, check_e_tissue.json, check_e_cell_*_all.json, check_e_histoatlas_*.json, check_e_diagnostics.json;
planted stroma from docs/HANDOFF_2026-11-24.md (2026-12-07 entry). Main 17-type model: ours, weights 10x faster
(full_rw1e-2), as in Appendix "The seventeen carcinoma types".

## Checks before Juan sees it

Every number traced by a separate agent against the sources; outsider reader; /humanize rules; compile clean.
