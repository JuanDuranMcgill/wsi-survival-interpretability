# Appendix restructure: working plan (2026-12-10, Juan said "Yes, do it")

Source map: docs/paper_rewrite/appendix_audit.md (every section, its new place, gaps ranked).
Current appendix copy: scratchpad overleaf_now/appendix.tex (taken after the Discussion rewrite).

## Order
Overview (new) -> A data/model -> B check I -> C check E -> D check R -> E Study 1 in full -> F other.
Inside B-D: methods (Study 1, Study 2), Study 1 results, Study 2 results.

## Rules
- Move blocks unchanged; edit only headings, stale references and true duplicates.
- Drop only verbatim duplicates of the main text: "Running the audit on another model" (its one extra sentence,
  that only the planted test retrains the model, goes to main sec:portability), "Relation to other tools" in the
  Study 1 discussion, "Retraining with fewer compartments" (absorbed by app:subsets), the two short paragraphs of
  1b, the empty headers "Supplementary methods/results". Keep all figures and tables.
- Keep every label the main text cites (app:methods, app:results, app:case1, app:discussion1, app:reliabresults,
  app:pancan, tab:cohort, tab:auroc, tab:findings); put app:methods on A, app:results on B.2 (or keep as anchors).
- Fix stale refs (audit section 3): sec:encoding -> new label on "Two versions of the model"; sec:weights_methods for
  epoch selection -> the epoch paragraph; tab:audit caption -> fig:glance; stray sec:bounds; "of the main text".
- Main text: scope the clinical reference sentence in 2.3 to Study 1 (no full-cohort clinical model in Study 2).

## Study 2 gaps to fill (numbers from results/pancan and the Beast)
1 per-type table (17 types; patients, events, hospitals; per-type C-index) and that BLCA, BRCA are among them
2 check E feature tables per family (HR, q), texture diagnostics (why 1,789 patients)
3 tissue classifier validation (held-out recall/precision; stroma just missed its bar)
4 check R: flagged groups that differ, AUROC details, no-skill shuffles (18 of 20), HistoAtlas excludes KIRC/KIRP
5 clinical reference: not fitted in Study 2 (say so)
6 run configuration (rounds, hold-out share, epochs, epoch choice)
7 planted stroma construction and results
8 ABMIL check R numbers in Study 2
9 magnification sensitivity for cell features (no20x runs)
10 events curve per repeat
