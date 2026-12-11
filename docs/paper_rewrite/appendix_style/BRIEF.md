# Brief: rewrite one appendix section in the paper's new style

## The paper
An audit (the IER audit) of AI survival models on whole-slide pathology images, with three checks:
check "I" (interpretability: do the model's learned tissue weights match what the model uses, and does that
match each tissue type's link with outcome), check "E" (explainability: a surrogate model explains the risk
score from features; are those features linked to outcome), check "R" (reliability profiling with MED3pa: can
the model's errors be predicted, and does its C-index differ in the patient groups flagged). Two studies:
Study 1, bladder and breast cancer (TCGA, fewer than 200 events each), where the models fail most checks;
Study 2, 17 carcinoma types (1,998 events), where the model passes most checks. The main text was rewritten in
a plain, story-like style. The appendix still carries old text that is dense and uses in-house words.

## Your job
Rewrite your section of the appendix in the new style, so a clinician-scientist who knows survival analysis but
not machine learning can follow it, and every word means something. Read first:
- C:\Users\sorkw\projects\wsi-survival-interpretability\.claude\skills\paper-writing-check\SKILL.md (sections 3 and 4)
- C:\Users\sorkw\projects\wsi-survival-interpretability\.claude\skills\paper-writing-check\references\ai-tells.md

## Must keep (a script will check this afterwards)
- Every result number: each distinct number in the old text must still appear at least once.
- Every \label, \ref, \eqref, \cite exactly as they are (you may move them with their sentence).
- Every figure, table and equation environment. Do not change table bodies or \includegraphics lines. You may
  rewrite captions in plain words, keeping all their numbers, \ref and \label.
- The heading levels (\section, \subsection, \subsubsection, \paragraph). You may rename a heading in plain words;
  keep any \label right after it.
- The verdicts and findings. Add no new claims, numbers or citations.

## Must do
- Add a lead right after the \section{...} and \label{...} lines: two or three plain sentences saying what the
  section contains and what it found, for both studies where the section covers both.
- Where the same number or statement appears twice in your section, state it once (keep the clearer place).
  Never delete content that appears only once.
- Terms in prose (tables and figure files may keep their labels):
  - "tissue type", not "compartment" or "region";
  - "check ``I''", "check ``E''", "check ``R''", never "leg";
  - "C-index", not "concordance" or "c-index";
  - "bladder cancer" and "breast cancer", with "(BLCA)" or "(BRCA)" only at first mention if useful;
  - "Study 1" and "Study 2";
  - "out-of-bag": keep it where it is the exact method, but explain it once in plain words.
- One claim per sentence, subject and verb early. Full sentences, no dropped words. British spelling as in the
  paper (tumour, haematoxylin, normalise). No em dashes, few semicolons, no colon set-ups, no "notably",
  "importantly", "moreover", "crucially", no stated takeaways like "this highlights".
- Parts already written for Study 2 are in the new style: touch them only lightly, for consistency.
- Keep LaTeX valid: balanced braces, math in $...$, ``quotes'' for check letters.

## Output
Write the full rewritten section to the path given in your task (a new file; do not edit the old one).
Reply in under 200 words: words before and after, what you merged as duplicate (one line each), and any sentence
you were unsure how to rewrite without changing its meaning.
