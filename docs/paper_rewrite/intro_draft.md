# Introduction: the three changes (draft 1)

Everything else in the Introduction stays word for word.

## Change 1 (one word)

Old: "Both models were trained and evaluated on bladder cancer (BLCA) and breast cancer (BRCA) ..."
New: "Both models were first trained and evaluated on bladder cancer (BLCA) and breast cancer (BRCA) ..."

## Change 2 (new paragraph, after "... M.S. (anatomical pathology) and G.S.-J. (veterinary anatomical pathology).")

On these two cancers, most outputs failed their checks. This left open whether the model or the small number of
patients who progressed was to blame. We therefore trained the model we designed on $17$ carcinoma types from TCGA
($6{,}937$ patients, of whom $1{,}998$ progressed or died). Each patient's risk was compared only with patients of the
same cancer type, and each test used slides from hospitals the model was not trained on. For the explainability check we added
image features that a pathologist can read: how many cells of each type a slide holds, and which tissue types lie
next to each other. The pass rules were fixed in code before any of these results were seen.

## Change 3 (contributions)

Old: "This paper makes four contributions."
New: "This paper makes five contributions."

New fifth item, after the bladder and breast demonstration:

\item \textbf{A second demonstration on $17$ carcinoma types}, in which the model we designed passed most checks, and an
estimate of how many patients who progressed are needed: check I passed from about $600$ such patients.
