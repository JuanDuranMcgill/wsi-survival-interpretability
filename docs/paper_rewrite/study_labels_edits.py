"""Build the list of edits that name the two studies everywhere (Intro, Methods, Results, 17-type appendix).
Each op is exact (old must occur once) or range (from start token through end token, both must occur once,
end searched after start). Writes serve/study_ops.json for the Overleaf page to apply."""
import json, sys

BT = "``"
ops = []
def exact(old, new): ops.append({"type": "exact", "old": old, "new": new})
def rng(start, end, new): ops.append({"type": "range", "start": start, "end": end, "new": new})

# ---------------- Introduction
exact("""Cohorts of this size are typical of published WSI survival models. In this paper, we first show how two models
trained on such cohorts fare under the audit. We then train the model we designed on enough patients, from $17$
carcinoma types, and show that it passes most checks, a step towards bringing such a model to the clinic.""",
"""Cohorts of this size are typical of published WSI survival models. This paper is about the audit, and it shows the
audit at work in two studies. Study 1 stands for the models commonly published. It trains two models on such cohorts
and shows how they fare under the audit. Study 2 stands for the kind of model with which we can begin a conversation
about the clinic. It trains the model we designed on enough patients, from $17$ carcinoma types, and shows that it
passes most checks.""")
exact("\\item \\textbf{A demonstration of the full audit} on TCGA bladder and breast cancer,",
      "\\item \\textbf{Study 1, a demonstration of the full audit} on TCGA bladder and breast cancer,")
exact("\\item \\textbf{A second demonstration on $17$ carcinoma types}, in which",
      "\\item \\textbf{Study 2, a second demonstration on $17$ carcinoma types}, in which")

# ---------------- Methods
exact("""The audit is applied in two parts, first to bladder and breast cancer and then to
$17$ carcinoma types. It has three checks, one for each way of making sense of a
survival model.""",
"""This paper is about the IER audit, and it applies the audit in two studies. Study 1
uses bladder and breast cancer, with cohorts of the size most published models are
trained on. Study 2 uses $17$ carcinoma types together, with enough patients to train
the kind of model with which a conversation about the clinic can begin. The audit has
three checks, one for each way of making sense of a survival model.""")
exact("""We first use
bladder cancer ($379$ patients, $163$ events) and breast cancer ($1{,}060$
patients, $139$ events). We then use the $17$ carcinoma types in which at
least $50$ patients had an event: $6{,}937$ patients and $1{,}998$ events.
Table~\\ref{tab:cohort} describes the first two cohorts.""",
"""Study 1 uses
bladder cancer ($379$ patients, $163$ events) and breast cancer ($1{,}060$
patients, $139$ events). Study 2 uses the $17$ carcinoma types in which at
least $50$ patients had an event: $6{,}937$ patients and $1{,}998$ events.
Table~\\ref{tab:cohort} describes the two cohorts of Study 1.""")

# ---------------- Results
rng("The results come in two parts.", "and passed most checks.",
"""The results come from two studies. In Study 1, our model was trained on bladder cancer
and on breast cancer, each with fewer than $200$ events, a size typical of published
models. It predicted about as well as such models do, but failed several of the audit's
tests in each cancer. In Study 2, our model was trained on $17$ carcinoma types
together, with $1{,}998$ events, and passed most tests.""")
rng("Trained on one cancer type at a time (left)", "and fails none.",
"""In Study 1 (left), trained on one cancer type at a time, the model fails several tests
in each cancer. In Study 2 (right), trained on $17$ carcinoma types together, it passes
most and fails none.""")
rng("\\subsection{Bladder and breast cancer: the models fail the audit}", "gives every analysis in full.",
"""\\subsection{Study 1. Bladder and breast cancer: the model looks good but fails}
\\label{sec:res_small}
\\definecolor{studyfill}{HTML}{F4F6FA}\\definecolor{studyedge}{HTML}{CDD4E2}
\\begin{center}
\\fcolorbox{studyedge}{studyfill}{\\parbox{0.94\\linewidth}{\\small
\\textbf{Study 1 at a glance.} Our model, trained on one cancer type at a time: bladder
cancer ($379$ patients, $163$ events) and breast cancer ($1{,}060$ patients, $139$
events). It predicted as well as published models, but failed several tests in each
cancer.}}
\\end{center}

Table~\\ref{tab:res_small} gives the numbers for Study 1, and
Appendix~\\ref{app:results} gives every analysis in full.""")
rng("\\subsection{Seventeen carcinoma types: the model passes most checks}", "fixed in code in advance.",
"""\\subsection{Study 2. Seventeen carcinoma types: the model passes}
\\label{sec:res_pancan}
\\begin{center}
\\fcolorbox{studyedge}{studyfill}{\\parbox{0.94\\linewidth}{\\small
\\textbf{Study 2 at a glance.} Our model, trained on $17$ carcinoma types together
($6{,}937$ patients, $1{,}998$ events), with patients compared within their cancer type
and hospitals held out. It passed most tests and failed none.}}
\\end{center}

Here, patients were compared only within their cancer type, every risk score came from
models that never saw the patient's hospital, and the pass rules were fixed in code in
advance.""")
exact("\\subsubsection{Check " + BT + "I'': passes}",
      "\\subsubsection{Check " + BT + "I'': the weights point to tumour and stroma, and the tests agree}")
rng("\\subsubsection{Check " + BT + "E'': texture fails, biomarkers pass}", "so much\nof what they measure is staining and scanning.",
"""\\subsubsection{Check """ + BT + """E'': the slide shows biology a pathologist knows}
From the slide alone, the biomarkers recovered biology that a pathologist would
recognise. Patients with more immune cells in the tumour progressed later (hazard ratio
$0.90$ per standard deviation with HoVer-Net, $0.87$ with HistoPLUS and with
HistoAtlas). Of the $23$ tissue-arrangement biomarkers, $10$ were linked to outcome
after correction, as were $5$ of the $10$ HoVer-Net cell counts, $8$ of the $17$
HistoPLUS features and $11$ of the $37$ HistoAtlas features
(Table~\\ref{tab:res_pancan_e}). The biomarkers also explained the model's risk score,
about $26$ to $29\\%$ of its variation in held-out patients, against about $-1\\%$ for
shuffled risk scores.

The texture features failed again. On the $1{,}789$ patients for whom we computed them
($508$ events), none of the $312$ features was linked to outcome after correction.
Within a cancer type, the hospital explained a median $42\\%$ of their variation, so much
of what they measure is staining and scanning.""")
exact("\\subsubsection{Check " + BT + "R'': errors predictable beyond a model with no skill}\n",
"""\\subsubsection{Check """ + BT + """R'': the audit finds where the model is more and less reliable}
Two of the flagged groups show what this check can tell a clinician. With clinical
variables, MED3pa flagged kidney cancers, where the model ranked patients better than
elsewhere, with a C-index of $0.78$ in clear-cell and $0.77$ in papillary renal cell
carcinoma, against $0.65$ over all evaluation patients. With the tissue-arrangement
biomarkers, it flagged $546$ patients whose stroma rarely bordered the tumour, where the
C-index fell to $0.54$ (interval $0.46$ to $0.62$), against $0.64$ over all evaluation
patients.

""")
exact("explains the difference between the two parts,", "explains the difference between the two studies,")

# ---------------- 17-type appendix
exact("As in the first part, one slide per patient", "As in Study 1, one slide per patient")
exact("learn ten times faster than in the first\npart,", "learn ten times faster than in Study 1,")

json.dump(ops, open(sys.argv[1], "w", encoding="utf-8", newline="\n"), ensure_ascii=False)
print(len(ops), "ops")
