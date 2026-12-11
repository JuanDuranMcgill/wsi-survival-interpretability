"""Rebuild the appendix in the I-E-R order (plan: appendix_restructure_plan.md, map: appendix_audit.md).

Moves blocks of the current appendix unchanged (line ranges of appendix.tex, inclusive), with new headings,
inserts the generated Study 2 parts (appendix_study2_parts.tex) and an overview, fixes stale references, and
writes appendix_new.tex plus main_edits.json (exact replacements for the main text).
Usage: python assemble_appendix.py <appendix.tex>
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
L = open(sys.argv[1], encoding="utf-8").read().split("\n")
BT = "``"
parts = {}
cur = None
for line in open(HERE / "appendix_study2_parts.tex", encoding="utf-8").read().split("\n"):
    if line.startswith("%%PART "):
        cur = line.split()[1]; parts[cur] = []
    elif cur:
        parts[cur].append(line)
parts = {k: "\n".join(v).strip() + "\n" for k, v in parts.items()}


def demote(text):
    text = re.sub(r"\\subsubsection\*?\{", r"\\paragraph{", text)
    text = re.sub(r"\\subsection\*?\{", r"\\subsubsection{", text)
    text = re.sub(r"\\section\*?\{", r"\\subsection{", text)
    return text


def block(a, b, head=None, keep_first=False):
    """Lines a..b of the old appendix. head replaces the block's first heading line (if it starts with one)."""
    lines = L[a - 1:b]
    if head is not None and lines and re.match(r"\\(section|subsection|subsubsection|paragraph)", lines[0]):
        lines = lines[1:]
        return head + "\n" + demote("\n".join(lines)).rstrip() + "\n"
    return demote("\n".join(lines)).rstrip() + "\n"


def sec(title, label):
    return f"\\section{{{title}}}\n\\label{{{label}}}\n"


S = []
add = S.append
add("\\appendix\n")
# ---------------------------------------------------------------- overview
add(sec("Overview of the appendix", "app:overview") + f"""The appendix follows the order of the paper. Each part covers both studies, Study 1 first
(bladder and breast cancer) and Study 2 second ($17$ carcinoma types), except
Appendix~\\ref{{app:study1}}, which is Study 1 only.
\\begin{{itemize}}
\\item \\textbf{{Appendix~\\ref{{app:methods}}, data, model and performance context.}} The cohorts
and clinical variables, how tissue types were labelled, the model and how it was trained,
how well it predicts, and the cohort-size subsets of Study 2.
\\item \\textbf{{Appendix~\\ref{{app:checkI}}, check {BT}I''.}} How the weights were tested, then the
results of each study, including the planted signals.
\\item \\textbf{{Appendix~\\ref{{app:checkE}}, check {BT}E''.}} The surrogate and the feature families,
then the results of each study, with every biomarker of Study 2.
\\item \\textbf{{Appendix~\\ref{{app:checkR}}, check {BT}R''.}} How MED3pa was adapted to survival
data, the results of each study, ABMIL, and per-patient bounds on time to progression
(Study 1).
\\item \\textbf{{Appendix~\\ref{{app:study1}}, Study 1 in full.}} One breast cancer patient through the
audit, and the discussion and limitations of Study 1.
\\item \\textbf{{Appendix~\\ref{{app:other}}, other.}} Recommendations for reporting, directions for
the architecture, and future work.
\\end{{itemize}}
""")
# ---------------------------------------------------------------- A data, model, context
add(sec("Data, model and performance context", "app:methods"))
add("\\subsection{Cohorts and clinical variables}\n")
add(block(6, 68, "\\subsubsection{Study 1: bladder and breast cancer}"))
add(block(1540, 1554, "\\paragraph{Clinical variables of Study 1}"))
add("\\subsubsection{Study 2: seventeen carcinoma types}\n\\label{app:pancan}\n" +
    parts["A1_study2"].replace("\\paragraph{Study 2: the seventeen carcinoma types}\n", ""))
add("\\subsection{Tissue labels}\n")
add(block(69, 119, "\\subsubsection{Study 1: CONCH labels}"))
add(block(1414, 1437, "\\paragraph{How decisively the tissue labels were assigned}"))
add("\\subsubsection{Study 2: a tissue classifier on UNI-2}\n" +
    parts["A2_study2"].replace("\\paragraph{Study 2: a tissue classifier on UNI-2}\n", ""))
add("\\subsection{Model, training and runs}\n")
two = block(131, 203, "\\subsubsection{The model}")
two = two.replace("\\paragraph{Two versions of the model}\n", "\\paragraph{Two versions of the model}\n\\label{app:twoversions}\n")
add(two)
add(block(352, 357, "\\paragraph{Epoch selection}\n\\label{app:epoch}"))
add(block(1618, 1665, "\\subsubsection{Study 1: training configuration and run details}"))
add(block(1555, 1598, "\\subsubsection{Study 1: runs}"))
add("\\subsubsection{Study 2: training and runs}\n" +
    parts["A3_study2"].replace("\\paragraph{Study 2: training and runs}\n", ""))
add("\\subsection{Performance context}\n")
add(block(204, 222, "\\subsubsection{Study 1: baselines and confounder checks}"))
add(block(475, 525, "\\subsubsection{Study 1: results}"))
add(block(1842, 1866, "\\paragraph{Calibration and sex}"))
add(block(1867, 1890, "\\paragraph{Scan magnification}"))
add("\\subsubsection{Study 2}\n" + parts["A4_study2"].replace("\\paragraph{Study 2: context}\n", ""))
add("\\subsection{Cohort-size subsets (Study 2)}\n\\label{app:curve}\n" + parts["A5"])
# ---------------------------------------------------------------- B check I
add(sec(f"Check {BT}I'' in detail", "app:checkI"))
add("\\subsection{Methods}\n")
add(block(223, 351, "\\subsubsection{Study 1}"))
add(block(1666, 1742, "\\paragraph{Shapley, ABMIL and planted-outcome details}"))
add(block(1599, 1614, "\\paragraph{Semi-synthetic outcomes}"))
add("\\subsection{Results of Study 1}\n\\label{app:results}\n")
add(block(526, 561, "\\subsubsection{The weights}"))
add(block(1891, 1963, "\\paragraph{Fusion weights over all rounds}"))
add(block(562, 695, "\\subsubsection{Exact Shapley values}"))
add(block(2045, 2061, "\\subsubsection{Robustness of the weight--Shapley comparison}"))
add(block(1964, 2044, "\\subsubsection{Single-region ablation}"))
add(block(2062, 2125, "\\subsubsection{Retraining on subsets of compartments}"))
add(block(712, 725, "\\subsubsection{Hospitals the model never saw}"))
add(block(726, 745, "\\subsubsection{A standard attention model}"))
add(block(746, 816, "\\subsubsection{When the driving compartment is known}"))
add(block(2126, 2147, "\\paragraph{Planted outcomes: limits of the comparison}"))
add("\\subsection{Results of Study 2}\n\\label{app:resI2}\n" + parts["B3"])
# ---------------------------------------------------------------- C check E
add(sec(f"Check {BT}E'' in detail", "app:checkE"))
add("\\subsection{Methods}\n")
add(block(358, 383, "\\subsubsection{Study 1}"))
add(block(1743, 1786, "\\paragraph{Explainability settings}"))
add("\\subsection{Results of Study 1}\n\\label{app:resE1}\n")
add(block(817, 901, "\\subsubsection{The surrogate and the outcome test}"))
add(block(2148, 2211, "\\subsubsection{Explainability details}"))
add("\\subsection{Results of Study 2}\n\\label{app:resE2}\n" + parts["C3"])
# ---------------------------------------------------------------- D check R
add(sec(f"Check {BT}R'' in detail", "app:checkR"))
add("\\subsection{Methods}\n")
add(block(384, 457, "\\subsubsection{Study 1}"))
add(block(1787, 1821, "\\paragraph{Reliability profiling details}"))
add(block(1438, 1457, "\\paragraph{Reading the profile thresholds}"))
add("\\subsection{Results of Study 1}\n\\label{app:resR1}\n")
add(block(902, 937, "\\subsubsection{Summary}"))
add(block(2212, 2323, "\\subsubsection{All tests, confound checks and profiles}"))
add("\\subsection{Results of Study 2}\n\\label{app:resR2}\n" + parts["D3"])
add("\\subsection{ABMIL}\n")
add(block(938, 967, "\\subsubsection{Study 1}"))
add(block(2324, 2383, "\\paragraph{Settings and comparison}"))
add("\\subsubsection{Study 2}\n" + parts["D4_study2"].replace("\\paragraph{ABMIL in Study 2}\n", ""))
add(block(1458, 1539, "\\subsection{Conformal lower bounds on PFI time (Study 1)}"))
# ---------------------------------------------------------------- E Study 1 in full
add(sec("Study 1 in full", "app:study1"))
add(block(968, 1031, "\\subsection{One patient of Study 1 through the audit}"))
disc = block(1032, 1271, "\\subsection{Discussion of Study 1}")
disc = disc.replace("This appendix gives, unchanged, the discussion of bladder and breast cancer that\n"
                    "Section~\\ref{sec:discussion} summarises.\n", "The main Discussion (Section~\\ref{sec:discussion}) summarises this discussion.\n")
disc = disc.replace("\\label{sec:bounds}", "")
add(disc)
add(block(1319, 1403, "\\subsection{Limitations of Study 1}"))
add(block(1822, 1838, "\\paragraph{Further limitations and choices not varied}"))
# ---------------------------------------------------------------- F other
add(sec("Other", "app:other"))
rec = block(1272, 1299, "\\subsection{Recommendations for reporting}")
rec = rec.replace("\\end{enumerate}",
                  f"\\item Compare check {BT}R'' with risk scores shuffled within the groups that the error depends on,\n"
                  "here cancer type, since a model with no skill can pass the predictability test.\n"
                  f"\\item For check {BT}E'', prefer features a pathologist can read, such as cell counts and tissue\n"
                  "arrangement, and test them against outcome; texture statistics largely record staining and scanning.\n"
                  "\\end{enumerate}")
add(rec)
add(block(2384, 2421, "\\subsection{Architecture directions}"))
add(block(2422, 2435, "\\paragraph{An additive head: pilot}"))
add(block(1404, 1413, "\\subsection{Future work}"))

out = "\n".join(S)
# ---------------------------------------------------------------- stale references inside the appendix
out = out.replace("Section~\\ref{sec:encoding}", "Appendix~\\ref{app:twoversions}")
out = out.replace("(Section~\\ref{sec:weights_methods}); no independent cohort", "(Appendix~\\ref{app:epoch}); no independent cohort")
out = out.replace("Section~\\ref{sec:weights_methods}", "Appendix~\\ref{app:checkI}")
out = out.replace("test~\\cite{hooker2019benchmark} of the main text;", "test~\\cite{hooker2019benchmark} of Appendix~\\ref{app:subsets};")
out = out.replace("compartments the Discussion uses as examples", "compartments the discussion of Study 1 uses as examples")
out = out.replace("bears directly\non the Discussion:", "bears directly\non the discussion of Study 1:")
out = out.replace("The others are cohorts with several times more events, tissue labels",
                  "The others are, for Study 1 types, cohorts with several times more events, tissue labels")
open(HERE / "appendix_new.tex", "w", encoding="utf-8", newline="\n").write(out)

main_edits = [
    ["Appendix~\\ref{app:methods} gives the full details, and Appendix~\\ref{app:pancan}\nthose of the $17$ carcinoma types.",
     "The appendix gives the full details of both studies in the same order, and opens with an\noverview of its parts (Appendix~\\ref{app:overview})."],
    ["Table~\\ref{tab:res_small} gives the numbers for Study 1, and\nAppendix~\\ref{app:results} gives every analysis in full.",
     "Table~\\ref{tab:res_small} gives the numbers for Study 1, and\nAppendices~\\ref{app:methods} to~\\ref{app:checkR} give every analysis in full."],
    ["significant after Benjamini-Hochberg control of the false discovery\nrate ($q<0.05$). Values as in Appendix~\\ref{app:results}.}",
     "significant after Benjamini-Hochberg control of the false discovery\nrate ($q<0.05$). Values as in Appendix~\\ref{app:resE1}.}"],
    ["with the test that checks it. Table~\\ref{tab:findings} summarises what each check\nfound for our model.}",
     "with the test that checks it. Figure~\\ref{fig:glance} summarises what each check\nfound for our model in both studies.}"],
    ["A Cox model on clinical variables\nalone, evaluated the same way, serves as the reference,",
     "In Study 1, a Cox model on clinical variables\nalone, evaluated the same way, serves as the reference,"],
    ["removing that tissue type's tiles from the slide. The code for every check is released\nwith the analysis code (Data availability).",
     "removing that tissue type's tiles from the slide. Only the test with a planted signal\nretrains the model, so it also needs the training code. The code for every check is\nreleased with the analysis code (Data availability)."],
]
json.dump(main_edits, open(HERE / "main_edits.json", "w", encoding="utf-8", newline="\n"), ensure_ascii=False)
labels_old = set(re.findall(r"\\label\{([^}]*)\}", "\n".join(L)))
labels_new = set(re.findall(r"\\label\{([^}]*)\}", out))
print("labels lost:", sorted(labels_old - labels_new))
print("labels new:", sorted(labels_new - labels_old))
print("words old/new:", len("\n".join(L).split()), len(out.split()))
