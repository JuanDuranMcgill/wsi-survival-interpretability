"""Write the Study 2 parts of the restructured appendix, with every table built from the result files.

Inputs: results/pancan/{manifest_by_type.csv, appendix_study2_numbers.json, audit_summary.json, curve_summary.csv,
check_e_tissue.json, check_e_cell_prognostic_*_{all,no20x}.json, check_e_histoatlas_prognostic.json,
check_e_cell_explains_*_{all,no20x}.json, check_e_histoatlas_explains.json, check_e_diagnostics.json,
site_rounds_summary.csv}; region_shapley values of the main 17-type model (Beast, copied below).
Output: docs/paper_rewrite/appendix_study2_parts.tex, parts separated by lines '%%PART <name>'.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results" / "pancan"
OUT = Path(__file__).parent / "appendix_study2_parts.tex"
BT = "``"
J = lambda f: json.load(open(R / f))
parts = {}


def num(x, d=2):
    s = f"{x:.{d}f}"
    return "$" + s.replace("-", "-") + "$"


def big(n):
    return "$" + f"{n:,}".replace(",", "{,}") + "$"


def tex_name(s):
    return "\\texttt{" + s.replace("_", "\\_") + "}"


NAMES = {"BLCA": "Bladder urothelial carcinoma", "BRCA": "Breast invasive carcinoma",
         "CESC": "Cervical squamous cell carcinoma", "COAD": "Colon adenocarcinoma",
         "ESCA": "Oesophageal carcinoma", "HNSC": "Head and neck squamous cell carcinoma",
         "KIRC": "Kidney renal clear-cell carcinoma", "KIRP": "Kidney renal papillary carcinoma",
         "LIHC": "Liver hepatocellular carcinoma", "LUAD": "Lung adenocarcinoma",
         "LUSC": "Lung squamous cell carcinoma", "OV": "Ovarian serous cystadenocarcinoma",
         "PAAD": "Pancreatic adenocarcinoma", "PRAD": "Prostate adenocarcinoma",
         "STAD": "Stomach adenocarcinoma", "THCA": "Thyroid carcinoma",
         "UCEC": "Uterine corpus endometrial carcinoma"}

# ------------------------------------------------------------------ A.1 cohort, Study 2
man = {r["type"]: r for r in csv.DictReader(open(R / "manifest_by_type.csv")) if r["in_cohort"] == "True"}
nums = J("appendix_study2_numbers.json")
pt = nums["per_type_c"]
rows = []
for t in sorted(man):
    m, p = man[t], pt[t]
    rows.append(f"{NAMES[t]} ({t}) & {m['n_institutions']} & {big(p['patients'])} & {big(p['events'])} & "
                f"{num(p['c'])} \\\\")
tp = sum(int(man[t]["eligible_patients"]) for t in man)
te = sum(int(man[t]["pfi_events"]) for t in man)
parts["A1_study2"] = f"""\\paragraph{{Study 2: the seventeen carcinoma types}}
Study 2 uses the $17$ TCGA carcinoma types in which at least $50$ patients with a
diagnostic slide had a PFI event (Table~\\ref{{tab:cohort17}}). Bladder and breast
cancer, the two cohorts of Study 1, are among them. As in Study 1, one slide per patient
enters the model. The checks use the {big(6705)} patients with a held-out risk score and
clinical data ({big(1874)} events). The clinical variables for check {BT}R'' are age, sex, stage, grade, a flag for each missing stage or grade, and the
cancer type.

\\begin{{table}}[H]
\\centering
\\caption{{\\small Study 2 cohort by cancer type. Hospitals are distinct TCGA institutions ($136$ in all). Patients and events: those with a
held-out risk score and clinical data, used by the checks; the cohort itself has {big(6937)}
patients and {big(1998)} events. C-index within the type, from each patient's risk
averaged over the rounds in which their hospital was held out (pooled over types:
{num(nums['pooled_within_c'], 3)}; the main text reports the mean over rounds, $0.636$). In
Study 1, bladder and breast patients were ranked with $0.622$ and $0.607$.}}
\\label{{tab:cohort17}}
\\small
\\begin{{adjustbox}}{{max width=\\linewidth}}
\\begin{{tabular}}{{lrrrr}}
\\hline
\\textbf{{Cancer type}} & \\textbf{{Hospitals}} & \\textbf{{Patients}} & \\textbf{{Events}} &
\\textbf{{C-index}} \\\\
\\hline
{chr(10).join(rows)}
\\hline
All & $136$ & {big(6705)} & {big(1874)} & {num(nums['pooled_within_c'])} \\\\
\\hline
\\end{{tabular}}
\\end{{adjustbox}}
\\end{{table}}
"""

# ------------------------------------------------------------------ A.2 tissue labels, Study 2
parts["A2_study2"] = f"""\\paragraph{{Study 2: a tissue classifier on UNI-2}}
CONCH prompts labelled only about half of the tiles of a public colon set correctly, so
Study 2 labels each tile with a small classifier that reads its UNI-2 embedding. It decides
first whether a tile is tumour, then which other tissue it is, with two logistic
regressions calibrated by temperature scaling. It was trained on public tiles that
pathologists had labelled and tested on hospitals and slides it never saw, at the $64\\,\\mu$m
field of our tiles. Each tile goes to tumour, normal epithelium, stroma (with vessels and
muscle), immune cells or fat; tiles it cannot place go to an {BT}other'' class that the
model does not use.

Each class had a pass mark, fixed before any result. Tumour against normal tissue
passed in all $17$ organs: on held-out TCGA tiles the classifier found at least $97.4\\%$ of
tumour tiles in every type, and called at most $0.7\\%$ of normal GTEx tissue tumour.
Held-out recall was $0.90$ to $0.99$ and precision $0.93$ to $0.95$ for normal epithelium,
$0.92$ to $1.00$ and $0.80$ to $0.99$ for immune cells, and $0.97$ and $1.00$ for fat.
Tumour precision was lower on one colon set ($0.74$). Stroma narrowly missed its bar
(recall $0.843$ against $0.85$ on BCSS; recall $0.77$ and precision $0.65$ on a kidney
set) and was kept as its own class so that tumour and stroma could be told apart. Stroma covers on average $14\\%$ of tiles in papillary kidney cancer and up to
$64\\%$ in prostate cancer.
"""

# ------------------------------------------------------------------ A.3 runs, Study 2
rows = list(csv.DictReader(open(R / "site_rounds_summary.csv")))
sh = [float(r["oob_share"]) for r in rows]
parts["A3_study2"] = f"""\\paragraph{{Study 2: training and runs}}
The model is the one described above, with five tissue types. Each training batch holds
one cancer type, and the Cox loss compares patients only within that type. The tissue
weights learn ten times faster than in Study 1, because at the original rate they stayed
close to equal; ABMIL is trained the same way. Each of $20$ rounds holds out whole
hospitals, stratified by cancer type, so that between $2\\%$ and $40\\%$ of a type's patients
are held out in a round, and every patient is scored by models that never saw their
hospital. Each round trains for $10$ epochs, and all checks read the model at the epoch with
the best mean C-index over the rounds (the third epoch for the main model). As in Study 1,
choosing the epoch on held-out patients makes the C-index slightly optimistic. The checks
compare measures within that one epoch.

The runs are the main model, the same model with the weights at the Study 1 rate, ABMIL,
the planted-stroma model, $12$ cohort-size subsets with $5$ rounds each, and, for every
setting of check {BT}R'', $20$ runs on risk scores shuffled within cancer type.
"""

# ------------------------------------------------------------------ A.4 performance context, Study 2
nh = J("check_e_cell_prognostic_hovernet_no20x.json")
nhp = J("check_e_cell_prognostic_histoplus_no20x.json")
ex = J("check_e_cell_explains_hovernet_no20x.json")
r2 = [r for r in ex["runs"] if r["run_dir"].rstrip("/").split("/")[-2] == "ours"][0]
parts["A4_study2"] = f"""\\paragraph{{Study 2: context}}
Within cancer types the model reached a C-index of $0.636$ and ABMIL $0.644$ (means over
rounds). By cancer type it ranged from {num(min(v['c'] for v in pt.values()))} to
{num(max(v['c'] for v in pt.values()))} (Table~\\ref{{tab:cohort17}}); bladder and breast
patients were ranked slightly better than in Study 1. No clinical-only Cox model was fitted
on the full Study 2 cohort, so this context is not given here as it is for Study 1.

Scan magnification differs between TCGA hospitals, and the cell features count nuclei in
fixed $512\\,\\mu$m windows. Without the slides scanned at $20\\times$, the cell features gave
the same verdicts: {sum(x['q'] < nh['alpha'] for x in nh['features'])} of the $10$ HoVer-Net
features and {sum(x['q'] < nhp['alpha'] for x in nhp['features'])} of the $17$ HistoPLUS
features were still linked to outcome ({big(nh['patients'])} and {big(nhp['patients'])}
patients), and the HoVer-Net features still explained the risk score ($R^2$
{num(r2['test_r2'])}, against {num(r2['null_r2_p95'])} for shuffled scores).
"""

# ------------------------------------------------------------------ A.5 cohort-size subsets
cs = list(csv.DictReader(open(R / "curve_summary.csv")))
cr = J("audit_summary.json")["curve_runs"]
def reps(ev, test):
    r = [x for x in cs if x["events"] == str(ev) and x["test"] == test]
    return r[0]["repeats_passing"] if r else "--"
rows = []
for ev in [150, 300, 600, 1200]:
    cc = [cr[f"e{ev}_r{i}"]["oob_cindex_within"] for i in range(3)]
    pp = [cr[f"e{ev}_r{i}"]["n_patients"] for i in range(3)]
    rows.append(f"{big(ev)} & {big(round(sum(pp)/3))} & ${min(cc):.2f}$--${max(cc):.2f}$ & "
                f"{reps(ev,'I faithful')} & {reps(ev,'I prognostic')} & "
                f"{reps(ev,'R clinical q0.5 predictable')} & {reps(ev,'R clinical q0.5 differs')} & "
                f"{reps(ev,'R clinical q0.5 AUROC above no-skill p95')} \\\\")
parts["A5"] = f"""To see how the verdicts depend on cohort size, the model was retrained on random subsets
of the $17$ types with $150$, $300$, $600$ and $1{{,}}200$ events, drawn within each cancer
type. Each size was drawn three times, with $5$ rounds per subset, all at the faster weight
rate, and a check passes at a size if it passes in at least two of the three subsets
(Table~\\ref{{tab:curve}}). Check {BT}E'' depends only on the features and the outcome, not
on the model, so it was not repeated on the subsets.

\\begin{{table}}[H]
\\centering
\\caption{{\\small Cohort-size subsets of Study 2: repeats (of three) passing each test.
C-index within cancer type, range over the three repeats. Check {BT}R'' with clinical
variables at the median cut-off. A size passes with at least $2$; counts below $2$ are a fail.}}
\\label{{tab:curve}}
\\small
\\begin{{adjustbox}}{{max width=\\linewidth}}
\\begin{{tabular}}{{rrcccccc}}
\\hline
\\textbf{{Events}} & \\textbf{{Patients}} & \\textbf{{C-index}} & \\textbf{{I: weights}} & \\textbf{{I: outcome}} &
\\textbf{{R: predictable}} & \\textbf{{R: differs}} & \\textbf{{R: beats no skill}} \\\\
\\hline
{chr(10).join(rows)}
\\hline
\\end{{tabular}}
\\end{{adjustbox}}
\\end{{table}}
"""

# ------------------------------------------------------------------ B.3 check I, Study 2
TIS = [("Tumour", .3083, (.2950, .3216), .0533, (.0462, .0605), -.0252, (-.0315, -.0190), .4023, (.3688, .4359)),
       ("Stroma", .2344, (.2212, .2476), .0504, (.0465, .0542), -.0184, (-.0216, -.0152), .2705, (.2444, .2967)),
       ("Normal epithelium", .1674, (.1541, .1807), .0043, (-.0008, .0094), .0029, (.0002, .0057), .1076, (.0924, .1228)),
       ("Immune", .1572, (.1460, .1683), .0075, (.0040, .0110), .0002, (-.0018, .0021), .1265, (.1046, .1483)),
       ("Fat", .1328, (.1195, .1461), .0096, (.0066, .0127), .0005, (-.0013, .0024), .0931, (.0792, .1070))]
f1 = lambda v: f"{100*v:.1f}"
sg = lambda v: (f"{100*v:+.2f}").replace("-", "-")
rows = [f"{n} & ${f1(w)}$ [${f1(wc[0])}$, ${f1(wc[1])}$] & ${sg(s)}$ [${sg(sc[0])}$, ${sg(sc[1])}$] & "
        f"${sg(d)}$ [${sg(dc[0])}$, ${sg(dc[1])}$] & ${f1(u)}$ [${f1(uc[0])}$, ${f1(uc[1])}$] \\\\"
        for n, w, wc, s, sc, d, dc, u, uc in TIS]
parts["B3"] = f"""Table~\\ref{{tab:shapley17}} gives, for each tissue type of the main Study 2 model, its
weight, its Shapley value on the C-index, the C-index lost when it alone is removed, and its
share of what the risk score uses, all from the same $20$ rounds. Tumour and stroma lead on
every measure, and removing either one costs C-index while removing any other costs none
that can be told from zero. The first question of check {BT}I'' gives $\\rho = 0.90$
(exact permutation $p = 0.042$; with five tissue types, $0.90$ is the lowest value that can
pass), and the second gives $\\rho = 0.70$ (bootstrap $95\\%$ interval $0.50$ to $1.00$). With the weights at the Study 1 rate the two values were the same,
$0.90$ and $0.70$ (interval $0.50$ to $0.90$).

\\begin{{table}}[H]
\\centering
\\caption{{\\small Study 2, check {BT}I'': weight (\\%), Shapley value on the within-type
C-index (percentage points), deletion (change in C-index when the tissue type alone is
removed, percentage points) and share of what the risk score uses (\\%), with $95\\%$
intervals over the $20$ rounds. Baseline C-index $0.625$ ($0.617$ to $0.633$).}}
\\label{{tab:shapley17}}
\\small
\\begin{{adjustbox}}{{max width=\\linewidth}}
\\begin{{tabular}}{{lcccc}}
\\hline
\\textbf{{Tissue type}} & \\textbf{{Weight (\\%)}} & \\textbf{{Shapley (pp)}} & \\textbf{{Deletion (pp)}} & \\textbf{{Model use (\\%)}} \\\\
\\hline
{chr(10).join(rows)}
\\hline
\\end{{tabular}}
\\end{{adjustbox}}
\\end{{table}}

\\paragraph{{The planted signal in stroma}}
The planted test of Study 1 projects a tissue type's mean embedding on a random direction.
In Study 2 that signal was shared with the other tissue types: the same projection of the
other types correlated $0.58$ to $0.68$ with stroma's, and on a first run stroma ranked only
fourth by weight. The final test therefore plants a signal specific to stroma, taken after
removing the main directions of variation of each other tissue type, with a within-type
C-index of $0.749$ for the true risk. Stroma explained it ($R^2$ $0.29$) and the other types
did not ($-0.16$). The model ranked stroma first by weight, by Shapley value and by what it
uses. Check {BT}I'' still gave a mixed result. The second question passed ($\\rho = 0.70$,
interval $0.10$ to $0.90$) and the first did not ($\\rho = 0.30$, $p = 0.34$).

\\paragraph{{Controls not repeated}}
The shuffled-outcome run, retraining without chosen tissue types, masked removal and the
graph diffusion variant were run in Study 1 only. In Study 2 every risk score already comes
from hospitals the model never saw, and the slower weight rate was checked as above.
"""

# ------------------------------------------------------------------ C.3 check E, Study 2
def ftable(title, label, feats, alpha, note):
    CHK = "\\checkmark"
    rows = [f"{tex_name(f['feature'])} & ${f['hr']:.2f}$ & ${f['q']:.2g}$ & {CHK if f['q'] < alpha else ''} \\\\"
            for f in sorted(feats, key=lambda x: x['q'])]
    return f"""\\begin{{table}}[H]
\\centering
\\caption{{\\small {title} Hazard ratio per standard deviation and Benjamini-Hochberg $q$ against PFI, Cox model
stratified by cancer type; $\\checkmark$, $q < {alpha}$. {note}}}
\\label{{{label}}}
\\scriptsize
\\begin{{tabular}}{{lccc}}
\\hline
\\textbf{{Feature}} & \\textbf{{HR}} & \\textbf{{$q$}} & \\\\
\\hline
{chr(10).join(rows)}
\\hline
\\end{{tabular}}
\\end{{table}}
"""
tis = J("check_e_tissue.json")["primary_excluding_explored"]
hv, hp, ha = J("check_e_cell_prognostic_hovernet_all.json"), J("check_e_cell_prognostic_histoplus_all.json"), J("check_e_histoatlas_prognostic.json")
dg = J("check_e_diagnostics.json")
parts["C3"] = f"""The feature families were fixed before their results were seen. The tissue-arrangement
features (Table~\\ref{{tab:e_tissue}}) describe the share of each tissue type, how often one
type sits next to another (for example \\texttt{{immune\\_to\\_stroma}}, the share of immune
tiles' eight neighbours that are stroma), the size and number of tumour pieces, and how
spread out each type is. The cell features count nuclei by type in eight $512\\,\\mu$m windows
per slide and summarise their density in tumour and stroma, their distance to cancer cells
and the size of cancer nuclei (Tables~\\ref{{tab:e_hovernet}} and~\\ref{{tab:e_histoplus}}).
HistoAtlas gives $37$ features per slide (Table~\\ref{{tab:e_histoatlas}}); it has no kidney
slides that match ours, so it leaves out the two kidney types. The pass threshold,
$q < 0.025$, splits the usual $0.05$ between the two primary families, tissue arrangement
and HoVer-Net. The tissue-arrangement test excludes the patients on whom the family was
explored before it was fixed.

{ftable('Study 2, tissue arrangement (' + f"{tis['patients']:,}".replace(',', '{,}') + ' patients, ' + f"{tis['events']:,}".replace(',', '{,}') + ' events).', 'tab:e_tissue', tis['features'], 0.025, '')}
{ftable('Study 2, cell counts from HoVer-Net (' + f"{hv['patients']:,}".replace(',', '{,}') + ' patients).', 'tab:e_hovernet', hv['features'], 0.025, '')}
{ftable('Study 2, cell features from HistoPLUS (' + f"{hp['patients']:,}".replace(',', '{,}') + ' patients).', 'tab:e_histoplus', hp['features'], 0.025, '')}
{ftable('Study 2, HistoAtlas features (' + f"{ha['patients']:,}".replace(',', '{,}') + ' patients).', 'tab:e_histoatlas', ha['features'], 0.025, 'Kidney types not included.')}

\\paragraph{{Texture features}}
The texture features were computed during an early phase of Study 2, on the first
{big(dg['patients'])} patients with a held-out risk score ({big(dg['events'])} events), and
were not computed on the full cohort. The rule that a feature must be
present on $90\\%$ of slides removed $504$ of the $840$ features, every immune, fat and
normal-epithelium feature among them; of the $312$ kept, $10$ had $p < 0.05$ and none
$p < 0.01$, where chance alone would give about $16$ and $3$, and the smallest $q$ was $0.97$.
None of the removed features passed either, tested on the patients who have them. Within a
cancer type, the hospital explained a median $42\\%$ of their variation (interquartile range
$37$ to $47\\%$).
"""

# ------------------------------------------------------------------ D.3 check R, Study 2, and D.4 ABMIL
NAMEF = {"clinical": "Clinical variables", "tissue": "Tissue arrangement", "histoatlas": "HistoAtlas"}
def rtable(run, label, title):
    rows = []
    for fam in ["clinical", "tissue", "histoatlas"]:
        for q in nums["R"][run][fam]["q"]:
            cut = {0.5: "median", 0.7: "70th", 0.8: "80th", 0.9: "90th"}[q["q"]]
            rows.append(f"{NAMEF[fam] if q['q'] == 0.5 else ''} & {cut} & {big(q['n_eval'])} & ${q['prev']:.2f}$ & "
                        f"${q['auroc']:.3f}$ & ${q['null_p95']:.3f}$ & ${round(q['null_share_pred']*20)}$ & "
                        f"${q['n_differ']}$ of ${q['n_profiles']}$ \\\\")
    return f"""\\begin{{table}}[H]
\\centering
\\caption{{\\small {title} Evaluation patients and high-error prevalence; AUROC of the error classifier;
95th percentile of the AUROC for risk scores shuffled within cancer type, and how many of $20$ shuffles passed the
predictability test; recurring groups whose C-index interval excludes the value for all evaluation patients.}}
\\label{{{label}}}
\\small
\\begin{{adjustbox}}{{max width=\\linewidth}}
\\begin{{tabular}}{{llrrrrrr}}
\\hline
\\textbf{{Predictors}} & \\textbf{{Cut-off}} & \\textbf{{Patients}} & \\textbf{{Prev.}} & \\textbf{{AUROC}} &
\\textbf{{No skill, p95}} & \\textbf{{Shuffles passing}} & \\textbf{{Groups differing}} \\\\
\\hline
{chr(10).join(rows)}
\\hline
\\end{{tabular}}
\\end{{adjustbox}}
\\end{{table}}
"""
diff = []
for fam in ["clinical", "tissue", "histoatlas"]:
    for q in nums["R"]["ours/full_rw1e-2"][fam]["q"]:
        for p in q["differ"]:
            cut = {0.5: "median", 0.7: "70th", 0.8: "80th", 0.9: "90th"}[q["q"]]
            rule = p["rule"].replace("_", "\\_").replace("<=", "$\\le$").replace(">", "$>$")
            diff.append(f"{NAMEF[fam]}, {cut} & {rule} & {p['n']} & ${p['c']:.3f}$ [${p['ci'][0]:.3f}$, ${p['ci'][1]:.3f}$] & ${q['eval_c']:.3f}$ \\\\")
parts["D3"] = f"""For Study 2, each setting of check {BT}R'' (three sets of predictors, four cut-offs) was
also run on $20$ risk scores shuffled within cancer type, and the real AUROC had to beat the
95th percentile of these (Table~\\ref{{tab:auroc17}}). With clinical variables the shuffled
scores often passed the predictability test themselves, up to $18$ of $20$ times at the
median cut-off, because a patient's error depends on how many patients of the same type
they can be compared with, and the cancer type is among the predictors. With the
biomarkers they passed far less often. The HistoAtlas arm leaves out the two kidney types.
Table~\\ref{{tab:groups17}} lists every recurring group whose C-index interval excluded the
value for all evaluation patients; the intervals are not corrected for the number of
groups. The image-feature predictors were added after the clinical results had been seen,
with the same rules.

{rtable('ours/full_rw1e-2', 'tab:auroc17', 'Study 2, check ' + BT + "R'' for the main model.")}

\\begin{{scriptsize}}
\\begin{{xltabular}}{{\\linewidth}}{{>{{\\raggedright\\arraybackslash}}p{{2.2cm}}>{{\\raggedright\\arraybackslash}}Xrcc}}
\\caption{{\\small Study 2: recurring groups whose C-index (within cancer type, $95\\%$ interval) excludes the
value for all evaluation patients (last column). Rules on standardised variables as MED3pa reports them;
\\texttt{{type\\_X}} $> 0.5$ means cancer type X.}}
\\label{{tab:groups17}}\\\\
\\hline
\\textbf{{Setting}} & \\textbf{{Rule}} & \\textbf{{$n$}} & \\textbf{{C-index}} & \\textbf{{All}} \\\\
\\hline
\\endfirsthead
\\hline
\\textbf{{Setting}} & \\textbf{{Rule}} & \\textbf{{$n$}} & \\textbf{{C-index}} & \\textbf{{All}} \\\\
\\hline
\\endhead
{chr(10).join(diff)}
\\hline
\\end{{xltabular}}
\\end{{scriptsize}}
"""
parts["D4_study2"] = f"""\\paragraph{{ABMIL in Study 2}}
ABMIL, trained the same way, reached a C-index of $0.644$ within cancer types. Check
{BT}R'' gave it a picture close to our model's (Table~\\ref{{tab:auroc17abmil}}). Check {BT}I''
was not run for ABMIL in Study 2, since it has no weights, and check {BT}E'' does not depend on
the model except for the surrogate's $R^2$, which was computed for our model.

{rtable('abmil/full', 'tab:auroc17abmil', 'Study 2, check ' + BT + "R'' for ABMIL.")}
"""

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    for k, v in parts.items():
        fh.write(f"%%PART {k}\n{v}\n")
print("wrote", OUT, list(parts))
