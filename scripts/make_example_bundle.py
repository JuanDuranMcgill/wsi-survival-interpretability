"""Build the example data bundle for the ier_audit tutorial (plan 3 Task 5; Beast, env audit).

  python -I scripts/make_example_bundle.py REF_DIR OUT_DIR --families tissue,hovernet,histoatlas --licence CC-BY-NC-4.0

REF_DIR is the export of scripts/export_reference_inputs.py (/data/scratch/juan/ier_reference). OUT_DIR gets
  ier_audit_example_study2/      the chosen files, config.yaml (paper settings), config_quick.yaml (check R at quick
                                 settings), DATA_README.md and MANIFEST.sha256 (one line per file)
  ier_audit_example_study2.zip   the same folder, zipped
  ZENODO_METADATA.md             what Juan pastes into Zenodo (next to the zip, not in it)
The files are per patient: never in git. They leave the Beast only through Juan's Zenodo upload.
"""
import argparse
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

NAME = "ier_audit_example_study2"
PAPER = ("Towards Trustworthy Explanations of Whole-Slide Image Survival Models: The IER Audit")
REPO = "https://github.com/JuanDuranMcgill/wsi-survival-interpretability"   # update if the repo moves
# Check R at quick settings. n_null stays at 20: check E's second question uses it too, and the quick run keeps
# checks I and E exact (plan 3 Task 5, ruling in the ledger).
QUICK = {"med3pa_runs": 20, "cutoffs": [0.5], "n_null_med3pa": 1, "null_med3pa_runs": 5}
LICENCES = {"CC-BY-NC-4.0": ("CC BY-NC 4.0", "https://creativecommons.org/licenses/by-nc/4.0/"),
            "CC-BY-NC-SA-4.0": ("CC BY-NC-SA 4.0", "https://creativecommons.org/licenses/by-nc-sa/4.0/")}
FILE_LICENCES = {"families/hovernet.csv": "CC-BY-NC-SA-4.0"}
AUTHORS = [
    ("Juan Felipe Duran", "Medical Physics Unit, Department of Oncology, McGill University; Lady Davis Institute for "
                          "Medical Research, Jewish General Hospital", True),
    ("Mauro Saieg", "Department of Pathology, McGill University", False),
    ("Guillaume St-Jean", "Department of Pathology and Microbiology, Faculty of Veterinary Medicine, Université de "
                          "Montréal", False),
    ("Shirin A. Enger", "Medical Physics Unit, Department of Oncology, McGill University; Lady Davis Institute for "
                        "Medical Research, Jewish General Hospital", False),
    ("Martin Vallières", "Medical Physics Unit, Department of Oncology, McGill University", False),
]

TYPES = {"BLCA": "bladder urothelial carcinoma", "BRCA": "breast invasive carcinoma",
         "CESC": "cervical squamous cell carcinoma and endocervical adenocarcinoma", "COAD": "colon adenocarcinoma",
         "ESCA": "oesophageal carcinoma", "HNSC": "head and neck squamous cell carcinoma",
         "KIRC": "kidney renal clear cell carcinoma", "KIRP": "kidney renal papillary cell carcinoma",
         "LIHC": "liver hepatocellular carcinoma", "LUAD": "lung adenocarcinoma", "LUSC": "lung squamous cell carcinoma",
         "OV": "ovarian serous cystadenocarcinoma", "PAAD": "pancreatic adenocarcinoma", "PRAD": "prostate adenocarcinoma",
         "STAD": "stomach adenocarcinoma", "THCA": "thyroid carcinoma", "UCEC": "uterine corpus endometrial carcinoma"}
ID = {"patient_id": "TCGA patient barcode."}
_share = "Share of the slide's tiles labelled {}, from 0 to 1 (the six shares add up to 1)."
_nb = ("Of the tiles next to {a} tiles (8 neighbours each), the share labelled {b}. Empty if no {a} tile has a "
       "neighbour.")
_ha = " (HistoAtlas.)"
# One line per column, from the code that made each table (scripts/export_reference_inputs.py and the modules it
# calls: analysis/pancan/cohort.py, check_r_core.py, info_kinds.py, cells.py, check_e_histoatlas.py) and, for
# HistoAtlas, paraphrased from its dataset card (huggingface.co/datasets/PABannier/HistoAtlas).
COLUMNS = {
    "outcomes.csv": {**ID,
        "time": "Progression-free interval (PFI) in days (TCGA-CDR column PFI.time).",
        "event": "1 = a PFI event as TCGA-CDR defines it, 0 = censored (TCGA-CDR column PFI).",
        "group": "Cancer type, as its TCGA project code (for example BRCA). The audit compares patients within a type."},
    "risk.csv": {**ID,
        "risk": "Held-out risk score. Higher means earlier progression expected. Standardised within cancer type in "
                "each round, then averaged over the rounds in which the patient was held out."},
    "clinical.csv": {**ID,
        "age": "Age at diagnosis, minus the cohort median, divided by the cohort SD. A missing age is set to the median.",
        "male": "1 if TCGA-CDR lists the patient as male, else 0 (a missing sex also gives 0).",
        "stage": "Stage I to IV as 1 to 4 (substages such as IIIA count as 3). AJCC pathologic stage, else the "
                 "clinical or FIGO stage; 0 if neither is known.",
        "stage_na": "1 if the stage is not known, else 0.",
        "grade": "Histological grade: G1 to G4 as 1 to 4, low grade and GB as 1, high grade as 3; 0 if not known.",
        "grade_na": "1 if the grade is not known (for example GX), else 0.",
        **{f"type_{k}": f"1 if the cancer type is {k} ({v}), else 0." for k, v in TYPES.items()}},
    "families/tissue.csv": {**ID,
        **{f"share_{t}": _share.format(n) for t, n in (("tumour", "tumour"), ("normal_epithelium", "normal epithelium"),
                                                     ("stroma", "stroma"), ("immune", "immune"), ("fat", "fat"))},
        "share_other": _share.format("other") + " Other holds necrosis, mucus, background and the rest.",
        "log_tissue_tiles": "Natural log of 1 + the number of tiles not labelled other: how much tissue the slide has.",
        **{f"{a}_to_{b}": _nb.format(a=a, b=b) for a in ("tumour", "stroma", "immune")
           for b in ("tumour", "stroma", "immune")},
        "tumour_pieces_per_100": "Number of separate tumour pieces (groups of touching tumour tiles) per 100 tumour "
                                 "tiles. Empty if there is no tumour.",
        "largest_tumour_piece_share": "Share of the tumour tiles that sit in the largest tumour piece. Empty if there "
                                      "is no tumour.",
        **{f"spread_{t}": f"How varied the {t} tiles look: mean squared distance of their UNI-2 embeddings from their "
                          f"average (up to 2,000 tiles). Empty if fewer than 2 {t} tiles." for t in
           ("tumour", "stroma", "immune")},
        "regions_tumour": "How much 1 mm areas of tumour differ: tumour tiles are grouped into squares of 16 by 16 "
                          "tiles (squares with 8 or more count), and the value is the mean squared distance of each "
                          "square's average embedding from the overall average. Empty if fewer than 2 squares.",
        "regions_tissue": "The same as regions_tumour, over all tiles not labelled other."},
    "families/hovernet.csv": {**ID,
        "immune_density_tumour": "Immune (inflammatory) nuclei per mm² of tumour tiles in the windows. Empty if the "
                                 "windows hold no tumour tile.",
        "immune_density_stroma": "Immune nuclei per mm² of stroma tiles in the windows. Empty if the windows hold no "
                                 "stroma tile.",
        "immune_exclusion": "ln((immune_density_stroma + 1) / (immune_density_tumour + 1)). Above 0 means immune "
                            "cells are denser in stroma than in tumour.",
        "cancer_density_tumour": "Neoplastic (cancer) nuclei per mm² of tumour tiles in the windows.",
        "connective_density_stroma": "Connective-tissue nuclei per mm² of stroma tiles in the windows.",
        "dead_per_1000_cancer": "Dead nuclei per 1,000 cancer nuclei, over the whole windows. Empty if there is no "
                                "cancer nucleus.",
        "immune_near_cancer_share": "Share of immune nuclei whose nearest cancer nucleus is within 20 µm.",
        "immune_to_cancer_median_distance": "Median distance in µm from an immune nucleus to the nearest cancer "
                                            "nucleus.",
        "cancer_nuclear_area_mean": "Mean area of cancer nuclei, in µm².",
        "cancer_nuclear_area_cv": "Coefficient of variation (SD / mean) of cancer nuclear area: how much nuclei "
                                  "differ in size."},
    "families/histoatlas.csv": {**ID, **{k: v + _ha for k, v in {
        "tumor_area_fraction": "Share of the tissue area segmented as cancerous epithelium",
        "stroma_area_fraction": "Share of the tissue area segmented as stroma",
        "normal_epithelium_area_fraction": "Share of the tissue area segmented as normal epithelium",
        "tumor_front_fraction": "Share of the tumour area in its outer 50 µm rim (the tumour front)",
        "largest_tumor_component_share": "Share of the tumour area in the largest connected tumour region",
        "tumor_region_solidity": "Solidity of the tumour mask (its area over its convex hull's area)",
        "intratumoral_lymphocyte_density": "Lymphocytes per mm² of tumour",
        "stromal_lymphocyte_density": "Lymphocytes per mm² of stroma",
        "intratumoral_cancer_cell_density": "Cancer cells per mm² of tumour",
        "fibroblast_density_stroma": "Fibroblasts per mm² of stroma",
        "intratumoral_eosinophil_density": "Eosinophils per mm² of tumour",
        "intratumoral_neutrophil_density": "Neutrophils per mm² of tumour",
        "tumor_nuclear_area_median": "Median area of tumour-cell nuclei, in µm²",
        "tumor_nuclear_eccentricity_median": "Median elongation of tumour nuclei, from 0 (circle) to 1 (line)",
        "tumor_nuclear_irregularity_median": "Median irregularity of the tumour nuclei's outline",
        "tumor_nuclear_irregularity_iqr": "Interquartile range of that irregularity",
        "tumor_pleomorphism_index": "Combined score of how much tumour nuclei vary in size and shape",
        "mitotic_index_tumor": "Mitotic figures per mm² of tumour",
        "apoptotic_index_tumor": "Apoptotic bodies per mm² of tumour",
        "apoptosis_mitosis_ratio_tumor": "Apoptotic events over mitotic events in tumour",
        "lymphocyte_infiltration_ratio_front": "Lymphocyte density at the tumour front over that in the tumour core",
        "myeloid_infiltration_ratio_front": "Myeloid-cell density at the tumour front over that in the tumour core",
        "tumor_lymphocyte_nn_distance_front": "Mean distance from tumour cells at the front to the nearest lymphocyte",
        "tumor_fibroblast_coupling_front": "Ratio of fibroblast density at the tumour front",
        "tumor_stroma_interface_density": "Length of tumour-stroma boundary per unit of tumour area",
        "interface_normalized_immune_pressure": "Immune-cell density over the length of the tumour-stroma boundary",
        "invasion_depth_p75": "75th percentile of tumour invasion depth, in µm",
        "peritumoral_immune_richness": "Diversity (Shannon index) of immune cell types in the stroma next to tumour",
        "peritumoral_fibroblast_enrichment": "Fibroblasts in the stroma next to tumour relative to distant stroma",
        "immune_desert_fraction": "Share of the tumour area with no immune cells",
        "deep_intratumoral_lymphocyte_fraction": "Share of intratumoral lymphocytes deeper than 50 µm into the tumour",
        "fibroblast_lymphocyte_proximity_stroma": "Mean distance between fibroblasts and lymphocytes in stroma",
        "intratumoral_myeloid_lymphoid_tilt": "Log-ratio of myeloid to lymphoid cells in tumour",
        "stromal_inflammatory_tilt": "Log-ratio of inflammatory cells to fibroblasts in stroma",
        "eosinophil_neutrophil_ratio_peritumoral": "Eosinophils over neutrophils in the stroma next to tumour",
        "perinecrotic_lymphocyte_enrichment": "Lymphocyte enrichment near necrosis; empty for every patient here",
        "perinecrotic_neutrophil_enrichment": "Neutrophil enrichment near necrosis; empty for every patient here",
        "perinecrotic_myeloid_tilt": "Myeloid-to-lymphoid tilt near necrosis; empty for every patient here",
        "lymphocyte_density_heterogeneity_tumor": "Coefficient of variation of lymphocyte density across tumour tiles",
        "tumor_cell_density_heterogeneity": "Coefficient of variation of cancer-cell density across tumour tiles",
        "stromal_cellularity_heterogeneity": "Coefficient of variation of cell density across stroma tiles",
    }.items()}},
}
# How each table was made, from the same sources.
ABOUT = {
    "outcomes.csv": {
        "short": "Survival outcome and cancer type",
        "how": "Every patient of the Study 2 cohort. Patients who were never held out in a training round have an "
               "outcome but no risk score; check E's first question still uses them. The outcome is the "
               "progression-free interval (PFI) from the TCGA Pan-Cancer Clinical Data Resource (TCGA-CDR; Liu et "
               "al., 2018)."},
    "risk.csv": {
        "short": "The model's held-out risk score",
        "how": "The model was trained 20 times. Each time, all patients from a set of hospitals (TCGA tissue source "
               "sites) were held out: hospitals were added until each cancer type had about 20% of its patients "
               "out, and never more than 40%. A patient's risk score "
               "comes only from the rounds in which they were held out. Each round's scores are standardised within "
               "cancer type (mean 0, SD 1) and then averaged per patient. Every round is read at the same training "
               "epoch, the one with the best mean held-out C-index within cancer type."},
    "clinical.csv": {
        "short": "Clinical predictors for check R",
        "how": "Check R's clinical predictors, from TCGA-CDR, for the patients with a risk score. There are no "
               "missing values: a missing age is set to the median, and a missing stage or grade is set to 0 and "
               "flagged in its `_na` column."},
    "families/tissue.csv": {
        "short": "Tissue arrangement features",
        "how": "Computed from a tissue map of each patient's slide (one diagnostic slide per patient). The slide was "
               "cut into tiles of 256 by 256 pixels at full resolution, about 64 µm across at 40x and twice that on "
               "slides scanned at 20x. A linear classifier on each tile's UNI-2 embedding labelled it tumour, normal "
               "epithelium, stroma (vessels and muscle included), immune, fat or other. The 23 features say how much "
               "of each tissue type there is, which types touch, and how varied each looks. The list was fixed on "
               "2026-11-27, before it was tested. A value is empty when the tissue type it needs is absent."},
    "families/hovernet.csv": {
        "short": "Cell counts from HoVer-Net",
        "how": "Up to 8 windows of 512 by 512 µm were placed on tumour in each slide, each centred on a random tumour "
               "tile and overlapping the others by at most half. Slides with no tumour tile have none. HoVer-Net "
               "(Graham et al., 2019), with weights trained on PanNuke and distributed by TIAToolbox, found and typed "
               "the nuclei in each window at 0.25 µm per pixel: neoplastic (cancer), inflammatory (immune), "
               "connective, dead and epithelial. Each nucleus takes the tissue label of its tile. A density counts "
               "nuclei per mm² of the window tiles of that tissue type, whole tile area."},
    "families/histoatlas.csv": {
        "short": "HistoAtlas whole-slide features",
        "how": "Taken unchanged from HistoAtlas (Bannier, arXiv:2603.16587), a public table of whole-slide features "
               "computed from cell detections and a tissue segmentation. Only patients whose Study 2 slide is the "
               "HistoAtlas slide have a row; HistoAtlas has no KIRC or KIRP. A value is empty when HistoAtlas marks "
               "it as not computed. The definitions below paraphrase the HistoAtlas dataset card "
               "(https://huggingface.co/datasets/PABannier/HistoAtlas)."},
    "rounds": {
        "short": "Coalition tables for check I, one per training round",
        "how": "For the patients held out in a round, the model's risk score with every combination of tissue types "
               "hidden (a hidden type's summary is set to zero). Check I computes its Shapley values from these."},
    "explored_patients.txt": {
        "short": "Patients looked at while the tissue features were designed",
        "how": "One TCGA barcode per line: the patients whose slides were looked at while the tissue features in "
               "`families/tissue.csv` were designed, before the list was fixed. The audit does not read this file. "
               "To check that the features were not fitted to these patients, check E's first question can be "
               "rerun without them; for Study 2, 10 of the 23 tissue features are then linked to outcome, against "
               "11 with them."},
    "licence_why": "The licence is non-commercial because the risk scores and tissue labels come from UNI-2-h, the cell counts from "
                   "HoVer-Net weights trained on PanNuke, and the last table from HistoAtlas. All three are shared "
                   "for non-commercial use only. The HoVer-Net weights are also share-alike, so the cell-count table "
                   "is too. The slides and clinical data come from The Cancer Genome Atlas (TCGA).",
    "sources": [
        "- Liu J, Lichtenberg T, Hoadley KA, et al. An integrated TCGA pan-cancer clinical data resource to drive "
        "high-quality survival outcome analytics. Cell 2018;173(2):400-416.e11. https://doi.org/10.1016/j.cell.2018.02.052",
        "- Chen RJ, Ding T, Lu MY, et al. Towards a general-purpose foundation model for computational pathology. "
        "Nat Med 2024;30:850-862. https://doi.org/10.1038/s41591-024-02857-3 (UNI; Study 2 uses UNI-2-h)",
        "- Graham S, Vu QD, Raza SEA, et al. HoVer-Net: simultaneous segmentation and classification of nuclei in "
        "multi-tissue histology images. Med Image Anal 2019;58:101563. https://doi.org/10.1016/j.media.2019.101563",
        "- Gamper J, Koohbanani NA, Benes K, et al. PanNuke dataset extension, insights and baselines. "
        "arXiv:2003.10778, 2020.",
        "- Pocock J, Graham S, Vu QD, et al. TIAToolbox as an end-to-end library for advanced tissue image "
        "analytics. Commun Med 2022;2:120. https://doi.org/10.1038/s43856-022-00186-5",
        "- Bannier P-A. HistoAtlas. arXiv:2603.16587. Data: https://huggingface.co/datasets/PABannier/HistoAtlas, "
        "https://doi.org/10.5281/zenodo.24014109 (CC BY-NC 4.0).",
    ],
}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _plan(ref, cfg, families):
    """The bundle's files (relative paths) and its config at the paper's settings."""
    known = [f["name"] for f in cfg.get("families", [])]
    unknown = [f for f in families if f not in known]
    if unknown:
        raise ValueError(f"families not in the export: {', '.join(unknown)} (it has {', '.join(known)})")
    fams = []
    for f in cfg.get("families", []):
        if f["name"] in families:
            f = dict(f)
            if f.get("explain_with") not in families:
                f.pop("explain_with", None)
            fams.append(f)
    full = {k: cfg[k] for k in ("outcomes", "risk", "rounds") if cfg.get(k)}
    full["families"] = fams
    if cfg.get("clinical"):
        full["clinical"] = cfg["clinical"]
    full["settings"] = {}
    files = [full[k] for k in ("outcomes", "risk") if k in full] + [f["path"] for f in fams]
    files += [full["clinical"]] if "clinical" in full else []
    files += sorted(p.relative_to(ref).as_posix() for p in ref.glob(full["rounds"])) if "rounds" in full else []
    if (ref / "explored_patients.txt").exists():
        files.append("explored_patients.txt")
    return files, full


def _check_columns(ref, files, columns):
    for rel in files:
        if rel.endswith(".csv"):
            for c in pd.read_csv(ref / rel, nrows=0).columns:
                if c not in columns.get(rel, {}):
                    raise ValueError(f"{rel}: column '{c}' is not documented; add it to COLUMNS in "
                                     f"scripts/make_example_bundle.py")


def _licence_text(licence, file_licences, files):
    name, url = LICENCES[licence]
    other = {rel: lic for rel, lic in file_licences.items() if rel in files}
    lines = [f"Everything in this folder is shared under {name} ({url}), except:" if other else
             f"Everything in this folder is shared under {name} ({url})."]
    for rel, lic in other.items():
        n, u = LICENCES[lic]
        lines.append(f"- `{rel}`: {n} ({u}).")
    return "\n".join(lines)


def _readme(folder, files, full, licence, columns, about, file_licences, doi=None):
    from ier_audit.rules import DEFAULTS as D
    o = pd.read_csv(folder / full["outcomes"])
    rounds = [np.load(folder / rel) for rel in files if rel.endswith(".npz")]
    n = {rel: len(pd.read_csv(folder / rel, usecols=["patient_id"])) for rel in files if rel.endswith(".csv")}
    fam_names = ", ".join(f["name"] for f in full["families"])
    rows = [f"| `{rel}` | {about.get(rel, {}).get('short', '')} | {n[rel]:,} |" for rel in files if rel in n]
    if rounds:
        sizes = [len(r["patient_ids"]) for r in rounds]
        rows.append(f"| `rounds/round_000.npz` to `round_{len(rounds) - 1:03d}.npz` | {about.get('rounds', {}).get('short', '')} "
                    f"| {min(sizes):,} to {max(sizes):,} each |")
    if "explored_patients.txt" in files:
        k = len((folder / "explored_patients.txt").read_text().split())
        rows.append(f"| `explored_patients.txt` | {about.get('explored_patients.txt', {}).get('short', '')} | {k:,} |")
    types = list(rounds[0]["tissue_types"]) if rounds else []
    out = [
        "# Example data for the IER audit (Study 2)",
        "",
        f"These files hold the numbers behind Study 2 of the paper \"{PAPER}\" (Duran et al.). Study 2 trained a "
        f"survival model on whole-slide images of TCGA patients with one of {o['group'].nunique()} carcinomas, "
        f"then audited it. "
        f"With these files and the `ier_audit` Python package you can run the same audit again and get the paper's "
        f"grades. You do not need the slides or the trained model.",
        "",
        "Every table has one row per patient. A patient is named by the 12-character TCGA barcode, for example "
        f"`{o['patient_id'].iat[0]}`.",
        "",
        "The audit has three checks. Check I (interpretability) asks whether the model uses each tissue type as "
        "much as its weights say, and whether that use matches what predicts the outcome. It needs the risk "
        "scores, the outcomes and a coalition table per training round: the risk score with every combination of "
        "tissue types hidden. Check E (explainability) asks whether features a pathologist can name are linked to "
        f"the outcome and explain the risk scores; it uses the feature tables in `families/` ({fam_names}). Check R "
        "(reliability) asks whether the patients the model ranks wrongly can be picked out in advance from their "
        "clinical data or slide features; it uses the clinical table and the feature tables marked `use_in_r` in "
        "the config.",
        "",
        "## Quick start",
        "",
        "```",
        f"pip install \"ier-audit[med3pa] @ git+{REPO}\"",
        "ier-audit run config_quick.yaml --out quick_out",
        "```",
        "",
        "Check R needs MED3pa, which installs only on Python 3.12 or newer. On older Python the audit runs checks "
        "I and E and says that check R was skipped.",
        "",
        "`config.yaml` runs the audit at the paper's settings. `config_quick.yaml` runs the same audit with a smaller "
        f"check R: {QUICK['med3pa_runs']} MED3pa runs instead of {D['med3pa_runs']}, only the median cut-off "
        f"(the paper also uses the " + ", ".join(f"{int(round(100 * c))}th" for c in D["cutoffs"] if c != 0.5)
        + " percentiles), and, for the comparison with shuffled risk scores, "
        f"{QUICK['n_null_med3pa']} shuffle of {QUICK['null_med3pa_runs']} MED3pa runs instead of "
        f"{D['n_null_med3pa']} of {D['null_med3pa_runs']}. Checks I and E are exact in both. The report lists every "
        "setting that differs from the paper's.",
        "",
        "## The files",
        "",
        "| File | What it holds | Patients |",
        "|---|---|---|",
        *rows,
        "",
        "## Columns",
    ]
    for rel in files:
        if rel.endswith(".csv"):
            out += ["", f"### `{rel}`", ""]
            if about.get(rel, {}).get("how"):
                out += [about[rel]["how"], ""]
            out += ["| Column | Meaning |", "|---|---|"]
            out += [f"| `{c}` | {columns[rel][c]} |" for c in pd.read_csv(folder / rel, nrows=0).columns]
    if rounds:
        R = len(types)
        out += ["", "### `rounds/round_###.npz`", ""]
        if about.get("rounds", {}).get("how"):
            out += [about["rounds"]["how"], ""]
        out += ["| Array | Meaning |", "|---|---|",
                "| `patient_ids` | The patients held out in this round (TCGA barcodes). |",
                f"| `tissue_types` | The {R} tissue types, in the order the bits below use: "
                + ", ".join(f"`{t}`" for t in types) + ". |",
                f"| `coalition_risks` | {2 ** R} rows, one column per patient. Row m is the patient's risk score when only "
                f"the tissue types whose bit is set in m are kept (bit r = tissue type r). Row 0 keeps none, row "
                f"{2 ** R - 1} keeps all. |"]
        if "weights" in rounds[0].files:
            out.append("| `weights` | The weight the model gives each tissue type in this round (they add up to 1). |")
    if "explored_patients.txt" in files:
        out += ["", "### `explored_patients.txt`", "", about.get("explored_patients.txt", {}).get("how", "")]
    out += ["", "## Licence", "", _licence_text(licence, file_licences, files), "",
            about.get("licence_why", ""),
            "", "## How to cite", "",
            f"Please cite the paper (Duran et al., \"{PAPER}\") and this dataset, "
            + (f"https://doi.org/{doi}. " if doi else "by the DOI on its Zenodo page. ") +
            "When you use a feature table, please also cite its source, listed below.",
            "", "## Sources", "", *about.get("sources", [])]
    return "\n".join(out).rstrip() + "\n"


def _zenodo(licence, files, file_licences, n_types):
    name, url = LICENCES[licence]
    authors = "\n".join(f"- {a}. {aff}" + (" (corresponding author)" if corr else "") for a, aff, corr in AUTHORS)
    other = [f"`{rel}` is under {LICENCES[lic][0]}" for rel, lic in file_licences.items() if rel in files]
    return "\n".join([
        "# Zenodo record (paste into the upload form)", "",
        "**Upload type:** Dataset", "",
        f"**Title:** Example data for the IER audit: per-patient inputs of Study 2 (TCGA, {n_types} carcinoma types)", "",
        "**Authors (in order):**", authors, "",
        "**Description:**", "",
        f"Per-patient inputs of Study 2 of the paper \"{PAPER}\". They let anyone rerun the IER audit "
        f"(interpretability, explainability, reliability) of a whole-slide survival model with the `ier_audit` "
        f"package and get the paper's grades, without the slides or the model. The folder holds outcomes, held-out "
        f"risk scores, coalition tables for check I, feature tables for check E, a clinical table for check R, and "
        f"two configs. DATA_README.md describes every file and column.", "",
        f"**Licence:** {name} ({url})" + (". " + "; ".join(other) + ", as the DATA_README says." if other else ""), "",
        "**Keywords:** computational pathology; whole-slide images; survival analysis; explainability; "
        "interpretability; reliability; audit; TCGA", "",
        "**Related identifiers:**",
        f"- is supplement to: {REPO} (software; update if the repo moves)",
        "- is supplement to: the paper's DOI, once it has one", "",
        "**Version:** 1.0",
    ]) + "\n"


def make_bundle(ref_dir, out_dir, families, licence, *, columns=None, about=None, file_licences=None, doi=None):
    """Build the bundle from an export; returns the zip's path. columns, about and file_licences default to the
    Study 2 tables' COLUMNS, ABOUT and FILE_LICENCES. doi: the data DOI Zenodo reserved, if known."""
    columns = COLUMNS if columns is None else columns
    about = ABOUT if about is None else about
    file_licences = FILE_LICENCES if file_licences is None else file_licences
    if licence not in LICENCES:
        raise ValueError(f"licence {licence}: use one of {', '.join(LICENCES)}")
    ref, out = Path(ref_dir), Path(out_dir)
    cfg = yaml.safe_load((ref / "config.yaml").read_text())
    files, full = _plan(ref, cfg, list(families))
    _check_columns(ref, files, columns)
    folder = out / NAME
    if folder.exists():
        shutil.rmtree(folder)
    for rel in files:
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ref / rel, folder / rel)
    quick = dict(full, settings=dict(QUICK))
    (folder / "config.yaml").write_text(yaml.safe_dump(full, sort_keys=False, allow_unicode=True))
    (folder / "config_quick.yaml").write_text(yaml.safe_dump(quick, sort_keys=False, allow_unicode=True))
    (folder / "DATA_README.md").write_text(_readme(folder, files, full, licence, columns, about, file_licences, doi),
                                           encoding="utf-8")
    listed = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    (folder / "MANIFEST.sha256").write_text("".join(f"{_sha256(folder / rel)}  {rel}\n" for rel in listed))
    z = out / f"{NAME}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in sorted(listed + ["MANIFEST.sha256"]):
            zf.write(folder / rel, f"{NAME}/{rel}")
    n_types = pd.read_csv(folder / full["outcomes"])["group"].nunique()
    (out / "ZENODO_METADATA.md").write_text(_zenodo(licence, files, file_licences, n_types), encoding="utf-8")
    return z


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ref_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--families", required=True, help="comma-separated, e.g. tissue,hovernet,histoatlas")
    ap.add_argument("--licence", required=True, choices=sorted(LICENCES))
    ap.add_argument("--doi", default=None, help="the DOI Zenodo reserved for the data, e.g. 10.5281/zenodo.123")
    a = ap.parse_args(argv)
    z = make_bundle(a.ref_dir, a.out_dir, [f for f in a.families.split(",") if f], a.licence, doi=a.doi)
    print(f"wrote {z} ({z.stat().st_size / 1e6:.1f} MB) and {z.parent / 'ZENODO_METADATA.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
