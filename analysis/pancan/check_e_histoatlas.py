"""Check E, external family: HistoAtlas's interpretable whole-slide features (frozen 2026-11-29 before any outcome was
computed with them; spec docs/superpowers/specs/2026-11-29-check-e-histoatlas.md; git tag pancan-e-histoatlas-frozen).
Beast, env audit.

  python -I check_e_histoatlas.py prognostic               -> results/pancan/check_e_histoatlas_prognostic.json
  python -I check_e_histoatlas.py explains <run_dir> ...   -> results/pancan/check_e_histoatlas_explains.json
  python -I check_e_histoatlas.py agreement <cell model>   -> results/pancan/check_e_histoatlas_agreement_<model>.json

Table: Bannier, HistoAtlas (arXiv 2603.16587; huggingface.co/datasets/PABannier/HistoAtlas, data.parquet, CC BY-NC 4.0;
Zenodo 10.5281/zenodo.24014109), converted to /data/scratch/juan/histoatlas/data.csv on the Beast (per-slide, never
in git). Patients: cohort patients whose slide is exactly the one in HistoAtlas (5,521 of 6,940; KIRC and KIRP are not
in HistoAtlas). A value counts only when its status is OK. The tests are those of the cell tier (check_e_cell.py):
prognostic (Cox stratified by type, Benjamini-Hochberg, q < 0.025; control: intratumoral lymphocyte density protective)
and explains (surrogate forest to the run's OOB risk, held-out R2 above the 95th percentile of 20 within-type shuffles).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

PANCAN = Path("/data/processed/juan/pancan")
DATA = Path("/data/scratch/juan/histoatlas/data.csv")
# The dataset card's five core categories (tissue composition, cell densities, nuclear morphology and kinetics,
# spatial organization, spatial heterogeneity), without tissue_coverage (how much of the slide holds tissue: a slide
# property, not tumour biology). The card's "additional features" (necrosis and contact features, artifact_fraction)
# are left out.
FROZEN_HA = [
    "tumor_area_fraction", "stroma_area_fraction", "normal_epithelium_area_fraction", "tumor_front_fraction",
    "largest_tumor_component_share", "tumor_region_solidity",
    "intratumoral_lymphocyte_density", "stromal_lymphocyte_density", "intratumoral_cancer_cell_density",
    "fibroblast_density_stroma", "intratumoral_eosinophil_density", "intratumoral_neutrophil_density",
    "tumor_nuclear_area_median", "tumor_nuclear_eccentricity_median", "tumor_nuclear_irregularity_median",
    "tumor_nuclear_irregularity_iqr", "tumor_pleomorphism_index", "mitotic_index_tumor", "apoptotic_index_tumor",
    "apoptosis_mitosis_ratio_tumor",
    "lymphocyte_infiltration_ratio_front", "myeloid_infiltration_ratio_front", "tumor_lymphocyte_nn_distance_front",
    "tumor_fibroblast_coupling_front", "tumor_stroma_interface_density", "interface_normalized_immune_pressure",
    "invasion_depth_p75", "peritumoral_immune_richness", "peritumoral_fibroblast_enrichment", "immune_desert_fraction",
    "deep_intratumoral_lymphocyte_fraction", "fibroblast_lymphocyte_proximity_stroma",
    "intratumoral_myeloid_lymphoid_tilt", "stromal_inflammatory_tilt", "eosinophil_neutrophil_ratio_peritumoral",
    "perinecrotic_lymphocyte_enrichment", "perinecrotic_neutrophil_enrichment", "perinecrotic_myeloid_tilt",
    "lymphocyte_density_heterogeneity_tumor", "tumor_cell_density_heterogeneity", "stromal_cellularity_heterogeneity"]
CONTROL = "intratumoral_lymphocyte_density"


def ha_table(raw, cohort):
    """Patient x FROZEN_HA table: cohort patients whose slide is exactly HistoAtlas's; values with status OK only."""
    r = raw.copy()
    r["slide"] = r["slide_name"].str.replace(".svs", "", regex=False)
    r = r.drop_duplicates("slide").set_index("slide")
    c = cohort[cohort["slide"].isin(r.index)]
    out = pd.DataFrame(index=c["patient"].values)
    for f in FROZEN_HA:
        v = r.loc[c["slide"], f"{f}_value"].to_numpy(dtype=float)
        ok = (r.loc[c["slide"], f"{f}_status"].astype(str).str.upper() == "OK").to_numpy()
        out[f] = np.where(ok, v, np.nan)
    return out


def _load():
    c = pd.read_csv(PANCAN / "cohort.csv")
    T = ha_table(pd.read_csv(DATA), c)
    return T, c.set_index("patient").loc[T.index]


def prognostic():
    from analysis.pancan.check_e import cox_per_feature
    from analysis.pancan.check_e_cell import ALPHA, _z, keep_present, prognostic_verdict
    T, c = _load()
    K = keep_present(T)
    cox = cox_per_feature(_z(K), c["pfi_time"], c["pfi_event"], c["type"], ["x"])
    ctrl = cox.set_index("feature").loc[CONTROL] if CONTROL in set(cox["feature"]) else None
    out = {"alpha": ALPHA, "patients": int(len(K)), "events": int(c["pfi_event"].sum()),
           "dropped_under_half_present": sorted(set(T.columns) - set(K.columns)),
           "verdict": prognostic_verdict(cox["q"].dropna()),
           "positive_control": None if ctrl is None else {"feature": CONTROL, "hr": float(ctrl["hr"]),
                                                            "protective": bool(ctrl["hr"] < 1)},
           "features": cox.sort_values("p")[["feature", "hr", "p", "q"]].round(6).to_dict("records")}
    (ROOT / "results" / "pancan" / "check_e_histoatlas_prognostic.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"E (HistoAtlas): {int((cox['q'] < ALPHA).sum())} of {len(cox)} with q < {ALPHA}; verdict {out['verdict']}; "
          f"control {out['positive_control']}")


def explains_run(run_dir):
    from analysis.pancan.check_e import surrogate
    from analysis.pancan.check_e_cell import N_NULL, N_TREES, _z, explains, keep_present
    from analysis.pancan.check_r_core import oob_risk
    d = oob_risk(Path(run_dir)).set_index("patient")
    T, _ = _load()
    Z = _z(keep_present(T.loc[T.index.isin(d.index)]))
    y = d.loc[Z.index]
    real = surrogate(Z, y["risk"].to_numpy(), ["x"], n_trees=N_TREES)
    rng = np.random.default_rng(0)
    null = []
    for _ in range(N_NULL):
        r = y["risk"].copy()
        for _, idx in y.groupby("type").groups.items():
            r.loc[idx] = rng.permutation(r.loc[idx].to_numpy())
        null.append(surrogate(Z, r.to_numpy(), ["x"], n_trees=N_TREES, n_repeats=1)["test_r2"])
    return {"run_dir": str(run_dir), "patients": int(len(Z)), "features": int(Z.shape[1]), "test_r2": real["test_r2"],
            "null_r2_p95": float(np.nanquantile(null, 0.95)), "null_r2": null, "verdict": explains(real["test_r2"], null),
            "top_10_features": real["top_10_features"]}


def agreement(model):
    """Spearman between our cell tier's lymphocyte (HoVer-Net: immune) density in tumour and HistoAtlas's, same slides."""
    from scipy.stats import spearmanr
    from analysis.pancan.check_e_cell import CONTROL as OURS, cell_table
    T, _ = _load()
    F, _ = cell_table(model)
    j = T[[CONTROL]].join(F[[OURS[model]]], how="inner").dropna()
    rho = spearmanr(j[CONTROL], j[OURS[model]]).correlation if len(j) > 2 else np.nan
    out = {"model": model, "patients": int(len(j)), "ours": OURS[model], "histoatlas": CONTROL, "spearman": float(rho)}
    (ROOT / "results" / "pancan" / f"check_e_histoatlas_agreement_{model}.json").write_text(json.dumps(out, indent=2))
    print(out)


def main(argv):
    if argv[0] == "prognostic":
        return prognostic()
    if argv[0] == "agreement":
        return agreement(argv[1])
    out = {"runs": [explains_run(r) for r in argv[1:]]}
    (ROOT / "results" / "pancan" / "check_e_histoatlas_explains.json").write_text(json.dumps(out, indent=2, default=float))
    for r in out["runs"]:
        print(f"{r['run_dir']}: held-out R2 {r['test_r2']:.3f} vs no-skill p95 {r['null_r2_p95']:.3f}; "
              f"explains {r['verdict']}")


if __name__ == "__main__":
    main(sys.argv[1:])
