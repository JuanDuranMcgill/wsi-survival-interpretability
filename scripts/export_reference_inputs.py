"""Export the paper's Study 2 main model as ier_audit inputs, for the reference test (Beast, env audit).

  python -I scripts/export_reference_inputs.py <run_dir> <out_dir>
  e.g. run_dir = /data/processed/juan/pancan/runs_audit/stroma/ours/full_rw1e-2, out_dir = /data/scratch/juan/ier_reference

Writes, per patient (never in git): outcomes.csv (every cohort patient: PFI time and event, cancer type as group),
risk.csv (the run's out-of-bag risk, check_r_core.oob_risk), rounds/round_###.npz (the check I coalition tables and
stated weights, shapley/), families/{tissue,hovernet,histoplus,histoatlas}.csv (the frozen check E tables),
clinical.csv (check R's clinical matrix, check_r.clinical_features), explored_patients.txt (the 1,052 patients
explored before the tissue features were frozen) and config.yaml.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

PANCAN = Path("/data/processed/juan/pancan")
CONFIG = {
    "outcomes": "outcomes.csv", "risk": "risk.csv", "rounds": "rounds/round_*.npz", "clinical": "clinical.csv",
    "families": [
        {"name": "tissue", "path": "families/tissue.csv", "primary": True, "use_in_r": True},
        {"name": "hovernet", "path": "families/hovernet.csv", "primary": True, "explain_with": "tissue",
         "control": "immune_density_tumour"},
        {"name": "histoplus", "path": "families/histoplus.csv", "primary": False, "explain_with": "tissue",
         "control": "lymph_density_tumour"},
        {"name": "histoatlas", "path": "families/histoatlas.csv", "primary": False, "use_in_r": True,
         "control": "intratumoral_lymphocyte_density"}],
    "settings": {}}


def _write(F, path):
    F.rename_axis("patient_id").reset_index().to_csv(path, index=False)


def main(run_dir, out_dir):
    from analysis.pancan.check_e_cell import cell_table
    from analysis.pancan.check_e_histoatlas import _load as histoatlas_table
    from analysis.pancan.check_e_interp import EXPLORED, primary_patients
    from analysis.pancan.check_e_interp import _table as tissue_table
    from analysis.pancan.check_r import clinical_features
    from analysis.pancan.check_r_core import oob_risk

    run, out = Path(run_dir), Path(out_dir)
    for sub in ("", "rounds", "families"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(PANCAN / "cohort.csv")
    pd.DataFrame({"patient_id": c["patient"], "time": c["pfi_time"], "event": c["pfi_event"],
                  "group": c["type"]}).to_csv(out / "outcomes.csv", index=False)
    d = oob_risk(run)
    pd.DataFrame({"patient_id": d["patient"], "risk": d["risk"]}).to_csv(out / "risk.csv", index=False)

    sh = run / "shapley"
    names = json.loads((sh / "region_shapley.json").read_text())["region_names"]
    n_rounds = 0
    for p in sorted(sh.glob("round_[0-9][0-9][0-9]_local.npz")):
        k = p.name[6:9]
        z = np.load(p)
        rec = json.loads((sh / f"round_{k}.json").read_text())
        np.savez_compressed(out / "rounds" / f"round_{k}.npz", patient_ids=z["patient_ids"].astype(str),
                            coalition_risks=z["coalition_risks"], tissue_types=np.array(names),
                            weights=np.array(rec["fusion_weights"]))
        n_rounds += 1

    tables = {"tissue": tissue_table("stroma")[0], "hovernet": cell_table("hovernet")[0],
              "histoplus": cell_table("histoplus")[0], "histoatlas": histoatlas_table()[0]}
    for name, F in tables.items():
        _write(F, out / "families" / f"{name}.csv")
    _write(clinical_features(d["patient"].values), out / "clinical.csv")
    explored = sorted(set(tables["tissue"].index) - set(primary_patients(list(tables["tissue"].index))))
    (out / "explored_patients.txt").write_text("\n".join(explored) + "\n")
    (out / "config.yaml").write_text(yaml.safe_dump(CONFIG, sort_keys=False))
    print(json.dumps({"patients_with_outcome": len(c), "patients_with_risk": len(d), "rounds": n_rounds,
                      "tissue_types": names, "families": {n: list(F.shape) for n, F in tables.items()},
                      "explored": len(explored), "explored_list": str(EXPLORED)}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
