"""Feature tables for check R's image-feature arm (declared 2026-12-02, docs/PANCAN_AUDIT_NOTES.md): the frozen check E
families as predictors of where the model errs, in place of the paper's texture features. Beast, env audit.

  python -I check_r_image_features.py   -> /data/processed/juan/pancan/check_r_features/{tissue,histoatlas}.csv

tissue: the 23 frozen tissue features (check_e_interp.FROZEN), all patients with them. histoatlas: the 41 frozen
HistoAtlas features (check_e_histoatlas.FROZEN_HA) on the patients whose slide is exactly HistoAtlas's, features present
on fewer than half of them dropped. Both median-filled and z-scored as in check E (check_e_cell._z). Per patient, so
never in git.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

OUT = Path("/data/processed/juan/pancan/check_r_features")


def main():
    from analysis.pancan.check_e_cell import _z, keep_present
    from analysis.pancan.check_e_histoatlas import _load
    from analysis.pancan.check_e_interp import _table
    OUT.mkdir(parents=True, exist_ok=True)
    tissue, _ = _table("stroma")
    ha, _ = _load()
    for name, F in (("tissue", tissue), ("histoatlas", keep_present(ha))):
        Z = _z(F)
        Z.to_csv(OUT / f"{name}.csv", index_label="patient")
        print(f"{name}: {Z.shape[0]} patients, {Z.shape[1]} features", flush=True)


if __name__ == "__main__":
    main()
