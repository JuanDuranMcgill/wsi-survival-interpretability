import numpy as np
import pandas as pd

from analysis.pancan.check_e_histoatlas import FROZEN_HA, ha_table


def test_frozen_family_is_the_card_core_minus_slide_coverage():
    assert len(FROZEN_HA) == 41 and "tissue_coverage" not in FROZEN_HA and "artifact_fraction" not in FROZEN_HA
    assert "intratumoral_lymphocyte_density" in FROZEN_HA and "perinecrotic_myeloid_tilt" in FROZEN_HA


def test_only_exact_slides_and_ok_values_are_used():
    raw = pd.DataFrame({
        "cancer_type": ["BRCA", "BRCA", "LUAD"],
        "slide_name": ["TCGA-AA-0001-01Z-00-DX1.X.svs", "TCGA-AA-0002-01Z-00-DX2.Y.svs", "TCGA-BB-0003-01Z-00-DX1.Z.svs"],
        **{f"{f}_value": [1.0, 2.0, 3.0] for f in FROZEN_HA},
        **{f"{f}_status": ["OK", "OK", "OK"] for f in FROZEN_HA}})
    raw.loc[0, "stroma_area_fraction_status"] = "NOT_COMPUTABLE"
    cohort = pd.DataFrame({"patient": ["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-BB-0003"],
                           "slide": ["TCGA-AA-0001-01Z-00-DX1.X", "TCGA-AA-0002-01Z-00-DX1.OTHER",
                                     "TCGA-BB-0003-01Z-00-DX1.Z"]})
    T = ha_table(raw, cohort)
    assert list(T.index) == ["TCGA-AA-0001", "TCGA-BB-0003"]          # patient 2's slide differs from ours
    assert np.isnan(T.loc["TCGA-AA-0001", "stroma_area_fraction"])     # status not OK -> missing
    assert T.loc["TCGA-BB-0003", "stroma_area_fraction"] == 3.0
    assert list(T.columns) == FROZEN_HA
