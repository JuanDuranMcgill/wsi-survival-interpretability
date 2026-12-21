import numpy as np
import pandas as pd
import pytest

from ier_audit.inputs import (AuditInputs, CoalitionRound, FeatureFamily, InputError, Outcomes, Risk,
                              coalition_table_from_function, load_inputs)
from tests.ier_audit_tests.paper import paper_module
from tests.ier_audit_tests.synthetic import make_inputs


def _small():
    ids = np.array([f"p{i}" for i in range(6)])
    out = Outcomes(ids, np.arange(1.0, 7.0), np.array([1, 0, 1, 1, 0, 1]))
    return ids, out, Risk(ids, np.linspace(0, 1, 6))


def test_risk_ids_missing_from_outcomes_name_the_count_and_table():
    ids, out, _ = _small()
    risk = Risk(np.append(ids, ["x1", "x2"]), np.zeros(8))
    with pytest.raises(InputError, match=r"2 patient ids in risk are not in outcomes"):
        AuditInputs(out, risk).validate()


def test_outcomes_without_a_risk_score_are_a_warning():
    ids, out, _ = _small()
    warnings = AuditInputs(out, Risk(ids[:5], np.zeros(5))).validate()
    assert any("1 of 6 patients with an outcome have no risk score" in w for w in warnings)


def test_feature_ids_not_in_outcomes_are_an_error_and_missing_rows_a_warning():
    ids, out, risk = _small()
    bad = FeatureFamily("cells", pd.DataFrame({"patient_id": ["zz"], "f": [1.0]}), primary=True)
    with pytest.raises(InputError, match=r"1 patient ids in family 'cells' are not in outcomes"):
        AuditInputs(out, risk, families=[bad]).validate()
    part = FeatureFamily("cells", pd.DataFrame({"patient_id": ids[:4], "f": np.arange(4.0)}), primary=True)
    warnings = AuditInputs(out, risk, families=[part]).validate()
    assert any("family 'cells' has no row for 2 of 6 patients" in w for w in warnings)


def test_events_must_be_zero_or_one():
    ids, _, risk = _small()
    with pytest.raises(InputError, match="event"):
        AuditInputs(Outcomes(ids, np.arange(1.0, 7.0), np.array([1, 0, 2, 1, 0, 1])), risk).validate()


def test_coalition_table_of_wrong_shape_states_the_bit_order():
    ids, out, risk = _small()
    bad = CoalitionRound(["a", "b", "c"], ids, np.zeros((7, 6)))
    with pytest.raises(InputError, match="bit r set = tissue type r kept"):
        AuditInputs(out, risk, rounds=[bad]).validate()


def test_rounds_must_list_tissue_types_in_one_order():
    ids, out, risk = _small()
    r0 = CoalitionRound(["a", "b"], ids, np.zeros((4, 6)))
    r1 = CoalitionRound(["b", "a"], ids, np.zeros((4, 6)))
    with pytest.raises(InputError, match="bit r set = tissue type r kept"):
        AuditInputs(out, risk, rounds=[r0, r1]).validate()


def test_table_from_a_score_function():
    vals = {"a": np.array([1.0, 2.0]), "b": np.array([10.0, 20.0]), "c": np.array([100.0, 200.0])}
    def score(patient_ids, kept):
        return sum((vals[k] for k in kept), np.zeros(len(patient_ids)))
    v = coalition_table_from_function(score, np.array(["p0", "p1"]), ["a", "b", "c"])
    expected = np.array([[0, 0], [1, 2], [10, 20], [11, 22], [100, 200], [101, 202], [110, 220], [111, 222]], float)
    np.testing.assert_array_equal(v, expected)


def test_risk_with_rounds_is_standardised_within_group_per_round_then_averaged():
    """As the paper's check_r_core.oob_risk: each round's risks z-scored within group (0 when a group has one patient
    or no spread in that round), then averaged per patient."""
    _z_within = paper_module("analysis.pancan.check_r_core")._z_within
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"patient_id": [f"p{i}" for i in rng.integers(0, 30, 120)], "round": np.repeat(range(4), 30),
                       "risk": rng.normal(size=120)}).drop_duplicates(["patient_id", "round"])
    groups = {f"p{i}": ("x" if i % 3 else "y") for i in range(30)}
    r = Risk.from_frame(df, groups)
    parts = []
    for _, d in df.groupby("round"):
        parts.append(d.assign(risk=_z_within(d["risk"], d["patient_id"].map(groups))))
    expected = pd.concat(parts).groupby("patient_id")["risk"].mean()
    got = dict(zip(r.patient_id, r.risk))
    assert set(got) == set(expected.index)
    for pid, v in expected.items():
        assert got[pid] == pytest.approx(v)
    tiny = Risk.from_frame(pd.DataFrame({"patient_id": ["a", "a", "b"], "round": [0, 1, 0], "risk": [1.0, 3.0, 5.0]}))
    assert dict(zip(tiny.patient_id, tiny.risk)) == {"a": -0.5, "b": 1.0}


def test_rounds_glob_that_matches_nothing_is_an_error(tmp_path):
    from tests.ier_audit_tests.synthetic import write_inputs
    cfg = write_inputs(make_inputs(n=40), tmp_path)
    with pytest.raises(InputError, match="no file matches"):
        load_inputs({**cfg, "rounds": "round/round_*.npz"}, tmp_path)


def test_missing_group_is_an_error():
    ids = np.array(["a", "b", "c"])
    with pytest.raises(InputError, match="no group"):
        Outcomes(ids, [1.0, 2.0, 3.0], [1, 0, 1], ["x", None, "y"])


def test_synthetic_inputs_validate_without_warnings():
    inp = make_inputs()
    assert inp.validate() == []
    assert len(inp.rounds) >= 2 and inp.rounds[0].coalition_risks.shape[0] == 2 ** 4


def test_load_inputs_round_trip(tmp_path):
    inp = make_inputs(n=60)
    pd.DataFrame({"patient_id": inp.outcomes.patient_id, "time": inp.outcomes.time, "event": inp.outcomes.event,
                  "group": inp.outcomes.group}).to_csv(tmp_path / "outcomes.csv", index=False)
    pd.DataFrame({"patient_id": inp.risk.patient_id, "risk": inp.risk.risk}).to_csv(tmp_path / "risk.csv", index=False)
    (tmp_path / "rounds").mkdir()
    for k, rd in enumerate(inp.rounds):
        np.savez(tmp_path / "rounds" / f"round_{k:03d}.npz", patient_ids=rd.patient_ids,
                 coalition_risks=rd.coalition_risks, tissue_types=np.array(rd.tissue_types), weights=rd.weights)
    inp.families[0].table.to_csv(tmp_path / "fam.csv", index=False)
    inp.clinical.to_csv(tmp_path / "clinical.csv", index=False)
    cfg = {"outcomes": "outcomes.csv", "risk": "risk.csv", "rounds": "rounds/round_*.npz", "clinical": "clinical.csv",
           "families": [{"name": inp.families[0].name, "path": "fam.csv", "primary": True, "use_in_r": True}]}
    got = load_inputs(cfg, tmp_path)
    assert got.validate() == []
    assert len(got.rounds) == len(inp.rounds) and got.rounds[0].tissue_types == inp.rounds[0].tissue_types
    np.testing.assert_allclose(got.rounds[1].coalition_risks, inp.rounds[1].coalition_risks)
    assert got.families[0].primary and got.families[0].use_in_r
    assert got.outcomes.patient_id.dtype.kind in "UO"
