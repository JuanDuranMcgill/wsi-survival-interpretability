import numpy as np
import pandas as pd
import pytest
import yaml

from ier_audit import check_r
from ier_audit.audit import run_audit
from ier_audit.cli import main
from ier_audit.inputs import AuditInputs, CoalitionRound, FeatureFamily, InputError, load_inputs
from ier_audit.rules import DEFAULTS, check_settings
from tests.ier_audit_tests.synthetic import make_inputs, write_inputs

FAST = {"i_boot_B": 40, "n_trees": 20, "n_null": 2}


@pytest.fixture
def no_med3pa(monkeypatch):
    monkeypatch.setattr(check_r, "has_med3pa", lambda: False)


@pytest.mark.parametrize("bad, name", [({"med3pa_run": 3}, "med3pa_run"), ({"med3pa_runs": "two hundred"}, "med3pa_runs"),
                                       ({"cutoffs": 0.5}, "cutoffs"), ({"cutoffs": [0.5, 1.5]}, "cutoffs"),
                                       ({"r_alpha": 0}, "r_alpha"), ({"n_trees": True}, "n_trees"),
                                       ({"i_boot_seed": -1}, "i_boot_seed")])
def test_bad_settings_are_refused_before_anything_runs(tmp_path, bad, name):
    with pytest.raises(InputError, match=name):
        check_settings(bad)
    with pytest.raises(InputError, match=name):
        run_audit(make_inputs(n=40), bad, tmp_path)


def test_check_settings_fills_defaults_and_makes_cutoffs_a_tuple():
    s = check_settings({"cutoffs": [0.5, 0.7, 0.8, 0.9], "e_null_seed": 0, "min_present": 1.0})
    assert s["cutoffs"] == (0.5, 0.7, 0.8, 0.9) and s["med3pa_runs"] == 200 and set(s) == set(DEFAULTS)


def test_unchanged_cutoffs_list_through_the_api_is_not_a_change(tmp_path, no_med3pa):
    js = run_audit(make_inputs(n=60), {**FAST, "cutoffs": [0.5, 0.7, 0.8, 0.9]}, tmp_path).to_json()
    assert "cutoffs" not in js["changed_settings"]


def _cfg(tmp_path, **over):
    cfg = {**write_inputs(make_inputs(n=40), tmp_path), "settings": FAST, **over}
    (tmp_path / "a.yaml").write_text(yaml.safe_dump(cfg))
    return str(tmp_path / "a.yaml")


def test_cli_missing_table_file(tmp_path, capsys):
    assert main(["run", _cfg(tmp_path, clinical="nope.csv")]) == 2
    assert "nope.csv" in capsys.readouterr().err


def test_cli_invalid_yaml_and_list_config(tmp_path, capsys):
    (tmp_path / "bad.yaml").write_text("outcomes: [unclosed\n")
    assert main(["run", str(tmp_path / "bad.yaml")]) == 2
    (tmp_path / "list.yaml").write_text("- outcomes.csv\n- risk.csv\n")
    assert main(["run", str(tmp_path / "list.yaml")]) == 2
    assert "mapping" in capsys.readouterr().err


def test_cli_relative_config_from_another_directory(tmp_path, monkeypatch, no_med3pa):
    sub = tmp_path / "sub"
    sub.mkdir()
    cfg = {**write_inputs(make_inputs(n=60), sub), "settings": FAST}
    (sub / "audit.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(tmp_path)
    assert main(["run", "sub/audit.yaml", "--out", "out"]) == 0
    assert (tmp_path / "out" / "audit_report.md").exists()


@pytest.mark.parametrize("w", [np.array([-1.0, -2.0, 0.5, 0.1]), np.array([np.nan, 1.0, 1.0, 1.0])])
def test_weights_must_be_finite_non_negative_with_positive_sum(w):
    inp = make_inputs(n=40)
    rd = inp.rounds[0]
    inp.rounds = [CoalitionRound(rd.tissue_types, rd.patient_ids, rd.coalition_risks, w)]
    with pytest.raises(InputError, match="weights"):
        inp.validate()


def test_round_saved_with_weights_none_says_omit_the_key(tmp_path):
    cfg = write_inputs(make_inputs(n=40), tmp_path)
    rd = make_inputs(n=40).rounds[0]
    np.savez(tmp_path / "rounds" / "round_000.npz", patient_ids=rd.patient_ids, coalition_risks=rd.coalition_risks,
             tissue_types=np.array(rd.tissue_types), weights=None)
    with pytest.raises(InputError, match="omit the weights key"):
        load_inputs(cfg, tmp_path)


def test_integer_patient_ids_in_family_and_clinical_tables_work(tmp_path, no_med3pa):
    inp = make_inputs(n=60)
    ids = {p: i for i, p in enumerate(inp.outcomes.patient_id)}
    from ier_audit.inputs import Outcomes, Risk
    o = inp.outcomes
    inp2 = AuditInputs(Outcomes([str(ids[p]) for p in o.patient_id], o.time, o.event, o.group),
                       Risk([str(ids[p]) for p in inp.risk.patient_id], inp.risk.risk),
                       families=[FeatureFamily(f.name, f.table.assign(patient_id=f.table["patient_id"].map(ids)),
                                               f.primary, f.use_in_r) for f in inp.families],
                       clinical=inp.clinical.assign(patient_id=inp.clinical["patient_id"].map(ids)))
    rep = run_audit(inp2, FAST, tmp_path)
    assert rep.results["check_e"]["linked"]["tissue"]["patients"] == 60
