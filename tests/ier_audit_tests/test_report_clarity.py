import json

import numpy as np
import pandas as pd
import pytest

from ier_audit import _med3pa, check_r
from ier_audit.audit import run_audit
from ier_audit.inputs import AuditInputs, FeatureFamily, Outcomes, Risk
from ier_audit.stats import groups_without_pairs
from tests.ier_audit_tests.synthetic import make_inputs

FAST = {"i_boot_B": 40, "n_trees": 20, "n_null": 2}


@pytest.fixture
def no_med3pa(monkeypatch):
    monkeypatch.setattr(check_r, "has_med3pa", lambda: False)


def _row(rep, test):
    return next(r for r in rep.rows if r["test"] == test)


def test_family_with_no_usable_features_is_not_tested_and_left_out_of_the_grade(tmp_path, no_med3pa):
    inp = make_inputs(n=80)
    ids = inp.outcomes.patient_id
    cells = FeatureFamily("cells", pd.DataFrame({"patient_id": ids, "a": np.nan, "b": 1.0}), primary=True)
    inp.families = [inp.families[0], cells]
    rep = run_audit(inp, FAST, tmp_path)
    assert "no usable features" in rep.results["check_e"]["linked"]["cells"]["not_tested"]
    row = _row(rep, "E linked to outcome (primary families)")
    assert "1 of 1 tested primary families" in row["settings_counted"] and "cells not tested" in row["settings_counted"]
    assert row["grade"] in {"pass", "fail"}


def test_no_primary_family_tested_means_not_run(tmp_path, no_med3pa):
    inp = make_inputs(n=60)
    inp.families = [FeatureFamily("cells", pd.DataFrame({"patient_id": inp.outcomes.patient_id, "a": 2.0}), True)]
    assert _row(run_audit(inp, FAST, tmp_path), "E linked to outcome (primary families)")["grade"] == "not run"


def test_family_whose_patients_have_no_risk_score_is_not_explained(tmp_path, no_med3pa):
    inp = make_inputs(n=80)
    keep = inp.risk.patient_id[:60]
    inp.risk = Risk(keep, inp.risk.risk[:60])
    late = inp.outcomes.patient_id[60:]
    fam = FeatureFamily("late", pd.DataFrame({"patient_id": late, "x": np.arange(20.0), "y": np.arange(20.0) ** 2}))
    inp.families = [inp.families[0], fam]
    ex = run_audit(inp, FAST, tmp_path).results["check_e"]["explains"]
    assert "no patient with a risk score" in ex["late"]["not_tested"]


def test_markdown_lists_dropped_features(tmp_path, no_med3pa):
    inp = make_inputs(n=60)
    inp.families[0].table = inp.families[0].table.assign(empty_feature=np.nan)
    assert "empty_feature" in run_audit(inp, FAST, tmp_path).to_markdown()


def test_groups_without_patient_error_pairs_use_the_strict_rule(tmp_path, no_med3pa):
    t, e, g = np.array([5.0, 5.0, 1.0, 2.0, 3.0]), np.array([1, 0, 1, 1, 0]), np.array(["tie", "tie", "a", "a", "a"])
    assert groups_without_pairs(t, e, g) == []
    assert groups_without_pairs(t, e, g, strict=True) == ["tie"]
    inp = make_inputs(n=60)
    o = inp.outcomes
    ids = np.append(o.patient_id, ["T1", "T2"])
    inp.outcomes = Outcomes(ids, np.append(o.time, [5.0, 5.0]), np.append(o.event, [1, 0]), np.append(o.group, ["tie", "tie"]))
    inp.risk = Risk(np.append(inp.risk.patient_id, ["T1", "T2"]), np.append(inp.risk.risk, [0.1, 0.2]))
    md = run_audit(inp, FAST, tmp_path).to_markdown()
    assert "get no patient error" in md and "tie" in md.split("get no patient error")[1][:80]


def test_check_r_prints_progress_and_the_partial_report_comes_first(tmp_path, monkeypatch, capsys):
    def fake_run(run_idx, X_disc, y_disc, names, X_eval, test_size, ref_size, params, n_test, outdir, save_runs=False):
        return [], np.random.default_rng(run_idx).random(len(X_eval))

    monkeypatch.setattr(_med3pa, "run_single_med3pa", fake_run)
    monkeypatch.setattr(check_r, "has_med3pa", lambda: True)
    seen = {}

    def spy(*a, **k):
        seen["partial"] = json.loads((tmp_path / "audit_report.partial.json").read_text())
        return real(*a, **k)

    real = check_r.run_check_r
    monkeypatch.setattr(check_r, "run_check_r", spy)
    inp = make_inputs(n=200)
    for f in inp.families:
        f.use_in_r = False
    run_audit(inp, {**FAST, "med3pa_runs": 2, "n_null": 1, "n_null_med3pa": 1, "null_med3pa_runs": 2}, tmp_path)
    err = capsys.readouterr().err
    assert err.count("check R: clinical, cut-off") == 4 and "(4 of 4)" in err
    assert {"check_i", "check_e"} <= set(seen["partial"]) and "check_r" not in seen["partial"]
