import json

import pytest

from ier_audit import check_r
from ier_audit.audit import run_audit
from ier_audit.rules import DEFAULTS
from tests.ier_audit_tests.paper import paper_module
from tests.ier_audit_tests.synthetic import make_inputs

FAST = {**DEFAULTS, "i_boot_B": 60, "n_trees": 30, "n_null": 2, "med3pa_runs": 3, "n_null_med3pa": 1,
        "null_med3pa_runs": 2, "group_boot": 100}
ROWS = ["I weights match use", "I use matches outcome", "E linked to outcome (primary families)",
        "E explains the risk", "R errors predictable", "R differs in flagged groups"]


@pytest.fixture
def no_med3pa(monkeypatch):
    monkeypatch.setattr(check_r, "has_med3pa", lambda: False)


def test_without_med3pa_r_is_not_run_and_i_and_e_still_are(tmp_path, no_med3pa):
    rep = run_audit(make_inputs(planted=1), FAST, tmp_path)
    assert [r["test"] for r in rep.rows] == ROWS
    by = {r["test"]: r for r in rep.rows}
    assert by["I weights match use"]["grade"] == "pass" and by["I use matches outcome"]["grade"] == "pass"
    assert by["E linked to outcome (primary families)"]["grade"] in {"pass", "partly", "fail"}
    for t in ROWS[4:]:
        assert by[t]["grade"] == "not run" and "install ier-audit[med3pa]" in by[t]["note"]


@pytest.mark.skipif(not check_r.has_med3pa(), reason="MED3pa not installed")
def test_with_med3pa_all_six_rows_are_graded(tmp_path):
    rep = run_audit(make_inputs(planted=1, n=300), FAST, tmp_path)
    assert all(r["grade"] in {"pass", "partly", "fail"} for r in rep.rows)
    assert "no_skill" in json.dumps(rep.to_json(tmp_path / "a.json"))


def test_changed_settings_and_files(tmp_path, no_med3pa):
    rep = run_audit(make_inputs(), FAST, tmp_path)
    js = rep.to_json(tmp_path / "audit_report.json")
    assert js["changed_settings"]["i_boot_B"] == {"default": 1000, "used": 60}
    assert js["ier_audit_version"] == "0.1.0" and len(js["inputs"]["sha256"]["outcomes"]) == 64
    assert json.loads((tmp_path / "audit_report.json").read_text())["rows"][0]["test"] == ROWS[0]
    md = rep.to_markdown(tmp_path / "audit_report.md")
    lines = [ln for ln in md.splitlines() if ln.startswith("| ") and any(t in ln for t in ROWS)]
    assert len(lines) == 6
    assert all(any(g in ln for g in ("Pass", "Partly", "Fail", "Not run")) for ln in lines)
    assert "i_boot_B" in md


def test_a_model_without_weights_skips_only_the_first_question(tmp_path, no_med3pa):
    inp = make_inputs()
    for rd in inp.rounds:
        rd.weights = None
    by = {r["test"]: r for r in run_audit(inp, FAST, tmp_path).rows}
    assert by["I weights match use"]["grade"] == "not run" and "weights" in by["I weights match use"]["note"]
    assert by["I use matches outcome"]["grade"] in {"pass", "fail"}


def test_r_arms_clinical_encoded_and_families_prepared_as_check_e():
    cell = paper_module("analysis.pancan.check_e_cell")
    _z, keep_present = cell._z, cell.keep_present
    from ier_audit.audit import predictor_sets
    inp = make_inputs(n=80)
    sets = predictor_sets(inp)
    assert list(sets) == ["clinical", "tissue"]
    assert "sex_male" in sets["clinical"].columns
    F = inp.families[0].table.set_index("patient_id")
    import pandas as pd
    pd.testing.assert_frame_equal(sets["tissue"], _z(keep_present(F)), check_names=False)


def test_check_e_settings_reach_check_e(tmp_path, no_med3pa):
    s = {**FAST, "e_null_seed": 7, "e_test_size": 0.5, "split_seed": 11}
    ex = run_audit(make_inputs(n=150), s, tmp_path).results["check_e"]["explains"]["tissue"]
    assert (ex["null_seed"], ex["test_size"], ex["split_seed"]) == (7, 0.5, 11)
    base = run_audit(make_inputs(n=150), FAST, tmp_path).results["check_e"]["explains"]["tissue"]
    assert ex["test_r2"] != base["test_r2"] and abs(ex["null_r2"][0] - base["null_r2"][0]) > 1e-6


def test_r_arm_feature_names_have_no_spaces():
    from ier_audit.audit import predictor_sets
    inp = make_inputs(n=80)
    inp.families[0].table = inp.families[0].table.rename(columns={"type0_amount": "type0 amount"})
    cols = list(predictor_sets(inp)["tissue"].columns)
    assert "type0_amount" in cols and not any(" " in c for c in cols)


def test_markdown_header_does_not_claim_defaults_when_settings_changed(tmp_path, no_med3pa):
    md = run_audit(make_inputs(n=80), FAST, tmp_path).to_markdown()
    head = md.split("| Check")[0]
    assert "defaults as in the paper" not in head and "changed settings are listed below" in head
