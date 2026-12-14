"""The package against the paper's Study 2 main model (runs_audit/stroma/ours/full_rw1e-2). Needs the per-patient
inputs written by scripts/export_reference_inputs.py (never in git):

  IER_AUDIT_REFERENCE_DIR=/data/scratch/juan/ier_reference python -m pytest tests/ier_audit_tests/test_reference_study2.py

Check R's full reproduction (12 settings x 200 MED3pa runs, plus the shuffles) takes hours; it runs only when
IER_AUDIT_REFERENCE_R=1 is also set. Expected values: results/pancan/reference_study2.json (aggregates only).
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

REF_DIR = os.environ.get("IER_AUDIT_REFERENCE_DIR")
pytestmark = pytest.mark.skipif(not REF_DIR, reason="set IER_AUDIT_REFERENCE_DIR to the exported Study 2 inputs")
EXPECTED = json.loads((Path(__file__).resolve().parents[2] / "results/pancan/reference_study2.json").read_text())


@pytest.fixture(scope="module")
def inputs():
    from ier_audit.inputs import load_inputs
    cfg = yaml.safe_load((Path(REF_DIR) / "config.yaml").read_text())
    inp = load_inputs(cfg, REF_DIR)
    inp.validate()
    return inp


def test_check_i(inputs):
    from ier_audit.check_i import run_check_i
    exp = EXPECTED["check_i"]
    res = run_check_i(inputs.rounds, inputs.outcomes)
    assert res["tissue_types"] == exp["tissue_types"]
    assert (res["n_rounds"], res["n_patients"]) == (exp["n_rounds"], exp["n_patients"])
    assert res["faithful"]["rho"] == pytest.approx(exp["faithful"]["rho"])
    assert res["faithful"]["p"] == pytest.approx(exp["faithful"]["p"])
    assert res["prognostic"]["rho"] == pytest.approx(exp["prognostic"]["rho"])
    np.testing.assert_allclose(res["prognostic"]["ci95"], exp["prognostic"]["ci95"], atol=1e-9)
    for name, ci in exp["bootstrap_ci95"].items():
        np.testing.assert_allclose(res["bootstrap"][name]["ci95"], ci, atol=1e-9)


def _family(inputs, name):
    return next(f for f in inputs.families if f.name == name)


def test_check_e_linked_to_outcome(inputs):
    from ier_audit.check_e import linked_to_outcome
    from ier_audit.inputs import FeatureFamily
    exp = EXPECTED["check_e"]["linked"]
    for name in ("tissue", "hovernet", "histoplus", "histoatlas"):
        f = _family(inputs, name)
        got = linked_to_outcome(f, inputs.outcomes, 0.025, f.control)
        e = exp[name]
        assert (got["patients"], got["events"], got["n_tested"], got["n_linked"]) == \
            (e["patients"], e["events"], e["n_tested"], e["n_linked"]), name
        if "control_hr" in e:
            assert got["control"]["hr"] == pytest.approx(e["control_hr"], rel=1e-6), name
    explored = set((Path(REF_DIR) / "explored_patients.txt").read_text().split())
    t = _family(inputs, "tissue")
    primary = FeatureFamily("tissue", t.table[~t.table["patient_id"].isin(explored)], True)
    got = linked_to_outcome(primary, inputs.outcomes, 0.025)
    e = exp["tissue_excluding_explored"]
    assert (got["patients"], got["events"], got["n_tested"], got["n_linked"]) == \
        (e["patients"], e["events"], e["n_tested"], e["n_linked"])


def test_check_e_explains_the_risk(inputs):
    from ier_audit.check_e import explain_sets, explains_risk
    exp = EXPECTED["check_e"]["explains"]
    sets = dict(explain_sets(inputs.families))
    assert sorted(sets) == sorted(exp)
    for name, e in exp.items():
        got = explains_risk(sets[name], inputs.risk, inputs.outcomes)
        assert (got["patients"], got["n_features"]) == (e["patients"], e["n_features"]), name
        assert got["test_r2"] == pytest.approx(e["test_r2"], abs=1e-9), name
        assert got["null_r2_p95"] == pytest.approx(e["null_r2_p95"], abs=1e-9), name
        assert got["pass"] == e["pass"]


R_OUT = Path(REF_DIR or ".") / "audit_out"


@pytest.mark.skipif(os.environ.get("IER_AUDIT_REFERENCE_R") != "1", reason="hours: set IER_AUDIT_REFERENCE_R=1")
@pytest.mark.parametrize("arm", ["clinical", "tissue", "histoatlas"])
def test_check_r_arm(inputs, arm):
    """One arm per test, so the three can run in parallel (pytest -k <arm>): each arm starts from fresh MED3pa
    settings, as the paper's one process per arm, so the result does not depend on the other arms."""
    from ier_audit.audit import predictor_sets
    from ier_audit.check_r import run_check_r
    from ier_audit.report import _clean
    R_OUT.mkdir(parents=True, exist_ok=True)
    X = predictor_sets(inputs)[arm]
    res = run_check_r({arm: X}, inputs.risk, inputs.outcomes, outdir=R_OUT)
    (R_OUT / f"check_r_{arm}.json").write_text(json.dumps(_clean(res), indent=1))
    got, exp = res["arms"][arm], EXPECTED["check_r"][arm]
    assert (got["n_patients"], len(got["predictors"])) == (exp["n_patients"], exp["n_predictors"])
    for g, e in zip(got["settings"], exp["settings"]):
        assert round(g["auroc"], 3) == round(e["auroc"], 3), (arm, e["cutoff"])
        assert round(g["eval_cindex"], 3) == round(e["eval_cindex"], 3), (arm, e["cutoff"])
        assert (g["predictable"], g["differs"]) == (e["predictable"], e["differs"]), (arm, e["cutoff"])
        assert len(g["profiles"]) == e["n_profiles"], (arm, e["cutoff"])
        assert round(g["no_skill"]["null_auroc_p95"], 3) == round(e["null_auroc_p95"], 3), (arm, e["cutoff"])


@pytest.mark.skipif(not all((R_OUT / f"check_r_{a}.json").exists() for a in ("clinical", "tissue", "histoatlas")),
                    reason="needs the three check R arms (test_check_r_arm)")
def test_grades_of_the_six_rows(inputs):
    from ier_audit.check_e import run_check_e
    from ier_audit.check_i import run_check_i
    from ier_audit.report import Report
    from ier_audit.rules import DEFAULTS, grade
    arms = {a: json.loads((R_OUT / f"check_r_{a}.json").read_text())["arms"][a]
            for a in ("clinical", "tissue", "histoatlas")}
    pred = [s["predictable"] for a in arms.values() for s in a["settings"]]
    diff = [s["differs"] for a in arms.values() for s in a["settings"]]
    r = {"arms": arms, "grades": {"predictable": grade(pred), "differs": grade(diff)}, "n_settings": len(pred),
         "n_predictable": sum(pred), "n_differs": sum(diff)}
    controls = {f.name: f.control for f in inputs.families if f.control}
    res = {"check_i": run_check_i(inputs.rounds, inputs.outcomes),
           "check_e": run_check_e(inputs.families, inputs.risk, inputs.outcomes, controls=controls), "check_r": r}
    rep = Report(inputs, dict(DEFAULTS), [], res)
    rep.to_json(R_OUT / "audit_report.json")
    rep.to_markdown(R_OUT / "audit_report.md")
    assert [row["grade"] for row in rep.rows] == EXPECTED["grades"]
    assert (r["n_predictable"], r["n_differs"]) == (12, 7)
