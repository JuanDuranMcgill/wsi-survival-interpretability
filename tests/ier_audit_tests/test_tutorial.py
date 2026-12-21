"""The tutorial's quick run on the example data (plan 3 Task 9). Runs only when IER_AUDIT_EXAMPLE_DIR points at the
unpacked bundle, e.g. on the Beast:

  IER_AUDIT_EXAMPLE_DIR=/data/scratch/juan/ier_example_unzipped/ier_audit_example_study2 \
    python -m pytest tests/ier_audit_tests/test_tutorial.py

config_quick.yaml runs check R at reduced settings (about an hour with MED3pa); checks I and E are exact and must give
the paper's numbers (results/pancan/reference_study2.json)."""
import json
import os
from pathlib import Path

import pytest

EX = os.environ.get("IER_AUDIT_EXAMPLE_DIR")
pytestmark = pytest.mark.skipif(not EX, reason="set IER_AUDIT_EXAMPLE_DIR to the unpacked example data")
REF = json.loads((Path(__file__).resolve().parents[2] / "results/pancan/reference_study2.json").read_text())
QUICK = {"med3pa_runs": 20, "cutoffs": [0.5], "n_null_med3pa": 1, "null_med3pa_runs": 5}


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    from ier_audit.cli import main
    out = tmp_path_factory.mktemp("tutorial")
    assert main(["run", str(Path(EX) / "config_quick.yaml"), "--out", str(out)]) == 0
    return json.loads((out / "audit_report.json").read_text()), (out / "audit_report.md").read_text()


def test_check_i_gives_the_papers_numbers(report):
    rep, _ = report
    got, exp = rep["check_i"], REF["check_i"]
    assert got["faithful"]["rho"] == pytest.approx(exp["faithful"]["rho"])
    assert got["faithful"]["p"] == pytest.approx(exp["faithful"]["p"])
    assert got["prognostic"]["rho"] == pytest.approx(exp["prognostic"]["rho"])
    assert got["prognostic"]["ci95"] == pytest.approx(exp["prognostic"]["ci95"])
    assert rep["rows"][0]["key_number"] == "rho 0.90, p 0.042"
    assert rep["rows"][1]["key_number"] == "rho 0.70, 95% CI 0.50 to 1.00"
    assert [r["grade"] for r in rep["rows"][:2]] == ["pass", "pass"]


def test_check_e_gives_the_papers_numbers(report):
    rep, _ = report
    linked, exp = rep["check_e"]["linked"], REF["check_e"]["linked"]
    for name in ("tissue", "hovernet", "histoatlas"):
        g, e = linked[name], exp[name]
        assert (g["patients"], g["events"], g["n_tested"], g["n_linked"]) == \
            (e["patients"], e["events"], e["n_tested"], e["n_linked"]), name
    assert (linked["tissue"]["n_linked"], linked["tissue"]["n_tested"]) == (11, 23)
    assert (linked["hovernet"]["n_linked"], linked["hovernet"]["n_tested"]) == (5, 10)
    assert linked["tissue"]["pass"] and linked["hovernet"]["pass"]
    explains, exp_x = rep["check_e"]["explains"], REF["check_e"]["explains"]
    assert sorted(explains) == ["histoatlas", "hovernet+tissue"]
    for name, g in explains.items():
        assert g["test_r2"] == pytest.approx(exp_x[name]["test_r2"], abs=1e-9), name
        assert g["null_r2_p95"] == pytest.approx(exp_x[name]["null_r2_p95"], abs=1e-9), name
        assert g["pass"], name
    assert [r["grade"] for r in rep["rows"][2:4]] == ["pass", "pass"]


def test_check_r_ran_at_the_quick_settings_and_the_report_says_so(report):
    rep, md = report
    assert set(rep["changed_settings"]) == set(QUICK)
    assert "- med3pa_runs: 200 -> 20" in md
    assert all(r["grade"] != "not run" for r in rep["rows"][4:])
    assert len(rep["check_r"]["arms"]) == 3
