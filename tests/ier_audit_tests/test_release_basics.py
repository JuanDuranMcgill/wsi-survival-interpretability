import sys

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

import ier_audit
from ier_audit import check_r
from ier_audit.audit import run_audit
from ier_audit.rules import DEFAULTS
from tests.ier_audit_tests.synthetic import make_inputs

FAST = {**DEFAULTS, "i_boot_B": 40, "n_trees": 20, "n_null": 2}


def test_report_records_library_versions(tmp_path, monkeypatch):
    monkeypatch.setattr(check_r, "has_med3pa", lambda: False)
    env = run_audit(make_inputs(n=60), FAST, tmp_path).to_json()["environment"]
    assert {"python", "ier_audit", "numpy", "pandas", "scipy", "scikit-learn", "lifelines", "pyyaml", "med3pa"} <= set(env)
    assert env["ier_audit"] == ier_audit.__version__ and env["numpy"]


def test_med3pa_extra_only_on_python_312():
    cfg = tomllib.load(open("pyproject.toml", "rb"))
    assert cfg["project"]["optional-dependencies"]["med3pa"] == ["med3pa==1.0.4; python_version >= '3.12'"]


@pytest.mark.parametrize("version, says", [((3, 11, 4), "needs Python 3.12"), ((3, 12, 3), "install ier-audit[med3pa]")])
def test_r_note_says_why_check_r_did_not_run(tmp_path, monkeypatch, version, says):
    monkeypatch.setattr(check_r, "has_med3pa", lambda: False)
    monkeypatch.setattr(sys, "version_info", version)
    rows = run_audit(make_inputs(n=60), FAST, tmp_path).rows
    r = [row for row in rows if row["check"] == "R"]
    assert all(says in row["note"] and "install ier-audit[med3pa]" in row["note"] for row in r)
