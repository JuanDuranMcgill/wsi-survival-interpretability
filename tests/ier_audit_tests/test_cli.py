import json

import pytest
import yaml

from ier_audit import check_r
from ier_audit.cli import main
from tests.ier_audit_tests.synthetic import make_inputs, write_inputs


@pytest.fixture
def no_med3pa(monkeypatch):
    monkeypatch.setattr(check_r, "has_med3pa", lambda: False)


def test_run_writes_both_reports(tmp_path, no_med3pa, capsys):
    cfg = write_inputs(make_inputs(n=120), tmp_path)
    cfg["settings"] = {"i_boot_B": 50, "n_trees": 30, "n_null": 2, "cutoffs": [0.5, 0.7, 0.8, 0.9]}
    (tmp_path / "audit.yaml").write_text(yaml.safe_dump(cfg))
    assert main(["run", str(tmp_path / "audit.yaml"), "--out", str(tmp_path / "out")]) == 0
    js = json.loads((tmp_path / "out" / "audit_report.json").read_text())
    assert (tmp_path / "out" / "audit_report.md").exists() and len(js["rows"]) == 6
    assert "cutoffs" not in js["changed_settings"] and js["changed_settings"]["n_trees"]["used"] == 30
    assert "| I | I weights match use |" in capsys.readouterr().out


def test_unknown_setting_and_bad_inputs_return_an_error(tmp_path, capsys):
    cfg = write_inputs(make_inputs(n=40), tmp_path)
    (tmp_path / "a.yaml").write_text(yaml.safe_dump({**cfg, "settings": {"n_tres": 3}}))
    assert main(["run", str(tmp_path / "a.yaml")]) == 2
    assert "n_tres" in capsys.readouterr().err
    (tmp_path / "b.yaml").write_text(yaml.safe_dump({**cfg, "risk": "outcomes.csv"}))
    assert main(["run", str(tmp_path / "b.yaml")]) == 2
    assert "risk" in capsys.readouterr().err


def test_example_config_is_valid_yaml_with_every_key(capsys):
    assert main(["example-config"]) == 0
    cfg = yaml.safe_load(capsys.readouterr().out)
    assert {"outcomes", "risk", "rounds", "families", "clinical", "settings"} <= set(cfg)
