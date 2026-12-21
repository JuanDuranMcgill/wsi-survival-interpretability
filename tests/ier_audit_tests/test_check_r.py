import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from ier_audit import check_r
from ier_audit.rules import DEFAULTS
from tests.ier_audit_tests.paper import paper_module
from tests.ier_audit_tests.synthetic import make_inputs

HAS_MED3PA = importlib.util.find_spec("MED3pa") is not None
needs_med3pa = pytest.mark.skipif(not HAS_MED3PA, reason="MED3pa not installed (pip install 'ier-audit[med3pa]')")


@pytest.mark.skipif(HAS_MED3PA, reason="MED3pa is installed")
def test_without_med3pa_check_r_says_what_to_install(tmp_path):
    inp = make_inputs(n=60)
    with pytest.raises(check_r.MissingDependency, match=r"ier-audit\[med3pa\]"):
        check_r.run_check_r({"clinical": check_r.encode(inp.clinical)}, inp.risk, inp.outcomes, outdir=tmp_path)


def _tcga():
    return pd.DataFrame({"patient": ["a", "b", "c", "d"], "age": [50, None, 70, 61], "type": ["BLCA", "BRCA", "BLCA", "LUAD"],
                         "sex": ["FEMALE", "FEMALE", "MALE", "MALE"],
                         "ajcc_pathologic_tumor_stage": [None, "Stage IIA", None, "Stage IV"],
                         "clinical_stage": ["Stage III", None, None, None],
                         "histological_grade": ["G2", "High Grade", None, "GX"]})


def test_tcga_clinical_matrix_equals_the_papers():
    core = paper_module("analysis.pancan.check_r_core")
    pd.testing.assert_frame_equal(check_r.clinical_matrix_tcga(_tcga()), core.clinical_matrix(_tcga()))


def test_encode_one_hots_categories_and_flags_missing_numbers():
    t = pd.DataFrame({"patient_id": ["a", "b", "c"], "tumour size": [1.0, None, 3.0], "sex": ["f", "m", "f"],
                      "age": [50, 60, 70]})
    X = check_r.encode(t)
    assert list(X.index) == ["a", "b", "c"]
    assert list(X.columns) == ["tumour_size", "tumour_size_na", "age", "sex_f", "sex_m"]
    assert X.loc["b", "tumour_size"] == 2.0 and X.loc["b", "tumour_size_na"] == 1
    assert X.dtypes.map(lambda d: d.kind in "fiu").all()


def test_split_metrics_and_helpers_equal_the_papers():
    core, pm = paper_module("analysis.pancan.check_r_core"), paper_module("analysis.profile_metrics")
    rng = np.random.default_rng(0)
    ids, y = np.array([f"p{i}" for i in range(80)]), rng.integers(0, 2, 80)
    for a, b in zip(check_r.discovery_eval_split(ids, 0.6, 20260908, y), pm.discovery_eval_split(ids, 0.6, 20260908, y)):
        np.testing.assert_array_equal(a, b)
    s = rng.normal(size=80)
    assert check_r.classifier_metrics(y, s, n_perm=300) == pm.classifier_metrics(y, s, n_perm=300)
    risk, g = rng.normal(size=80), rng.choice(["x", "y"], 80)
    np.testing.assert_array_equal(check_r.null_risk(risk, g, seed=3), core.null_risk(risk, g, seed=3))
    X = rng.normal(size=(80, 3))
    np.testing.assert_allclose(check_r.rf_scores(X[:50], y[:50], X[50:], ["a", "b", "c"], 2),
                               core.rf_scores(X[:50], y[:50], X[50:], ["a", "b", "c"], 2))
    t, e = rng.integers(1, 50, 80).astype(float), rng.integers(0, 2, 80)
    mask = rng.random(80) < 0.5
    assert check_r.profile_cindex(mask, t, e, risk, g, n_boot=200) == core.profile_cindex(mask, t, e, risk, g, n_boot=200)


def _small_settings(**kw):
    return {**DEFAULTS, "med3pa_runs": 3, "n_null": 2, "n_null_med3pa": 1, "null_med3pa_runs": 2, **kw}


@needs_med3pa
def test_check_r_runs_every_cutoff_per_arm(tmp_path):
    inp = make_inputs(n=300)
    sets = {"clinical": check_r.encode(inp.clinical), "tissue": check_r.encode(inp.families[0].table)}
    res = check_r.run_check_r(sets, inp.risk, inp.outcomes, settings=_small_settings(), outdir=tmp_path)
    for arm in sets:
        assert [s["cutoff"] for s in res["arms"][arm]["settings"]] == [0.5, 0.7, 0.8, 0.9]
        for s in res["arms"][arm]["settings"]:
            assert {"auroc", "p", "predictable", "profiles", "differs", "no_skill"} <= set(s)
            assert {"null_auroc_p95", "real_auroc_above_null_p95"} <= set(s["no_skill"])
    assert set(res["grades"]) == {"predictable", "differs"}


@needs_med3pa
def test_one_setting_equals_the_papers_r_check(tmp_path):
    r_check = paper_module("analysis.pancan.check_r").r_check
    inp = make_inputs(n=250, seed=7)
    X = check_r.encode(inp.clinical).sort_index()
    o = inp.outcomes.frame().loc[X.index]
    r = inp.risk.series().loc[X.index].to_numpy()
    d = pd.DataFrame({"patient": X.index, "time": o["time"].to_numpy(), "event": o["event"].to_numpy(),
                      "type": o["group"].to_numpy(), "risk": r})
    paper = r_check(0.7, X.to_numpy(float), list(X.columns), d, r, 3, tmp_path / "paper")
    ours = check_r.run_setting("clinical", 0.7, X, inp.risk, inp.outcomes, _small_settings(), tmp_path / "ours")
    assert ours["auroc"] == pytest.approx(paper["classifier_metrics_on_eval"]["auroc"])
    assert ours["p"] == pytest.approx(paper["classifier_metrics_on_eval"]["auroc_p_vs_0.5"])
    assert ours["eval_cindex"] == pytest.approx(paper["eval_cindex_within"])
    assert [p["profile"] for p in ours["profiles"]] == [p["profile"] for p in paper["profiles"]]
    assert ours["predictable"] == paper["verdict_predictable"] and ours["differs"] == paper["verdict_differs"]


def test_med3pa_settings_fresh_per_arm_carried_within_it(tmp_path, monkeypatch):
    """MED3pa writes its tuned settings back into the dict it is given, so later runs depend on earlier ones. The
    paper ran each arm in its own process: fresh settings per arm, carried across that arm's runs. Keep that."""
    from ier_audit import _med3pa
    before = json.dumps(_med3pa.MED3PA_PARAMS, sort_keys=True)
    seen = []

    def fake_run(run_idx, X_disc, y_disc, names, X_eval, test_size, ref_size, params, n_test, outdir, save_runs=False):
        seen.append(id(params))
        params["ipc_params"]["touched"] = params["ipc_params"].get("touched", 0) + 1
        return [], np.random.default_rng(run_idx).random(len(X_eval))

    monkeypatch.setattr(_med3pa, "run_single_med3pa", fake_run)
    monkeypatch.setattr(check_r, "has_med3pa", lambda: True)
    inp = make_inputs(n=200)
    sets = {"clinical": check_r.encode(inp.clinical), "tissue": check_r.encode(inp.families[0].table)}
    s = {**DEFAULTS, "med3pa_runs": 2, "n_null": 1, "n_null_med3pa": 1, "null_med3pa_runs": 2, "cutoffs": (0.5, 0.7)}
    check_r.run_check_r(sets, inp.risk, inp.outcomes, settings=s, outdir=tmp_path)
    per_arm = len(seen) // 2
    assert len(set(seen[:per_arm])) == 1 and len(set(seen[per_arm:])) == 1 and seen[0] != seen[-1]
    assert json.dumps(_med3pa.MED3PA_PARAMS, sort_keys=True) == before
