import numpy as np
import pandas as pd
import pytest

from ier_audit.check_e import explain_sets, explains_risk, linked_to_outcome, prepare, run_check_e
from ier_audit.inputs import AuditInputs, FeatureFamily, InputError
from tests.ier_audit_tests.paper import paper_module
from tests.ier_audit_tests.synthetic import make_inputs


def _fam(inp, name):
    return next(f for f in inp.families if f.name == name)


def test_planted_feature_is_linked_and_noise_is_not():
    inp = make_inputs(n=300)
    t = linked_to_outcome(_fam(inp, "tissue"), inp.outcomes, 0.025)
    q = {r["feature"]: r["q"] for r in t["features"]}
    assert q["type0_amount"] < 0.025 and t["pass"] and t["patients"] == 300
    assert not linked_to_outcome(_fam(inp, "noise"), inp.outcomes, 0.025)["pass"]


def test_all_missing_and_constant_columns_are_dropped_and_listed():
    inp = make_inputs(n=120)
    tab = _fam(inp, "tissue").table.assign(empty=np.nan, flat=3.0)
    Z, dropped = prepare(tab.set_index("patient_id"))
    assert set(dropped) == {"empty", "flat"} and "empty" not in Z.columns and "flat" not in Z.columns
    res = linked_to_outcome(FeatureFamily("t", tab, primary=True), inp.outcomes, 0.025)
    assert set(res["dropped"]) == {"empty", "flat"} and len(res["features"]) == tab.shape[1] - 3


def test_linked_to_outcome_equals_the_papers_cox_and_bh():
    cox_per_feature = paper_module("analysis.pancan.check_e").cox_per_feature
    cell = paper_module("analysis.pancan.check_e_cell")
    _z, keep_present = cell._z, cell.keep_present
    inp = make_inputs(n=150, seed=4)
    fam = _fam(inp, "tissue")
    F = fam.table.set_index("patient_id")
    F.iloc[:10, 0] = np.nan                                   # some missing values, median-filled
    o = inp.outcomes.frame().loc[F.index]
    paper = cox_per_feature(_z(keep_present(F)), o["time"], o["event"], o["group"], ["x"]).set_index("feature")
    ours = linked_to_outcome(FeatureFamily("tissue", F.reset_index(), True), inp.outcomes, 0.025)
    for r in ours["features"]:
        assert r["hr"] == pytest.approx(paper.loc[r["feature"], "hr"])
        assert r["p"] == pytest.approx(paper.loc[r["feature"], "p"])
        assert r["q"] == pytest.approx(paper.loc[r["feature"], "q"])


def test_explains_risk_equals_the_papers_surrogate_and_null():
    surrogate = paper_module("analysis.pancan.check_e").surrogate
    cell = paper_module("analysis.pancan.check_e_cell")
    _z, keep_present = cell._z, cell.keep_present
    inp = make_inputs(n=150, seed=5)
    F = _fam(inp, "tissue").table.set_index("patient_id")
    Z = _z(keep_present(F))
    y = pd.DataFrame({"risk": inp.risk.series().loc[Z.index], "type": inp.outcomes.frame().loc[Z.index, "group"]})
    real = surrogate(Z, y["risk"].to_numpy(), ["x"], n_trees=40)
    rng = np.random.default_rng(0)
    null = []
    for _ in range(3):
        r = y["risk"].copy()
        for _, idx in y.groupby("type").groups.items():
            r.loc[idx] = rng.permutation(r.loc[idx].to_numpy())
        null.append(surrogate(Z, r.to_numpy(), ["x"], n_trees=40, n_repeats=1)["test_r2"])
    ours = explains_risk(F.reset_index(), inp.risk, inp.outcomes, n_trees=40, n_null=3)
    assert ours["test_r2"] == pytest.approx(real["test_r2"])
    np.testing.assert_allclose(ours["null_r2"], null)
    assert ours["pass"] and ours["test_r2"] > ours["null_r2_p95"]


def test_alpha_is_split_over_primary_families():
    inp = make_inputs(n=150)
    res = run_check_e(inp.families, inp.risk, inp.outcomes, n_trees=30, n_null=3)
    assert res["alpha_per_family"] == 0.025 and res["linked"]["tissue"]["pass"]
    one = [inp.families[0], FeatureFamily("noise", inp.families[1].table, primary=False)]
    assert run_check_e(one, inp.risk, inp.outcomes, n_trees=30, n_null=3)["alpha_per_family"] == 0.05


def test_explain_sets_join_cell_families_with_tissue():
    t = pd.DataFrame({"patient_id": ["a"], "x": [1.0]})
    fams = [FeatureFamily("tissue", t, True), FeatureFamily("cells", t.rename(columns={"x": "c"}), True,
                                                             explain_with="tissue"),
            FeatureFamily("atlas", t.rename(columns={"x": "h"}), False)]
    assert [name for name, _ in explain_sets(fams)] == ["cells+tissue", "atlas"]
    assert list(dict(explain_sets(fams))["cells+tissue"].columns) == ["patient_id", "x", "c"]


def test_explain_with_must_name_another_family():
    inp = make_inputs(n=40)
    fams = [inp.families[0], FeatureFamily("cells", inp.families[1].table, True, explain_with="tisue")]
    with pytest.raises(InputError, match="explain_with"):
        AuditInputs(inp.outcomes, inp.risk, families=fams).validate()
