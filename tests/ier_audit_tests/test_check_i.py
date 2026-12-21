import json

import numpy as np
import pytest

from ier_audit.check_i import interaction_from_table, run_check_i, shapley_from_table
from ier_audit.inputs import CoalitionRound
from ier_audit.stats import cindex
from tests.ier_audit_tests.paper import paper_module
from tests.ier_audit_tests.synthetic import make_inputs


def test_shapley_values_add_up_to_full_minus_empty():
    v = np.random.default_rng(0).normal(size=(16, 5))
    np.testing.assert_allclose(shapley_from_table(v, 4).sum(0), v[-1] - v[0])


def _paper_shapley():
    """The paper's region_shapley imports torch; the comparisons skip without it."""
    pytest.importorskip("torch")
    return paper_module("analysis.region_shapley")


def test_shapley_and_interactions_equal_the_papers():
    region_shapley = _paper_shapley()
    v = np.random.default_rng(1).normal(size=(32, 7))
    np.testing.assert_allclose(shapley_from_table(v, 5), region_shapley.shapley_from_table(v, 5))
    np.testing.assert_allclose(interaction_from_table(v, 5), region_shapley.interaction_from_table(v, 5))


def test_planted_type_ranks_first_and_both_questions_pass():
    inp = make_inputs(planted=1)
    res = run_check_i(inp.rounds, inp.outcomes, B=200)
    assert int(np.argmax(res["local_share_mean"])) == 1
    assert int(np.argmax(res["shapley_cindex_mean"])) == 1
    assert res["faithful"]["pass"] and res["prognostic"]["pass"]
    assert res["n_rounds"] == 2 and res["n_patients"] == 200 and res["tissue_types"][1] == "type1"


def test_without_weights_the_first_question_is_not_asked():
    inp = make_inputs()
    rounds = [CoalitionRound(r.tissue_types, r.patient_ids, r.coalition_risks, None) for r in inp.rounds]
    res = run_check_i(rounds, inp.outcomes, B=50)
    assert res["faithful"] is None and res["weights_mean"] is None and "rho" in res["prognostic"]


def _write_paper_rounds(inp, d):
    region_shapley = _paper_shapley()
    o = inp.outcomes.frame()
    R = len(inp.rounds[0].tissue_types)
    for k, rd in enumerate(inp.rounds):
        tab = rd.coalition_risks.astype(np.float32)
        t, e, g = (o.loc[rd.patient_ids, c].to_numpy() for c in ("time", "event", "group"))
        t, e, g = t.astype(float), e.astype(int), g.astype(str)
        phi = region_shapley.shapley_from_table(tab.astype(np.float64), R)
        share = np.abs(phi) / np.maximum(np.abs(phi).sum(0, keepdims=True), 1e-12)
        v = [cindex(t, e, tab[m], g) for m in range(1 << R)]
        np.savez_compressed(d / f"round_{k:03d}_local.npz", patient_ids=rd.patient_ids, times=t, events=e, types=g,
                            coalition_risks=tab, phi_local=phi.astype(np.float32))
        (d / f"round_{k:03d}.json").write_text(json.dumps({"fusion_weights": (rd.weights / rd.weights.sum()).tolist(),
                                                           "v_perf": v, "local_share_mean": share.mean(1).tolist()}))


def test_bootstrap_equals_the_papers_check_i_bootstrap(tmp_path):
    _paper_shapley()
    bootstrap = paper_module("analysis.pancan.check_i_bootstrap").bootstrap
    inp = make_inputs(n=120, planted=2, seed=3)
    _write_paper_rounds(inp, tmp_path)
    info, boot = bootstrap(tmp_path, B=60, seed=11, chunk=25)
    rounds = [CoalitionRound(r.tissue_types, r.patient_ids, r.coalition_risks.astype(np.float32), r.weights)
              for r in inp.rounds]
    res = run_check_i(rounds, inp.outcomes, B=60, seed=11, chunk=25)
    assert res["prognostic"]["rho"] == pytest.approx(info["point"]["local_share_vs_shapley"])
    np.testing.assert_allclose(res["prognostic"]["ci95"], boot["local_share_vs_shapley"]["ci95"], atol=1e-9)
    for name, summ in boot.items():
        np.testing.assert_allclose(res["bootstrap"][name]["ci95"], summ["ci95"], atol=1e-9)
        assert res["point"][name] == pytest.approx(info["point"][name])
