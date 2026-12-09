import json


def _run(root, size, rep, faithful, prognostic, predictable_q5, above_q5):
    from analysis.pancan.summarise_checks import CURVE
    d = root / CURVE.format(size=size, rep=rep)
    (d / "shapley").mkdir(parents=True)
    (d / "shapley" / "check_i.json").write_text(json.dumps({
        "faithful": {"rho": 0.9, "p": 0.04, "pass": faithful},
        "prognostic": {"rho": 0.5, "ci95": [0.1, 0.9], "pass": prognostic}}))
    qs = [{"quantile": q, "verdict_predictable": predictable_q5 if q == 0.5 else False, "verdict_differs": False,
           "classifier_metrics_on_eval": {"auroc": 0.6},
           "null_control": {"null_auroc_p95": 0.58, "real_auroc_above_null_p95": above_q5 if q == 0.5 else False}}
          for q in (0.5, 0.7, 0.8, 0.9)]
    (d / "check_r_clinical.json").write_text(json.dumps({"n_patients": 100, "n_events": 30, "epoch": 5,
                                                         "oob_cindex_within": 0.6, "quantiles": qs}))


def test_curve_rows_count_repeats_and_apply_the_two_of_three_rule(tmp_path):
    from analysis.pancan.summarise_checks import curve_rows
    _run(tmp_path, 150, 0, True, False, True, True)
    _run(tmp_path, 150, 1, False, False, True, False)
    _run(tmp_path, 150, 2, True, True, False, False)
    t = curve_rows(tmp_path, sizes=(150,)).set_index("test")
    assert t.loc["I faithful", "repeats_passing"] == 2 and t.loc["I faithful", "curve_pass"]
    assert t.loc["I prognostic", "repeats_passing"] == 1 and not t.loc["I prognostic", "curve_pass"]
    assert t.loc["R clinical q0.5 predictable", "repeats_passing"] == 2
    assert t.loc["R clinical q0.5 AUROC above no-skill p95", "repeats_passing"] == 1
    assert t.loc["R clinical q0.9 predictable", "repeats_passing"] == 0
    assert (t["repeats_with_output"] == 3).all()


def test_a_missing_repeat_gives_no_curve_verdict(tmp_path):
    from analysis.pancan.summarise_checks import curve_rows
    _run(tmp_path, 300, 0, True, True, True, True)
    _run(tmp_path, 300, 1, True, True, True, True)
    t = curve_rows(tmp_path, sizes=(300,)).set_index("test")
    assert t.loc["I faithful", "repeats_with_output"] == 2 and t.loc["I faithful", "curve_pass"] is None
