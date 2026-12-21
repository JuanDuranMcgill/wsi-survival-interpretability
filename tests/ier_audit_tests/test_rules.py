from ier_audit.rules import DEFAULTS, changed_settings, faithful, family_passes, grade, r_predictable
from tests.ier_audit_tests.paper import paper_module


def test_faithful_with_five_types_needs_rho_090():
    assert faithful([5, 4, 3, 2, 1], [5, 4, 3, 1, 2])["pass"]          # rho 0.9, p 5/120
    assert not faithful([5, 4, 3, 2, 1], [5, 4, 2, 1, 3])["pass"]      # rho 0.7


def test_bonferroni_over_16():
    assert r_predictable(0.6, 0.05 / 16 - 1e-9) and not r_predictable(0.6, 0.05 / 16 + 1e-9)


def test_grades():
    assert grade([True, True]) == "pass" and grade([True, False]) == "partly" and grade([False]) == "fail"


def test_family_alpha_split():
    assert family_passes([0.02, 0.9], 0.025) and not family_passes([0.03], 0.025)


def test_changed_settings_lists_only_differences():
    assert changed_settings({**DEFAULTS, "med3pa_runs": 50}) == {"med3pa_runs": {"default": 200, "used": 50}}


def test_defaults_are_the_papers():
    d = DEFAULTS
    assert (d["r_alpha"], d["r_n_tests"], d["e_alpha_total"], d["cutoffs"], d["med3pa_runs"]) == (0.05, 16, 0.05, (0.5, 0.7, 0.8, 0.9), 200)
    assert (d["test_size"], d["ref_size"], d["disc_frac"], d["split_seed"]) == (0.3, 0.25, 0.6, 20260908)
    assert (d["n_null"], d["n_null_med3pa"], d["null_med3pa_runs"], d["min_run_share"], d["group_boot"]) == (20, 3, 20, 0.05, 1000)
    assert (d["n_trees"], d["e_test_size"], d["e_null_seed"], d["i_boot_B"], d["i_boot_seed"], d["min_present"]) == (500, 0.3, 0, 1000, 20261112, 0.5)


def test_paper_scripts_still_import_the_rules():
    verdicts = paper_module("analysis.pancan.verdicts")
    assert verdicts.r_predictable is r_predictable
