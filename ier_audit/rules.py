"""The audit's pass rules and default settings, frozen as in the paper (analysis/pancan/verdicts.py, git tag
pancan-rules-frozen). Never change a rule to make a check pass; any setting that differs from DEFAULTS is listed in
the report (changed_settings).

I faithful    Spearman rho between the stated weights and each tissue type's share of what the model uses > 0, with
              an exact one-sided permutation p < 0.05 over the tissue types (with 5 types only rho >= 0.9 passes).
I prognostic  Spearman rho between what the model uses and the outcome-based Shapley values > 0, with the
              patient-bootstrap 95% interval excluding 0.
E             a family passes if any of its features has a Benjamini-Hochberg q below alpha (alpha 0.05 split over
              the primary families); the family explains the risk score if the held-out R2 is above the 95th
              percentile of the same fit on shuffled risk scores.
R predictable error-classifier AUROC > 0.5 with permutation p below 0.05 / 16.
R differs     at least one recurring group (>= 5% of runs) whose C-index 95% interval excludes the overall value.
Row grade     pass when every setting passes, partly when some do, fail when none do.
"""
from itertools import permutations

import numpy as np
from scipy.stats import rankdata

DEFAULTS = {
    "r_alpha": 0.05, "r_n_tests": 16, "e_alpha_total": 0.05, "cutoffs": (0.5, 0.7, 0.8, 0.9), "med3pa_runs": 200,
    "test_size": 0.3, "ref_size": 0.25, "disc_frac": 0.6, "split_seed": 20260908, "n_null": 20, "n_null_med3pa": 3,
    "null_med3pa_runs": 20, "min_run_share": 0.05, "group_boot": 1000, "n_trees": 500, "e_test_size": 0.3,
    "e_null_seed": 0, "i_boot_B": 1000, "i_boot_seed": 20261112, "min_present": 0.5,
}


def _rho(a, b):
    ra, rb = rankdata(a), rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def perm_p_spearman(a, b):
    """Exact one-sided p: share of orderings of b whose Spearman rho with a is at least the observed one."""
    obs = _rho(a, b)
    b = np.asarray(b, dtype=float)
    vals = [_rho(a, b[list(p)]) for p in permutations(range(len(b)))]
    return float(np.mean(np.array(vals) >= obs - 1e-12))


def faithful(weights, local_share, alpha=0.05):
    rho, p = _rho(weights, local_share), perm_p_spearman(weights, local_share)
    return {"rho": rho, "p": p, "pass": bool(rho > 0 and p < alpha)}


def prognostic(rho, ci95):
    return bool(rho > 0 and ci95[0] > 0)


def e_check(qvalues, alpha=0.05):
    return bool(np.any(np.asarray(qvalues, dtype=float) < alpha))


def family_passes(qvalues, alpha):
    return e_check(qvalues, alpha)


def explains(r2, null_r2):
    return bool(r2 > np.nanquantile(np.asarray(null_r2, dtype=float), 0.95))


def r_predictable(auroc, perm_p, n_tests=16, alpha=0.05):
    return bool(auroc > 0.5 and perm_p < alpha / n_tests)


def r_differs(profiles, cohort_c, min_run_share=0.05):
    return any(p["run_share"] >= min_run_share and (p["ci"][0] > cohort_c or p["ci"][1] < cohort_c)
               for p in profiles)


def curve_pass(repeat_verdicts, need=2):
    return bool(sum(bool(v) for v in repeat_verdicts) >= need)


def grade(verdicts):
    v = [bool(x) for x in verdicts]
    if v and all(v):
        return "pass"
    return "partly" if any(v) else "fail"


def changed_settings(settings):
    return {k: {"default": DEFAULTS[k], "used": settings[k]} for k in DEFAULTS
            if k in settings and settings[k] != DEFAULTS[k]}
