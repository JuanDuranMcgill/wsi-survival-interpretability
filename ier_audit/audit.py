"""Run the whole audit on validated inputs and return the report."""
import json
from pathlib import Path

from . import check_r as _r
from .check_e import prepare, run_check_e
from .check_i import run_check_i
from .report import Report, _clean, environment
from .rules import DEFAULTS, check_settings


def predictor_sets(inputs, min_present=DEFAULTS["min_present"]):
    """Check R's arms: the clinical table (numbers kept, other columns one-hot) and each family marked use_in_r,
    prepared as in check E (features on fewer than half of the patients dropped, median fill, z-score), as the paper
    built its image arms (analysis/pancan/check_r_image_features.py)."""
    sets = {}
    if inputs.clinical is not None:
        sets["clinical"] = _r.encode(inputs.clinical)
    for f in inputs.families:
        if f.use_in_r:
            sets[f.name] = _r.clean_names(prepare(f.table.set_index("patient_id"), min_present)[0])
    return sets


def run_audit(inputs, settings=DEFAULTS, outdir=Path("ier_audit_out")):
    """Checks I, E and R with the paper's rules. settings: any subset of rules.DEFAULTS to change (listed in the
    report). A check whose inputs are missing, or check R without MED3pa, is reported as not run."""
    s = check_settings(settings)
    warnings = inputs.validate()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    res = {}

    if inputs.rounds:
        res["check_i"] = run_check_i(inputs.rounds, inputs.outcomes, B=s["i_boot_B"], seed=s["i_boot_seed"])
    else:
        res["check_i"] = {"not_run": "no coalition tables given"}

    if inputs.families:
        controls = {f.name: f.control for f in inputs.families if f.control}
        res["check_e"] = run_check_e(inputs.families, inputs.risk, inputs.outcomes, s["e_alpha_total"], controls,
                                     n_trees=s["n_trees"], n_null=s["n_null"], min_present=s["min_present"],
                                     test_size=s["e_test_size"], split_seed=s["split_seed"],
                                     null_seed=s["e_null_seed"])
    else:
        res["check_e"] = {"not_run": "no feature families given"}

    sets = predictor_sets(inputs, s["min_present"])
    if not sets:
        res["check_r"] = {"not_run": "no clinical table and no feature family marked use_in_r"}
    elif not _r.has_med3pa():
        res["check_r"] = {"not_run": f"not run: {_r.install_hint()}"}
    else:
        partial = {"note": "checks I and E, written before check R started; audit_report.json replaces it",
                   "environment": environment(), "settings": s, "check_i": res["check_i"], "check_e": res["check_e"]}
        (outdir / "audit_report.partial.json").write_text(json.dumps(_clean(partial), indent=2))
        res["check_r"] = _r.run_check_r(sets, inputs.risk, inputs.outcomes, s, outdir)
    return Report(inputs, s, warnings, res)
