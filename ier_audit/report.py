"""The audit report: one row per test with its grade and key number (audit_report.md), and every number, setting
and input hash (audit_report.json)."""
import hashlib
import json
import math
import platform
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .rules import changed_settings, grade
from .stats import groups_without_pairs

TESTS = [("I", "I weights match use"), ("I", "I use matches outcome"), ("E", "E linked to outcome (primary families)"),
         ("E", "E explains the risk"), ("R", "R errors predictable"), ("R", "R differs in flagged groups")]
SHOW = {"pass": "Pass", "partly": "Partly", "fail": "Fail", "not run": "Not run"}


def _f(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{d}f}"


def _row(k, grade_, key="", counted="", note=""):
    check, test = TESTS[k]
    return {"check": check, "test": test, "grade": grade_, "key_number": key, "settings_counted": counted,
            "note": note}


def _not_run(k, why):
    return _row(k, "not run", note=why)


def _rows_i(i):
    if "not_run" in i:
        return [_not_run(0, i["not_run"]), _not_run(1, i["not_run"])]
    f, p = i["faithful"], i["prognostic"]
    first = (_not_run(0, "the model states no tissue-type weights") if f is None else
             _row(0, "pass" if f["pass"] else "fail", f"rho {_f(f['rho'])}, p {_f(f['p'], 3)}", "1 of 1"))
    second = _row(1, "pass" if p["pass"] else "fail",
                  f"rho {_f(p['rho'])}, 95% CI {_f(p['ci95'][0])} to {_f(p['ci95'][1])}", "1 of 1")
    return [first, second]


def _rows_e(e):
    if "not_run" in e:
        return [_not_run(2, e["not_run"]), _not_run(3, e["not_run"])]
    linked = e["linked"]
    short = lambda v: v["not_tested"].split(" (")[0]  # noqa: E731
    primary = {n: v for n, v in linked.items() if v["primary"] and "not_tested" not in v}
    untested = {n: v for n, v in linked.items() if v["primary"] and "not_tested" in v}
    further = {n: v for n, v in linked.items() if not v["primary"]}
    notes = [f"alpha {e['alpha_per_family']:g} per family (Benjamini-Hochberg within each family)"]
    if further:
        notes.append("further families, same alpha: " + ", ".join(
            f"{n} not tested ({short(v)})" if "not_tested" in v else f"{n} {v['n_linked']}/{v['n_tested']}"
            for n, v in further.items()))
    for n, v in linked.items():
        if v["dropped"]:
            notes.append(f"{n} dropped: " + ", ".join(map(str, v["dropped"])))
    for n, v in linked.items():
        if v["control"]:
            c = v["control"]
            notes.append(f"positive control {c['feature']} ({n}): HR {_f(c['hr'])}"
                         f"{', protective as expected' if c['protective'] else ', NOT protective'}")
    if primary:
        ok = [v["pass"] for v in primary.values()]
        counted = f"{sum(ok)} of {len(ok)} primary families"
        if untested:
            counted = counted.replace("primary", "tested primary") + "; " + ", ".join(
                f"{n} not tested: {short(v)}" for n, v in untested.items())
        first = _row(2, grade(ok), ", ".join(f"{n} {v['n_linked']}/{v['n_tested']}" for n, v in primary.items()),
                     counted, "; ".join(notes))
    elif untested:
        first = _not_run(2, "no primary family could be tested: " + ", ".join(f"{n}: {short(v)}"
                                                                             for n, v in untested.items()))
    else:
        first = _not_run(2, "no feature family marked primary")
    ex = {n: v for n, v in e["explains"].items() if "not_tested" not in v}
    skipped = {n: v for n, v in e["explains"].items() if "not_tested" in v}
    if ex:
        ok = [v["pass"] for v in ex.values()]
        counted = f"{sum(ok)} of {len(ok)} sets"
        if skipped:
            counted += "; " + ", ".join(f"{n} not tested: {short(v)}" for n, v in skipped.items())
        second = _row(3, grade(ok), ", ".join(f"{n} R2 {_f(v['test_r2'])} (shuffled p95 {_f(v['null_r2_p95'])})"
                                              for n, v in ex.items()), counted)
    else:
        second = _not_run(3, "no feature set could be tested: " + ", ".join(f"{n}: {short(v)}"
                                                                           for n, v in skipped.items()))
    return [first, second]


def _rows_r(r):
    if "not_run" in r:
        return [_not_run(4, r["not_run"]), _not_run(5, r["not_run"])]
    settings = [(arm, s) for arm, a in r["arms"].items() for s in a["settings"]]
    n = len(settings)
    above = sum(s["no_skill"]["real_auroc_above_null_p95"] for _, s in settings)
    null_pred = np.nanmean([s["no_skill"]["null_share_passing_predictable"] for _, s in settings])
    null_diff = np.nanmean([s["no_skill"]["null_share_passing_differs"] for _, s in settings])
    per_arm = lambda key: ", ".join(f"{arm} {sum(s[key] for s in a['settings'])}/{len(a['settings'])}"  # noqa: E731
                                    for arm, a in r["arms"].items())
    au = [s["auroc"] for _, s in settings]
    first = _row(4, r["grades"]["predictable"], f"AUROC {_f(np.nanmin(au))} to {_f(np.nanmax(au))}; {per_arm('predictable')}",
                 f"{r['n_predictable']} of {n} settings",
                 f"no-skill reference (not graded): AUROC above the shuffled 95th percentile in {above} of {n}; "
                 f"shuffled risk scores pass the rule in {_f(100 * null_pred, 0)}% of shuffles")
    second = _row(5, r["grades"]["differs"], per_arm("differs"), f"{r['n_differs']} of {n} settings",
                  f"no-skill reference (not graded): shuffled risk scores pass in {_f(100 * null_diff, 0)}% of shuffles")
    return [first, second]


def environment():
    """Versions of Python and of the libraries the numbers depend on (None: not installed)."""
    def version(dist):
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            return None
    env = {"python": platform.python_version(), "ier_audit": __version__}
    for key, dist in (("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"), ("scikit-learn", "scikit-learn"),
                      ("lifelines", "lifelines"), ("pyyaml", "PyYAML"), ("med3pa", "med3pa")):
        env[key] = version(dist)
    return env


def _sha(obj):
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        data = obj.to_csv().encode()
    else:
        data = b"".join(np.ascontiguousarray(a).tobytes() for a in obj if a is not None)
    return hashlib.sha256(data).hexdigest()


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


class Report:
    def __init__(self, inputs, settings, warnings, results):
        self.inputs, self.settings, self.warnings, self.results = inputs, settings, warnings, results
        self.rows = _rows_i(results["check_i"]) + _rows_e(results["check_e"]) + _rows_r(results["check_r"])
        o = inputs.outcomes
        groups = o.group if o.group is not None else np.zeros(len(o.time), dtype=int)
        self.summary = {"n_patients": int(len(o.patient_id)), "n_events": int(o.event.sum()),
                        "n_groups": int(len(np.unique(groups))),
                        "groups_without_error_pairs": groups_without_pairs(o.time, o.event, groups, strict=True)}

    def _hashes(self):
        h = {"outcomes": _sha(self.inputs.outcomes.frame()), "risk": _sha(self.inputs.risk.series()),
             "rounds": [_sha([rd.patient_ids.astype("U"), rd.coalition_risks, rd.weights]) for rd in self.inputs.rounds],
             "families": {f.name: _sha(f.table) for f in self.inputs.families}}
        if self.inputs.clinical is not None:
            h["clinical"] = _sha(self.inputs.clinical)
        return h

    def to_json(self, path=None):
        out = _clean({"ier_audit_version": __version__, "environment": environment(), "rows": self.rows,
                      "settings": self.settings,
                      "changed_settings": changed_settings(self.settings),
                      "inputs": {**self.summary, "sha256": self._hashes()}, "warnings": self.warnings,
                      **self.results})
        if path is not None:
            Path(path).write_text(json.dumps(out, indent=2))
        return out

    def to_markdown(self, path=None):
        s = self.summary
        lines = ["# IER audit report", "",
                 f"ier_audit {__version__}. {s['n_patients']:,} patients, {s['n_events']:,} events, "
                 f"{s['n_groups']} group(s). "
                 + ("Pass rules as in the paper; changed settings are listed below" if changed_settings(self.settings)
                    else "Pass rules and defaults as in the paper")
                 + "; a row passes when every setting passes, partly when some do.", "",
                 "| Check | Test | Grade | Key number | Settings |", "|---|---|---|---|---|"]
        lines += [f"| {r['check']} | {r['test']} | {SHOW[r['grade']]} | {r['key_number']} | {r['settings_counted']} |"
                  for r in self.rows]
        notes = [f"- {r['test']}: {r['note']}" for r in self.rows if r["note"]]
        if notes:
            lines += ["", "## Notes", ""] + notes
        changed = changed_settings(self.settings)
        lines += ["", "## Settings changed from the paper's defaults", ""]
        lines += [f"- {k}: {v['default']} -> {v['used']}" for k, v in changed.items()] or ["- none"]
        if self.warnings:
            lines += ["", "## Warnings", ""] + [f"- {w}" for w in self.warnings]
        if s["groups_without_error_pairs"]:
            lines += ["", "Patients in these groups get no patient error: " + ", ".join(s["groups_without_error_pairs"])
                      + " (no pair with a strictly shorter time and an event; check R labels them low-error)."]
        md = "\n".join(lines) + "\n"
        if path is not None:
            Path(path).write_text(md)
        return md
