"""ier-audit run CONFIG.yaml [--out DIR] | ier-audit example-config"""
import argparse
import sys
from importlib import resources
from pathlib import Path

import yaml

from .inputs import InputError, load_inputs
from .rules import check_settings




def main(argv=None):
    ap = argparse.ArgumentParser(prog="ier-audit", description="The IER audit of a whole-slide survival model.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="run the audit from a config file")
    run.add_argument("config")
    run.add_argument("--out", default="ier_audit_out")
    sub.add_parser("example-config", help="print an example config")
    a = ap.parse_args(argv)
    if a.cmd == "example-config":
        print(resources.files("ier_audit").joinpath("example_config.yaml").read_text())
        return 0
    from .audit import run_audit
    cfg_path = Path(a.config)
    try:
        cfg = yaml.safe_load(cfg_path.read_text()) or {}
        if not isinstance(cfg, dict):
            raise InputError("the config must be a mapping of keys (outcomes, risk, rounds, families, clinical, "
                             "settings); see ier-audit example-config")
        settings = check_settings(cfg.get("settings") or {})
        report = run_audit(load_inputs(cfg, cfg_path.parent), settings, Path(a.out))
    except (InputError, OSError, yaml.YAMLError) as err:
        print(f"ier-audit: {err}", file=sys.stderr)
        return 2
    out = Path(a.out)
    report.to_json(out / "audit_report.json")
    print(report.to_markdown(out / "audit_report.md"))
    print(f"wrote {out / 'audit_report.json'} and {out / 'audit_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
