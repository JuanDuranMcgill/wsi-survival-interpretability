"""The docs say what the code does: README.md, docs/ier_audit/guide.md and docs/ier_audit/tutorial.md."""
import json
import re
import shlex
from importlib import resources
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
README, GUIDE, TUTORIAL = ROOT / "README.md", ROOT / "docs/ier_audit/guide.md", ROOT / "docs/ier_audit/tutorial.md"
REF = json.loads((ROOT / "results/pancan/reference_study2.json").read_text())


def _section(text, heading):
    """The text under a '## heading' line, up to the next '## '."""
    m = re.search(rf"^## {re.escape(heading)}\s*$(.*?)(?=^## |\Z)", text, re.M | re.S)
    assert m, f"no '## {heading}' section"
    return m.group(1)


def _show(v):
    return ", ".join(f"{x:g}" for x in v) if isinstance(v, (list, tuple)) else f"{v:g}" if isinstance(v, float) \
        else str(v)


def test_the_guides_defaults_table_lists_exactly_the_defaults():
    from ier_audit.rules import DEFAULTS
    rows = re.findall(r"^\| `(\w+)` \| ([^|]+?) \|", _section(GUIDE.read_text(encoding="utf-8"), "Defaults"), re.M)
    assert dict(rows) == {k: _show(v) for k, v in DEFAULTS.items()}


def test_the_guides_example_config_is_the_packaged_one():
    block = re.search(r"```yaml\n(.*?)```", GUIDE.read_text(encoding="utf-8"), re.S).group(1)
    packaged = resources.files("ier_audit").joinpath("example_config.yaml").read_text()
    assert block.strip() == packaged.strip()


@pytest.mark.parametrize("doc", [README, GUIDE, TUTORIAL], ids=lambda p: p.name)
def test_every_command_in_the_docs_parses(doc):
    from ier_audit.cli import build_parser
    blocks = re.findall(r"```[a-z]*\n(.*?)```", doc.read_text(encoding="utf-8"), re.S)
    commands = [line.strip() for b in blocks for line in b.splitlines() if line.strip().startswith("ier-audit ")]
    assert commands, f"{doc.name} shows no ier-audit command"
    for cmd in commands:
        words = shlex.split(cmd)
        cut = next((i for i, w in enumerate(words) if w in (">", "|")), len(words))   # drop a shell redirect
        build_parser().parse_args(words[1:cut])


def _get(d, path):
    for key in path.split("."):
        d = d[int(key)] if isinstance(d, list) else d[key]
    return d


def test_the_tutorials_expected_numbers_equal_the_reference():
    text = _section(TUTORIAL.read_text(encoding="utf-8"), "Expected results")
    rows = re.findall(r"^\|[^|]*\|[^|]*\| ([-\d.]+) \| `([\w.+-]+)` \|", text, re.M)
    assert len(rows) >= 10
    for shown, path in rows:
        want = _get(REF, path)
        decimals = len(shown.split(".")[1]) if "." in shown else 0
        assert shown == f"{want:.{decimals}f}", path


def test_the_tutorials_grades_are_the_papers():
    text = _section(TUTORIAL.read_text(encoding="utf-8"), "The full run")
    grades = re.findall(r"^\| [^|]+ \| (Pass|Partly|Fail) \|", text, re.M)
    assert [g.lower() for g in grades] == REF["grades"]
