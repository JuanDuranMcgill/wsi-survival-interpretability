try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10: tomli is in the dev extra
    import tomli as tomllib


def test_package_imports_with_version():
    import ier_audit
    assert ier_audit.__version__ == "0.1.0"


def test_only_ier_audit_is_packaged():
    cfg = tomllib.load(open("pyproject.toml", "rb"))
    assert cfg["project"]["name"] == "ier-audit"
    assert cfg["project"]["license"]["text"] == "MIT"
    assert cfg["tool"]["setuptools"]["packages"]["find"]["include"] == ["ier_audit*"]
    assert cfg["project"]["optional-dependencies"]["med3pa"][0].startswith("med3pa==1.0.4")
