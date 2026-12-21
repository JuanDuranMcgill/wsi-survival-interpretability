"""The example data bundle (scripts/make_example_bundle.py) on a synthetic export, and on the real one when
IER_AUDIT_REFERENCE_DIR points at it (Beast: /data/scratch/juan/ier_reference)."""
import hashlib
import importlib.util
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from tests.ier_audit_tests.synthetic import make_inputs, write_inputs

ROOT = Path(__file__).resolve().parents[2]
NAME = "ier_audit_example_study2"
QUICK = {"med3pa_runs": 20, "cutoffs": [0.5], "n_null_med3pa": 1, "null_med3pa_runs": 5}


def _mod():
    spec = importlib.util.spec_from_file_location("make_example_bundle", ROOT / "scripts" / "make_example_bundle.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _export(d):
    """A synthetic export in the layout of scripts/export_reference_inputs.py: families/ folder, config.yaml,
    explored_patients.txt."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    cfg = write_inputs(make_inputs(), d)
    (d / "families").mkdir()
    for f in cfg["families"]:
        (d / f["path"]).rename(d / "families" / f["path"])
        f["path"] = f"families/{f['path']}"
    cfg["families"][1]["explain_with"] = "tissue"
    cfg["settings"] = {}
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (d / "explored_patients.txt").write_text("P0000\nP0001\n")
    return d


def _columns(ref):
    """Descriptions for every column of the synthetic export."""
    cols = {}
    for p in sorted(ref.rglob("*.csv")):
        rel = p.relative_to(ref).as_posix()
        cols[rel] = {c: f"{c} described" for c in pd.read_csv(p, nrows=0).columns}
    return cols


@pytest.fixture
def built(tmp_path):
    m = _mod()
    ref = _export(tmp_path / "ref")
    z = m.make_bundle(ref, tmp_path / "out", ["tissue", "noise"], "CC-BY-NC-4.0", columns=_columns(ref),
                      file_licences={"families/noise.csv": "CC-BY-NC-SA-4.0"})
    return m, ref, z, tmp_path / "out" / NAME


def test_the_manifest_lists_every_file_with_its_sha256(built):
    _, _, _, folder = built
    lines = (folder / "MANIFEST.sha256").read_text().splitlines()
    listed = {}
    for line in lines:
        digest, rel = line.split("  ", 1)
        listed[rel] = digest
    files = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()} - {"MANIFEST.sha256"}
    assert set(listed) == files
    for rel, digest in listed.items():
        assert hashlib.sha256((folder / rel).read_bytes()).hexdigest() == digest, rel


def test_both_configs_load_validate_and_differ_only_in_check_r_settings(built):
    from ier_audit.inputs import load_inputs
    from ier_audit.rules import check_settings
    _, _, _, folder = built
    full = yaml.safe_load((folder / "config.yaml").read_text())
    quick = yaml.safe_load((folder / "config_quick.yaml").read_text())
    for cfg in (full, quick):
        load_inputs(cfg, folder).validate()
        check_settings(cfg.get("settings") or {})
    assert full["settings"] == {}
    assert quick["settings"] == QUICK
    assert {k: v for k, v in quick.items() if k != "settings"} == {k: v for k, v in full.items() if k != "settings"}


def test_a_family_left_out_is_gone_from_files_configs_and_explain_with(tmp_path):
    m = _mod()
    ref = _export(tmp_path / "ref")
    m.make_bundle(ref, tmp_path / "out", ["noise"], "CC-BY-NC-4.0", columns=_columns(ref))
    folder = tmp_path / "out" / NAME
    assert not (folder / "families" / "tissue.csv").exists()
    for name in ("config.yaml", "config_quick.yaml"):
        cfg = yaml.safe_load((folder / name).read_text())
        assert [f["name"] for f in cfg["families"]] == ["noise"]
        assert "explain_with" not in cfg["families"][0]
        assert "tissue" not in (folder / name).read_text()


def test_the_zip_unpacks_to_the_same_files(built, tmp_path):
    _, _, z, folder = built
    with zipfile.ZipFile(z) as zf:
        zf.extractall(tmp_path / "unzipped")
    got = tmp_path / "unzipped" / NAME
    a = {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    b = {p.relative_to(got).as_posix(): p.read_bytes() for p in got.rglob("*") if p.is_file()}
    assert a == b


def test_an_undocumented_column_stops_the_build(tmp_path):
    m = _mod()
    ref = _export(tmp_path / "ref")
    cols = _columns(ref)
    del cols["risk.csv"]["risk"]
    with pytest.raises(ValueError, match=r"risk\.csv.*'risk'"):
        m.make_bundle(ref, tmp_path / "out", ["tissue", "noise"], "CC-BY-NC-4.0", columns=cols)


def test_the_data_readme_documents_every_column_and_the_licence_of_each_file(built):
    _, _, _, folder = built
    text = (folder / "DATA_README.md").read_text(encoding="utf-8")
    for p in folder.rglob("*.csv"):
        for c in pd.read_csv(p, nrows=0).columns:
            assert f"`{c}`" in text, (p.name, c)
    assert "CC BY-NC-SA 4.0" in text and "families/noise.csv" in text
    assert "CC BY-NC 4.0" in text
    assert "explored_patients.txt" in text


def test_the_zenodo_metadata_sits_next_to_the_zip_with_the_papers_authors(built):
    m, _, z, _ = built
    meta = (z.parent / "ZENODO_METADATA.md").read_text(encoding="utf-8")
    for author in ("Duran", "Saieg", "St-Jean", "Enger", "Vallières"):
        assert author in meta
    assert "CC BY-NC 4.0" in meta
    assert not (z.parent / NAME / "ZENODO_METADATA.md").exists()


def test_a_reserved_doi_goes_into_the_data_readme(tmp_path):
    m = _mod()
    ref = _export(tmp_path / "ref")
    m.make_bundle(ref, tmp_path / "out", ["tissue"], "CC-BY-NC-4.0", columns=_columns(ref),
                  doi="10.5281/zenodo.999")
    text = (tmp_path / "out" / NAME / "DATA_README.md").read_text(encoding="utf-8")
    assert "https://doi.org/10.5281/zenodo.999" in text


REF_DIR = os.environ.get("IER_AUDIT_REFERENCE_DIR")


@pytest.mark.skipif(not REF_DIR, reason="set IER_AUDIT_REFERENCE_DIR to the exported Study 2 inputs")
def test_the_real_bundle_has_tcga_barcodes_and_every_column_documented(tmp_path):
    m = _mod()
    m.make_bundle(Path(REF_DIR), tmp_path, ["tissue", "hovernet", "histoatlas"], "CC-BY-NC-4.0")
    folder = tmp_path / NAME
    assert not (folder / "families" / "histoplus.csv").exists()
    for p in folder.rglob("*.csv"):
        ids = pd.read_csv(p, usecols=["patient_id"])["patient_id"].astype(str)
        assert (ids.str.len() == 12).all() and ids.str.startswith("TCGA-").all(), p.name
    for p in (folder / "rounds").glob("*.npz"):
        assert all(len(i) == 12 for i in np.load(p)["patient_ids"])
    assert all(len(i) == 12 for i in (folder / "explored_patients.txt").read_text().split())
