"""ier-audit download-example: a fake Zenodo record served from a temp folder through file:// URLs."""
import hashlib
import json
import zipfile
from pathlib import Path

import pytest

NAME = "ier_audit_example_study2"


def _zip(path, files, manifest=None):
    """A bundle zip: NAME/<file> for each file, plus NAME/MANIFEST.sha256 (of `manifest`, default the files)."""
    manifest = files if manifest is None else manifest
    lines = "".join(f"{hashlib.sha256(b).hexdigest()}  {rel}\n" for rel, b in sorted(manifest.items()))
    with zipfile.ZipFile(path, "w") as zf:
        for rel, b in files.items():
            zf.writestr(f"{NAME}/{rel}", b)
        zf.writestr(f"{NAME}/MANIFEST.sha256", lines)
    return path


def _record(tmp, zip_path, record_id="123"):
    """A Zenodo-style record JSON at <api>/<record_id>; returns the api URL."""
    api = tmp / "api"
    api.mkdir(exist_ok=True)
    md5 = hashlib.md5(zip_path.read_bytes()).hexdigest()
    rec = {"id": record_id, "files": [{"key": zip_path.name, "size": zip_path.stat().st_size, "checksum": f"md5:{md5}",
                                       "links": {"self": zip_path.as_uri()}}]}
    (api / record_id).write_text(json.dumps(rec))
    return api.as_uri()


FILES = {"risk.csv": b"patient_id,risk\nTCGA-AA-0001,0.5\n", "rounds/round_000.npz": b"\x00\x01binary"}


def test_a_good_record_unpacks_and_returns_the_folder(tmp_path):
    from ier_audit.example_data import fetch
    api = _record(tmp_path, _zip(tmp_path / f"{NAME}.zip", FILES))
    folder = fetch(tmp_path / "dest", "123", api)
    assert folder == tmp_path / "dest" / NAME
    assert (folder / "risk.csv").read_bytes() == FILES["risk.csv"]
    assert (folder / "rounds" / "round_000.npz").read_bytes() == FILES["rounds/round_000.npz"]
    assert not (tmp_path / "dest" / ".partial").exists()


def test_a_changed_byte_names_the_file_and_leaves_no_folder(tmp_path):
    from ier_audit.example_data import fetch
    from ier_audit.inputs import InputError
    bad = dict(FILES, **{"risk.csv": FILES["risk.csv"].replace(b"0.5", b"0.6")})
    api = _record(tmp_path, _zip(tmp_path / f"{NAME}.zip", bad, manifest=FILES))
    with pytest.raises(InputError, match="risk.csv"):
        fetch(tmp_path / "dest", "123", api)
    assert not (tmp_path / "dest" / NAME).exists()


def test_a_download_that_does_not_match_zenodos_checksum_names_the_file(tmp_path):
    from ier_audit.example_data import fetch
    from ier_audit.inputs import InputError
    z = _zip(tmp_path / f"{NAME}.zip", FILES)
    api = _record(tmp_path, z)
    z.write_bytes(z.read_bytes()[:-10])           # cut short, as an interrupted download would be
    with pytest.raises(InputError, match=f"{NAME}.zip"):
        fetch(tmp_path / "dest", "123", api)
    assert not (tmp_path / "dest" / NAME).exists()


def test_no_record_yet_says_the_data_is_not_released(tmp_path):
    from ier_audit.example_data import fetch
    from ier_audit.inputs import InputError
    with pytest.raises(InputError, match="the example data is not released yet"):
        fetch(tmp_path / "dest", None)


def test_an_unreachable_host_gives_a_message(tmp_path):
    from ier_audit.example_data import fetch
    from ier_audit.inputs import InputError
    with pytest.raises(InputError, match="could not reach"):
        fetch(tmp_path / "dest", "123", "http://127.0.0.1:9/api/records")


def test_the_command_returns_0_on_success_and_2_on_failure(tmp_path, monkeypatch, capsys):
    from ier_audit import example_data
    from ier_audit.cli import main
    api = _record(tmp_path, _zip(tmp_path / f"{NAME}.zip", FILES))
    monkeypatch.setattr(example_data, "RECORD_ID", "123")
    monkeypatch.setattr(example_data, "API", api)
    assert main(["download-example", str(tmp_path / "dest")]) == 0
    assert str(tmp_path / "dest" / NAME) in capsys.readouterr().out
    monkeypatch.setattr(example_data, "RECORD_ID", None)
    assert main(["download-example", str(tmp_path / "dest2")]) == 2
    assert "not released yet" in capsys.readouterr().err
    monkeypatch.setattr(example_data, "RECORD_ID", "123")
    monkeypatch.setattr(example_data, "API", "http://127.0.0.1:9/api/records")
    assert main(["download-example", str(tmp_path / "dest3")]) == 2
    assert "could not reach" in capsys.readouterr().err
