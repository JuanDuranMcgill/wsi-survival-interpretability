"""Download the Study 2 example data from Zenodo: ier-audit download-example DEST.

The record holds one zip, ier_audit_example_study2.zip. fetch() downloads it into DEST/.partial, checks it against
Zenodo's checksum, unzips it, checks every file against the bundle's MANIFEST.sha256, and only then moves the folder
to DEST/ier_audit_example_study2. A failed download leaves no half-filled folder behind.
"""
import hashlib
import json
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from .inputs import InputError

RECORD_ID = None      # the Zenodo record id, set when the data is published
DOI = None            # the data's DOI, e.g. "10.5281/zenodo.<id>"
API = "https://zenodo.org/api/records"
NAME = "ier_audit_example_study2"
TIMEOUT = 60


def _get(url):
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT) as r:
            return r.read()
    except (urllib.error.URLError, OSError, ValueError) as err:
        reason = getattr(err, "reason", err)
        raise InputError(f"could not reach {url} ({reason}). Check the internet connection and try again") from None


def _file_url(entry):
    links = entry.get("links", {})
    for key in ("content", "download", "self"):
        if key in links:
            return links[key]
    raise InputError(f"the Zenodo record gives no download link for {entry.get('key')}")


def _digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _check_manifest(folder):
    manifest = folder / "MANIFEST.sha256"
    if not manifest.exists():
        raise InputError(f"{NAME}: MANIFEST.sha256 is missing from the download")
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        path = folder / rel
        if not path.is_file():
            raise InputError(f"{rel}: listed in MANIFEST.sha256 but missing from the download")
        if _digest(path, "sha256") != digest:
            raise InputError(f"{rel}: its checksum does not match MANIFEST.sha256 (the file is damaged or "
                             f"incomplete). Download again")


def fetch(dest, record_id=RECORD_ID, api=API):
    """Download, check and unpack the example data into dest; return dest/ier_audit_example_study2."""
    if record_id is None:
        raise InputError("the example data is not released yet; see the README for its status")
    dest = Path(dest)
    final = dest / NAME
    if final.exists():
        raise InputError(f"{final} already exists; remove it or choose another folder")
    rec = json.loads(_get(f"{api.rstrip('/')}/{record_id}"))
    partial = dest / ".partial"
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    try:
        for entry in rec.get("files", []):
            key = entry.get("key") or entry.get("filename")
            path = partial / key
            path.write_bytes(_get(_file_url(entry)))
            algo, _, want = (entry.get("checksum") or "").partition(":")
            if want and _digest(path, algo) != want:
                raise InputError(f"{key}: the download does not match Zenodo's checksum (interrupted or damaged). "
                                 f"Download again")
            if key.endswith(".zip"):
                try:
                    with zipfile.ZipFile(path) as zf:
                        zf.extractall(partial)
                except zipfile.BadZipFile:
                    raise InputError(f"{key}: not a readable zip file. Download again") from None
        if not (partial / NAME).is_dir():
            raise InputError(f"the Zenodo record {record_id} holds no {NAME} folder")
        _check_manifest(partial / NAME)
        (partial / NAME).rename(final)
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    return final
