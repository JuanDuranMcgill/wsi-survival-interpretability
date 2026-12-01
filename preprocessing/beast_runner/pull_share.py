"""Pull the hospital share (bags, tissue features, coords+labels) from the private HF dataset to the Beast, file by
file, under Hugging Face's limit of 1,000 requests per 5 minutes (on 2026-12-01 a bulk snapshot_download hit it and
left 1,063 of 1,499 bags and no other files). Retries after a pause on 429; copies finished files into place.

  python -I pull_share.py        -> /data/scratch/juan/share_pull/share/..., then /data/processed/juan/pancan/<kind>/...
Exit status 0 only when every share file on HF is present locally and copied.
"""
import shutil
import sys
import time
from pathlib import Path

REPO, PULL, PAN = "Sorkwos/pancan-bags-stroma", Path("/data/scratch/juan/share_pull"), Path("/data/processed/juan/pancan")
KINDS = ("bags_stroma", "info_kinds_stroma", "coords_labels_stroma")


def main():
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError
    files = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
             if f.startswith("share/") and f.split("/")[1] in KINDS]
    todo = [f for f in files if not (PULL / f).exists()]
    print(f"{len(files)} share files on HF, {len(todo)} to download", flush=True)
    i = 0
    while i < len(todo):
        f = todo[i]
        try:
            hf_hub_download(REPO, f, repo_type="dataset", local_dir=str(PULL))
            i += 1
            if i % 200 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
            time.sleep(0.6)  # about 500 files per 5 minutes, 2 requests each
        except HfHubHTTPError as e:
            if e.response is not None and e.response.status_code == 429:
                print("  rate limited; pausing 6 minutes", flush=True)
                time.sleep(360)
            else:
                raise
    missing = [f for f in files if not (PULL / f).exists()]
    if missing:
        sys.exit(f"still missing {len(missing)} files")
    n = 0
    for f in files:
        _, kind, typ, name = f.split("/")
        dst = PAN / kind / typ / name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(PULL / f, dst)
            n += 1
    print(f"all {len(files)} share files present; {n} copied into place", flush=True)


if __name__ == "__main__":
    main()
