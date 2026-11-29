"""Hospital PC: send its share's small per-slide outputs to the Beast through the private Hugging Face dataset
(the direct Tailscale link runs at about 30 KB/s). Juan approved HF for this on 2026-11-24 ("Yes, use HF").

  python -I share_upload.py coords   write coords_labels_stroma/<type>/<slide>.npz (tile corners + stroma-kept labels,
                                     what the cell tier needs besides the raw slide) for share slides that lack it
  python -I share_upload.py upload   upload the share's bags_stroma, info_kinds_stroma and coords_labels_stroma files to
                                     Sorkwos/pancan-bags-stroma under share/ (only files not uploaded yet)
  python -I share_upload.py status   share slides done / with bags / with features / uploaded
  python -I share_upload.py done     upload share/DONE.txt (counts) so the Beast's after-the-run script knows the share
                                     is complete

The Beast downloads share/ with `hf download ... --include "share/*"` and moves the files into its own folders.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P = Path("/data/processed/juan/pancan")
REPO = "Sorkwos/pancan-bags-stroma"
KINDS = {"bags_stroma": ".pt", "info_kinds_stroma": ".npz", "coords_labels_stroma": ".npz"}


def share_stems():
    m = pd.read_csv(P / "manifest_order_share.csv")
    return {f.replace(".svs", ""): t for f, t in zip(m["file_name"], m["type"])}


def local_files():
    out = []
    for stem, typ in share_stems().items():
        for kind, ext in KINDS.items():
            f = P / kind / typ / f"{stem}{ext}"
            if f.exists():
                out.append((kind, typ, f))
    return out


def write_coords():
    import torch
    n = 0
    for stem, typ in share_stems().items():
        out = P / "coords_labels_stroma" / typ / f"{stem}.npz"
        lab = P / "tissue_labels_stroma" / typ / f"{stem}.pt"
        emb = P / "features" / typ / f"{stem}_emb16.pt"
        if out.exists() or not lab.exists() or not emb.exists():
            continue
        coords = np.asarray(torch.load(emb, map_location="cpu", weights_only=False)["coords"], dtype=np.int32)
        label = torch.load(lab, map_location="cpu", weights_only=False)["label"].numpy().astype(np.uint8)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, coords=coords, label=label)
        n += 1
    print("coords written:", n)


def upload():
    from huggingface_hub import HfApi
    api = HfApi()
    have = {f for f in api.list_repo_files(REPO, repo_type="dataset") if f.startswith("share/")}
    stage = P / "share_stage"
    new = 0
    for kind, typ, f in local_files():
        rel = f"share/{kind}/{typ}/{f.name}"
        if rel in have:
            continue
        link = stage / kind / typ / f.name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(f)
        new += 1
    if new:
        api.upload_folder(folder_path=str(stage), path_in_repo="share", repo_id=REPO, repo_type="dataset",
                          commit_message=f"share: {new} new files")
        for x in stage.rglob("*"):
            if x.is_symlink():
                x.unlink()
    print("uploaded new files:", new)


def status():
    stems = share_stems()
    done = sum((P / "features" / t / f"{s}_emb16.pt").exists() for s, t in stems.items())
    counts = {k: sum((P / k / t / f"{s}{e}").exists() for s, t in stems.items()) for k, e in KINDS.items()}
    print(f"share slides {len(stems)}: embedded {done}; " + ", ".join(f"{k} {v}" for k, v in counts.items()))


def mark_done():
    from huggingface_hub import HfApi
    stems = share_stems()
    counts = {k: sum((P / k / t / f"{s}{e}").exists() for s, t in stems.items()) for k, e in KINDS.items()}
    text = "share complete\n" + "\n".join(f"{k} {v}" for k, v in counts.items()) + "\n"
    HfApi().upload_file(path_or_fileobj=text.encode(), path_in_repo="share/DONE.txt", repo_id=REPO,
                        repo_type="dataset", commit_message="share complete")
    print(text)


if __name__ == "__main__":
    {"coords": write_coords, "upload": upload, "status": status, "done": mark_done}[sys.argv[1]]()
