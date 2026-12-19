"""Whole-slide bags for a side test (2026-12-18, Farhood: "you could add the whole image as another tissue type
alongside the others"; Juan: "lets run it"). Beast, env audit, CPU.

  python -I whole_bags.py [variant] [workers]   -> /data/processed/juan/pancan/bags_<variant>_whole/<type>/<slide>.pt

For every slide's bag (bags.py), a random sample of at most CAP tiles of the whole slide, drawn from all five tissue
types in the slide's real proportions (each type's tile count before the cap, n_tiles), with a seed per slide.
Built from the bags, which every slide has on the Beast; the full tile features of 1,499 slides are on
medomics-juan only. So the 'other' tiles the classifier could not place (about 14% of tiles, mostly necrosis) are not
in it. Each file: feats (n x 1536 float16), coords (n x 2), n_tiles (tiles of the five types), cap, take (tiles
drawn per type). train.py --whole adds it as the last compartment. Re-runnable: slides done with the same cap are
skipped.
"""
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.pancan.bags import BAGS, CAP, SEED  # noqa: E402


def allocate(n_tiles, cap=CAP):
    """Tiles to draw from each type: all of them if the slide has at most cap, else cap split in proportion to
    n_tiles (largest remainder), never more than a type's capped bag holds."""
    n = np.asarray(n_tiles, dtype=np.int64)
    total = int(n.sum())
    if total <= cap:
        return n.copy()
    exact = cap * n / total
    k = np.floor(exact).astype(np.int64)
    for i in np.argsort(-(exact - k), kind="stable")[:cap - int(k.sum())]:
        k[i] += 1
    return np.minimum(k, np.minimum(n, cap))


def whole_from_bag(bag, cap=CAP, seed=SEED):
    """(feats, coords, take) of the whole-slide sample of one bag."""
    import torch
    rng = np.random.default_rng(seed)
    take = allocate(bag["n_tiles"], cap)
    F, C = [], []
    for f, c, k in zip(bag["feats"], bag["coords"], take):
        if k == 0:
            continue
        idx = np.sort(rng.choice(len(f), int(k), replace=False)) if k < len(f) else np.arange(len(f))
        F.append(f[idx])
        C.append(torch.as_tensor(np.asarray(c))[idx])
    dim = bag["feats"][0].shape[1] if len(bag["feats"]) else 1536
    feats = torch.cat(F) if F else torch.zeros(0, dim, dtype=torch.float16)
    coords = torch.cat(C) if C else torch.zeros(0, 2, dtype=torch.long)
    return feats, coords, take


def whole_one(args):
    import torch
    bag_path, out, cap = args
    if out.exists():
        try:
            if torch.load(out, map_location="cpu", weights_only=False).get("cap") == cap:
                return "skip_done"
        except Exception:  # noqa: BLE001 - a broken file is redone
            pass
    bag = torch.load(bag_path, map_location="cpu", weights_only=False)
    feats, coords, take = whole_from_bag(bag, cap, SEED + 1 + zlib.crc32(bag_path.stem.encode()))
    rec = {"feats": feats.clone(), "coords": coords.clone(), "n_tiles": int(sum(bag["n_tiles"])), "cap": cap,
           "take": take.tolist()}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    torch.save(rec, tmp)
    tmp.replace(out)
    return "bagged"


def main(variant="stroma", workers=16):
    from concurrent.futures import ProcessPoolExecutor
    src, dst = BAGS / f"bags_{variant}", BAGS / f"bags_{variant}_whole"
    jobs = [(b, dst / b.parent.name / b.name, CAP) for b in sorted(src.glob("*/*.pt"))]
    counts = {}
    with ProcessPoolExecutor(workers) as ex:
        for i, s in enumerate(ex.map(whole_one, jobs, chunksize=4), 1):
            counts[s] = counts.get(s, 0) + 1
            if i % 500 == 0:
                print(f"{i}/{len(jobs)} {counts}", flush=True)
    print(variant, counts, flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "stroma", int(sys.argv[2]) if len(sys.argv) > 2 else 16)
