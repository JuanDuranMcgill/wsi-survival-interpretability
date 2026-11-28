"""Backup speed and sanity pilot for check E's cell tier: HoVer-Net trained on PanNuke (TIAToolbox 2.1, weights
CC BY-NC-SA 4.0), while HistoPLUS access waits for Owkin's approval (2026-11-27). Beast, env cellsfb, GPU. No
survival data is read.

  python -I cells_pilot_hv.py [n_slides] [n_windows]

Same slides and windows as cells_pilot.py. Each window is cut into 256 px
patches on a 164 px stride (HoVer-Net predicts the central 164 px), so predicted centres tile the window once; TIAToolbox
patch mode, centroids shifted to level-0 pixels. Per slide: seconds, nuclei by PanNuke type, share inside
the windows. Cell tables -> /data/scratch/juan/cells_pilot_hv/<slide>.npz.
"""
import shutil
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis.pancan.cells import STEP, sample_windows  # noqa: E402
from analysis.pancan.cells_pilot import PANCAN, SIZE, pick_slides  # noqa: E402

OUT = Path("/data/scratch/juan/cells_pilot_hv")
PANNUKE = {0: "no_label", 1: "neoplastic", 2: "inflammatory", 3: "connective", 4: "dead", 5: "epithelial"}
MASK_DOWN = 16


IN, OUTSZ = 256, 164          # HoVer-Net fast: 256 px input, the central 164 px is predicted
MARGIN = (IN - OUTSZ) // 2    # 46 px


def patch_origins(x0, y0, side):
    """Top-left corners of input patches whose predicted centres tile [x0, x0+side) x [y0, y0+side) exactly once."""
    n = -(-side // OUTSZ)
    return [(x0 - MARGIN + OUTSZ * i, y0 - MARGIN + OUTSZ * j) for j in range(n) for i in range(n)]


def polygon_area(p):
    """Shoelace area in px^2. TIAToolbox 2.1 pads short outlines to a fixed length with filler points far outside
    any patch (about +-32,768); points outside +-10,000 px are dropped first."""
    p = np.asarray(p, dtype=float).reshape(-1, 2)
    p = p[(np.abs(p) < 1e4).all(1)]
    if len(p) < 3:
        return 0.0
    return float(0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))))


def main(n=10, n_windows=8):
    import openslide
    import torch
    from tiatoolbox.models.engine.multi_task_segmentor import MultiTaskSegmentor
    OUT.mkdir(parents=True, exist_ok=True)
    seg = MultiTaskSegmentor(model="hovernet_fast-pannuke", device="cuda", batch_size=64, num_workers=0,
                             verbose=False)
    side = SIZE * STEP
    tot, tot_p = 0.0, 0
    for fname, typ, raw in pick_slides(n):
        stem = fname.replace(".svs", "")
        lab = torch.load(PANCAN / "tissue_labels_stroma" / typ / f"{stem}.pt", weights_only=False)["label"].numpy()
        coords = np.asarray(torch.load(PANCAN / "features" / typ / f"{stem}_emb16.pt", weights_only=False,
                                       map_location="cpu")["coords"])
        wins = sample_windows(coords, lab, n_windows, SIZE, seed=zlib.crc32(stem.encode()))
        slide = openslide.open_slide(raw)
        t0 = time.time()
        cen, typ_, prob, area = [], [], [], []
        for x0, y0 in wins:
            ext = side + 2 * MARGIN + OUTSZ
            reg = np.asarray(slide.read_region((x0 - MARGIN, y0 - MARGIN), 0, (ext, ext)).convert("RGB"))
            origins = patch_origins(x0, y0, side)
            batch = np.stack([reg[oy - (y0 - MARGIN):oy - (y0 - MARGIN) + IN, ox - (x0 - MARGIN):ox - (x0 - MARGIN) + IN]
                              for ox, oy in origins])
            out = seg.run(batch, patch_mode=True, output_type="dict")
            for k, (ox, oy) in enumerate(origins):
                c = np.asarray(out["centroid"][k], dtype=float).reshape(-1, 2)
                if not len(c):
                    continue
                c = c + [ox + MARGIN, oy + MARGIN]
                keep = (c[:, 0] >= x0) & (c[:, 0] < x0 + side) & (c[:, 1] >= y0) & (c[:, 1] < y0 + side)
                cen += c[keep].tolist()
                typ_ += [PANNUKE.get(int(t), str(t)) for t in np.asarray(out["type"][k])[keep]]
                prob += np.asarray(out["prob"][k], dtype=float)[keep].tolist()
                area += [polygon_area(out["contours"][k][j]) for j in np.flatnonzero(keep)]
            tot_p += len(origins)
        dt = time.time() - t0
        cen = np.asarray(cen, dtype=float).reshape(-1, 2)
        np.savez_compressed(OUT / f"{stem}.npz", centroid=cen.astype(np.float32), cell_type=np.array(typ_),
                            prob=np.array(prob, dtype=np.float32), area=np.array(area, dtype=np.float32),
                            windows=np.array(wins))
        kinds, counts = np.unique(np.array(typ_), return_counts=True)
        top = sorted(zip(counts.tolist(), kinds.tolist()), reverse=True)
        mm2 = len(wins) * (side * 0.25 / 1000) ** 2
        print(f"{typ} {stem[:23]} windows={len(wins)} {dt:.1f}s nuclei={len(cen)} "
              f"({len(cen) / mm2:.0f} per mm2) types={top}", flush=True)
        tot += dt
    print(f"TOTAL {tot:.0f}s for {n} slides: {tot / n:.1f} s per slide with {n_windows} windows of 512 um; "
          f"{tot_p / tot:.0f} patches/s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10, int(sys.argv[2]) if len(sys.argv) > 2 else 8)
