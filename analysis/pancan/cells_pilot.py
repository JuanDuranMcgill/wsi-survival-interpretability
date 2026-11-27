"""Speed and sanity pilot for check E's cell tier (Beast, env cells, GPU; Juan approved 30 minutes, 2026-11-27).
No survival data is read.

  HF_HOME=/data/scratch/juan/cache/huggingface python -I cells_pilot.py [n_slides] [n_windows]

For n finished 40x slides (seeded, spread over types): the stroma-kept labels and tile coordinates, cells.py windows
(8 x 8 run tiles = 512 um, centred on tumour), HistoPLUS on the 224 px DeepZoom tiles at 0.5 um/px that cover the
windows, then per slide: seconds, inference tiles, cells by type, and whether cell centroids fall in the windows
(the coordinate frame). Cell tables -> /data/scratch/juan/cells_pilot/<slide>.npz (centroid, type, confidence,
nuclear area in px^2 at the inference level).
"""
import sqlite3
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis.pancan.cells import STEP, sample_windows  # noqa: E402

PANCAN = Path("/data/processed/juan/pancan")
OUT = Path("/data/scratch/juan/cells_pilot")
SIZE = 8


def pick_slides(n, seed=0):
    c = sqlite3.connect(f"file:{PANCAN / 'ledger.sqlite'}?mode=ro", uri=True)
    rows = c.execute("select file_name, type, raw_loc from slides where state='done' and app_mag like '40%'").fetchall()
    rows = [r for r in rows if r[2] and Path(r[2]).exists()
            and (PANCAN / "tissue_labels_stroma" / r[1] / r[0].replace(".svs", ".pt")).exists()]
    rng = np.random.default_rng(seed)
    by_type = {}
    for r in rng.permutation(len(rows)):
        by_type.setdefault(rows[r][1], []).append(rows[r])
    picked, types = [], sorted(by_type)
    while len(picked) < n and any(by_type.values()):
        for t in types:
            if by_type[t] and len(picked) < n:
                picked.append(by_type[t].pop())
    return picked


def polygon_area(p):
    p = np.asarray(p, dtype=float)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def main(n=10, n_windows=8):
    import openslide
    import torch
    from openslide.deepzoom import DeepZoomGenerator
    from histoplus.extract import extract
    from histoplus.helpers.segmentor import CellViTSegmentor
    from histoplus.helpers.tiling.optimal_mpp import get_tiling_slide_level
    OUT.mkdir(parents=True, exist_ok=True)
    seg = CellViTSegmentor.from_histoplus(mpp=0.25, mixed_precision=True, inference_image_size=784)
    tot_s, tot_tiles = 0.0, 0
    for fname, typ, raw in pick_slides(n):
        stem = fname.replace(".svs", "")
        lab = torch.load(PANCAN / "tissue_labels_stroma" / typ / f"{stem}.pt", weights_only=False)["label"].numpy()
        coords = np.asarray(torch.load(PANCAN / "features" / typ / f"{stem}_emb16.pt", weights_only=False,
                                       map_location="cpu")["coords"])
        wins = sample_windows(coords, lab, n_windows, SIZE, seed=zlib.crc32(stem.encode()))
        slide = openslide.open_slide(raw)
        dz = DeepZoomGenerator(slide, tile_size=224, overlap=0)
        level = get_tiling_slide_level(slide, dz, mpp=0.5, verbose=0)
        scale = dz.level_dimensions[level][0] / slide.dimensions[0]          # level-0 px -> 0.5 um/px level
        tiles = set()
        for x0, y0 in wins:
            a, b = int(x0 * scale) // 224, int(y0 * scale) // 224
            c2, d2 = int((x0 + SIZE * STEP) * scale) // 224, int((y0 + SIZE * STEP) * scale) // 224
            tiles |= {(i, j) for i in range(max(a, 0), c2 + 1) for j in range(max(b, 0), d2 + 1)}
        tc = np.array(sorted(tiles))
        t0 = time.time()
        res = extract(slide=slide, coords=tc, deepzoom_level=level, segmentor=seg, tile_size=224, batch_size=16,
                      n_workers=4, verbose=0)
        dt = time.time() - t0
        cen, typ_, conf, area = [], [], [], []
        for tile in res.cell_masks:
            for m in tile.masks:
                cen.append(m.centroid)
                typ_.append(m.cell_type)
                conf.append(m.confidence)
                area.append(polygon_area(m.coordinates))
        cen = np.asarray(cen, dtype=float).reshape(-1, 2)
        np.savez_compressed(OUT / f"{stem}.npz", centroid=cen.astype(np.float32), cell_type=np.array(typ_),
                            confidence=np.array(conf, dtype=np.float32), area=np.array(area, dtype=np.float32),
                            windows=np.array(wins), level=level, scale=scale)
        lo = np.array(wins).min(0) if wins else np.zeros(2)
        hi = np.array(wins).max(0) + SIZE * STEP if wins else np.zeros(2)
        inside0 = float(((cen >= lo) & (cen <= hi)).all(1).mean()) if len(cen) else float("nan")
        inside05 = float(((cen >= lo * scale) & (cen <= hi * scale)).all(1).mean()) if len(cen) else float("nan")
        kinds, counts = np.unique(np.array(typ_), return_counts=True)
        top = sorted(zip(counts.tolist(), kinds.tolist()), reverse=True)[:6]
        print(f"{typ} {stem[:23]} windows={len(wins)} infer_tiles={len(tc)} {dt:.1f}s cells={len(cen)} "
              f"in-bounds(level0)={inside0:.2f} in-bounds(0.5um)={inside05:.2f} top={top}", flush=True)
        tot_s, tot_tiles = tot_s + dt, tot_tiles + len(tc)
    print(f"TOTAL {tot_s:.0f}s for {n} slides: {tot_s / n:.1f} s per slide, {tot_tiles / tot_s:.1f} tiles/s "
          f"(224 px at 0.5 um/px)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10, int(sys.argv[2]) if len(sys.argv) > 2 else 8)
