"""Check E cell tier, production run: cells in each slide's windows and its frozen features (Beast, GPU, after the
pre-processing run). Env cellsfb for hovernet, env cells for histoplus.

  python -I cells_run.py <hovernet|histoplus> [workers] [--ledger L --state S]
                                     -> /data/processed/juan/pancan/cells_<model>/<type>/<slide>.npz

Per slide: 8 windows of 512 x 512 um centred on tumour (cells.sample_windows; 8 x 8 run tiles at 40x, 4 x 4 at 20x),
seed = crc32(slide name). HoVer-Net runs at 0.25 um/px (20x regions are upsampled 2x); HistoPLUS on its 224 px
DeepZoom tiles covering the windows (its 40x or 20x model). Saved: cells (level-0 centroid, type, confidence, nuclear
area in level-0 px^2), the windows, mpp, and the frozen features (cells.cell_features). Slides already done are
skipped. No survival data is read.
"""
import sqlite3
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis.pancan.cells import FROZEN_CELL, STEP, cell_features, sample_windows  # noqa: E402

PANCAN = Path("/data/processed/juan/pancan")
N_WINDOWS, WINDOW_UM = 8, 512
MAX_FAILED = 20  # slides allowed to fail before the run stops (a systematic error should not be skipped through)


def slide_mpp(props):
    """um per pixel at level 0: the slide's own value, else 10 / AppMag (40x -> 0.25, 20x -> 0.5), else 0.25.
    46 of 3,508 slides on 2026-11-27 had no mpp; 141 labelled 20x are really about 0.25 um/px, so mpp comes first."""
    try:
        return float(props["openslide.mpp-x"])
    except (KeyError, ValueError):
        pass
    try:
        return 10.0 / float(props["aperio.AppMag"])
    except (KeyError, ValueError, ZeroDivisionError):
        return 0.25


def window_tiles(mpp):
    return int(round(WINDOW_UM / (STEP * mpp)))


def hv_batch(gpu_bytes):
    """HoVer-Net patches per batch: 128 takes about 38 GB (Beast); a 16 GB card (medomics-juan) spills into system
    RAM under Windows/WSL and runs over 100x slower. The batch does not change the result (eval mode)."""
    return 128 if gpu_bytes > 40e9 else 16


def hovernet_cells(model, pool, slide, wins, size, mpp, batch=128):
    """Cells inside the windows: (x, y) level-0, type name, prob, area in level-0 px^2."""
    import torch
    from PIL import Image
    from tiatoolbox.models.architecture.hovernet import HoVerNet
    from analysis.pancan.cells_hv_fast import _post
    from analysis.pancan.cells_pilot_hv import IN, MARGIN, OUTSZ, PANNUKE, patch_origins
    scale = mpp / 0.25
    side0 = size * STEP
    side = int(round(side0 * scale))
    ext = side + 2 * MARGIN + OUTSZ
    ext0 = int(np.ceil(ext / scale))
    out = []
    for x0, y0 in wins:
        bx, by = x0 - MARGIN / scale, y0 - MARGIN / scale
        reg = slide.read_region((int(round(bx)), int(round(by))), 0, (ext0, ext0)).convert("RGB")
        if abs(scale - 1) > 1e-3:
            reg = reg.resize((ext, ext), Image.BICUBIC)
        reg = np.asarray(reg)
        origins = patch_origins(MARGIN, MARGIN, side)   # region frame (0.25 um/px); the window starts at MARGIN
        patches = np.stack([reg[oy:oy + IN, ox:ox + IN] for ox, oy in origins])
        maps = []
        for s in range(0, len(patches), batch):
            h = HoVerNet.infer_batch(model, torch.from_numpy(patches[s:s + batch]), device="cuda")
            h = list(h.values()) if isinstance(h, dict) else list(h)
            maps += [(h[0][i], h[1][i], h[2][i]) for i in range(len(h[0]))]
        for (ox, oy), res in zip(origins, pool.map(_post, maps, chunksize=8)):
            for (cx, cy), t, p, a in res:
                rx, ry = cx + ox + MARGIN, cy + oy + MARGIN          # region frame, 0.25 um/px
                if MARGIN <= rx < MARGIN + side and MARGIN <= ry < MARGIN + side:
                    out.append((bx + rx / scale, by + ry / scale, PANNUKE.get(int(t), str(t)), p, a / scale ** 2))
    return out


def histoplus_level0(cell_masks, sc):
    """HistoPLUS gives centroids and outlines in each tile's own frame at the DeepZoom level (0-224 per tile; seen on
    TCGA-55-8205 on 2026-12-02). Level-0 pixels: (tile origin + local) / sc; areas / sc^2. sc = DeepZoom level width
    / level-0 width. Returns (x, y, type, confidence, area in level-0 px^2) per cell."""
    from analysis.pancan.cells_pilot import polygon_area
    out = []
    for t in cell_masks:
        ox, oy = t.x * t.width, t.y * t.height
        for m in t.masks:
            out.append(((ox + float(m.centroid[0])) / sc, (oy + float(m.centroid[1])) / sc, m.cell_type,
                        float(m.confidence), polygon_area(m.coordinates) / sc ** 2))
    return out


def hp_batch(gpu_bytes):
    """HistoPLUS tiles per batch: 16 on the Beast; a 16 GB card spills into system RAM at 16 (130 s per slide instead
    of 20 on medomics-juan). The batch does not change the result (eval mode)."""
    return 16 if gpu_bytes > 40e9 else 4


def histoplus_tiles(wins, sc, side0, grid):
    """DeepZoom tiles (224 px) covering the windows, clipped to the level's grid (columns, rows): a window at the slide
    edge reaches past the last tile, which DeepZoom refuses (seen 2026-12-03). Shape (n, 2), possibly empty."""
    nc, nr = grid
    tiles = set()
    for x0, y0 in wins:
        a, b = int(x0 * sc) // 224, int(y0 * sc) // 224
        c, d = int((x0 + side0) * sc) // 224, int((y0 + side0) * sc) // 224
        tiles |= {(i, j) for i in range(max(a, 0), min(c, nc - 1) + 1) for j in range(max(b, 0), min(d, nr - 1) + 1)}
    return np.array(sorted(tiles), dtype=int).reshape(-1, 2)


def histoplus_cells(seg, slide, wins, size, mpp, batch=16):
    """Cells inside the windows from HistoPLUS. Centroids are checked to fall in the windows in level-0 pixels."""
    from openslide.deepzoom import DeepZoomGenerator
    from histoplus.extract import extract
    from histoplus.helpers.tiling.optimal_mpp import get_tiling_slide_level
    dz = DeepZoomGenerator(slide, tile_size=224, overlap=0)
    level = get_tiling_slide_level(slide, dz, mpp=0.5, verbose=0)
    sc = dz.level_dimensions[level][0] / slide.dimensions[0]
    side0 = size * STEP
    tiles = histoplus_tiles(wins, sc, side0, dz.level_tiles[level])
    if len(tiles) == 0:  # no tumour windows: no cells, as in the HoVer-Net path
        return []
    res = extract(slide=slide, coords=tiles, deepzoom_level=level, segmentor=seg, tile_size=224,
                  batch_size=batch, n_workers=4, verbose=0)
    out, near = [], []
    for x, y, t, p, ar in histoplus_level0(res.cell_masks, sc):
        near.append(any(x0 - 224 / sc <= x < x0 + side0 + 224 / sc and y0 - 224 / sc <= y < y0 + side0 + 224 / sc
                        for x0, y0 in wins))
        if any(x0 <= x < x0 + side0 and y0 <= y < y0 + side0 for x0, y0 in wins):
            out.append((x, y, t, p, ar))
    if near and np.mean(near) < 0.9:   # the inferred tiles cover the windows plus at most one tile around them
        raise RuntimeError("HistoPLUS centroids do not fall on the inferred tiles in level-0 pixels; check the frame")
    return out


def failure_marker(out):
    """<slide>.failed next to where <slide>.npz would be: the error, so the slide is not retried on every restart."""
    return out.with_suffix(".failed")


def handled(out, retry_failed=False):
    return out.exists() or (not retry_failed and failure_marker(out).exists())


def ledger_rows(ledger, state):
    """(file_name, type, raw_loc) of the slides in a given state (read-only)."""
    c = sqlite3.connect(f"file:{ledger}?mode=ro", uri=True)
    try:
        return c.execute("select file_name, type, raw_loc from slides where state=?", (state,)).fetchall()
    finally:
        c.close()


def main(model_name, workers=12, ledger=PANCAN / "ledger.sqlite", state="done", retry_failed=False):
    import openslide
    import torch
    out_dir = PANCAN / f"cells_{model_name}"
    gpu = torch.cuda.get_device_properties(0).total_memory
    rows = ledger_rows(ledger, state)
    pool, model, seg = None, None, None
    if model_name == "hovernet":
        from tiatoolbox.models.architecture import get_pretrained_model
        from analysis.pancan.cells_hv_fast import _init_worker
        model, _ = get_pretrained_model("hovernet_fast-pannuke")
        model = model.to("cuda").eval()
        pool = ProcessPoolExecutor(workers, initializer=_init_worker)
    n_done = n_skip = 0
    failed = []
    for fname, typ, raw in rows:
        stem = fname.replace(".svs", "")
        out = out_dir / typ / f"{stem}.npz"
        lab_f = PANCAN / "tissue_labels_stroma" / typ / f"{stem}.pt"
        if handled(out, retry_failed) or not raw or not Path(raw).exists() or not lab_f.exists():
            n_skip += 1
            continue
        t0 = time.time()
        try:
            slide = openslide.open_slide(raw)
            mpp = slide_mpp(slide.properties)
            lab = torch.load(lab_f, weights_only=False)["label"].numpy()
            coords = np.asarray(torch.load(PANCAN / "features" / typ / f"{stem}_emb16.pt", weights_only=False,
                                           map_location="cpu")["coords"])
            size = window_tiles(mpp)
            wins = sample_windows(coords, lab, N_WINDOWS, size, seed=zlib.crc32(stem.encode()))
            if model_name == "hovernet":
                cells = hovernet_cells(model, pool, slide, wins, size, mpp, batch=hv_batch(gpu))
            else:
                if seg is None or getattr(seg, "_mpp", None) != (0.25 if mpp < 0.35 else 0.5):
                    from histoplus.helpers.segmentor import CellViTSegmentor
                    seg = CellViTSegmentor.from_histoplus(mpp=0.25 if mpp < 0.35 else 0.5, mixed_precision=True,
                                                          inference_image_size=784)
                    seg._mpp = 0.25 if mpp < 0.35 else 0.5
                cells = histoplus_cells(seg, slide, wins, size, mpp, batch=hp_batch(gpu))
            a = np.array([(x, y, p, ar) for x, y, _, p, ar in cells], dtype=float).reshape(-1, 4)
            types = np.array([t for _, _, t, _, _ in cells])
            inw = np.zeros(len(coords), dtype=bool)
            for x0, y0 in wins:
                inw |= ((coords[:, 0] >= x0) & (coords[:, 0] < x0 + size * STEP)
                        & (coords[:, 1] >= y0) & (coords[:, 1] < y0 + size * STEP))
            feats = cell_features(a[:, :2], types, a[:, 3], coords[inw], lab[inw], mpp, model_name)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, centroid=a[:, :2].astype(np.float32), cell_type=types,
                                confidence=a[:, 2].astype(np.float32), area=a[:, 3].astype(np.float32),
                                windows=np.array(wins), mpp=mpp, window_tiles=size,
                                feature_names=np.array(FROZEN_CELL[model_name]),
                                feature_values=np.array([feats[k] for k in FROZEN_CELL[model_name]], dtype=float))
        except Exception as e:  # logged, marked (not retried unless --retry-failed) and skipped; many in one run stop it
            msg = f"{type(e).__name__}: {e}"
            out.parent.mkdir(parents=True, exist_ok=True)
            failure_marker(out).write_text(msg[:4000])
            # a slide with neither 0.25 nor 0.5 um/px within HistoPLUS's 20% (e.g. 0.39, 0.66) cannot run: recorded,
            # not counted as a failure of the run
            if type(e).__name__ != "MPPNotAvailableError":
                failed.append(stem)
            print(f"FAILED {typ} {stem}: {msg}"[:400], flush=True)
            if len(failed) > MAX_FAILED:
                raise
            continue
        n_done += 1
        print(f"{typ} {stem[:23]} mpp={mpp:.3f} windows={len(wins)} cells={len(a)} {time.time() - t0:.1f}s",
              flush=True)
    print(f"done {n_done}, skipped {n_skip}, failed {len(failed)}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["hovernet", "histoplus"])
    ap.add_argument("workers", nargs="?", type=int, default=12)
    ap.add_argument("--ledger", default=str(PANCAN / "ledger.sqlite"))
    ap.add_argument("--state", default="done")  # medomics-juan: its re-download ledger, state 'downloaded'
    ap.add_argument("--retry-failed", action="store_true")  # ignore <slide>.failed markers
    a = ap.parse_args()
    main(a.model, a.workers, Path(a.ledger), a.state, a.retry_failed)
