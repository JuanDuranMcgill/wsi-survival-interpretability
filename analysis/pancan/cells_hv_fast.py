"""Faster HoVer-Net (PanNuke) on the cell-tier windows: the network on the GPU in large batches, its per-patch
post-processing (watershed, contours) spread over CPU workers. TIAToolbox's own patch mode post-processes in one
process (33 patches/s in the pilot). Beast, env cellsfb, GPU. No survival data is read.

  python -I cells_hv_fast.py [n_slides] [n_windows] [workers]   -> /data/scratch/juan/cells_hv_fast/<slide>.npz

Same slides, windows and patch layout as cells_pilot_hv.py (256 px inputs on a 164 px stride, centres kept inside
the window), so the cell tables must match the pilot's.
"""
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis.pancan.cells import STEP, sample_windows  # noqa: E402
from analysis.pancan.cells_pilot import PANCAN, SIZE, pick_slides  # noqa: E402
from analysis.pancan.cells_pilot_hv import IN, MARGIN, OUTSZ, PANNUKE, patch_origins, polygon_area  # noqa: E402

OUT = Path("/data/scratch/juan/cells_hv_fast")
_MODEL = None


def _init_worker():
    global _MODEL
    import torch
    from tiatoolbox.models.architecture import get_pretrained_model
    torch.set_num_threads(1)
    _MODEL, _ = get_pretrained_model("hovernet_fast-pannuke")


def _post(args):
    np_map, hv_map, tp_map = args
    info = _MODEL.postproc([np_map, hv_map, tp_map])[0]["info_dict"]  # TIAToolbox 2.1: arrays per instance
    cen = np.asarray(info["centroid"], dtype=float).reshape(-1, 2)
    return [((float(cen[i, 0]), float(cen[i, 1])), int(info["type"][i]), float(info["prob"][i]),
             polygon_area(info["contours"][i])) for i in range(len(cen))]


def segment_slide(model, pool, slide, wins, batch=128):
    import torch
    from tiatoolbox.models.architecture.hovernet import HoVerNet
    side = SIZE * STEP
    cells = []
    for x0, y0 in wins:
        ext = side + 2 * MARGIN + OUTSZ
        reg = np.asarray(slide.read_region((x0 - MARGIN, y0 - MARGIN), 0, (ext, ext)).convert("RGB"))
        origins = patch_origins(x0, y0, side)
        patches = np.stack([reg[oy - (y0 - MARGIN):oy - (y0 - MARGIN) + IN, ox - (x0 - MARGIN):ox - (x0 - MARGIN) + IN]
                            for ox, oy in origins])
        maps = []
        for s in range(0, len(patches), batch):
            out = HoVerNet.infer_batch(model, torch.from_numpy(patches[s:s + batch]), device="cuda")
            out = list(out.values()) if isinstance(out, dict) else list(out)
            maps += [(out[0][i], out[1][i], out[2][i]) for i in range(len(out[0]))]
        for (ox, oy), res in zip(origins, pool.map(_post, maps, chunksize=8)):
            for (cx, cy), t, p, a in res:
                x, y = cx + ox + MARGIN, cy + oy + MARGIN
                if x0 <= x < x0 + side and y0 <= y < y0 + side:
                    cells.append((x, y, t, p, a))
    return cells


def main(n=2, n_windows=8, workers=12):
    import openslide
    import torch
    from tiatoolbox.models.architecture import get_pretrained_model
    OUT.mkdir(parents=True, exist_ok=True)
    model, _ = get_pretrained_model("hovernet_fast-pannuke")
    model = model.to("cuda").eval()
    tot = 0.0
    with ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
        for fname, typ, raw in pick_slides(n):
            stem = fname.replace(".svs", "")
            lab = torch.load(PANCAN / "tissue_labels_stroma" / typ / f"{stem}.pt", weights_only=False)["label"].numpy()
            coords = np.asarray(torch.load(PANCAN / "features" / typ / f"{stem}_emb16.pt", weights_only=False,
                                           map_location="cpu")["coords"])
            wins = sample_windows(coords, lab, n_windows, SIZE, seed=zlib.crc32(stem.encode()))
            t0 = time.time()
            cells = segment_slide(model, pool, openslide.open_slide(raw), wins)
            dt = time.time() - t0
            c = np.array(cells, dtype=float).reshape(-1, 5)
            types = np.array([PANNUKE.get(int(t), str(t)) for t in c[:, 2]])
            np.savez_compressed(OUT / f"{stem}.npz", centroid=c[:, :2].astype(np.float32), cell_type=types,
                                prob=c[:, 3].astype(np.float32), area=c[:, 4].astype(np.float32), windows=np.array(wins))
            kinds, counts = np.unique(types, return_counts=True)
            print(f"{typ} {stem[:23]} {dt:.1f}s nuclei={len(c)} types={sorted(zip(counts.tolist(), kinds.tolist()), reverse=True)}",
                  flush=True)
            tot += dt
    print(f"TOTAL {tot:.0f}s for {n} slides: {tot / n:.1f} s per slide ({workers} post-processing workers)")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 2, int(a[1]) if len(a) > 1 else 8, int(a[2]) if len(a) > 2 else 12)
