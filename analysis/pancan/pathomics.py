"""Pathomic features per slide for check E (Beast, env pathomics311).

  python -I pathomics.py [--variant stroma] [--workers 16] [--limit N] [--part k/n]
      -> /data/processed/juan/pancan/pathomics_<variant>/<type>/<slide>.npz   (patient-level: never in git)

Env pathomics311: Python 3.11 (uv), pyradiomics 3.1.0 built from its git tag (the PyPI source lacks its C headers
and does not build on 3.12), openslide, scikit-image, CPU torch; freeze in /home/users/juan/envs/pathomics311_freeze.txt.

The paper's extraction (preprocessing/pathomics/extract_radiomics.py) adapted to the pan-carcinoma run (plan Task 8,
spec decision 14). Kept from the paper: per tile, the haematoxylin and eosin channels by colour deconvolution
(skimage rgb2hed), each rescaled to 0-255; pyradiomics first-order and GLCM features of each channel (binWidth 25,
force2D, the whole tile as the mask); per compartment the mean and SD over its tiles; at least 5 tiles per
compartment (else missing) and at most 1,000. Changed, as the plan says:
- tiles are the run's grid (256 px at level 0, the coords of the features file) and labels are the run's tissue
  classifier (label set <variant>, the one the models were trained on); compartments are the bags' (tumour plus the
  classes the label set keeps, without 'other');
- a tile counts for its compartment only at or above that class's confidence cut (the classifier's thresholds,
  90% precision), not at the paper's fixed 0.7;
- the draw of 1,000 is seeded per slide (the paper's had no seed);
- mean and SD ignore a tile's feature when pyradiomics returns NaN for it (the paper's np.mean would make the whole
  compartment NaN).
The cohort is the slides with a bag (bags_<variant>), the same slides the models use. Re-runnable: a slide whose
output has the same settings is skipped.
"""
import argparse
import json
import logging
import os
import sqlite3
import sys
import time
import warnings
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

PANCAN = Path("/data/processed/juan/pancan")
RESULTS = Path(__file__).resolve().parents[2] / "results" / "pancan"
TILE = 256
MIN_TILES, MAX_TILES = 5, 1000
SETTINGS = {"tile": TILE, "min_tiles": MIN_TILES, "max_tiles": MAX_TILES, "bin_width": 25,
            "features": ["firstorder", "glcm"], "channels": ["H", "E"], "cut": "classifier thresholds",
            "seed": "crc32(slide stem)", "version": 1}


def select_tiles(label, probs, thresholds, comps, classes, seed, lo=MIN_TILES, hi=MAX_TILES):
    """Per compartment: indices of the tiles labelled that class with their own probability at or above its cut
    (a NaN cut keeps every tile of the class, as label_run.kept_counts); None when fewer than lo; at most hi drawn without replacement (seeded), returned sorted. Also the number of tiles
    that passed the cut, per compartment."""
    label = np.asarray(label).astype(int)
    probs = np.asarray(probs, dtype=np.float32)
    own = probs[np.arange(len(label)), label] if len(label) else np.zeros(0)
    rng = np.random.default_rng(seed)
    sel, n_kept = {}, {}
    for c in comps:
        k = classes.index(c)
        cut = thresholds[k]
        idx = np.flatnonzero((label == k) & (own >= (cut if np.isfinite(cut) else -np.inf)))
        n_kept[c] = int(len(idx))
        if len(idx) < lo:
            sel[c] = None
            continue
        if len(idx) > hi:
            idx = np.sort(rng.choice(idx, hi, replace=False))
        sel[c] = idx
    return sel, n_kept


def he_channels(rgb):
    """The paper's stain separation: H and E of rgb2hed, each min-max rescaled to 0-255 uint8."""
    from skimage.color import rgb2hed
    hed = rgb2hed(rgb)

    def rescale(ch):
        ch = ch - ch.min()
        mx = ch.max()
        if mx > 0:
            ch = ch / mx
        return (ch * 255).astype(np.uint8)

    return rescale(hed[:, :, 0]), rescale(hed[:, :, 1])


def make_extractor():
    """The paper's pyradiomics settings."""
    from radiomics import featureextractor
    logging.getLogger("radiomics").setLevel(logging.ERROR)
    ex = featureextractor.RadiomicsFeatureExtractor(force2D=True, force2Ddimension=0, binWidth=25,
                                                    minimumROIDimensions=1, minimumROISize=1)
    ex.disableAllFeatures()
    ex.enableFeatureClassByName("firstorder")
    ex.enableFeatureClassByName("glcm")
    return ex


def tile_features(extractor, gray):
    """pyradiomics features of one grayscale tile, the whole tile as the mask: {name: value}."""
    import SimpleITK as sitk
    arr = gray[np.newaxis, :, :].astype(np.float64)
    im = sitk.GetImageFromArray(arr)
    ma = sitk.GetImageFromArray(np.ones_like(arr, dtype=np.uint8))
    ma.CopyInformation(im)
    return {k: float(v) for k, v in extractor.execute(im, ma).items() if not k.startswith("diagnostics_")}


def slide_features(read, coords, sel, comps, extractor):
    """read(x, y) -> (TILE, TILE, 3) uint8 RGB or None. Returns (vector, names, n_used): per compartment and
    feature, the mean and SD over its tiles (NaN for a missing compartment)."""
    per_comp, base = {}, None
    n_used = {}
    for c in comps:
        idx = sel[c]
        rows = []
        if idx is not None:
            for i in idx:
                rgb = read(int(coords[i][0]), int(coords[i][1]))
                if rgb is None:
                    continue
                try:  # as the paper's process_tile: a tile that fails is skipped
                    h, e = he_channels(rgb)
                    fh, fe = tile_features(extractor, h), tile_features(extractor, e)
                except Exception:  # noqa: BLE001
                    continue
                if base is None:
                    base = sorted(fh)
                rows.append([fh.get(k, np.nan) for k in base] + [fe.get(k, np.nan) for k in base])
        n_used[c] = len(rows)
        per_comp[c] = np.array(rows, dtype=np.float64) if rows else None
    if base is None:
        return None, None, n_used
    feats = [f"H_{k}" for k in base] + [f"E_{k}" for k in base]
    vec, names = [], []
    for c in comps:
        M = per_comp[c]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.full(len(feats), np.nan) if M is None else np.nanmean(M, 0)
            sd = np.full(len(feats), np.nan) if M is None else np.nanstd(M, 0)
        for j, f in enumerate(feats):
            vec += [mean[j], sd[j]]
            names += [f"{c}_{f}_mean", f"{c}_{f}_sd"]
    return np.array(vec), np.array(names), n_used


def _slide_paths():
    """Slide file stem -> path on the Beast (the run's ledger, read-only)."""
    c = sqlite3.connect(f"file:{PANCAN / 'ledger.sqlite'}?mode=ro", uri=True, timeout=60)
    rows = c.execute("select file_name, raw_loc from slides where state='done'").fetchall()
    return {Path(f).stem: p for f, p in rows if p and os.path.exists(p)}


def _one(args):
    stem = args[0]
    t0 = time.time()
    try:
        return _one_slide(args)
    except Exception as e:  # noqa: BLE001 - one bad slide must not stop the run; it is logged and left undone
        return stem, f"error {type(e).__name__}: {str(e)[:200]}", time.time() - t0


def _one_slide(args):
    import SimpleITK as sitk
    import torch
    from openslide import OpenSlide
    from analysis.tissue.classes import CLASSES
    stem, ttype, slide_path, label_path, feat_path, out, comps, thresholds, digest = args
    out = Path(out)
    if out.exists():
        try:
            o = np.load(out, allow_pickle=False)
            if json.loads(str(o["settings"])) == SETTINGS and str(o["labels"]) == digest:
                return stem, "skip_done", 0.0
        except Exception:  # noqa: BLE001 - a broken output is redone
            pass
    t0 = time.time()
    warnings.filterwarnings("ignore")
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    torch.set_num_threads(1)
    lab = torch.load(label_path, map_location="cpu", weights_only=False)
    if lab.get("classifier") != digest:  # labels from another classifier: its cuts would not apply
        return stem, "stale_labels", time.time() - t0
    coords = torch.load(feat_path, map_location="cpu", weights_only=False, mmap=True)["coords"].numpy()
    label, probs = lab["label"].numpy(), lab["probs"].float().numpy()
    if len(label) != len(coords):
        return stem, f"error labels {len(label)} != coords {len(coords)}", time.time() - t0
    sel, n_kept = select_tiles(label, probs, thresholds, comps, CLASSES, seed=zlib.crc32(stem.encode()))
    s = OpenSlide(slide_path)

    def read(x, y):
        try:
            return np.array(s.read_region((x, y), 0, (TILE, TILE)).convert("RGB"))
        except Exception:  # noqa: BLE001 - as the paper: an unreadable tile is skipped
            return None

    vec, names, n_used = slide_features(read, coords, sel, comps, make_extractor())
    if vec is None:
        return stem, "no_compartment", time.time() - t0
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, feature_vector=vec, feature_names=names, compartments=np.array(comps),
             n_kept=np.array([n_kept[c] for c in comps]), n_used=np.array([n_used[c] for c in comps]),
             settings=json.dumps(SETTINGS), labels=digest, slide=stem, type=ttype)
    os.replace(tmp, out)
    return stem, "done", time.time() - t0


def jobs(variant, part=None, limit=None):
    import hashlib
    from analysis.pancan.bags import compartments
    from analysis.tissue.label_run import paths_for
    weights, labels, _ = paths_for(variant)
    thresholds = np.load(weights, allow_pickle=False)["thresholds"].astype(float)
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    comps = compartments(weights)
    paths = _slide_paths()
    out_dir = PANCAN / f"pathomics_{variant}"
    js, missing = [], []
    for b in sorted((PANCAN / f"bags_{variant}").glob("*/*.pt")):
        stem, ttype = b.stem, b.parent.name
        if stem not in paths:
            missing.append(stem)
            continue
        js.append((stem, ttype, paths[stem], str(labels / ttype / f"{stem}.pt"),
                   str(PANCAN / "features" / ttype / f"{stem}_emb16.pt"), str(out_dir / ttype / f"{stem}.npz"),
                   comps, thresholds, digest))
    js.sort(key=lambda j: zlib.crc32(j[0].encode()))  # a fixed shuffle: a partial run covers every cancer type
    if part:
        k, n = (int(x) for x in part.split("/"))
        js = js[k::n]
    return js[:limit] if limit else js, missing


def main(argv=None):
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="stroma")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--part", default=None, help="k/n: every n-th slide from the k-th (to split across machines)")
    a = ap.parse_args(argv)
    js, missing = jobs(a.variant, a.part, a.limit)
    print(f"{len(js)} slides, {len(missing)} bagged slides without a slide file: {missing[:5]}", flush=True)
    counts, t0 = {}, time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (stem, status, dt) in enumerate(ex.map(_one, js), 1):
            counts[status] = counts.get(status, 0) + 1
            print(f"{time.strftime('%H:%M:%S')} {i}/{len(js)} {status} {stem} {dt:.0f}s", flush=True)
    print(counts, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
