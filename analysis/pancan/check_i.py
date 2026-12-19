"""Check I for the pan-carcinoma runs: exact Shapley over compartments, within-type C-index as payoff (Beast, env audit).

  python -I check_i.py <run_dir> [--device cuda]    run_dir = .../runs/<variant>/ours/<subset>

Per round (as analysis/region_shapley.py run_round), at ONE epoch for all rounds: the epoch with the best mean
within-type OOB C-index across rounds, the epoch check R uses (2026-11-25 review: each round's own best epoch was
chosen on the same OOB patients, often epoch 5-6, once 1, and differed from check R's). The model is the run's own
(ours, ours_graph, ours_ctx from the run folder's name) with its kNN graph and tissue context. Per round: the
model's per-compartment embeddings of the OOB patients, the risk of every coalition of compartments, the exact
Shapley values with the within-type C-index as payoff (global) and with each patient's risk as payoff (local).
Writes <run_dir>/shapley/round_###.json and round_###_local.npz in the paper's format, then the paper's
region_shapley.aggregate -> <run_dir>/shapley/region_shapley.json. Verdicts: analysis/pancan/verdicts.py.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from region_shapley import (aggregate, cache_region_embeddings, coalition_risks,  # noqa: E402
                            interaction_from_table, shapley_from_table)

from analysis.pancan.metrics import best_mean_epoch, cindex_within  # noqa: E402
from analysis.pancan.fusion import FUSION_KINDS  # noqa: E402
from analysis.pancan.train import GRAPH_KINDS, BagDataset, collate, make_model, risks_of, stated_weights  # noqa: E402


@torch.no_grad()
def cache_embeddings(model, kind, loader, device):
    """region_shapley.cache_region_embeddings for any of the run's models: graph and context models embed each
    compartment with their kNN graph and tissue context, and the full risk is the trained model's own."""
    if kind not in GRAPH_KINDS and kind not in FUSION_KINDS:
        return cache_region_embeddings(model, loader, device)
    model.eval()
    E, T, Ev, R_full = [], [], [], []
    for feats, pos, t, e, _, ex in loader:
        risk = risks_of(model, kind, feats, pos, device, train=False, extras=ex)
        if kind in FUSION_KINDS:
            E.extend(model.embed(feats, pos).cpu())
        for si in range(len(feats) if kind in GRAPH_KINDS else 0):
            E.append(torch.stack([torch.zeros(model.d_model, device=device) if f is None else
                                  model.bag(f, pos[si][ri], ex["A"][si][ri], ex["ctx"][si][ri], ri)
                                  for ri, f in enumerate(feats[si])]).cpu())
        R_full.extend(risk.detach().cpu().tolist())
        T.extend(np.asarray(t).tolist())
        Ev.extend(np.asarray(e).tolist())
    return torch.stack(E), np.array(T), np.array(Ev), np.array(R_full)


@torch.no_grad()
def fusion_coalitions(model, E, device, chunk=4096):
    """coalition_risks for the fusion models (analysis/pancan/fusion.py): their own fuse() with the removed
    compartments zeroed. (2^R, n), bit r set = compartment r kept."""
    model.eval()
    n, R, _ = E.shape
    out = np.zeros((1 << R, n), dtype=np.float64)
    for mask in range(1 << R):
        keep = torch.tensor([(mask >> r) & 1 == 1 for r in range(R)], device=device)
        out[mask] = torch.cat([model.fuse(E[s:s + chunk].to(device), keep)[0].cpu()
                               for s in range(0, n, chunk)]).numpy()
    return out


def shapley_round(round_dir, table, R, out_dir, device="cpu", *, epoch, kind="ours", whole=False):
    """epoch: 1-based, the same for every round of a run (main: best mean epoch across rounds). whole: the run's
    whole-slide bag is the last compartment (train.py --whole)."""
    o = np.load(round_dir / "oob.npz")
    oob = table.set_index("patient").loc[o["patient"]].reset_index()
    types = oob["type"].values
    model = make_model(kind, R)
    model.load_state_dict(torch.load(round_dir / f"epoch_{epoch:02d}.pt", map_location="cpu"))
    model.to(device).eval()
    loader = DataLoader(BagDataset(oob, whole), batch_size=16, shuffle=False, collate_fn=collate)
    E, times, events, risk_full = cache_embeddings(model, kind, loader, device)
    tab = fusion_coalitions(model, E, device) if kind in FUSION_KINDS else coalition_risks(model, E, device)
    full = (1 << R) - 1
    head_check = float(np.max(np.abs(tab[full] - risk_full)))
    if head_check > 1e-3:
        raise RuntimeError(f"cached-embedding head differs from the model by {head_check}")
    v = np.array([cindex_within(times, events, tab[m], types) for m in range(1 << R)])
    phi = shapley_from_table(v, R)
    phi_loc = shapley_from_table(tab, R)
    I_loc = interaction_from_table(tab, R)
    share = np.abs(phi_loc) / np.maximum(np.abs(phi_loc).sum(0, keepdims=True), 1e-12)
    risk_sd = float(np.std(risk_full)) or 1.0
    w = stated_weights(model, kind).detach().cpu()
    rnd = int(round_dir.name.split("_")[1])
    rec = {"round": rnd, "epoch": epoch, "best_epoch": epoch, "epoch_rule": "best mean within-type OOB C over rounds",
           "kind": kind, "n_oob": len(oob), "oob_events": int(events.sum()),
           "removal": "zeroed", "baseline_cindex": float(v[full]), "empty_coalition_cindex": float(v[0]),
           "head_check_max_abs_diff": head_check, "efficiency_gap": float(abs(phi.sum() - (v[full] - v[0]))),
           "fusion_weights": (w / w.sum()).numpy().tolist(), "v_perf": v.tolist(), "phi_perf": phi.tolist(),
           "interaction_perf": interaction_from_table(v, R).tolist(),
           "deletion_delta": [float(v[full & ~(1 << r)] - v[full]) for r in range(R)],
           "keep_only_gain": [float(v[1 << r] - v[0]) for r in range(R)],
           "local_share_mean": share.mean(1).tolist(), "local_share_sd_across_patients": share.std(1).tolist(),
           "local_signed_mean_in_risk_sd": (phi_loc.mean(1) / risk_sd).tolist(),
           "local_interaction_mean_in_risk_sd": (I_loc.mean(2) / risk_sd).tolist(),
           "payoff": "within-cancer-type out-of-bag concordance"}
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"round_{rnd:03d}_local.npz", patient_ids=np.asarray(oob["patient"], dtype=str),
                        times=times, events=events, types=np.asarray(types, dtype=str),
                        coalition_risks=tab.astype(np.float32), phi_local=phi_loc.astype(np.float32))
    (out_dir / f"round_{rnd:03d}.json").write_text(json.dumps(rec))
    return rec


def main(argv=None):
    from analysis.pancan.train import run_table
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    run = Path(a.run_dir)
    meta = json.loads((run / "meta.json").read_text())
    table = run_table(meta)
    variant, subset = meta["variant"], run.name
    comps = torch.load(table["bag"].iat[0], map_location="cpu", weights_only=False)["compartments"]
    whole = bool(meta.get("whole", False))
    comps = list(comps) + (["whole slide"] if whole else [])
    kind = run.parent.name
    if kind != "ours" and kind not in GRAPH_KINDS and kind not in FUSION_KINDS:
        raise SystemExit(f"check I needs the paper's model or a graph/context model, not {kind}")
    rounds = [rd for rd in sorted(run.glob("round_*")) if (rd / "oob.npz").exists()]
    epoch = best_mean_epoch([np.load(rd / "oob.npz")["cindex"] for rd in rounds]) + 1
    out = run / "shapley"
    print(f"{kind}: {len(rounds)} rounds, all read at epoch {epoch} (best mean within-type OOB C)", flush=True)
    for rd in rounds:
        done = out / f"{rd.name}.json"
        if done.exists() and json.loads(done.read_text()).get("epoch") == epoch:
            continue
        r = shapley_round(rd, table, len(comps), out, a.device, epoch=epoch, kind=kind, whole=whole)
        print(f"{rd.name}: within-type C {r['baseline_cindex']:.4f} at epoch {epoch}", flush=True)
    aggregate(str(out), comps, str(out / "region_shapley.json"), f"pancan-{variant}-{subset}")


if __name__ == "__main__":
    main()
