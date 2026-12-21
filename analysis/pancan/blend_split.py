"""Step-8 blend split (2026-12-19, Juan: "we dont know how much of the actual tissue is there for each tissue").

  python -I blend_split.py <run_dir> [--device cpu]    run_dir = .../runs_audit/<variant>/ours/<subset>

In the paper's model (IPGGraphFormer, kind "ours") each tissue type is first summarised from its own tiles only
(E_r, step 7). Step 8 then mixes them: y_r = LN(E_r + MHA(E)_r). The fusion weight w_r multiplies y_r, not E_r, so
part of what "tumour" carries into the risk score comes from the other tissue types. This script measures how much.

The split is exact for each patient:
  - MHA(E)_r = sum_j sum_heads A_h[r, j] (E_j Wv_h) Wo_h + const: one part per source tissue j, given that patient's
    attention weights A (Kobayashi et al., EMNLP 2020, "Attention is not only a weight"). const = value and output
    biases, which come from no tissue.
  - LayerNorm is linear once its scale sigma_r (one number per patient and tissue) is held at its actual value.
  - The head is linear, so risk = b_head + sum_r w_r theta . y_r splits into M[r, s] = w_r theta . (part s of y_r).
Sources s: the tissue's own summary E_r (residual), each tissue j through the attention (j = r is the tissue
attending to itself), and "none" (the biases). Every round checks that the parts add back to the model's own risk.

Same rounds and epoch as check I (best mean within-type OOB C-index across rounds), the OOB patients of each round.
Writes <run_dir>/blend/round_###.json and <run_dir>/blend/blend_split.json. Descriptive; no pass rule.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))


@torch.no_grad()
def blend_parts(model, E):
    """Exact split of the step-8 output, per patient.

    E: (n, R, d) per-tissue summaries before step 8 (zero rows = tissue absent, as the model sees them).
    Returns
      Y     (n, R, S, d): part of y_r from each source s; S = R + 2, s < R = tissue s through the attention,
            s = R = own summary E_r (residual), s = R + 1 = biases (value and output bias of the attention).
            y_r = Y[:, r].sum(1) + ln_bias.
      A     (n, H, R, R): attention weights, A[:, h, r, j] = how much slot r takes from tissue j in head h.
      sigma (n, R): the LayerNorm scale of each slot.
    """
    mha, ln = model.cross_region_attn, model.cross_region_norm
    n, R, d = E.shape
    H = mha.num_heads
    dh = d // H
    Wq, Wk, Wv = mha.in_proj_weight.split(d, dim=0)
    bq, bk, bv = mha.in_proj_bias.split(d, dim=0)
    Wo, bo = mha.out_proj.weight, mha.out_proj.bias
    q = (E @ Wq.T + bq).view(n, R, H, dh).transpose(1, 2)            # (n, H, R, dh)
    k = (E @ Wk.T + bk).view(n, R, H, dh).transpose(1, 2)
    A = torch.softmax(q @ k.transpose(-1, -2) / dh ** 0.5, dim=-1)   # (n, H, R, R)
    vE = (E @ Wv.T).view(n, R, H, dh)                                # value without its bias: (n, j, H, dh)
    # part of slot r's head-h output from tissue j: A[n, h, r, j] * vE[n, j, h]
    T = torch.einsum("nhrj,njhc->nrjhc", A, vE).reshape(n, R, R, d)  # (n, r, j, d), heads concatenated
    from_tissue = T @ Wo.T                                           # (n, r, j, d)
    const = (bv @ Wo.T + bo).expand(n, R, d)                         # attention rows sum to 1 in every head
    P = torch.cat([from_tissue, E.unsqueeze(2), const.unsqueeze(2)], dim=2)   # (n, R, S, d)
    x = P.sum(2)                                                     # = E + MHA(E)
    sigma = torch.sqrt(x.var(-1, unbiased=False) + ln.eps)           # (n, R)
    Y = ln.weight * (P - P.mean(-1, keepdim=True)) / sigma[..., None, None]
    return Y, A, sigma


@torch.no_grad()
def risk_parts(model, Y):
    """M[n, r, s] = w_r theta . Y[n, r, s]; constant = b_head + sum_r w_r theta . ln_bias.
    risk = M.sum((1, 2)) + constant."""
    w = torch.relu(model.region_weights) + 0.01
    w = w / w.sum()
    theta = model.head.weight[0]
    M = w.view(1, -1, 1) * (Y @ theta)
    constant = float(model.head.bias[0] + (w * (model.cross_region_norm.bias @ theta)).sum())
    return M, constant, w


def model_step8(model, E):
    """The model's own step 8 and fusion on cached summaries (as region_ablation.IPGGraphFormer.forward_batch)."""
    attn, _ = model.cross_region_attn(E, E, E, need_weights=False)
    y = model.cross_region_norm(E + attn)
    w = torch.relu(model.region_weights) + 0.01
    return y, model.head(((w / w.sum()).view(1, -1, 1) * y).sum(1)).squeeze(-1)


def summarise_round(M, A, present, R, Ynorm=None):
    """Per-round numbers. M: (n, R, S) risk parts; A: (n, H, R, R); present: (n, R) bool, tissue in the slide;
    Ynorm: (n, R, S) length of each part of y_r.

    own_norm_share[r]: the same as own_abs_share, with the length of each part of the 384-number summary y_r in place
      of its contribution to the risk (parts' lengths do not add up exactly; a size comparison).
    own_abs_share[r]: for patients who have tissue r, the share of slot r's risk contribution that comes from
      tissue r's own tiles (residual + attending to itself), as |part| / sum |parts| per patient, then averaged.
    from_abs_share[r][s]: the same, split by source s (R tissues + "own residual" + "none"); s = r is tissue r
      attending to itself.
    own_var_share[r]: across patients who have tissue r, Cov(own part, slot total) / Var(slot total): the share of
      the patient-to-patient differences in slot r's contribution that comes from tissue r's own tiles.
    by_source_abs_share[s]: share of the whole risk (all slots together) that comes from each source.
    absent_slot_abs_share: share of the whole risk carried by the slots of tissue types the slide does not have
      (their contribution is made only of other tissues and the biases).
    """
    n, _, S = M.shape
    absM = np.abs(M)
    own = np.zeros((n, R))
    for r in range(R):
        own[:, r] = M[:, r, r] + M[:, r, R]
    rec = {"n": int(n), "present_frac": present.mean(0).tolist(), "own_abs_share": [], "from_abs_share": [],
           "own_var_share": [], "own_norm_share": [], "attention_mean": A.mean(1)[present.all(1)].mean(0).tolist()
           if present.all(1).any() else None}
    for r in range(R):
        m = present[:, r]
        tot_abs = absM[m, r].sum(1)
        ok = tot_abs > 0
        own_abs = (np.abs(M[m, r, r]) + np.abs(M[m, r, R]))[ok] / tot_abs[ok]
        rec["own_abs_share"].append(float(own_abs.mean()))
        rec["from_abs_share"].append((absM[m, r][ok] / tot_abs[ok, None]).mean(0).tolist())
        tot = M[m, r].sum(1)
        v = tot.var()
        rec["own_var_share"].append(float(np.cov(own[m, r], tot, bias=True)[0, 1] / v) if v > 0 else float("nan"))
        if Ynorm is not None:
            nr = Ynorm[m, r]
            rec["own_norm_share"].append(float(((nr[:, r] + nr[:, R]) / nr.sum(1)).mean()))
    all_abs = absM.sum((1, 2))
    # tissue j: through the attention in every slot, plus its own summary in its own slot
    by_src = np.concatenate([absM[:, :, :R].sum(1) + absM[:, np.arange(R), R],
                             absM[:, :, R + 1].sum(1, keepdims=True)], axis=1)
    rec["by_source_abs_share"] = (by_src / all_abs[:, None]).mean(0).tolist()
    rec["absent_slot_abs_share"] = float(((absM.sum(2) * ~present).sum(1) / all_abs).mean())
    return rec


def blend_round(round_dir, table, R, out_dir, device="cpu", *, epoch):
    from region_shapley import cache_region_embeddings
    from analysis.pancan.train import BagDataset, collate, make_model
    o = np.load(round_dir / "oob.npz")
    oob = table.set_index("patient").loc[o["patient"]].reset_index()
    model = make_model("ours", R)
    model.load_state_dict(torch.load(round_dir / f"epoch_{epoch:02d}.pt", map_location="cpu"))
    model.to(device).eval()
    loader = DataLoader(BagDataset(oob, False), batch_size=16, shuffle=False, collate_fn=collate)
    E, _, _, risk_full = cache_region_embeddings(model, loader, device)
    E = E.to(device)
    Y, A, _ = blend_parts(model, E)
    M, constant, w = risk_parts(model, Y)
    Ynorm = Y.norm(dim=-1).double().cpu().numpy()
    M, A = M.double().cpu().numpy(), A.cpu().numpy()
    gap = float(np.max(np.abs(M.sum((1, 2)) + constant - risk_full)))
    if gap > 1e-3:
        raise RuntimeError(f"blend parts do not add up to the model's risk: max gap {gap}")
    present = (E.abs().sum(-1) > 0).cpu().numpy()
    rnd = int(round_dir.name.split("_")[1])
    rec = {"round": rnd, "epoch": epoch, "risk_check_max_abs_diff": gap, "fusion_weights": w.cpu().tolist(),
           **summarise_round(M, A, present, R, Ynorm)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"round_{rnd:03d}.json").write_text(json.dumps(rec))
    return rec


def aggregate(recs, comps):
    from region_shapley import summarise
    R = len(comps)
    sources = list(comps) + ["own summary (residual)", "none (biases)"]
    out = {"compartments": comps, "n_rounds": len(recs), "epoch": recs[0]["epoch"],
           "risk_check_max_abs_diff": max(r["risk_check_max_abs_diff"] for r in recs),
           "per_tissue": {}, "by_source_abs_share": {}, "absent_slot_abs_share":
           summarise([r["absent_slot_abs_share"] for r in recs])}
    for i, c in enumerate(comps):
        out["per_tissue"][c] = {
            "fusion_weight": summarise([r["fusion_weights"][i] for r in recs]),
            "present_frac": summarise([r["present_frac"][i] for r in recs]),
            "own_abs_share": summarise([r["own_abs_share"][i] for r in recs]),
            "own_var_share": summarise([r["own_var_share"][i] for r in recs]),
            "own_norm_share": summarise([r["own_norm_share"][i] for r in recs]),
            "from_abs_share": {s: summarise([r["from_abs_share"][i][k] for r in recs])
                               for k, s in enumerate(sources)}}
    for k, s in enumerate(list(comps) + ["none (biases)"]):
        out["by_source_abs_share"][s] = summarise([r["by_source_abs_share"][k] for r in recs])
    att = [r["attention_mean"] for r in recs if r["attention_mean"] is not None]
    out["attention_mean_all_present"] = np.mean(att, 0).tolist() if att else None
    out["reading"] = ("own_abs_share: for patients who have the tissue, the share of its slot's contribution to the "
                      "risk score that comes from its own tiles (own summary + attending to itself), |part| / sum "
                      "|parts|. from_abs_share splits it by source. own_var_share: share of the patient-to-patient "
                      "differences in the slot's contribution that come from its own tiles. by_source_abs_share: "
                      "share of the whole risk score from each source tissue, all slots together. "
                      "absent_slot_abs_share: share of the risk carried by slots of tissue types the slide lacks.")
    return out


def main(argv=None):
    from analysis.pancan.metrics import best_mean_epoch
    from analysis.pancan.train import run_table
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--rounds", default="", help="e.g. 0:1 for a timing test")
    a = ap.parse_args(argv)
    run = Path(a.run_dir)
    if run.parent.name != "ours":
        raise SystemExit("the blend split is for the paper's model (runs_audit/<variant>/ours/<subset>)")
    meta = json.loads((run / "meta.json").read_text())
    if meta.get("whole"):
        raise SystemExit("not for the whole-slide side test")
    table = run_table(meta)
    comps = list(torch.load(table["bag"].iat[0], map_location="cpu", weights_only=False)["compartments"])
    rounds = [rd for rd in sorted(run.glob("round_*")) if (rd / "oob.npz").exists()]
    epoch = best_mean_epoch([np.load(rd / "oob.npz")["cindex"] for rd in rounds]) + 1
    if a.rounds:
        lo, hi = (int(x) for x in a.rounds.split(":"))
        rounds = rounds[lo:hi]
    out = run / "blend"
    print(f"{len(rounds)} rounds at epoch {epoch}", flush=True)
    recs = []
    for rd in rounds:
        done = out / f"{rd.name}.json"
        if done.exists() and json.loads(done.read_text()).get("epoch") == epoch:
            recs.append(json.loads(done.read_text()))
            continue
        r = blend_round(rd, table, len(comps), out, a.device, epoch=epoch)
        print(f"{rd.name}: own share {np.round(r['own_abs_share'], 3).tolist()}, check {r['risk_check_max_abs_diff']:.1e}",
              flush=True)
        recs.append(r)
    if not a.rounds:
        (out / "blend_split.json").write_text(json.dumps(aggregate(recs, comps), indent=1))


if __name__ == "__main__":
    main()
