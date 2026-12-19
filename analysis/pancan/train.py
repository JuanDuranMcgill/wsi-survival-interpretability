"""Train our per-tissue model or ABMIL on hospital-held-out rounds (Beast, env audit; GPU only after the run ends).

  python -I train.py --model ours|abmil --variant main|stroma --rounds 0:20 [--epochs 30] [--device cuda]
                     [--subset all|<name>] [--batch-size 32] [--workers 8]

Same model and settings as the paper (analysis/region_ablation.py, abmil_compartment_shapley.py), except:
batches come from one cancer type at a time and the Cox loss and every C-index are within type
(analysis/pancan/metrics.py); out-of-bag (OOB) patients are whole hospitals (analysis/pancan/splits.py); inputs are
the per-slide bags of analysis/pancan/bags.py.

Writes /data/processed/juan/pancan/runs/<variant>/<model>/<subset>/round_###/:
  epoch_##.pt (state dict) and oob.npz (patient, time, event, type, risk[epoch, patient], cindex[epoch],
  region_weights[epoch, R] for ours). A round with oob.npz is skipped, so the command is re-runnable.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

torch.multiprocessing.set_sharing_strategy("file_system")  # bags hold many small tensors; fd sharing hits ulimit 1024

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from abmil_compartment_shapley import GatedABMIL  # noqa: E402
from region_ablation import IPGGraphFormer, normalize_xy, set_seed  # noqa: E402

from analysis.pancan.fusion import FUSION_KINDS, drop_compartments, make_fusion  # noqa: E402
from analysis.pancan.metrics import cindex_within, cox_loss_stratified  # noqa: E402
from analysis.pancan.splits import site_rounds, type_batches  # noqa: E402

PANCAN = Path("/data/processed/juan/pancan")
N_ROUNDS = 20  # design decision 10: about 20 rounds for the full cohort
ABMIL_MAX_TILES = 4096  # as in the paper's ABMIL


class BagDataset(Dataset):
    """whole: add the slide's whole-slide bag (whole_bags.py, column whole_bag) as the last compartment."""

    def __init__(self, table, whole=False):
        self.t = table.reset_index(drop=True)
        self.whole = whole

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        r = self.t.iloc[i]
        o = torch.load(r["bag"], map_location="cpu", weights_only=False)
        feats = [f if len(f) else None for f in o["feats"]]
        pos = [torch.from_numpy(normalize_xy(np.asarray(c))) if len(c) else None for c in o["coords"]]
        if self.whole:
            if "knn" in o:
                raise ValueError("the whole-slide branch is not set up for graph and context bags")
            w = torch.load(r["whole_bag"], map_location="cpu", weights_only=False)
            feats.append(w["feats"] if len(w["feats"]) else None)
            pos.append(torch.from_numpy(normalize_xy(np.asarray(w["coords"]))) if len(w["coords"]) else None)
        extras = {"patient": r["patient"], "A": None, "ctx": None}
        if "knn" in o:  # graph and context bags (bags.py ... ctx)
            extras["A"] = [_row_normalised(e, len(f)) if len(f) else None for e, f in zip(o["knn"], o["feats"])]
            extras["ctx"] = [c if len(c) else None for c in o["ctx"]]
        return feats, pos, float(r["pfi_time"]), int(r["pfi_event"]), r["type"], extras


def _row_normalised(edges, n):
    e = torch.as_tensor(edges, dtype=torch.long)
    if e.shape[1] == 0:
        return None
    deg = torch.bincount(e[0], minlength=n).clamp_min(1).float()
    return torch.sparse_coo_tensor(e, 1.0 / deg[e[0]], (n, n)).coalesce()


def collate(batch):
    feats, pos, t, e, ty, ex = zip(*batch)
    extras = {"patient": [x["patient"] for x in ex], "A": [x["A"] for x in ex], "ctx": [x["ctx"] for x in ex]}
    return list(feats), list(pos), np.array(t), np.array(e), np.array(ty), extras


class TypeBatchSampler(Sampler):
    def __init__(self, types, batch_size, seed):
        self.types, self.bs, self.seed, self.epoch = np.asarray(types), batch_size, seed, 0

    def __iter__(self):
        self.epoch += 1
        rng = np.random.default_rng(self.seed * 1000 + self.epoch)
        return iter([b.tolist() for b in type_batches(self.types, self.bs, rng)])

    def __len__(self):
        return len(type_batches(self.types, self.bs, np.random.default_rng(0)))


GRAPH_KINDS = {"ours_graph": (True, False), "ours_ctx": (False, True), "ours_graph_ctx": (True, True)}


def make_model(kind, R):
    if kind in GRAPH_KINDS:
        from analysis.pancan.model import PancanFormer
        g, c = GRAPH_KINDS[kind]
        return PancanFormer(num_regions=R, use_graph=g, use_ctx=c)
    if kind in FUSION_KINDS:
        return make_fusion(kind, R)
    return IPGGraphFormer(num_regions=R) if kind == "ours" else GatedABMIL()


def risks_of(model, kind, feats, pos, device, train, extras=None):
    if kind in GRAPH_KINDS:
        if extras is None or extras["A"][0] is None and extras["ctx"][0] is None:
            raise ValueError(f"{kind} needs graph and context bags (bags.py <variant> ctx; train.py --bags _ctx)")
        return model.forward_batch(feats, pos, extras["A"], extras["ctx"])
    if kind == "ours" or kind in FUSION_KINDS:
        return model.forward_batch(feats, pos)
    return torch.stack([model.forward_bag(f, device, ABMIL_MAX_TILES if train else None) for f in feats])


def optimiser(model, kind, steps_per_epoch, epochs, rw_lr=1e-3, beta_lr=None):
    """The paper's settings: ours AdamW 3e-5 (region weights 1e-3), 3-epoch warmup then cosine; ABMIL AdamW 1e-4.
    rw_lr: learning rate of the region weights (1e-3 = the paper). Started equal, they move about 0.1 in 30 epochs at
    1e-3, so the fusion weights stay at 18-23% (2026-11-25, Juan: "test it").
    beta_lr: learning rate of the graph's hop weights (beta, started at 1); None = the paper (3e-5 with the rest,
    where they stay within 1.00 +- 0.01, so the graph is a fixed H + AH + A2H + A3H)."""
    if kind == "abmil":
        return torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4), None
    fast = model.fast_params() if hasattr(model, "fast_params") else [model.region_weights]  # fusion models: gates
    slow = list(model.beta) if beta_lr is not None else []
    special = {id(p) for p in fast + slow}
    groups = [{"params": [p for p in model.parameters() if id(p) not in special], "weight_decay": 1e-3},
              {"params": fast, "lr": rw_lr, "weight_decay": 0.0}]
    if beta_lr is not None:
        groups.append({"params": slow, "lr": beta_lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=3e-5)
    warm = min(3, max(epochs - 1, 1)) * steps_per_epoch
    total = max(epochs * steps_per_epoch - warm, 1)
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt, [torch.optim.lr_scheduler.LinearLR(opt, 0.33, 1.0, total_iters=warm),
              torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total, eta_min=5e-6)], milestones=[warm])
    return opt, sched


@torch.no_grad()
def predict(model, kind, loader, device):
    model.eval()
    out = []
    for feats, pos, _, _, _, ex in loader:
        out.append(risks_of(model, kind, feats, pos, device, train=False, extras=ex).float().cpu().numpy())
    return np.concatenate(out)


def stated_weights(model, kind):
    """The compartment shares the model states: the paper's normalised region weights, or a fusion model's own."""
    if kind in FUSION_KINDS:
        return model.stated_weights()
    w = torch.relu(model.region_weights) + 0.01
    return w / w.sum()


def train_round(kind, R, train_table, oob_table, out_dir, epochs, device, batch_size=32, workers=8, seed=0,
                rw_lr=1e-3, beta_lr=None, comp_drop=0.0, aux_weight=0.5, whole=False):
    """comp_drop: compartment dropout in training (fusion.drop_compartments). aux_weight: fusion models' deep
    supervision, the mean Cox loss of their experts alone. whole: the whole-slide bag is the last compartment (R
    counts it)."""
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = make_model(kind, R).to(device)
    sampler = TypeBatchSampler(train_table["type"].values, batch_size, seed)
    tl = DataLoader(BagDataset(train_table, whole), batch_sampler=sampler, collate_fn=collate, num_workers=workers)
    ol = DataLoader(BagDataset(oob_table, whole), batch_size=16, shuffle=False, collate_fn=collate,
                    num_workers=workers)
    opt, sched = optimiser(model, kind, len(sampler), epochs, rw_lr, beta_lr)
    risk, cidx, weights = [], [], []
    for ep in range(1, epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for feats, pos, t, e, ty, ex in tl:
            if e.sum() == 0:
                if sched is not None:
                    sched.step()
                continue
            if comp_drop > 0:
                feats = drop_compartments(feats, comp_drop, gen)
            r = risks_of(model, kind, feats, pos, device, train=True, extras=ex)
            tt = torch.tensor(t, dtype=torch.float32, device=device)
            ee = torch.tensor(e, dtype=torch.float32, device=device)
            loss = cox_loss_stratified(r, tt, ee, ty)
            if kind == "ours" or kind in GRAPH_KINDS:
                w = stated_weights(model, kind)
                loss = loss + 1e-3 * (-(w * torch.log(w + 1e-8)).sum())
            if kind in FUSION_KINDS:
                aux = model.last_aux
                loss = loss + model.penalty() + aux_weight * sum(
                    cox_loss_stratified(aux[:, j], tt, ee, ty) for j in range(aux.size(1))) / aux.size(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            tot, nb = tot + float(loss.detach()), nb + 1
        p = predict(model, kind, ol, device)
        c = cindex_within(oob_table["pfi_time"].values, oob_table["pfi_event"].values, p, oob_table["type"].values)
        risk.append(p)
        cidx.append(c)
        if kind == "ours" or kind in GRAPH_KINDS or kind in FUSION_KINDS:
            weights.append(stated_weights(model, kind).detach().cpu().numpy())
        torch.save(model.state_dict(), out_dir / f"epoch_{ep:02d}.pt")
        print(f"  epoch {ep}/{epochs} loss={tot / max(nb, 1):.4f} OOB within-type C={c:.4f}", flush=True)
    np.savez(out_dir / "oob.npz", patient=np.asarray(oob_table["patient"], dtype=str),
             time=oob_table["pfi_time"].values, event=oob_table["pfi_event"].values,
             type=np.asarray(oob_table["type"], dtype=str), risk=np.array(risk), cindex=np.array(cidx),
             region_weights=np.array(weights) if weights else np.zeros((0, R)))
    return cidx


def patient_table(variant, subset="all", bags="", whole=False):
    """Cohort patients whose bag exists, with their bag path (subset: 'all' or a patient list from curve.py).
    whole: also the whole-slide bag (whole_bags.py, column whole_bag); a patient needs both."""
    c = pd.read_csv(PANCAN / "cohort.csv")
    c["bag"] = [str(PANCAN / f"bags_{variant}{bags}" / t / f"{s}.pt") for t, s in zip(c["type"], c["slide"])]
    c = c[[Path(b).exists() for b in c["bag"]]]
    if whole:
        c["whole_bag"] = [str(PANCAN / f"bags_{variant}_whole" / t / f"{s}.pt") for t, s in zip(c["type"], c["slide"])]
        c = c[[Path(b).exists() for b in c["whole_bag"]]]
    if subset != "all":
        keep = set(pd.read_csv(PANCAN / "curve" / f"{subset}.csv")["patient"])
        c = c[c["patient"].isin(keep)]
    return c.reset_index(drop=True)


def run_table(meta):
    """The patient table of a run, from its meta.json: label set, subset, and an optional outcome file that
    replaces PFI (the planted-signal test, analysis/pancan/planted.py)."""
    t = patient_table(meta["variant"], meta["subset"], meta.get("bags", ""), meta.get("whole", False))
    if meta.get("outcome"):
        o = pd.read_csv(meta["outcome"]).set_index("patient")
        t = t[t["patient"].isin(o.index)].copy()
        t["pfi_time"] = o.loc[t["patient"], "pfi_time"].values
        t["pfi_event"] = o.loc[t["patient"], "pfi_event"].values
    return t.reset_index(drop=True)


META_DEFAULTS = {"outcome": "", "bags": "", "rw_lr": 1e-3, "beta_lr": None, "comp_drop": 0.0, "whole": False}


def check_meta(old, new):
    """A run folder keeps one set of settings: finished rounds are skipped, so a rerun with other settings would mix
    them (a key missing from an older meta.json means its default)."""
    diff = {k: (old.get(k, META_DEFAULTS.get(k)), v) for k, v in new.items() if old.get(k, META_DEFAULTS.get(k)) != v}
    if diff:
        raise SystemExit(f"run folder has other settings {diff}: use another --tag")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ours", "abmil", *GRAPH_KINDS, *FUSION_KINDS], required=True)
    ap.add_argument("--bags", default="", help="bag folder suffix, e.g. _ctx for graph and context bags")
    ap.add_argument("--variant", choices=["main", "stroma"], required=True)
    ap.add_argument("--rounds", default=f"0:{N_ROUNDS}")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--subset", default="all")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(PANCAN / "runs"))
    ap.add_argument("--outcome", default="", help="csv patient,pfi_time,pfi_event replacing PFI (planted test)")
    ap.add_argument("--tag", default="", help="run folder name instead of the subset name")
    ap.add_argument("--rw-lr", type=float, default=1e-3, help="learning rate of the region weights (1e-3 = paper)")
    ap.add_argument("--beta-lr", type=float, default=None, help="learning rate of the graph hop weights (none = paper)")
    ap.add_argument("--comp-drop", type=float, default=0.0, help="compartment dropout in training (0 = paper)")
    ap.add_argument("--whole", action="store_true", help="add the whole-slide bag as the last compartment (ours)")
    a = ap.parse_args(argv)
    if a.whole and a.model != "ours":
        raise SystemExit("--whole is set up for the paper's model (--model ours) only")
    meta = {"variant": a.variant, "subset": a.subset, "outcome": a.outcome, "bags": a.bags, "rw_lr": a.rw_lr,
            "beta_lr": a.beta_lr, "comp_drop": a.comp_drop, "whole": a.whole}
    run_dir = Path(a.out) / a.variant / a.model / (a.tag or a.subset)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "meta.json").exists():
        check_meta(json.loads((run_dir / "meta.json").read_text()), meta)
    (run_dir / "meta.json").write_text(json.dumps(meta))
    table = run_table(meta)
    R = len(torch.load(table["bag"].iat[0], map_location="cpu", weights_only=False)["compartments"]) + int(a.whole)
    cohort = pd.read_csv(PANCAN / "cohort.csv")
    rounds = site_rounds(cohort, N_ROUNDS)  # fixed on the whole cohort, whatever is finished
    lo, hi = (int(x) for x in a.rounds.split(":"))
    print(f"{a.model} {a.variant} {a.subset}: {len(table)} patients, {table['pfi_event'].sum()} events, R={R}")
    for r in range(lo, hi):
        out = run_dir / f"round_{r:03d}"
        if (out / "oob.npz").exists():
            print(f"round {r}: done, skipped")
            continue
        tr = set(rounds.loc[(rounds["round"] == r) & rounds["in_train"], "patient"])
        train_t, oob_t = table[table["patient"].isin(tr)], table[~table["patient"].isin(tr)]
        print(f"round {r}: train {len(train_t)} ({train_t['pfi_event'].sum()} events), "
              f"OOB {len(oob_t)} ({oob_t['pfi_event'].sum()} events)", flush=True)
        train_round(a.model, R, train_t, oob_t, out, a.epochs, a.device, a.batch_size, a.workers, seed=r,
                    rw_lr=a.rw_lr, beta_lr=a.beta_lr, comp_drop=a.comp_drop, whole=a.whole)


if __name__ == "__main__":
    main()
