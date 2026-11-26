"""New ways to fuse the tissue compartments (2026-11-25, Juan: keep each tissue's signal separate, add a separate
mixed signal, and let a single tissue win when it is better). Ideas and protocol:
docs/superpowers/specs/2026-11-25-tissue-fusion-ideas.md.

The per-compartment encoders are the paper's (IPGGraphFormer.forward_bag: projection, position, linear-attention
layers, attention pooling); only the fusion differs. Every model here has the same interface:

  embed(feats_list, pos_list) -> E (n, R, d), zero for a compartment the slide lacks
  fuse(E, keep=None)          -> (risk (n,), aux (n, m) raw expert risks); keep (R,) bool, a removed one is zeroed
  forward_batch(feats, pos)   -> risk; in training it also keeps self.last_aux for the deep-supervision loss
  stated_weights()            -> (R,) shares of the risk the model says come from each compartment (sum 1)
  penalty()                   -> scalar added to the loss
  fast_params()               -> parameters trained at the region-weights learning rate (--rw-lr)

TissueExperts  one risk head per compartment on that compartment's embedding only, plus one mix expert that sees all
               compartments through cross-compartment attention. Expert risks are standardised (batch norm without
               scale), so the gate g = softmax(region_weights) over the R + 1 experts is each expert's share of the
               risk; a learned scale s sets the overall strength. Every expert is also trained alone (aux Cox
               loss), so the gate can only favour an expert that predicts. mix_penalty * g_mix makes the model use
               the mix only when it beats the single tissues. Stated weight of compartment k: g_k + g_mix / R.
               experts_nomix: no mix expert at all, a purely additive model of the tissues (stated weight = gate).
TissueGAM      risk = s * (sum_k a_k z_k + sum_{k<l} b_kl z_kl): z_k standardised per-tissue effects f_k(E_k), z_kl
               standardised pair effects f_kl(E_k, E_l), a = softmax over compartments, b sparse (L1). Shapley
               values of this model are each main effect plus half of each pair effect, so it is faithful by
               design. Stated weight of k: a_k + sum_l |b_kl| / 2, normalised.
TissueExpertsCal  (2026-11-26) the experts made faithful by construction: every term is 0 when its compartment is
               absent or removed, centred over the slides that have it and scaled to mean |z| = 1, so the gate is
               each term's share of the risk and the Shapley value is known exactly. experts_cal: single tissues
               only; experts_calpair: plus one calibrated term per pair of tissues (the mix), split half-half.
"""
import sys
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from region_ablation import IPGGraphFormer  # noqa: E402


class _Standardise(nn.Module):
    """Batch norm without scale or shift; a batch of one uses the running statistics."""

    def __init__(self, m):
        super().__init__()
        self.bn = nn.BatchNorm1d(m, affine=False)

    def forward(self, x):
        if self.training and x.size(0) < 2:
            return F.batch_norm(x, self.bn.running_mean, self.bn.running_var, training=False, eps=self.bn.eps)
        return self.bn(x)


class _FusionBase(IPGGraphFormer):
    """The paper's per-compartment encoders; subclasses replace the fusion. The paper's fusion parameters
    (cross_region_attn, region_weights, head) are re-declared by subclasses as needed."""

    def embed(self, feats_list, pos_list):
        device = next(self.parameters()).device
        out = []
        for si in range(len(feats_list)):
            out.append(torch.stack([torch.zeros(self.d_model, device=device) if f is None else
                                    self.forward_bag(f, pos_list[si][ri], None, ri)
                                    for ri, f in enumerate(feats_list[si])]))
        return torch.stack(out)

    def forward_batch(self, feats_list, pos_list):
        risk, aux = self.fuse(self.embed(feats_list, pos_list))
        self.last_aux = aux if self.training else None
        return risk

    def _keep(self, E, keep):
        return E if keep is None else E * keep.to(E.device, E.dtype).view(1, -1, 1)

    def _scale(self):
        return F.softplus(self.log_scale)


class TissueExperts(_FusionBase):
    def __init__(self, num_regions, mix_penalty=0.0, use_mix=True, **kw):
        super().__init__(num_regions, **kw)
        R, d = num_regions, self.d_model
        self.mix_penalty, self.use_mix = mix_penalty, use_mix
        m = R + 1 if use_mix else R
        self.experts = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.2), nn.Linear(d, 1))
                                      for _ in range(R)])
        self.mix_head = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, 1))
        self.region_weights = nn.Parameter(torch.zeros(m))  # gate logits: R tissues, then the mix if used
        self.log_scale = nn.Parameter(torch.tensor(0.5413))  # softplus = 1
        self.std = _Standardise(m)
        del self.head
        if not use_mix:
            del self.mix_head, self.cross_region_attn, self.cross_region_norm

    def fuse(self, E, keep=None):
        E = self._keep(E, keep)
        raw = torch.cat([self.experts[k](E[:, k]) for k in range(self.num_regions)], dim=1)
        if self.use_mix:
            attn, _ = self.cross_region_attn(E, E, E, need_weights=False)
            raw = torch.cat([raw, self.mix_head(self.cross_region_norm(E + attn).mean(dim=1))], dim=1)
        g = torch.softmax(self.region_weights, dim=0)
        return self._scale() * (self.std(raw) @ g), raw

    def stated_weights(self):
        g = torch.softmax(self.region_weights, dim=0)
        return g[:-1] + g[-1] / self.num_regions if self.use_mix else g

    def penalty(self):
        return self.mix_penalty * torch.softmax(self.region_weights, dim=0)[-1] if self.use_mix else             self.region_weights.sum() * 0.0

    def fast_params(self):
        return [self.region_weights, self.log_scale]


class TissueGAM(_FusionBase):
    def __init__(self, num_regions, pair_l1=0.02, pair_hidden=64, **kw):
        super().__init__(num_regions, **kw)
        R, d = num_regions, self.d_model
        self.pairs = list(combinations(range(R), 2))
        self.pair_l1 = pair_l1
        self.main = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.2), nn.Linear(d, 1))
                                   for _ in range(R)])
        self.pair_norm = nn.LayerNorm(d)
        self.pair_mlp = nn.ModuleList([nn.Sequential(nn.Linear(3 * d, pair_hidden), nn.ReLU(), nn.Dropout(0.2),
                                                     nn.Linear(pair_hidden, 1)) for _ in self.pairs])
        self.region_weights = nn.Parameter(torch.zeros(R))  # main-effect logits
        self.pair_weights = nn.Parameter(torch.full((len(self.pairs),), 0.05))
        self.log_scale = nn.Parameter(torch.tensor(0.5413))
        self.std_main, self.std_pair = _Standardise(R), _Standardise(len(self.pairs))
        del self.head, self.cross_region_attn, self.cross_region_norm

    def fuse(self, E, keep=None):
        E = self._keep(E, keep)
        main = torch.cat([self.main[k](E[:, k]) for k in range(self.num_regions)], dim=1)
        N = self.pair_norm(E)
        pair = torch.cat([self.pair_mlp[j](torch.cat([N[:, k], N[:, l], N[:, k] * N[:, l]], dim=1))
                          for j, (k, l) in enumerate(self.pairs)], dim=1)
        a = torch.softmax(self.region_weights, dim=0)
        risk = self._scale() * (self.std_main(main) @ a + self.std_pair(pair) @ self.pair_weights)
        return risk, main

    def stated_weights(self):
        w = torch.softmax(self.region_weights, dim=0)
        half = self.pair_weights.abs() / 2
        extra = torch.zeros_like(w)
        for j, (k, l) in enumerate(self.pairs):
            extra = extra + F.one_hot(torch.tensor(k), self.num_regions).to(w) * half[j] \
                          + F.one_hot(torch.tensor(l), self.num_regions).to(w) * half[j]
        w = w + extra
        return w / w.sum()

    def penalty(self):
        return self.pair_l1 * self.pair_weights.abs().sum()

    def fast_params(self):
        return [self.region_weights, self.pair_weights, self.log_scale]


class _Calibrate(nn.Module):
    """Centre each column over the slides where its term is present (mean 0 there) and scale it by its mean absolute
    value over all slides (mean |z| = 1); a term that is absent is exactly 0. Training uses the batch (gradients
    flow through the centre and scale, so a term cannot grow its share by growing its values); eval and a batch of
    one use running estimates."""

    def __init__(self, m, momentum=0.1):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("centre", torch.zeros(m))
        self.register_buffer("scale", torch.ones(m))

    def forward(self, x, present):
        p = present.to(x.dtype)
        if self.training and x.size(0) > 1:
            n_present = p.sum(0)
            centre = (x * p).sum(0) / n_present.clamp_min(1)
            c = p * (x - centre)
            scale = c.abs().mean(0).clamp_min(1e-6)
            with torch.no_grad():
                seen = n_present > 0
                self.centre[seen] = (1 - self.momentum) * self.centre[seen] + self.momentum * centre.detach()[seen]
                self.scale[seen] = (1 - self.momentum) * self.scale[seen] + self.momentum * scale.detach()[seen]
            return c / scale
        return p * (x - self.centre) / self.scale


class TissueExpertsCal(_FusionBase):
    """Calibrated tissue experts: risk = s * (sum_k g_k z_k [+ sum_pairs g_kl z_kl]), one softmax gate g over all
    terms. Each term is calibrated (_Calibrate): 0 when its compartment (or either member of its pair) is absent or
    removed, mean 0 over the slides that have it, mean |z| = 1. So the gate is each term's share of the risk, and the
    exact Shapley value of compartment k is s * (g_k z_k + sum_l g_kl z_kl / 2): its own term plus half of each of
    its pair terms. Stated weight of k: g_k + sum_l g_kl / 2. The pair terms are the "mix" signals (two tissues
    together); they start small (logit -2) and pay pair_l1 * their total gate, so a pair is used only when it
    beats the single tissues."""

    def __init__(self, num_regions, use_pairs=False, pair_l1=0.05, pair_hidden=64, **kw):
        super().__init__(num_regions, **kw)
        R, d = num_regions, self.d_model
        self.pairs = list(combinations(range(R), 2)) if use_pairs else []
        self.pair_l1 = pair_l1
        self.experts = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.2), nn.Linear(d, 1))
                                      for _ in range(R)])
        self.cal_main = _Calibrate(R)
        logits = torch.zeros(R + len(self.pairs))
        if self.pairs:
            logits[R:] = -2.0
            self.pair_norm = nn.LayerNorm(d)
            self.pair_mlp = nn.ModuleList([nn.Sequential(nn.Linear(3 * d, pair_hidden), nn.ReLU(), nn.Dropout(0.2),
                                                         nn.Linear(pair_hidden, 1)) for _ in self.pairs])
            self.cal_pair = _Calibrate(len(self.pairs))
        self.region_weights = nn.Parameter(logits)  # gate logits: R single tissues, then the pairs
        self.log_scale = nn.Parameter(torch.tensor(0.5413))  # softplus = 1
        del self.head, self.cross_region_attn, self.cross_region_norm

    def terms(self, E, keep=None):
        """(z_main (n, R), z_pair (n, P) or None), calibrated; removed compartments are zeroed first."""
        E = self._keep(E, keep)
        present = E.abs().sum(-1) > 0
        main = torch.cat([self.experts[k](E[:, k]) for k in range(self.num_regions)], dim=1)
        z_main = self.cal_main(main, present)
        if not self.pairs:
            return z_main, None
        N = self.pair_norm(E)
        pair = torch.cat([self.pair_mlp[j](torch.cat([N[:, k], N[:, l], N[:, k] * N[:, l]], dim=1))
                          for j, (k, l) in enumerate(self.pairs)], dim=1)
        both = torch.stack([present[:, k] & present[:, l] for k, l in self.pairs], dim=1)
        return z_main, self.cal_pair(pair, both)

    def fuse(self, E, keep=None):
        z_main, z_pair = self.terms(E, keep)
        z = z_main if z_pair is None else torch.cat([z_main, z_pair], dim=1)
        return self._scale() * (z @ torch.softmax(self.region_weights, dim=0)), z_main

    def stated_weights(self):
        g = torch.softmax(self.region_weights, dim=0)
        R = self.num_regions
        w = g[:R]
        for j, (k, l) in enumerate(self.pairs):
            w = w + (F.one_hot(torch.tensor(k), R) + F.one_hot(torch.tensor(l), R)).to(w) * g[R + j] / 2
        return w

    def penalty(self):
        return self.pair_l1 * torch.softmax(self.region_weights, dim=0)[self.num_regions:].sum()

    def fast_params(self):
        return [self.region_weights, self.log_scale]


class TissueExpertsCalPair(TissueExpertsCal):
    def __init__(self, num_regions, **kw):
        super().__init__(num_regions, use_pairs=True, **kw)


FUSION_KINDS = {"experts": (TissueExperts, {}), "experts_pen": (TissueExperts, {"mix_penalty": 0.1}),
                "experts_nomix": (TissueExperts, {"use_mix": False}), "gam": (TissueGAM, {}),
                "experts_cal": (TissueExpertsCal, {}), "experts_calpair": (TissueExpertsCalPair, {})}


def make_fusion(kind, R):
    cls, kw = FUSION_KINDS[kind]
    return cls(num_regions=R, **kw)


def drop_compartments(feats_list, p, gen):
    """Compartment dropout: each present compartment of each slide is removed (None) with probability p, keeping at
    least one present per slide. Returns a new list; the tensors are shared."""
    out = []
    for fs in feats_list:
        present = [i for i, f in enumerate(fs) if f is not None]
        drop = {i for i in present if torch.rand(1, generator=gen).item() < p}
        if present and len(drop) == len(present):
            drop.discard(present[int(torch.randint(len(present), (1,), generator=gen))])
        out.append([None if i in drop else f for i, f in enumerate(fs)])
    return out
