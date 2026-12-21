import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")


def _model(R=3, seed=0):
    from region_ablation import IPGGraphFormer
    torch.manual_seed(seed)
    m = IPGGraphFormer(num_regions=R).eval()
    with torch.no_grad():  # move every bias and scale off its default so the constants are tested
        m.region_weights.copy_(torch.randn(R))
        m.cross_region_norm.weight.copy_(1 + 0.3 * torch.randn(m.d_model))
        m.cross_region_norm.bias.copy_(0.2 * torch.randn(m.d_model))
        m.cross_region_attn.in_proj_bias.copy_(0.2 * torch.randn(3 * m.d_model))
        m.cross_region_attn.out_proj.bias.copy_(0.2 * torch.randn(m.d_model))
        m.head.bias.fill_(0.7)
    return m


def test_parts_rebuild_the_models_step8_and_risk_exactly():
    from analysis.pancan.blend_split import blend_parts, model_step8, risk_parts
    m = _model()
    E = torch.randn(6, 3, m.d_model)
    E[2, 1] = 0.0  # a slide without the second tissue type
    with torch.no_grad():
        Y, A, _ = blend_parts(m, E)
        y, risk = model_step8(m, E)
        M, const, _ = risk_parts(m, Y)
        _, A_ref = m.cross_region_attn(E, E, E, need_weights=True, average_attn_weights=False)
    assert torch.allclose(Y.sum(2) + m.cross_region_norm.bias, y, atol=1e-4)
    assert torch.allclose(M.sum((1, 2)) + const, risk, atol=1e-4)
    assert torch.allclose(A, A_ref, atol=1e-5)
    assert torch.allclose(Y[2, 1, 3], torch.zeros(m.d_model))  # an absent tissue has no own part


def test_a_slot_without_mixing_is_all_its_own():
    from analysis.pancan.blend_split import summarise_round
    R, n = 2, 5
    rng = np.random.default_rng(0)
    M = np.zeros((n, R, R + 2))
    M[:, 0, R] = rng.normal(size=n)          # slot 0: own summary only
    M[:, 1, 1] = rng.normal(size=n)          # slot 1: attends only to itself
    M[:, 1, 0] = 0.5 * rng.normal(size=n)    # ... and to tissue 0
    present = np.ones((n, R), dtype=bool)
    A = np.full((n, 4, R, R), 0.5)
    rec = summarise_round(M, A, present, R)
    assert rec["own_abs_share"][0] == pytest.approx(1.0)
    assert rec["own_var_share"][0] == pytest.approx(1.0)
    assert 0 < rec["own_abs_share"][1] < 1
    assert sum(rec["by_source_abs_share"]) == pytest.approx(1.0)
    assert rec["absent_slot_abs_share"] == 0.0


def _bags(tmp_path, n=16, R=2, dim=1536):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        feats = [torch.randn(int(rng.integers(0, 6)), dim, dtype=torch.float16) for _ in range(R)]
        coords = [torch.from_numpy(rng.integers(0, 5000, (len(f), 2))) for f in feats]
        p = tmp_path / f"s{i}.pt"
        torch.save({"compartments": ["tumour", "fat"][:R], "feats": feats, "coords": coords}, p)
        rows.append({"patient": f"P{i}", "type": "A" if i % 2 else "B", "pfi_time": float(rng.integers(10, 900)),
                     "pfi_event": int(i % 3 == 0), "bag": str(p)})
    return pd.DataFrame(rows)


def test_blend_round_on_a_trained_round_adds_up_to_the_models_risk(tmp_path):
    from analysis.pancan.blend_split import aggregate, blend_round
    from analysis.pancan.train import train_round
    t = _bags(tmp_path)
    rd = tmp_path / "run" / "round_000"
    train_round("ours", 2, t.iloc[:8], t.iloc[8:], rd, epochs=1, device="cpu", batch_size=4, workers=0)
    rec = blend_round(rd, t, 2, tmp_path / "run" / "blend", epoch=1)
    assert rec["risk_check_max_abs_diff"] < 1e-4
    assert all(0 <= s <= 1 for s in rec["own_abs_share"])
    assert (tmp_path / "run" / "blend" / "round_000.json").exists()
    agg = aggregate([rec, rec], ["tumour", "fat"])
    assert agg["per_tissue"]["tumour"]["own_abs_share"]["mean"] == pytest.approx(rec["own_abs_share"][0])
