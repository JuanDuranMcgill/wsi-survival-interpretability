import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_pancan_train import _bags  # noqa: E402  (tests/ is on sys.path under pytest)

FUSION = ["experts", "experts_pen", "experts_nomix", "gam"]


@pytest.mark.parametrize("kind", FUSION)
def test_fusion_models_train_and_check_i_reproduces_their_risk(tmp_path, kind):
    from analysis.pancan.check_i import shapley_round
    from analysis.pancan.train import train_round
    t = _bags(tmp_path, n=16)
    rd = tmp_path / "run" / "round_000"
    train_round(kind, 2, t.iloc[:8], t.iloc[8:], rd, epochs=2, device="cpu", batch_size=4, workers=0, rw_lr=1e-2)
    o = np.load(rd / "oob.npz")
    assert np.isfinite(o["risk"]).all() and o["region_weights"].shape == (2, 2)
    assert np.allclose(o["region_weights"].sum(1), 1.0)
    rec = shapley_round(rd, t, 2, tmp_path / "run" / "shapley", epoch=2, kind=kind)
    assert rec["head_check_max_abs_diff"] < 1e-4 and rec["efficiency_gap"] < 1e-9
    full = np.load(tmp_path / "run" / "shapley" / "round_000_local.npz")["coalition_risks"][3]
    assert np.allclose(full, o["risk"][1], atol=1e-4)
    assert np.allclose(rec["fusion_weights"], o["region_weights"][1], atol=1e-6)


def test_experts_state_the_gate_with_the_mix_shared_equally():
    from analysis.pancan.fusion import TissueExperts
    m = TissueExperts(num_regions=3)
    with torch.no_grad():
        m.region_weights.copy_(torch.tensor([0.0, 0.0, 0.0, 20.0]))  # all on the mix expert
    assert torch.allclose(m.stated_weights(), torch.full((3,), 1 / 3), atol=1e-6)
    with torch.no_grad():
        m.region_weights.copy_(torch.tensor([20.0, 0.0, 0.0, 0.0]))  # all on tumour
    assert m.stated_weights()[0] > 0.999
    assert float(m.penalty()) == 0.0
    assert float(TissueExperts(num_regions=3, mix_penalty=0.1).penalty()) == pytest.approx(0.1 / 4)


def test_gam_states_main_effect_plus_half_of_each_pair():
    from analysis.pancan.fusion import TissueGAM
    m = TissueGAM(num_regions=3)
    assert m.pairs == [(0, 1), (0, 2), (1, 2)]
    with torch.no_grad():
        m.region_weights.copy_(torch.tensor([30.0, -30.0, -30.0]))
        m.pair_weights.copy_(torch.tensor([0.0, 0.0, -1.0]))  # strength counts, sign does not
    assert torch.allclose(m.stated_weights(), torch.tensor([0.5, 0.25, 0.25]), atol=1e-6)
    assert float(m.penalty()) == pytest.approx(0.02)


def test_removed_compartment_changes_only_its_own_expert():
    # the experts of the other compartments see only their own embedding
    from analysis.pancan.fusion import TissueExperts
    m = TissueExperts(num_regions=3).eval()
    E = torch.randn(5, 3, m.d_model)
    _, raw = m.fuse(E)
    _, raw2 = m.fuse(E, torch.tensor([True, False, True]))
    assert torch.allclose(raw[:, [0, 2]], raw2[:, [0, 2]]) and not torch.allclose(raw[:, 1], raw2[:, 1])


def test_drop_compartments_keeps_at_least_one_per_slide():
    from analysis.pancan.fusion import drop_compartments
    g = torch.Generator().manual_seed(0)
    x = torch.zeros(1)
    feats = [[x, x, None], [x, None, None], [x, x, x]] * 50
    assert drop_compartments(feats, 0.0, g) == feats
    out = drop_compartments(feats, 1.0, g)
    assert all(sum(f is not None for f in fs) == 1 for fs in out)
    assert all(fs[2] is None for fs, orig in zip(out, feats) if orig[2] is None)
    half = drop_compartments(feats, 0.5, g)
    kept = sum(f is not None for fs in half for f in fs) / sum(f is not None for fs in feats for f in fs)
    assert 0.4 < kept < 0.7


def test_training_with_compartment_dropout_runs(tmp_path):
    from analysis.pancan.train import train_round
    t = _bags(tmp_path)
    train_round("ours", 2, t.iloc[:8], t.iloc[8:], tmp_path / "out", epochs=1, device="cpu", batch_size=4,
                workers=0, comp_drop=0.5)
    assert np.isfinite(np.load(tmp_path / "out" / "oob.npz")["risk"]).all()


@pytest.mark.parametrize("kind", ["ours", "ours_graph", "ours_ctx", *FUSION])
@pytest.mark.parametrize("beta_lr", [None, 1e-2])
def test_optimiser_puts_every_parameter_in_exactly_one_group(kind, beta_lr):
    from analysis.pancan.train import make_model, optimiser
    model = make_model(kind, 5)
    opt, _ = optimiser(model, kind, steps_per_epoch=10, epochs=5, rw_lr=1e-2, beta_lr=beta_lr)
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in model.parameters()}
    fast = model.fast_params() if hasattr(model, "fast_params") else [model.region_weights]
    assert {id(p) for p in opt.param_groups[1]["params"]} == {id(p) for p in fast}
    assert opt.param_groups[1]["initial_lr"] == pytest.approx(1e-2)


def test_experts_without_mix_state_their_gate():
    from analysis.pancan.fusion import TissueExperts
    m = TissueExperts(num_regions=3, use_mix=False).eval()
    with torch.no_grad():
        m.region_weights.copy_(torch.tensor([1.0, 0.0, -1.0]))
    assert torch.allclose(m.stated_weights(), torch.softmax(torch.tensor([1.0, 0.0, -1.0]), 0))
    risk, raw = m.fuse(torch.randn(4, 3, m.d_model))
    assert raw.shape == (4, 3) and risk.shape == (4,) and float(m.penalty()) == 0.0
