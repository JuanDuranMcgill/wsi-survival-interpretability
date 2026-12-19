import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")


def _bags(tmp_path, n=12, R=2, dim=1536):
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


@pytest.mark.parametrize("kind", ["ours", "abmil"])
def test_train_round_runs_on_cpu_and_writes_oob_results(tmp_path, kind):
    from analysis.pancan.train import train_round
    t = _bags(tmp_path)
    tr, oob = t.iloc[:8], t.iloc[8:]
    c = train_round(kind, 2, tr, oob, tmp_path / "out", epochs=2, device="cpu", batch_size=4, workers=0)
    o = np.load(tmp_path / "out" / "oob.npz")
    assert o["risk"].shape == (2, 4) and np.isfinite(o["risk"]).all()
    assert len(c) == 2 and (tmp_path / "out" / "epoch_02.pt").exists()
    assert o["region_weights"].shape == ((2, 2) if kind == "ours" else (0, 2))


def test_shapley_round_reproduces_the_model_and_is_efficient(tmp_path):
    import json
    from analysis.pancan.check_i import shapley_round
    from analysis.pancan.train import train_round
    t = _bags(tmp_path, n=16)
    rd = tmp_path / "run" / "round_000"
    train_round("ours", 2, t.iloc[:8], t.iloc[8:], rd, epochs=1, device="cpu", batch_size=4, workers=0)
    rec = shapley_round(rd, t, 2, tmp_path / "run" / "shapley", epoch=1)
    assert rec["head_check_max_abs_diff"] < 1e-3
    assert rec["efficiency_gap"] < 1e-9
    assert json.loads((tmp_path / "run" / "shapley" / "round_000.json").read_text())["round"] == 0


def test_check_i_bootstrap_reproduces_the_saved_within_type_payoffs(tmp_path):
    from analysis.pancan.check_i import shapley_round
    from analysis.pancan.check_i_bootstrap import bootstrap
    from analysis.pancan.train import train_round
    t = _bags(tmp_path, n=24)
    for r in range(2):
        rd = tmp_path / "run" / f"round_{r:03d}"
        oob = t.iloc[r * 12:(r + 1) * 12]
        train_round("ours", 2, t.drop(oob.index), oob, rd, epochs=1, device="cpu", batch_size=4, workers=0, seed=r)
        shapley_round(rd, t, 2, tmp_path / "run" / "shapley", epoch=1)
    info, boot = bootstrap(tmp_path / "run" / "shapley", B=20, seed=0, chunk=10)
    assert info["check_max_abs_diff_coalition_cindex"] < 1e-6
    assert set(boot) == {"fusion_weight_vs_shapley", "local_share_vs_shapley", "fusion_weight_vs_local_share"}


def _ctx_bags(tmp_path, n=12):
    from analysis.pancan.bags import knn_edges
    t = _bags(tmp_path, n=n)
    for b in t["bag"]:  # add context and kNN edges, as bags.py ... ctx writes them
        o = torch.load(b, weights_only=False)
        o["ctx"] = [torch.rand(len(f), 9).half() for f in o["feats"]]
        o["knn"] = [torch.from_numpy(knn_edges(c.numpy(), k=3)) for c in o["coords"]]
        torch.save(o, b)
    return t


@pytest.mark.parametrize("kind", ["ours_graph", "ours_ctx"])
def test_graph_and_context_models_train_from_context_bags(tmp_path, kind):
    from analysis.pancan.train import train_round
    t = _ctx_bags(tmp_path)
    train_round(kind, 2, t.iloc[:8], t.iloc[8:], tmp_path / "out", epochs=1, device="cpu", batch_size=4, workers=0)
    o = np.load(tmp_path / "out" / "oob.npz")
    assert np.isfinite(o["risk"]).all() and o["region_weights"].shape == (1, 2)


@pytest.mark.parametrize("rw_lr", [1e-3, 3e-2])
def test_optimiser_gives_region_weights_their_own_learning_rate(rw_lr):
    from analysis.pancan.train import make_model, optimiser
    model = make_model("ours", 5)
    opt, _ = optimiser(model, "ours", steps_per_epoch=10, epochs=5, rw_lr=rw_lr)
    rw = [g for g in opt.param_groups if any(p is model.region_weights for p in g["params"])]
    assert len(rw) == 1 and rw[0]["initial_lr"] == pytest.approx(rw_lr)
    assert opt.param_groups[0]["initial_lr"] == pytest.approx(3e-5)


def _full_coalition_risk(shapley_dir, R):
    return np.load(shapley_dir / "round_000_local.npz")["coalition_risks"][(1 << R) - 1]


def test_shapley_round_reads_the_given_epoch(tmp_path):
    from analysis.pancan.check_i import shapley_round
    from analysis.pancan.train import train_round
    t = _bags(tmp_path, n=16)
    rd = tmp_path / "run" / "round_000"
    train_round("ours", 2, t.iloc[:8], t.iloc[8:], rd, epochs=3, device="cpu", batch_size=4, workers=0,
                rw_lr=3e-2)
    o = np.load(rd / "oob.npz")
    rec = shapley_round(rd, t, 2, tmp_path / "run" / "shapley", epoch=2)
    assert rec["epoch"] == 2
    assert np.allclose(rec["fusion_weights"], o["region_weights"][1], atol=1e-6)
    assert np.allclose(_full_coalition_risk(tmp_path / "run" / "shapley", 2), o["risk"][1], atol=1e-3)


@pytest.mark.parametrize("kind", ["ours_graph", "ours_ctx"])
def test_shapley_round_keeps_the_graph_and_context_of_the_run(tmp_path, kind):
    # the full coalition must give the risks the trained model gave (with its kNN graph and tissue context)
    from analysis.pancan.check_i import shapley_round
    from analysis.pancan.train import train_round
    t = _ctx_bags(tmp_path, n=16)
    rd = tmp_path / "run" / "round_000"
    train_round(kind, 2, t.iloc[:8], t.iloc[8:], rd, epochs=1, device="cpu", batch_size=4, workers=0)
    o = np.load(rd / "oob.npz")
    rec = shapley_round(rd, t, 2, tmp_path / "run" / "shapley", epoch=1, kind=kind)
    assert rec["head_check_max_abs_diff"] < 1e-3
    assert np.allclose(_full_coalition_risk(tmp_path / "run" / "shapley", 2), o["risk"][0], atol=1e-3)


def test_optimiser_gives_the_graph_hop_weights_their_own_learning_rate():
    from analysis.pancan.train import make_model, optimiser
    model = make_model("ours_graph", 5)
    opt, _ = optimiser(model, "ours_graph", steps_per_epoch=10, epochs=5, rw_lr=1e-2, beta_lr=1e-2)
    betas = {id(p) for p in model.beta}
    g = [g for g in opt.param_groups if any(id(p) in betas for p in g["params"])]
    assert len(g) == 1 and g[0]["initial_lr"] == pytest.approx(1e-2) and len(g[0]["params"]) == 5
    opt, _ = optimiser(model, "ours_graph", steps_per_epoch=10, epochs=5)  # default: the paper (3e-5 with the rest)
    g = [g for g in opt.param_groups if any(id(p) in betas for p in g["params"])]
    assert len(g) == 1 and g[0]["initial_lr"] == pytest.approx(3e-5)


def test_a_run_folder_refuses_different_settings():
    from analysis.pancan.train import check_meta
    old = {"variant": "stroma", "subset": "all", "outcome": "", "bags": ""}  # written before rw_lr existed
    check_meta(old, {**old, "rw_lr": 1e-3, "beta_lr": None, "comp_drop": 0.0})  # same as the defaults: fine
    with pytest.raises(SystemExit):
        check_meta(old, {**old, "rw_lr": 1e-2, "beta_lr": None, "comp_drop": 0.0})
    with pytest.raises(SystemExit):
        check_meta({**old, "comp_drop": 0.2}, {**old, "comp_drop": 0.0})


# -- whole-slide branch (2026-12-18, Farhood: "add the whole image as another tissue type") --

def _with_whole(tmp_path, t, dim=1536):
    """Adds a whole-slide bag per slide (feats, coords) and its path as column whole_bag."""
    rng = np.random.default_rng(1)
    paths = []
    for i in range(len(t)):
        n = int(rng.integers(1, 9))
        p = tmp_path / f"w{i}.pt"
        torch.save({"feats": torch.randn(n, dim, dtype=torch.float16),
                    "coords": torch.from_numpy(rng.integers(0, 5000, (n, 2))), "n_tiles": n, "cap": 1024}, p)
        paths.append(str(p))
    return t.assign(whole_bag=paths)


def test_the_whole_slide_branch_is_the_last_compartment(tmp_path):
    from analysis.pancan.train import BagDataset
    t = _with_whole(tmp_path, _bags(tmp_path, n=3))
    feats, pos, *_ = BagDataset(t, whole=True)[0]
    plain, _, *_ = BagDataset(t)[0]
    w = torch.load(t["whole_bag"].iat[0], weights_only=False)
    assert len(feats) == len(plain) + 1
    assert torch.equal(feats[-1], w["feats"])
    assert pos[-1].shape == (len(w["feats"]), 2) and float(pos[-1].max()) <= 1.0


def test_train_and_check_i_run_with_the_whole_slide_branch(tmp_path):
    from analysis.pancan.check_i import shapley_round
    from analysis.pancan.train import train_round
    t = _with_whole(tmp_path, _bags(tmp_path, n=16))
    rd = tmp_path / "run" / "round_000"
    train_round("ours", 3, t.iloc[:8], t.iloc[8:], rd, epochs=1, device="cpu", batch_size=4, workers=0, whole=True)
    assert np.load(rd / "oob.npz")["region_weights"].shape == (1, 3)
    rec = shapley_round(rd, t, 3, tmp_path / "run" / "shapley", epoch=1, whole=True)
    assert rec["head_check_max_abs_diff"] < 1e-3 and len(rec["fusion_weights"]) == 3


def test_whole_bag_splits_the_cap_in_the_slides_real_proportions():
    from analysis.pancan.whole_bags import allocate
    assert allocate([3, 0, 2], cap=10).tolist() == [3, 0, 2]            # small slide: every tile
    k = allocate([6000, 3000, 1000], cap=1000)
    assert k.sum() == 1000 and k.tolist() == [600, 300, 100]           # real proportions, not the capped bags'
    k = allocate([5000, 1, 1], cap=100)
    assert k.sum() == 100 and (k <= [100, 1, 1]).all()


def test_whole_bag_is_written_from_the_slide_bag(tmp_path):
    import analysis.pancan.whole_bags as wb
    rng = np.random.default_rng(0)
    feats = [torch.randn(m, 8, dtype=torch.float16) for m in (6, 2, 0)]
    coords = [torch.from_numpy(rng.integers(0, 99, (len(f), 2))) for f in feats]
    bag = tmp_path / "bags" / "BLCA" / "S1.pt"
    bag.parent.mkdir(parents=True)
    torch.save({"compartments": ["tumour", "stroma", "fat"], "feats": feats, "coords": coords,
                "n_tiles": [60, 20, 0]}, bag)
    out = tmp_path / "whole" / "BLCA" / "S1.pt"
    assert wb.whole_one((bag, out, 4)) == "bagged"
    o = torch.load(out, weights_only=False)
    assert o["take"] == [3, 1, 0] and o["feats"].shape == (4, 8) and o["coords"].shape == (4, 2)
    assert o["n_tiles"] == 80 and o["cap"] == 4
    rows = {tuple(r.tolist()) for r in torch.cat(feats).float()}
    assert all(tuple(r.tolist()) in rows for r in o["feats"].float())
    assert wb.whole_one((bag, out, 4)) == "skip_done"
