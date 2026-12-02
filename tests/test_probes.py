"""Tests for plasticity.probes (Thura's probe statistics)."""
import math

import pandas as pd
import pytest
import torch
from torch import nn

from plasticity import probes
from plasticity.checkpoints import save_checkpoint
from plasticity.config import RunConfig, run_dirs
from plasticity.models import resnet18_cifar


# ------------------------------------------------------------------ small math
def test_effective_rank_identity_and_rank_one():
    assert probes.effective_rank(torch.eye(8)) == pytest.approx(8.0)
    v = torch.randn(8, 1)
    assert probes.effective_rank(v @ v.T) == pytest.approx(1.0, abs=1e-6)
    assert probes.effective_rank(torch.zeros(4, 4)) == 0.0


def test_kernel_alignment_perfect_and_bounded():
    y = torch.arange(20) % 4
    onehot = nn.functional.one_hot(y, 4).double()
    assert probes.kernel_alignment(onehot @ onehot.T, y, 4) == pytest.approx(1.0)
    x = torch.randn(20, 5).double()
    a = probes.kernel_alignment(x @ x.T, y, 4)
    assert -1.0 <= a <= 1.0


def test_spectrum_rank():
    feats = torch.zeros(10, 6)
    feats[:, 0] = 1.0
    assert probes.spectrum_rank(feats) == 1
    assert probes.spectrum_rank(torch.eye(6), energy=0.99) == 6


def test_conv_fc_weight_norm_ignores_bias_and_bn():
    m = nn.Sequential(nn.Conv2d(1, 1, 1, bias=True), nn.BatchNorm2d(1), nn.Flatten(),
                      nn.Linear(1, 1))
    with torch.no_grad():
        m[0].weight.fill_(3.0); m[0].bias.fill_(100.0)
        m[1].weight.fill_(100.0)
        m[3].weight.fill_(4.0); m[3].bias.fill_(100.0)
    assert probes.conv_fc_weight_norm(m) == pytest.approx(5.0)


# ------------------------------------------------------------------ model stats
def test_hessian_top_eigenvalue_linear_model():
    # Tiny linear model: compare power iteration against the exact Hessian's top eigenvalue.
    torch.manual_seed(0)
    m = nn.Linear(3, 2, bias=False)
    x, y = torch.randn(16, 3), torch.randint(0, 2, (16,))
    est = probes.hessian_top_eigenvalue(m, x, y, iters=200, tol=1e-8)

    w0 = m.weight.detach().clone()
    def loss(w):
        return nn.functional.cross_entropy(x @ w.reshape(2, 3).T, y)
    h = torch.autograd.functional.hessian(loss, w0.reshape(-1))
    eig = torch.linalg.eigvalsh(h)
    top = eig[eig.abs().argmax()]
    assert est == pytest.approx(float(top), rel=1e-3)


def test_empirical_ntk_symmetric_psd_and_matches_jacobian():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 3))
    x = torch.randn(6, 4)
    k = probes.empirical_ntk(m, x, output="sum", max_block=7)  # tiny blocks: tests blocking
    assert torch.allclose(k, k.T, atol=1e-8)
    assert torch.linalg.eigvalsh(k).min() > -1e-6
    grads = []
    for i in range(len(x)):
        out = m(x[i:i + 1])[0].sum() / math.sqrt(3)
        g = torch.autograd.grad(out, list(m.parameters()))
        grads.append(torch.cat([t.reshape(-1) for t in g]))
    j = torch.stack(grads).double()
    assert torch.allclose(k, j @ j.T, atol=1e-5)


def test_activation_stats_counts_dead_units():
    m = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 2))
    with torch.no_grad():
        m[0].weight.zero_()
        m[0].bias.copy_(torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0, 1.0]))  # 2 units always off
    out = probes.activation_stats(m, torch.randn(32, 4))
    assert out["dormant_units"] == 2
    assert out["dormant_frac"] == pytest.approx(2 / 6)


def test_first_step_does_not_modify_model():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Flatten(), nn.Linear(12, 10))
    before = {k: v.clone() for k, v in m.state_dict().items()}
    batches = [(torch.randn(8, 3, 2, 2), torch.randint(0, 10, (8,))) for _ in range(3)]
    out = probes.first_step_test(m, batches, *batches[0], lr=0.01, momentum=0.0,
                                 weight_decay=0.0)
    assert out["fs_steps"] == 2
    for k, v in m.state_dict().items():
        assert torch.equal(v, before[k])


def test_first_step_small_lr_reduces_loss():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Flatten(), nn.Linear(12, 10))
    x, y = torch.randn(32, 3, 2, 2), torch.randint(0, 10, (32,))
    out = probes.first_step_test(m, [(x, y)] * 11, x, y, lr=0.05, momentum=0.0,
                                 weight_decay=0.0)
    assert out["fs_loss_drop"] > 0


def test_color_overlap_pure_gray_filter():
    from plasticity.data import COLORS
    gray = COLORS.double().mean(0)
    w = (gray / gray.norm())[None, :, None, None].repeat(1, 1, 3, 3).float()
    out = probes.color_overlap(w)
    assert out["overlap_gray_max"] == pytest.approx(1.0, abs=1e-6)
    assert out["chroma_energy_frac"] == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(ValueError):
        probes.color_overlap(torch.randn(4, 1, 3, 3))


# ------------------------------------------------------------------ end to end
@pytest.mark.parametrize("experiment,kind", [("cmnist_phase1", "mnist"),
                                             ("cifar_fresh", "cifar")])
def test_probe_run_end_to_end(tmp_path, fake_raw, experiment, kind):
    cfg = RunConfig(experiment, root=str(tmp_path), batch_size=16, eval_size=100,
                    train_subset=200, durations=[0, 1])
    ckpt_dir = run_dirs(cfg)["ckpt"]
    ckpt_dir.mkdir(parents=True)
    torch.manual_seed(0)
    m = resnet18_cifar()
    phase = "phase1" if experiment.startswith("cmnist") else "train"
    for step in (0, 12):
        save_checkpoint(ckpt_dir / f"step_{step:09d}.pt", m, cfg, step=step, phase=phase,
                        phase_step=step, epoch=step / 12, data_recipe={})
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.01 * torch.randn_like(p))

    out = probes.probe_run(ckpt_dir, root=str(tmp_path), stats=probes.CHEAP,
                           raw=fake_raw(kind), device="cpu", n_probe=32, act_n=32,
                           fs_probe_n=16)
    df = pd.read_csv(out)
    assert list(df["step"]) == [0, 12]
    assert df.loc[0, "dist_from_init"] == pytest.approx(0.0)
    assert df.loc[1, "dist_from_init"] > 0
    assert not df.drop(columns=probes.ID_COLUMNS).isna().any().any()
    if experiment.startswith("cmnist"):
        assert "overlap_color_max" in df.columns

    # Re-running a subset keeps the existing rows (resume-safe CSV).
    probes.probe_run(ckpt_dir, root=str(tmp_path), stats=("weights",), steps=[12],
                     raw=fake_raw(kind), device="cpu", n_probe=32)
    assert len(pd.read_csv(out)) == 2


def test_probe_run_rejects_unknown_stats(tmp_path):
    with pytest.raises(ValueError):
        probes.probe_run(tmp_path, stats=("nope",))
