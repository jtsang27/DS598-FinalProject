from dataclasses import replace
from pathlib import Path

import pytest

from plasticity.config import RunConfig, load_config, phase1_run_id, run_dirs, run_id


def test_load_config_applies_overrides(tmp_path):
    p = tmp_path / "c.json"; p.write_text('{"experiment": "cifar_fresh", "lr": 0.1}')
    cfg = load_config(str(p), {"seed": 3, "lr": None})
    assert cfg.lr == 0.1 and cfg.seed == 3 and cfg.batch_size == 128


def test_load_config_rejects_unknown_key(tmp_path):
    p = tmp_path / "c.json"; p.write_text('{"experiment": "cifar_fresh", "lrr": 0.1}')
    with pytest.raises(ValueError, match="lrr"):
        load_config(str(p), {})


def test_run_id_formats():
    assert run_id(RunConfig("cifar_fresh")) == "resnet18_a1.0_lr0.05_wd0.0005_bs128_seed0"
    assert run_id(RunConfig("cmnist_phase2", branch_n=4)).endswith("_color1.00_N4ep")


def test_run_id_changes_with_every_setting():
    base = RunConfig("cmnist_phase2", branch_n=2)
    for field, value in [("alpha", 2.0), ("lr", 0.1), ("weight_decay", 0.0),
                         ("batch_size", 64), ("seed", 1), ("color_corr", 0.9), ("branch_n", 4)]:
        assert run_id(replace(base, **{field: value})) != run_id(base), field


def test_run_id_ignores_total_steps():
    assert run_id(RunConfig("cifar_fresh", total_steps=10)) == run_id(RunConfig("cifar_fresh"))


def test_run_dirs_share_cmnist_folder():
    a = run_dirs(RunConfig("cmnist_phase1", root="/r"))
    b = run_dirs(RunConfig("cmnist_phase2", branch_n=1, root="/r"))
    assert a["ckpt"].parent == b["ckpt"].parent == Path("/r/checkpoints/cmnist")
    assert a["figures"] == Path("/r/figures/cmnist") and a["data"] == Path("/r/data")


@pytest.mark.parametrize("name", ["cifar_fresh", "cmnist_phase1", "cmnist_phase2"])
def test_shipped_configs_load(name):
    cfg = load_config(str(Path(__file__).parents[1] / "configs" / f"{name}.json"), {})
    assert cfg.experiment == name


def test_run_id_phase2_requires_branch_n():
    with pytest.raises(ValueError, match="branch_n"):
        run_id(RunConfig("cmnist_phase2"))
    assert run_id(RunConfig("cmnist_phase1")).endswith("_color1.00")


def test_run_id_independent_of_numeric_type():
    assert run_id(RunConfig("cifar_fresh", alpha=1, weight_decay=0, lr=1)) == \
        run_id(RunConfig("cifar_fresh", alpha=1.0, weight_decay=0.0, lr=1.0))
    assert RunConfig("cifar_fresh", alpha=1).alpha == 1.0
    assert isinstance(RunConfig("cifar_fresh", batch_size=128.0).batch_size, int)


def test_full_state_interval_fits_two_hour_jobs():
    assert RunConfig("cifar_fresh").full_state_every_s == 1800


def test_run_id_suffixes_only_for_non_defaults():
    base = run_id(RunConfig("cmnist_phase1"))
    assert base == "resnet18_a1.0_lr0.05_wd0.0005_bs128_seed0_color1.00"
    assert run_id(RunConfig("cmnist_phase1", batch_norm=False)) == base + "_nobn"
    assert run_id(RunConfig("cmnist_phase1", phase1_epochs=64)) == base + "_p1ep64"
    p2 = RunConfig("cmnist_phase2", phase1_epochs=64, batch_norm=False, branch_n=16)
    assert run_id(p2) == base + "_nobn_p1ep64_N16ep"
    assert phase1_run_id(p2) == base + "_nobn_p1ep64"
    assert "_p1ep" not in run_id(RunConfig("cifar_fresh", phase1_epochs=64))


def test_phase2_override_gets_own_run_id_but_same_phase1():
    base = RunConfig("cmnist_phase2", branch_n=16)
    lr = replace(base, phase2_lr=0.1)
    wd = replace(base, phase2_weight_decay=5e-3)
    assert run_id(lr).endswith("_color1.00_p2lr0.1_N16ep")
    assert run_id(wd).endswith("_color1.00_p2wd0.005_N16ep")
    assert len({run_id(base), run_id(lr), run_id(wd)}) == 3
    assert phase1_run_id(lr) == phase1_run_id(wd) == phase1_run_id(base)
    assert lr.phase2_optim() == (0.1, base.weight_decay)
    assert wd.phase2_optim() == (base.lr, 5e-3)
    assert base.phase2_optim() == (base.lr, base.weight_decay)


def test_phase2_override_rejected_outside_phase2():
    for exp in ("cmnist_phase1", "cifar_fresh"):
        with pytest.raises(ValueError, match="phase2_lr"):
            RunConfig(exp, phase2_lr=0.1)


def _cli_config(*argv):
    """Config exactly as ``python -m plasticity.train`` builds it from the command line."""
    from plasticity.train import _parser
    args = vars(_parser().parse_args(["--config", "configs/cmnist_phase2.json", *argv]))
    config = Path(__file__).parents[1] / args.pop("config")
    return load_config(str(config), {k: v for k, v in args.items() if v is not None})


@pytest.mark.parametrize("flag,value,suffix,optim", [
    ("--phase2-weight-decay", "0", "_p2wd0.0", (0.05, 0.0)),        # 0 is an override, not unset
    ("--phase2-weight-decay", "5e-3", "_p2wd0.005", (0.05, 5e-3)),
    ("--phase2-lr", "0.01", "_p2lr0.01", (0.01, 5e-4)),
    ("--phase2-lr", "0.1", "_p2lr0.1", (0.1, 5e-4)),
])
def test_cli_phase2_override_run_id_and_optimizer(flag, value, suffix, optim):
    cfg = _cli_config("--branch-n", "16", flag, value)
    ref = "resnet18_a1.0_lr0.05_wd0.0005_bs128_seed0_color1.00"
    assert run_id(cfg) == ref + suffix + "_N16ep"
    assert cfg.phase2_optim() == optim
    assert phase1_run_id(cfg) == ref
    assert run_id(_cli_config("--branch-n", "0", flag, value)) == ref + suffix + "_N0ep"


def test_cli_without_override_keeps_plain_run_id():
    cfg = _cli_config("--branch-n", "16")
    assert cfg.phase2_lr is None and cfg.phase2_weight_decay is None
    assert run_id(cfg) == "resnet18_a1.0_lr0.05_wd0.0005_bs128_seed0_color1.00_N16ep"


def test_color_strength_phase2_branches_from_the_p1ep20_color_run():
    cfg = _cli_config("--branch-n", "16", "--color-corr", "0.25", "--phase1-epochs", "20",
                      "--seed", "1")
    p1 = "resnet18_a1.0_lr0.05_wd0.0005_bs128_seed1_color0.25_p1ep20"  # existing Phase-1 runs
    assert phase1_run_id(cfg) == p1
    assert run_id(cfg) == p1 + "_N16ep"
    assert run_id(_cli_config("--branch-n", "0", "--color-corr", "0.5",
                              "--phase1-epochs", "20")).endswith("_color0.50_p1ep20_N0ep")


def test_alpha_runs_have_their_own_phase1():
    cfg = _cli_config("--branch-n", "16", "--alpha", "0.5", "--seed", "2")
    assert phase1_run_id(cfg) == "resnet18_a0.5_lr0.05_wd0.0005_bs128_seed2_color1.00"
    assert run_id(_cli_config("--branch-n", "0", "--alpha", "2")) == \
        "resnet18_a2.0_lr0.05_wd0.0005_bs128_seed0_color1.00_N0ep"
