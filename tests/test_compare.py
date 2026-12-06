import numpy as np
import pandas as pd

from plasticity import compare
from plasticity.plot import REFERENCE_SETTING

SPE = 10


def _run(root, setting, seed, n, rate, epochs=2):
    """Fake phase-2 shape curve acc = 1 - exp(-rate * step), checked every step."""
    head, tail = setting.split("_color1.00")
    rid = f"{head}_seed{seed}_color1.00{tail}_N{n}ep"  # e.g. ..._seed0_color1.00_p2lr0.1_N16ep
    steps = np.arange(0, epochs * SPE + 1)
    acc = 1 - np.exp(-rate * steps)
    d = root / "logs" / "cmnist" / rid
    d.mkdir(parents=True)
    pd.DataFrame({"run_id": rid, "experiment": "cmnist_phase2", "phase": "phase2",
                  "global_step": steps + n * SPE, "phase_step": steps,
                  "epoch": (steps + n * SPE) / SPE, "test_set": "color_random", "loss": 0.0,
                  "acc": acc, "acc_color_label": np.nan, "lr": 0.05, "train_loss_avg": 0.0,
                  "weight_norm": 1.0, "dist_from_init": 0.0, "wall_time_s": 0.0}
                 ).to_csv(d / "metrics.csv", index=False)


def test_arm_name():
    assert compare.arm_name(REFERENCE_SETTING) == "control"
    assert compare.arm_name(REFERENCE_SETTING + "_p2lr0.1") == "LR 0.1"
    assert compare.arm_name(REFERENCE_SETTING + "_p2wd0.005") == "WD 0.005"
    assert compare.arm_name(REFERENCE_SETTING + "_p2lr0.1_p2wd0.005") == "LR 0.1 + WD 0.005"
    assert compare.arm_name(REFERENCE_SETTING.replace("_color1.00", "_color0.50_p1ep20")) is None
    assert compare.arm_name(REFERENCE_SETTING + "_nobn") is None


def test_compare_end_to_end(tmp_path):
    a, b = tmp_path / "team", tmp_path / "mine"
    lr = REFERENCE_SETTING + "_p2lr0.1"
    for seed, root in ((0, a), (1, b)):  # controls split across roots, like seeds 0-1 / 2-4
        _run(root, REFERENCE_SETTING, seed, 0, 1.0)
        _run(root, REFERENCE_SETTING, seed, 16, 0.25)   # slowed down 4x
        _run(a, lr, seed, 0, 1.0)
        _run(a, lr, seed, 16, 0.5)                      # intervention: only 2x slower
    compare.main(["--roots", str(a), str(b), "--epochs", "2", "--out", str(tmp_path / "out")])
    t = pd.read_csv(tmp_path / "out" / "intervention_table_2ep.csv")
    assert sorted(t.arm.unique()) == ["LR 0.1", "control"] and len(t) == 4
    ctrl, inter = t[t.arm == "control"], t[t.arm == "LR 0.1"]
    assert np.allclose(ctrl.ratio, 4.0, rtol=0.05) and np.allclose(inter.ratio, 2.0, rtol=0.05)
    assert np.allclose(inter.speedup_vs_control, 2.0, rtol=0.05)
    assert (tmp_path / "out" / "intervention_2ep.png").exists()
