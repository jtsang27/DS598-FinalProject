import math

import numpy as np
import pandas as pd
import pytest

from plasticity.plot import (
    load_runs,
    main,
    plasticity_table,
    plot_cifar,
    plot_cmnist_branch,
    plot_cmnist_overlay,
)

COLUMNS = ["run_id", "experiment", "phase", "global_step", "phase_step", "epoch", "test_set",
           "loss", "acc", "acc_color_label", "lr", "train_loss_avg", "weight_norm",
           "dist_from_init", "wall_time_s"]
CIFAR_BASE = "resnet18_a1.0_lr0.1_wd0.0005_bs128"
CMNIST_BASE = CIFAR_BASE + "_color0.90"
STEPS_PER_EPOCH = 50


def _row(run_id, experiment, phase, gstep, pstep, test_set, acc, loss=1.0, color=np.nan):
    return {"run_id": run_id, "experiment": experiment, "phase": phase, "global_step": gstep,
            "phase_step": pstep, "epoch": gstep // STEPS_PER_EPOCH, "test_set": test_set,
            "loss": loss, "acc": acc, "acc_color_label": color, "lr": 0.1,
            "train_loss_avg": 1.0, "weight_norm": 10.0, "dist_from_init": 1.0, "wall_time_s": 1.0}


def synthetic_cifar(seeds=(0, 1)):
    grid = [0] + [2 ** k for k in range(0, 11)]
    rows = []
    for seed in seeds:
        run_id = f"{CIFAR_BASE}_seed{seed}"
        for s in grid:
            for i, ts in enumerate(("real", "gaussian", "independent")):
                acc = min(0.95, 0.1 + 0.1 * math.log2(s + 1) * (1 - 0.1 * i)) + 0.01 * seed
                rows.append(_row(run_id, "cifar_fresh", "train", s, s, ts, acc,
                                 loss=2.3 - 0.2 * math.log2(s + 1)))
    return pd.DataFrame(rows, columns=COLUMNS)


def synthetic_cmnist(control_hits_target_at=100, branch_hits=None, seeds=(0,)):
    """Control final color_random acc is 0.9, so the 0.9 target is 0.81.

    A curve crosses the target exactly at its given phase_step (None = never)."""
    branch_hits = {4: 200, 16: None} if branch_hits is None else branch_hits
    hits = {0: control_hits_target_at, **branch_hits}
    target = 0.9 * 0.9
    p2_grid = sorted({0, *(2 ** k for k in range(0, 11)), *(h for h in hits.values() if h)})
    rows = []
    for seed in seeds:
        p1 = f"{CMNIST_BASE}_seed{seed}"
        p1_steps = sorted({0, *(2 ** k for k in range(0, 11)),
                           *(n * STEPS_PER_EPOCH for n in hits)})
        for g in p1_steps:
            for ts in ("color_matched", "color_random", "color_conflict", "gaussian"):
                rows.append(_row(p1, "cmnist_phase1", "phase1", g, g, ts, 0.5,
                                 color=0.7 if ts == "color_conflict" else np.nan))
        for n, hit in hits.items():
            rid = f"{p1}_N{n}ep"
            for s in p2_grid:
                for ts in ("color_matched", "color_random", "color_conflict", "gaussian"):
                    if ts == "color_random":
                        if hit is None:
                            acc = 0.05
                        elif n == 0 and s == p2_grid[-1]:
                            acc = 0.9
                        else:
                            acc = 0.05 if s < hit else (target if s == hit else 0.9)
                    else:
                        acc = 0.5
                    rows.append(_row(rid, "cmnist_phase2", "phase2", n * STEPS_PER_EPOCH + s, s,
                                     ts, acc, color=0.6 if ts == "color_conflict" else np.nan))
    return pd.DataFrame(rows, columns=COLUMNS)


def _write_logs(root, folder, df):
    for rid, g in df.groupby("run_id"):
        d = root / "logs" / folder / rid
        d.mkdir(parents=True)
        g.to_csv(d / "metrics.csv", index=False)


def test_plot_cifar_writes_png(tmp_path):
    assert plot_cifar(synthetic_cifar(), tmp_path / "a.png").stat().st_size > 0


def test_plot_cifar_single_seed(tmp_path):
    assert plot_cifar(synthetic_cifar(seeds=(0,)), tmp_path / "a.png").stat().st_size > 0


def test_plasticity_ratio(tmp_path):
    df = synthetic_cmnist(control_hits_target_at=100, branch_hits={4: 200, 16: None})
    t = plasticity_table(df).set_index("branch_n")
    assert t.loc[0, "ratio"] == 1.0 and t.loc[4, "ratio"] == 2.0
    assert t.loc[0, "steps_to_target"] == 100 and t.loc[0, "control_steps"] == 100
    assert t.loc[4, "reached"] and not t.loc[16, "reached"]
    assert pd.isna(t.loc[16, "ratio"]) and pd.isna(t.loc[16, "steps_to_target"])
    for col in ("setting", "steps_to_target", "control_steps", "ratio", "reached"):
        assert col in plasticity_table(df).columns


def test_plasticity_table_averages_seeds_and_target_frac():
    df = synthetic_cmnist(100, {4: 200}, seeds=(0, 1))
    t = plasticity_table(df).set_index("branch_n")
    assert t.loc[4, "ratio"] == 2.0
    assert plasticity_table(df).setting.nunique() == 1
    assert "seed" not in plasticity_table(df).setting.iloc[0]
    # a lower target is reached at or before the default one
    t2 = plasticity_table(df, target_frac=0.1).set_index("branch_n")
    assert t2.loc[0, "steps_to_target"] <= t.loc[0, "steps_to_target"]


def test_plasticity_table_requires_control():
    df = synthetic_cmnist(100, {4: 200})
    df = df[~df.run_id.str.endswith("_N0ep")]
    with pytest.raises(ValueError, match="resnet18_a1.0"):
        plasticity_table(df)


def test_plot_cmnist_branch_and_overlay(tmp_path):
    df = synthetic_cmnist(100, {4: 200, 16: None}, seeds=(0, 1))
    assert plot_cmnist_branch(df, 4, tmp_path / "b.png").stat().st_size > 0
    assert plot_cmnist_branch(df, 0, tmp_path / "b0.png").stat().st_size > 0
    assert plot_cmnist_overlay(df, tmp_path / "o.png").stat().st_size > 0


def test_load_runs(tmp_path):
    _write_logs(tmp_path, "cmnist", synthetic_cmnist(seeds=(0, 1)))
    df = load_runs(tmp_path / "logs", "cmnist")
    assert df.run_id.nunique() == 8  # 2 seeds x (phase 1 + N in {0, 4, 16})
    with pytest.raises(FileNotFoundError):
        load_runs(tmp_path / "logs", "cifar_fresh")


def test_cli_writes_all_figures(tmp_path, capsys):
    _write_logs(tmp_path, "cmnist", synthetic_cmnist(100, {4: 200, 16: None}, seeds=(0, 1)))
    main(["--root", str(tmp_path), "--experiment", "cmnist"])
    fig = tmp_path / "figures" / "cmnist"
    for name in ("overlay.png", "switch.png", "branch_N0.png", "branch_N4.png",
                 "branch_N16.png", "plasticity_table.csv"):
        assert (fig / name).stat().st_size > 0
    assert "ratio" in capsys.readouterr().out
    assert "ratio" in pd.read_csv(fig / "plasticity_table.csv").columns


def test_cli_cifar(tmp_path):
    _write_logs(tmp_path, "cifar_fresh", synthetic_cifar())
    main(["--root", str(tmp_path), "--experiment", "cifar_fresh"])
    assert (tmp_path / "figures" / "cifar_fresh" / "curves.png").stat().st_size > 0


def test_cli_no_metrics_exits_nonzero(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        main(["--root", str(tmp_path), "--experiment", "cmnist"])
    assert e.value.code not in (0, None)
    assert "metrics" in capsys.readouterr().err


# --- figure content -------------------------------------------------------
from plasticity.plot import _draw_cifar, _draw_cmnist_branch, _draw_cmnist_overlay  # noqa: E402


def _labels(ax):
    return [ln.get_label() for ln in ax.lines]


def test_cifar_lines_chance_and_band():
    fig = _draw_cifar(synthetic_cifar(seeds=(0, 1)))
    acc, loss = fig.axes
    assert sorted(_labels(acc)) == ["chance", "gaussian", "independent", "real"]
    chance = next(ln for ln in acc.lines if ln.get_label() == "chance")
    assert list(chance.get_ydata()) == [CHANCE_Y, CHANCE_Y]
    real = next(ln for ln in acc.lines if ln.get_label() == "real")
    assert real.get_color() == "black"
    assert min(real.get_xdata()) == 0.5 and acc.get_xscale() == "log"
    assert len(acc.collections) == 3 and len(loss.collections) == 0  # no band on loss
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_loss_panels_skip_startup_and_use_log_scale():
    from plasticity.plot import STARTUP_STEPS
    import matplotlib.pyplot as plt
    for fig in (_draw_cifar(synthetic_cifar(seeds=(0, 1))),
                _draw_cmnist_branch(synthetic_cmnist(100, {4: 200}, seeds=(0, 1)), 4)):
        loss = fig.axes[1]
        assert loss.get_yscale() == "log"
        assert len(loss.collections) == 0
        for ln in loss.lines:
            if ln.get_label() == "switch":
                continue
            assert min(ln.get_xdata()) >= STARTUP_STEPS, ln.get_label()
        plt.close(fig)


def test_branch_loss_keeps_phase2_of_control_from_step_0():
    # N = 0 starts Phase 2 at global step 0; its early steps are after the switch, keep them
    import matplotlib.pyplot as plt
    fig = _draw_cmnist_branch(synthetic_cmnist(100, {4: 200}, seeds=(0,)), 0)
    rnd = next(ln for ln in fig.axes[1].lines if ln.get_label() == "color_random")
    assert min(rnd.get_xdata()) == 0.5  # step 0, drawn at 0.5 on the log2 axis
    plt.close(fig)


def test_switch_figure_content():
    from plasticity.plot import SWITCH_WINDOW, _draw_cmnist_switch
    import matplotlib.pyplot as plt
    fig = _draw_cmnist_switch(synthetic_cmnist(100, {4: 200, 16: None}, seeds=(0, 1)))
    loss, acc = fig.axes
    for ax in (loss, acc):
        runs = [ln for ln in ax.lines if ln.get_label() != "chance"]
        assert sorted(ln.get_label() for ln in runs) == ["N=0 (control)", "N=16", "N=4"]
        assert next(ln for ln in runs if ln.get_label() == "N=0 (control)").get_color() == "black"
        assert max(max(ln.get_xdata()) for ln in runs) <= SWITCH_WINDOW
    assert "chance" in _labels(acc)
    assert loss.get_yscale() == "log" and len(loss.collections) == 0
    assert len(acc.collections) == 3  # seed band on accuracy only
    plt.close(fig)


def test_cifar_band_is_mean_pm_std():
    df = synthetic_cifar(seeds=(0, 1))
    fig = _draw_cifar(df)
    acc = fig.axes[0]
    real = next(ln for ln in acc.lines if ln.get_label() == "real")
    band = next(c for c in acc.collections
                if np.allclose(c.get_paths()[0].vertices[:, 0].min(), 0.5))
    assert band.get_paths()[0].vertices[:, 0].max() == 1024
    vals = df[(df.test_set == "real") & (df.global_step == 1024)].acc
    mean, std = vals.mean(), vals.std(ddof=1)
    assert real.get_ydata()[-1] == pytest.approx(mean)
    tail = band.get_paths()[0].vertices
    tail = tail[tail[:, 0] == 1024][:, 1]
    assert sorted(tail)[0] == pytest.approx(mean - std)
    assert sorted(tail)[-1] == pytest.approx(mean + std)
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_cifar_single_seed_has_no_band():
    fig = _draw_cifar(synthetic_cifar(seeds=(0,)))
    assert all(len(ax.collections) == 0 for ax in fig.axes)
    assert len([ln for ln in fig.axes[0].lines if ln.get_label() != "chance"]) == 3
    import matplotlib.pyplot as plt
    plt.close(fig)


@pytest.mark.parametrize("seeds,bands", [((0,), 0), ((0, 1), 5)])
def test_branch_switch_line_and_bands(seeds, bands):
    import matplotlib.pyplot as plt
    df = synthetic_cmnist(100, {4: 200, 16: None}, seeds=seeds)
    fig = _draw_cmnist_branch(df, 4)
    acc, loss = fig.axes
    for ax in (acc, loss):
        sw = [ln for ln in ax.lines if ln.get_label() == "switch"]
        assert len(sw) == 1 and list(sw[0].get_xdata()) == [4 * STEPS_PER_EPOCH] * 2
    assert len(acc.collections) == bands  # 4 test sets + color-label line
    for ts in CMNIST_TS:
        ln = next(ln for ln in acc.lines if ln.get_label() == ts)
        x = np.asarray(ln.get_xdata())
        assert x.min() == 0.5 and x.max() > 4 * STEPS_PER_EPOCH
        assert np.sum(x == 4 * STEPS_PER_EPOCH) == 1  # switch step not double-counted
    plt.close(fig)


def test_branch_switch_step_is_not_double_counted_single_seed():
    import matplotlib.pyplot as plt
    df = synthetic_cmnist(100, {4: 200}, seeds=(0,))
    fig = _draw_cmnist_branch(df, 4)
    assert len(fig.axes[0].collections) == 0
    plt.close(fig)


def test_overlay_content():
    import matplotlib.pyplot as plt
    df = synthetic_cmnist(100, {4: 200, 16: None}, seeds=(0, 1))
    fig = _draw_cmnist_overlay(df)
    ax = fig.axes[0]
    assert sorted(_labels(ax)) == ["N=0 (control)", "N=16", "N=4"]
    assert next(ln for ln in ax.lines if ln.get_label() == "N=0 (control)").get_color() == "black"
    assert len(ax.collections) == 3
    plt.close(fig)
    fig = _draw_cmnist_overlay(synthetic_cmnist(seeds=(0,)))
    assert len(fig.axes[0].collections) == 0
    plt.close(fig)


CHANCE_Y = 0.1
CMNIST_TS = ("color_matched", "color_random", "color_conflict", "gaussian")


def test_first_reach_interpolates_in_log_step():
    from plasticity.plot import _first_reach
    steps = np.array([0, 16, 32, 64, 128])
    acc = np.array([0.0, 0.2, 0.4, 0.6, 0.8])
    # halfway (in accuracy) between checks 32 and 64 -> geometric mean of the steps
    assert _first_reach(steps, acc, 0.5) == pytest.approx(math.sqrt(32 * 64))
    assert _first_reach(steps, acc, 0.4) == pytest.approx(32)      # exactly on a check
    assert _first_reach(steps, acc, 0.0) == 0.0                     # reached at the start
    assert _first_reach(steps, acc, 0.1) == pytest.approx(8)       # from step 0: linear
    assert math.isnan(_first_reach(steps, acc, 0.9))


def test_plasticity_ratio_not_limited_by_check_spacing():
    # control crosses the target between checks 64 and 128; the branch exactly at 128
    target = 0.81
    ctrl_steps = np.array([0, 64, 128, 256])
    rows = []
    for n, accs in {0: [0.0, target - 0.4, target + 1.2, 0.9],
                    4: [0.0, 0.0, target, 0.9]}.items():
        rid = f"{CMNIST_BASE}_seed0_N{n}ep"
        for s, a in zip(ctrl_steps, accs):
            if n == 0 and s == 256:
                a = 0.9
            rows.append(_row(rid, "cmnist_phase2", "phase2", n * STEPS_PER_EPOCH + s, s,
                             "color_random", min(a, 0.9)))
    df = pd.DataFrame(rows, columns=COLUMNS)
    t = plasticity_table(df).set_index("branch_n")
    # control: a0 = 0.41, a1 = 0.9 (clipped) -> frac (0.81-0.41)/(0.49)
    frac = (target - (target - 0.4)) / (0.9 - (target - 0.4))
    expected = 64 * 2 ** frac
    assert t.loc[0, "steps_to_target"] == pytest.approx(expected)
    assert t.loc[4, "ratio"] == pytest.approx(128 / expected)


# ----------------------------------------- baselines, flat rules, settings table
from plasticity import plot as P  # noqa: E402

REF = P.REFERENCE


def _run(rid, phase, losses, accs, spe=100, off=0):
    """Half-epoch checks; losses/accs are functions of the epoch."""
    rows = []
    for k in range(0, 41):
        s = k * spe // 2
        rows.append({**_row(rid, "cmnist_" + phase, phase, s + off, s, "color_random",
                            accs(k / 2)), "epoch": (s + off) / spe,
                     "train_loss_avg": losses(k / 2) if k else np.nan})
    return pd.DataFrame(rows, columns=COLUMNS)


def test_flat_rules():
    flat = _run(f"{REF}_seed0_color1.00_N0ep", "phase2", lambda e: 0.02, lambda e: 0.99)
    r = P.flatness(flat)
    assert r["rule"] == "B" and r["flat"]
    drop = _run(f"{REF}_seed0_color1.00_N0ep", "phase2", lambda e: 1 / (e + 1), lambda e: 0.99)
    assert not P.flatness(drop)["flat"]
    acc = _run(f"{REF}_seed0_color1.00_N0ep", "phase2", lambda e: 0.02, lambda e: 0.5 + e / 50)
    assert not P.flatness(acc)["flat"]
    nan = _run(f"{REF}_seed0_color1.00_N0ep", "phase2", lambda e: np.nan, lambda e: 0.1)
    assert not P.flatness(nan)["flat"]
    assert not P.flatness(flat, epochs=8)["flat"]          # too short to compare
    color = _run(f"{REF}_seed0_color1.00", "phase1", lambda e: 0.001, lambda e: 0.1)
    r = P.flatness(color)
    assert r["rule"] == "A" and r["flat"]
    spike = _run(f"{REF}_seed0_color1.00", "phase1", lambda e: 0.1 if e == 17 else 0.001,
                 lambda e: 0.1)
    assert not P.flatness(spike)["flat"]
    mixed = _run(f"{REF}_seed0_color0.75_p1ep20", "phase1", lambda e: 0.05, lambda e: 0.9)
    r = P.flatness(mixed)
    assert r["rule"] == "B" and r["flat"]


def test_flat_rejects_a_big_jump():
    rid = f"{REF}_seed0_color1.00_N0ep"
    run = _run(rid, "phase2", lambda e: 0.02, lambda e: 0.99)
    assert P.flatness(run)["flat"]
    for col in ("train_loss_avg", "loss"):
        for factor, flat in ((1.4, True), (2.5, False)):
            r = run.copy()
            i = r.index[r["phase_step"] == 1800]
            r.loc[i, col] = r.loc[i, col] * factor
            if col == "train_loss_avg":                 # keep the mean change within 15%
                j = r.index[r["phase_step"] == 1000 + 50 * 3]
                r.loc[j, col] = r.loc[j, col] * factor
            assert P.flatness(r)["flat"] is flat, (col, factor)
    early = run.copy()                                  # a jump before the window is allowed
    early.loc[early["phase_step"] == 700, "loss"] *= 5
    assert P.flatness(early)["flat"]


def _shape_run(rid, hit):
    return _run(rid, "phase2", lambda e: 0.02, lambda e: 0.99 if e >= hit else 0.1)


def test_sweep_table_blank_rows_and_ratio():
    base = "resnet18_a1.0_lr0.01_wd0.0_bs64_seed0_color1.00"
    only16 = "resnet18_a1.0_lr0.1_wd0.0_bs64_seed0_color1.00_N16ep"
    bad = "resnet18_a1.0_lr0.1_wd0.0001_bs64_seed0_color1.00_nobn"
    df = pd.concat([_shape_run(base + "_N0ep", 2), _shape_run(base + "_N16ep", 4),
                    _shape_run(only16, 4),
                    _run(bad + "_N0ep", "phase2", lambda e: np.nan, lambda e: 0.1),
                    _run(bad + "_N16ep", "phase2", lambda e: np.nan, lambda e: 0.1)])
    t = P.sweep_table(df, P.load_sweep_rows()).set_index("row")
    assert len(t) == 22
    assert t.loc["07", "ratio"] > 1.5 and t.loc["07", "n0_flat"] and not t.loc["07", "unstable"]
    assert pd.isna(t.loc["13", "ratio"]) and pd.isna(t.loc["01", "unstable"])
    assert t.loc["21", "unstable"] and pd.isna(t.loc["21", "ratio"])


def test_sweep_rows_give_training_run_ids():
    from plasticity.config import RunConfig, run_id
    rows = P.load_sweep_rows()
    assert rows["row"].tolist() == ["Ref"] + [f"{i:02d}" for i in range(1, 22)]
    for r in rows.itertuples():
        cfg = RunConfig("cmnist_phase1", lr=r.lr, weight_decay=r.weight_decay,
                        batch_size=r.batch_size, batch_norm=r.batch_norm == "on")
        rid = run_id(cfg)
        df = pd.concat([_shape_run(rid + "_N0ep", 2), _shape_run(rid + "_N16ep", 4)])
        assert P.sweep_table(df, rows).set_index("row").loc[r.row, "seeds"] == 1


def test_main_figures_use_only_the_reference_setting(tmp_path):
    ref = REF + "_seed0_color1.00"
    other = "resnet18_a1.0_lr0.01_wd0.0_bs64_seed0_color1.00"
    df = P._annotate(pd.concat([_shape_run(r + f"_N{n}ep", 2) for r in (ref, other)
                                for n in (0, 8)]))
    assert set(P.main_setting(df)["setting"]) == {P.REFERENCE_SETTING}
    one = P._annotate(_shape_run(other + "_N0ep", 2))
    assert len(P.main_setting(one)) == len(one)              # smoke runs: their only setting
    _write_logs(tmp_path, "cmnist", pd.concat([df[COLUMNS]]))
    main(["--root", str(tmp_path), "--experiment", "cmnist"])
    figs = tmp_path / "figures" / "cmnist"
    for f in ("flatness.csv", "sweep_table.csv", "baseline.png", "switch_simple_N8.png"):
        assert (figs / f).exists()
    assert set(pd.read_csv(figs / "plasticity_table.csv")["setting"]) == {P.REFERENCE_SETTING}


def test_main_without_control_does_not_crash(tmp_path):
    _write_logs(tmp_path, "cmnist", _shape_run(REF + "_seed0_color1.00_N16ep", 2))
    main(["--root", str(tmp_path), "--experiment", "cmnist"])


def test_baseline_figure_lines_and_startup():
    df = pd.concat([_run(f"{REF}_seed0_color1.00", "phase1", lambda e: 0.1, lambda e: 0.1),
                    _run(f"{REF}_seed0_color0.75_p1ep20", "phase1", lambda e: 0.1, lambda e: 0.9),
                    _shape_run(f"{REF}_seed0_color1.00_N0ep", 2),
                    _shape_run(f"{REF}_seed0_color1.00_N8ep", 2)])
    fig = P._draw_baseline(df)
    labels = [l.get_label()[:2] for l in fig.axes[0].lines]
    assert labels == ["B1", "B2", "B5"]
    assert min(fig.axes[0].lines[0].get_xdata()) >= P.STARTUP_STEPS
    assert min(fig.axes[1].lines[0].get_xdata()) < P.STARTUP_STEPS
    P.plt.close(fig)


def test_diverged_run_is_plottable(tmp_path):
    rid = REF + "_seed0_color1.00"
    df = pd.concat([_run(rid, "phase1", lambda e: np.nan, lambda e: 0.1),
                    _run(rid + "_N0ep", "phase2", lambda e: np.inf, lambda e: 0.1),
                    _run(rid + "_N8ep", "phase2", lambda e: np.nan, lambda e: 0.1)])
    df["loss"] = np.nan
    _write_logs(tmp_path, "cmnist", df)
    main(["--root", str(tmp_path), "--experiment", "cmnist"])
    assert (tmp_path / "figures" / "cmnist" / "branch_N8.png").exists()


def _extended(run, to=40, spe=100, acc=0.5, loss=9.0):
    """Continue a run past 20 epochs with values that would show up if lengths were mixed."""
    last = run.iloc[-1]
    off = last["global_step"] - last["phase_step"]
    more = []
    for s in range(int(last["phase_step"]) + spe // 2, to * spe + 1, spe // 2):
        more.append({**last, "phase_step": s, "global_step": s + off, "epoch": (s + off) / spe,
                     "acc": acc, "train_loss_avg": loss})
    return pd.concat([run, pd.DataFrame(more)[COLUMNS]], ignore_index=True)


def _full(seeds=(0, 1), ns=(0, 8, 16)):
    return {(s, n): _shape_run(f"{REF}_seed{s}_color1.00_N{n}ep", 2 + n / 4 + s)
            for s in seeds for n in ns}


def test_plasticity_table_never_mixes_lengths():
    runs = _full()
    want = plasticity_table(pd.concat(runs.values()))
    for key in runs:                                    # one run extended
        mixed = dict(runs, **{})
        mixed[key] = _extended(runs[key])
        pd.testing.assert_frame_equal(plasticity_table(pd.concat(mixed.values())), want)
    df = P._annotate(pd.concat([_extended(r) for r in runs.values()]))   # all extended
    assert plasticity_table(df)["target_acc"].iloc[0] == pytest.approx(0.45)
    pd.testing.assert_frame_equal(plasticity_table(P.comparable(df, 20)), want)


def test_unfinished_seed_is_left_out():
    runs = _full()
    want = plasticity_table(pd.concat(runs.values()))
    young = _shape_run(f"{REF}_seed2_color1.00_N0ep", 2)
    df = P._annotate(pd.concat([*runs.values(), young[young["phase_step"] <= 300]]))
    got = P.comparable(df)
    assert not got["run_id"].str.contains("seed2").any()
    pd.testing.assert_frame_equal(plasticity_table(got), want)
    lone = P._annotate(pd.concat([*runs.values(), young]))     # finished, but only one branch
    pd.testing.assert_frame_equal(plasticity_table(P.comparable(lone)), want)


def test_cli_20_epoch_table_survives_extension(tmp_path):
    runs = _full()
    _write_logs(tmp_path / "a", "cmnist", pd.concat(runs.values()))
    _write_logs(tmp_path / "b", "cmnist", pd.concat([_extended(r) for r in runs.values()]))
    for sub in "ab":
        main(["--root", str(tmp_path / sub), "--experiment", "cmnist",
              "--max-phase2-epochs", "20"])
    a, b = ((tmp_path / s / "figures" / "cmnist" / "plasticity_table_20ep.csv").read_text()
            for s in "ab")
    assert a == b


def test_baseline_uses_first_20_epochs_of_control():
    runs = _full(ns=(0,))
    df = pd.concat([_extended(runs[0, 0]), runs[1, 0]])
    b5 = P.baseline_runs(df)["B5"]
    assert b5["phase_step"].max() == 2000 and b5["run_id"].nunique() == 2


def test_flatness_states_the_epoch():
    run = _extended(_shape_run(f"{REF}_seed0_color1.00_N0ep", 2), acc=0.99, loss=0.02)
    t = P.flatness_table(run)
    assert t["judged_at_epoch"].tolist() == [20, 40] and t["flat"].tolist() == [True, True]


def test_sweep_pair_of_mixed_length_uses_the_shared_one():
    a, b = _full(seeds=(0,), ns=(0, 16)).values()
    rows = P.load_sweep_rows()
    want = P.sweep_table(pd.concat([a, b]), rows).set_index("row").loc["Ref"]
    got = P.sweep_table(pd.concat([_extended(a), b]), rows).set_index("row").loc["Ref"]
    assert got["epochs"] == 20 and got["ratio"] == want["ratio"]
    both = pd.concat([_extended(a), _extended(b)])
    assert P.sweep_table(both, rows).set_index("row").loc["Ref", "epochs"] == 40
    assert P.sweep_table(both, rows, 20).set_index("row").loc["Ref", "ratio"] == want["ratio"]
    short = a[a["phase_step"] <= 300]
    assert pd.isna(P.sweep_table(pd.concat([short, b]), rows).set_index("row").loc["Ref", "ratio"])


def test_flat_weights_short_intervals_by_steps():
    rid = f"{REF}_seed0_color1.00_N0ep"
    run = _run(rid, "phase2", lambda e: 0.02, lambda e: 0.99)
    # An extra check splits the half epoch ending at step 1750: 46 steps, then 4 noisy ones.
    i = run.index[run["phase_step"] == 1750][0]
    extra = run.loc[i].copy()
    extra["phase_step"] = extra["global_step"] = 1746
    run.loc[i, "train_loss_avg"] = 0.2                           # 4 steps at 10x
    split = pd.concat([run, extra.to_frame().T]).astype(run.dtypes)
    r = P.flatness(split)
    assert r["train_jump"] == pytest.approx((46 * 0.02 + 4 * 0.2) / 50 / 0.02)
    assert r["flat"]


def test_common_length_picks_complete_seeds_before_cutting():
    runs = _full()
    want = plasticity_table(pd.concat(runs.values()))
    short = _shape_run(f"{REF}_seed2_color1.00_N0ep", 2)
    short = short[short["phase_step"] <= 300]            # incomplete seed must not cut the rest
    assert plasticity_table(pd.concat([*runs.values(), short])).equals(want)


def test_common_length_is_never_empty():
    runs = _full()
    del runs[0, 16], runs[1, 8]                          # no seed has every branch
    got = P._common_length(P._annotate(pd.concat(runs.values())))
    assert len(got) and (got["branch_n"] == 0).any()
    per_branch = got.groupby("branch_n")["run_id"].apply(
        lambda s: tuple(sorted(s.str.extract(r"_seed(\d+)")[0].unique())))
    assert per_branch.nunique() == 1                     # same seeds in every mean


def test_sweep_20_epochs_ignores_later_divergence():
    a, b = _full(seeds=(0,), ns=(0, 16)).values()
    late = [_extended(a, acc=0.1, loss=np.nan), _extended(b)]
    rows = P.load_sweep_rows()
    t20 = P.sweep_table(pd.concat(late), rows, 20).set_index("row").loc["Ref"]
    assert t20["unstable"] == False and t20["ratio"] > 1  # noqa: E712
    assert P.sweep_table(pd.concat(late), rows).set_index("row").loc["Ref", "unstable"]


def test_unfinished_color_phase_is_not_judged():
    color = _run(f"{REF}_seed0_color1.00", "phase1", lambda e: 0.001, lambda e: 0.1)
    part = color[color["phase_step"] <= 800]
    assert P.flatness(color)["flat"] is True and P.flatness(part)["flat"] is None
    long = color.assign(run_id=f"{REF}_seed0_color1.00_p1ep64")
    assert P.flatness(long)["flat"] is None
    t = P.sweep_table(part, P.load_sweep_rows()).set_index("row")
    assert pd.isna(t.loc["Ref", "color_settled"])


def test_submit_sweep_rejects_duplicate_rows():
    import os
    import subprocess
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    def go(*a):
        return subprocess.run(["bash", "jobs/submit_sweep.sh", *a], cwd=repo, text=True,
                              capture_output=True, env={**os.environ, "DRY": "1"})
    bad = go("rows", "01 13 01")
    assert bad.returncode != 0 and "01" in bad.stderr and "qsub" not in bad.stdout
    assert go("rows", "01 13").returncode == 0


def test_sweep_figures_one_panel_per_finished_row(tmp_path):
    a = "resnet18_a1.0_lr0.01_wd0.0_bs64_seed0_color1.00"          # row 07: both branches
    b = "resnet18_a1.0_lr0.1_wd0.0_bs64_seed0_color1.00"           # row 13: N = 16 missing
    df = pd.concat([_shape_run(a + "_N0ep", 2), _shape_run(a + "_N16ep", 4),
                    _shape_run(b + "_N0ep", 2)])
    rows = P.load_sweep_rows()
    assert [r.row for r, _ in P._sweep_curves(df, rows)] == ["07"]
    paths = P.plot_sweep_rows(df, rows, tmp_path)
    assert [p.name for p in paths] == ["sweep_shape.png", "sweep_loss.png"]
    assert all(p.exists() for p in paths)
    fig = P._draw_sweep_rows(P._sweep_curves(df, rows), P.sweep_table(df, rows, 20)
                             .set_index("row")["ratio"], "acc")
    title = fig.axes[0].get_title()
    assert title.startswith("Row 07: lr 0.01") and "ratio" in title and "none" not in title
    assert P.plot_sweep_rows(_shape_run(b + "_N0ep", 2), rows, tmp_path / "x") == []


# ------------------------------------------------------- question figures (q1 - q4)
def _hit_steps(hit):
    """Steps a single ``_shape_run`` curve takes to the 0.9 x 0.99 target (log interpolation)."""
    r = _shape_run("x", hit)
    return P._first_reach(r["phase_step"].to_numpy(), r["acc"].to_numpy(), 0.9 * 0.99)


def _texts(fig):
    return [t.get_text() for ax in fig.axes for t in ax.texts] + \
        [t.get_text() for t in fig.texts]


def test_q1_main_effect(tmp_path):
    df = P._annotate(pd.concat(_full(seeds=(0, 1), ns=(0, 1, 2, 4, 8, 16)).values()))
    path = P.plot_q1_main_effect(df, tmp_path)
    assert path == tmp_path / "q1_main_effect.png" and path.stat().st_size > 0
    fig = P._draw_q1(df)
    left, right = fig.axes[:2]
    assert [l.get_label() for l in left.lines][:2] == ["N = 0 (fresh)", "N = 16 color epochs"]
    assert left.get_xscale() == "log" and len(left.collections) == 2       # seed bands
    mean = [l for l in right.lines if l.get_label() == "mean curve"][0]
    assert list(mean.get_xdata()) == [1, 2, 4, 8, 16]
    want = plasticity_table(df).set_index("branch_n")["ratio"]
    assert list(mean.get_ydata()) == pytest.approx([want[n] for n in (1, 2, 4, 8, 16)])
    assert fig._suptitle.get_text().startswith("Q1")
    P.plt.close(fig)


def test_q1_skipped_without_data(tmp_path, capsys):
    only0 = P._annotate(_shape_run(f"{REF}_seed0_color1.00_N0ep", 2))
    assert P.plot_q1_main_effect(only0, tmp_path) is None
    assert not (tmp_path / "q1_main_effect.png").exists()
    assert "q1_main_effect.png skipped" in capsys.readouterr().out


def test_q2_settings_heat_map_and_alpha(tmp_path):
    row07 = "resnet18_a1.0_lr0.01_wd0.0_bs64_seed0_color1.00"           # lr 0.01, wd 0, bs 64
    row18 = "resnet18_a1.0_lr0.1_wd0.001_bs256_seed0_color1.00"         # lr 0.1, wd 1e-3, bs 256
    a05 = "resnet18_a0.5_lr0.05_wd0.0005_bs128_seed{}_color1.00"
    df = P._annotate(pd.concat(
        [_shape_run(row07 + "_N0ep", 2), _shape_run(row07 + "_N16ep", 4),
         _shape_run(row18 + "_N0ep", 4), _shape_run(row18 + "_N16ep", 2),
         *(_shape_run(a05.format(s) + f"_N{n}ep", 2 + n / 8) for s in (0, 1) for n in (0, 16))]))
    assert P.plot_q2_settings(df, tmp_path).name == "q2_settings.png"
    fig = P._draw_q2(*P._q2_data(df, P.load_sweep_rows()))
    bs64, bs256, alpha = fig.axes[:3]
    r07 = P.pair_ratio(df, "resnet18_a1.0_lr0.01_wd0.0_bs64_color1.00")[0]
    r18 = P.pair_ratio(df, "resnet18_a1.0_lr0.1_wd0.001_bs256_color1.00")[0]
    assert r07 > 1 > r18
    t64 = [t.get_text() for t in bs64.texts]
    assert any(t.startswith(f"{r07:.2f}") for t in t64) and t64.count("not run") == 8
    assert any(t.startswith(f"{r18:.2f}") for t in (t.get_text() for t in bs256.texts))
    img = bs64.images[0]
    assert img.norm.vcenter == 0                                     # log2(ratio) centered at 1
    assert img.get_array()[1, 0] == pytest.approx(np.log2(r07))     # row lr 0.01, col wd 0
    assert np.ma.is_masked(img.get_array()[0, 0])
    a = [t.get_text() for t in alpha.texts]
    assert a.count("not run") == 2                                   # alpha 1 (Ref) and 2
    assert any(t.startswith(f"{P.pair_ratio(df, P._alpha_setting(0.5))[0]:.2f}") for t in a)
    assert fig._suptitle.get_text().startswith("Q2")
    P.plt.close(fig)


def test_q2_skipped_without_data(tmp_path, capsys):
    df = P._annotate(_run(f"{REF}_seed0_color1.00", "phase1", lambda e: 0.1, lambda e: 0.5))
    assert P.plot_q2_settings(df, tmp_path) is None
    assert "q2_settings.png skipped" in capsys.readouterr().out


def _switch_runs():
    ref = REF + "_seed{}_color1.00"
    runs = [_shape_run(ref.format(s) + "_N0ep", 1) for s in (0, 1)]        # Ref fresh
    runs += [_shape_run(ref.format(0) + "_N16ep", 5),                      # unchanged
             _shape_run(ref.format(1) + "_N16ep", 9),
             _shape_run(ref.format(0) + "_N4ep", 4),
             _shape_run(ref.format(1) + "_N4ep", 4),
             _shape_run(ref.format(0) + "_p2lr0.1_N16ep", 3),              # change, seed 0 only
             _shape_run(ref.format(0) + "_p2lr0.1_N0ep", 2),               # its own fresh
             _shape_run(ref.format(0) + "_p2wd0.0_N4ep", 2),               # no own fresh
             _shape_run(ref.format(1) + "_p2wd0.0_N4ep", 2)]
    short = _shape_run(ref.format(1) + "_p2lr0.1_N16ep", 1)                # still running
    runs.append(short[short["phase_step"] <= 1000])
    return P._annotate(pd.concat(runs))


def test_switch_table_definitions():
    t = P.switch_table(_switch_runs()).set_index(["change", "N"])
    fresh, unch16, lr16 = _hit_steps(1), _hit_steps(5), _hit_steps(3)
    row = t.loc[("lr → 0.1", 16)]
    assert row["seeds"] == "0"                     # seed 1 of the change is unfinished
    assert row["steps_fixed"] == pytest.approx(lr16)
    assert t.loc[("unchanged", 16), "steps_fixed"] == pytest.approx(unch16)  # seed 0 only
    assert row["recovery_pct"] == pytest.approx(100 * (unch16 - lr16) / (unch16 - fresh))
    assert row["own_fresh_steps"] == pytest.approx(_hit_steps(2))
    assert row["ratio_vs_own_fresh"] == pytest.approx(lr16 / _hit_steps(2))
    assert t.loc[("unchanged", 16), "recovery_pct"] == 0
    assert t.loc[("unchanged", 16), "own_fresh_steps"] == pytest.approx(fresh)
    wd = t.loc[("wd → 0", 4)]
    assert wd["seeds"] == "0,1"
    unch4 = _hit_steps(4)
    assert wd["recovery_pct"] == pytest.approx(100 * (unch4 - _hit_steps(2)) / (unch4 - fresh))
    assert pd.isna(wd["own_fresh_steps"]) and pd.isna(wd["ratio_vs_own_fresh"])
    assert ("wd → 0", 16) not in t.index and ("lr → 0.1", 4) not in t.index
    assert list(P.switch_table(_switch_runs()).columns[:7]) == [
        "change", "N", "seeds", "steps_fixed", "recovery_pct", "own_fresh_steps",
        "ratio_vs_own_fresh"]


def test_q3_switch_figure_and_csv(tmp_path):
    path = P.plot_q3_switch(_switch_runs(), tmp_path)
    assert path.name == "q3_switch.png" and path.exists()
    csv = pd.read_csv(tmp_path / "switch_table.csv")
    assert set(csv["change"]) == {"unchanged", "lr → 0.1", "wd → 0"}
    fig = P._draw_q3(P.switch_table(_switch_runs()))
    steps, acc = fig.axes[:2]
    # one bar per finished (change, pause): unchanged @4, wd 0 @4, unchanged @16, lr 0.1 @16
    assert len(steps.patches) == 4 and len(acc.patches) == 4
    assert "not run" in [t.get_text() for t in steps.texts]
    labels = [l.get_label() for l in steps.lines]
    assert any(l.startswith("fresh model") for l in labels)
    csv_row = csv.set_index(["change", "N"]).loc[("wd → 0", 4)]
    assert csv_row["seed_steps_mean"] == pytest.approx(csv_row["steps_fixed"], rel=1e-6)
    assert "control\n(no change)" in [t.get_text() for t in steps.get_xticklabels()]
    assert not [c for c in steps.collections
                if type(c).__name__ == "PathCollection"]  # no per-seed dots (scatter)
    assert fig._suptitle.get_text().startswith("Q3")
    P.plt.close(fig)


def test_q3_skipped_without_switch_runs(tmp_path, capsys):
    df = P._annotate(pd.concat(_full(ns=(0, 4, 16)).values()))
    t = P.switch_table(df)
    assert set(t["change"]) == {"unchanged"} and list(t["N"]) == [4, 16]
    assert P.plot_q3_switch(df, tmp_path) is None
    assert not (tmp_path / "switch_table.csv").exists()
    assert "q3_switch.png skipped" in capsys.readouterr().out


def test_q4_color_strength(tmp_path):
    c25 = REF + "_seed{}_color0.25_p1ep20"
    df = P._annotate(pd.concat(
        [_shape_run(c25.format(0) + "_N0ep", 2), _shape_run(c25.format(0) + "_N16ep", 3),
         *(_shape_run(REF + f"_seed{s}_color1.00_N{n}ep", 2 + n / 4) for s in (0, 1)
           for n in (0, 16)),
         _run(c25.format(1), "phase1", lambda e: 0.1, lambda e: 0.5)]))
    assert P.plot_q4_color_strength(df, tmp_path).name == "q4_color_strength.png"
    fig = P._draw_q4(P._q4_data(df))
    ax = fig.axes[0]
    pts = ax.lines[0]
    assert list(pts.get_xdata()) == [0.25, 1.0]
    want = [P.pair_ratio(df, P._color_setting(c))[0] for c in (0.25, 1.0)]
    assert list(pts.get_ydata()) == pytest.approx(want)
    assert [t.get_text() for t in ax.texts].count("not run") == 2
    assert any("16 color epochs" in t for t in _texts(fig))           # footnote
    assert fig._suptitle.get_text().startswith("Q4")
    P.plt.close(fig)


def test_q4_skipped_without_data(tmp_path, capsys):
    df = P._annotate(_run(REF + "_seed0_color0.25_p1ep20", "phase1", lambda e: 0.1,
                          lambda e: 0.5))
    assert P.plot_q4_color_strength(df, tmp_path) is None
    assert "q4_color_strength.png skipped" in capsys.readouterr().out


def test_main_writes_question_figures_from_a_mixed_folder(tmp_path):
    row07 = "resnet18_a1.0_lr0.01_wd0.0_bs64_seed0_color1.00"
    df = pd.concat([*_full(seeds=(0, 1), ns=(0, 4, 16)).values(),
                    _switch_runs()[COLUMNS],
                    _run(REF + "_seed0_color1.00", "phase1", lambda e: 0.1, lambda e: 0.5),
                    _run(REF + "_seed0_color0.25_p1ep20", "phase1", lambda e: 0.1,
                         lambda e: 0.5),
                    _shape_run(REF + "_seed0_color0.25_p1ep20_N0ep", 2),
                    _shape_run(REF + "_seed0_color0.25_p1ep20_N16ep", 3),
                    _shape_run(row07 + "_N0ep", 2), _shape_run(row07 + "_N16ep", 4)])
    df = df.drop_duplicates(["run_id", "phase_step", "test_set"])
    _write_logs(tmp_path, "cmnist", df[COLUMNS])
    main(["--root", str(tmp_path), "--experiment", "cmnist"])
    figs = tmp_path / "figures" / "cmnist"
    for f in ("q1_main_effect.png", "q2_settings.png", "q3_switch.png",
              "q4_color_strength.png", "switch_table.csv", "plasticity_table.csv",
              "sweep_table.csv"):
        assert (figs / f).stat().st_size > 0, f
    # switch and color-strength runs are their own settings: the main table is Ref only
    assert set(pd.read_csv(figs / "plasticity_table.csv")["setting"]) == {P.REFERENCE_SETTING}
