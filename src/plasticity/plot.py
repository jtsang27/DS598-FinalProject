"""Figures and the plasticity table, built from the per-run ``metrics.csv`` logs."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import DEFAULT_PHASE1_EPOCHS  # noqa: E402

CIFAR_SETS = ("real", "gaussian", "independent")
CMNIST_SETS = ("color_matched", "color_random", "color_conflict", "gaussian")
CHANCE = 0.1
LINESTYLES = ("-", "--", ":", "-.")
# Loss before this step is a start-up instability (lr 0.05 from step 0, no warmup), not part of
# the analysis; loss panels leave it out. Phase-2 rows are always kept (they follow the switch).
STARTUP_STEPS = 64
# Steps after the switch shown in the switch figure.
SWITCH_WINDOW = 512
STARTUP_NOTE = f"steps < {STARTUP_STEPS} not shown (start-up instability)"
_BRANCH_RE = re.compile(r"_N(\d+)ep$")
_SEED_RE = re.compile(r"_seed\d+")
# Phase-2 runs shorter than this are still running; the figures and tables leave them out.
STANDARD_EPOCHS = 20


def _setting(run_id: str) -> str:
    return _SEED_RE.sub("", _BRANCH_RE.sub("", run_id))


def _branch_n(run_id: str) -> int | None:
    m = _BRANCH_RE.search(run_id)
    return int(m.group(1)) if m else None


def load_runs(logs_root: Path, experiment_folder: str) -> pd.DataFrame:
    """Concatenate every ``<logs_root>/<folder>/<run_id>/metrics.csv``.

    Adds ``setting`` (run_id without seed / branch suffix) and ``branch_n``
    (Phase-2 branch, NaN elsewhere). Raises FileNotFoundError if none exist."""
    files = sorted((Path(logs_root) / experiment_folder).glob("*/metrics.csv"))
    if not files:
        raise FileNotFoundError(f"no metrics.csv files under {Path(logs_root) / experiment_folder}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return _annotate(df)


def _annotate(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["setting"] = df["run_id"].map(_setting)
    df["branch_n"] = df["run_id"].map(_branch_n)
    return df


def _x(steps) -> np.ndarray:
    """log2-axis position: step 0 is drawn at 0.5."""
    s = np.asarray(steps, dtype=float)
    return np.where(s == 0, 0.5, s)


def _style_log2(ax, max_step: float) -> None:
    ax.set_xscale("log", base=2)
    top = int(np.ceil(np.log2(max(max_step, 1))))
    ticks = [0.5] + [2.0 ** k for k in range(0, top + 1, max(1, top // 8))]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0"] + [f"{int(t)}" for t in ticks[1:]])
    ax.minorticks_off()
    ax.set_xlim(0.5 * 0.9, max(ticks[-1], max_step) * 1.1)


def _mean_std(df: pd.DataFrame, by: str, col: str):
    g = df.groupby(by)[col]
    mean, std, n = g.mean(), g.std(ddof=1), g.count()
    return mean.index.to_numpy(), mean.to_numpy(), std.to_numpy(), int(n.max()) if len(n) else 0


def _line(ax, df, xcol, ycol, label, color, ls="-", lw=1.5, band=True, log_x=True):
    xs, mean, std, n = _mean_std(df, xcol, ycol)
    x = _x(xs) if log_x else xs
    ax.plot(x, mean, color=color, ls=ls, lw=lw, label=label)
    if band and n > 1:
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.2, lw=0)


def _drop_startup(df: pd.DataFrame) -> pd.DataFrame:
    """Rows for loss panels: everything except pre-switch steps < STARTUP_STEPS."""
    return df[(df["phase"] == "phase2") | (df["global_step"] >= STARTUP_STEPS)]


def _log_y(ax) -> None:
    """Log y axis, unless the panel has nothing positive to draw (every run diverged)."""
    ys = [np.asarray(line.get_ydata(), dtype=float) for line in ax.lines
          if line.get_transform() == ax.transData]  # not axvline/axhline
    if any((y[np.isfinite(y)] > 0).any() for y in ys):
        ax.set_yscale("log")


def _style_loss(ax) -> None:
    _log_y(ax)
    ax.text(0.01, 0.98, STARTUP_NOTE, transform=ax.transAxes, ha="left", va="top",
            fontsize=7, color="gray")


def _save(fig, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(out, dpi=130, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out


def _colors(names):
    cyc = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    return {n: cyc[i % len(cyc)] for i, n in enumerate(names)}


def plot_cifar(df: pd.DataFrame, out: Path) -> Path:
    return _save(_draw_cifar(df), out)


def _draw_cifar(df: pd.DataFrame):
    """Accuracy and loss vs global step (log2 axis), one line per test set."""
    df = df if "setting" in df else _annotate(df)
    settings = sorted(df["setting"].unique())
    colors = _colors([t for t in CIFAR_SETS if t != "real"])
    colors["real"] = "black"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, col in zip(axes, ("acc", "loss")):
        data = df if col == "acc" else _drop_startup(df)
        for si, setting in enumerate(settings):
            ls = LINESTYLES[si % len(LINESTYLES)]
            for ts in CIFAR_SETS:
                sub = data[(data["setting"] == setting) & (data["test_set"] == ts)]
                if sub.empty:
                    continue
                label = ts if len(settings) == 1 else f"{ts} ({setting})"
                _line(ax, sub, "global_step", col, label, colors[ts], ls, band=col == "acc")
        if col == "acc":
            ax.axhline(CHANCE, color="gray", ls="--", lw=1, label="chance")
        else:
            _style_loss(ax)
        _style_log2(ax, df["global_step"].max())
        ax.set_xlabel("global step (log2; 0 drawn at 0.5)")
        ax.set_ylabel("accuracy" if col == "acc" else "loss")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    return fig


def _switch(p2: pd.DataFrame) -> float:
    return float(p2["global_step"].min())


def plot_cmnist_branch(df: pd.DataFrame, n: int, out: Path) -> Path:
    return _save(_draw_cmnist_branch(df, n), out)


def _draw_cmnist_branch(df: pd.DataFrame, n: int):
    """Phase 1 (up to the switch) then Phase 2 of branch ``n`` on the four test sets."""
    df = df if "setting" in df else _annotate(df)
    p2_all = df[(df["phase"] == "phase2") & (df["branch_n"] == n)]
    if p2_all.empty:
        raise ValueError(f"no Phase-2 rows for branch N={n}")
    settings = sorted(p2_all["setting"].unique())
    colors = _colors(CMNIST_SETS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharex=True)
    switch = _switch(p2_all)
    for si, setting in enumerate(settings):
        ls = LINESTYLES[si % len(LINESTYLES)]
        p2 = p2_all[p2_all["setting"] == setting]
        p1 = df[(df["phase"] == "phase1") & (df["setting"] == setting)
                & (df["global_step"] < _switch(p2))]
        for ts in CMNIST_SETS:
            seg = pd.concat([p1[p1["test_set"] == ts], p2[p2["test_set"] == ts]])
            if seg.empty:
                continue
            label = ts if len(settings) == 1 else f"{ts} ({setting})"
            _line(axes[0], seg, "global_step", "acc", label, colors[ts], ls)
            loss_seg = _drop_startup(seg)
            if not loss_seg.empty:
                _line(axes[1], loss_seg, "global_step", "loss", label, colors[ts], ls, band=False)
        cl = pd.concat([p1, p2])
        cl = cl[cl["test_set"] == "color_conflict"].dropna(subset=["acc_color_label"])
        if not cl.empty:
            _line(axes[0], cl, "global_step", "acc_color_label",
                  "color_conflict (color label)" if len(settings) == 1 else None,
                  colors["color_conflict"], ":", 1.0)
    for ax, name in zip(axes, ("accuracy", "loss")):
        ax.axvline(_x([switch])[0], color="gray", ls="--", lw=1, label="switch")
        _style_log2(ax, df["global_step"].max())
        ax.set_xlabel("global step (log2; 0 drawn at 0.5)")
        ax.set_ylabel(name)
        ax.grid(alpha=0.3)
    _style_loss(axes[1])
    axes[0].set_title(f"branch N = {n}")
    axes[0].legend(fontsize=8)
    return fig


def plot_cmnist_overlay(df: pd.DataFrame, out: Path) -> Path:
    return _save(_draw_cmnist_overlay(df), out)


def _draw_cmnist_overlay(df: pd.DataFrame):
    """``color_random`` accuracy vs Phase-2 step for every N (control N = 0 in black)."""
    df = df if "setting" in df else _annotate(df)
    p2 = df[(df["phase"] == "phase2") & (df["test_set"] == "color_random")]
    ns = sorted(int(n) for n in p2["branch_n"].dropna().unique())
    settings = sorted(p2["setting"].unique())
    colors = _colors([n for n in ns if n != 0])
    colors[0] = "black"
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for si, setting in enumerate(settings):
        ls = LINESTYLES[si % len(LINESTYLES)]
        for n in ns:
            sub = p2[(p2["setting"] == setting) & (p2["branch_n"] == n)]
            if sub.empty:
                continue
            name = "N=0 (control)" if n == 0 else f"N={n}"
            _line(ax, sub, "phase_step", "acc", name if len(settings) == 1
                  else f"{name} ({setting})", colors[n], ls)
    _style_log2(ax, p2["phase_step"].max() if len(p2) else 1)
    ax.set_xlabel("Phase-2 step (log2; 0 drawn at 0.5)")
    ax.set_ylabel("color_random accuracy (shape learning)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    return fig


def plot_cmnist_switch(df: pd.DataFrame, out: Path) -> Path:
    return _save(_draw_cmnist_switch(df), out)


def _draw_cmnist_switch(df: pd.DataFrame):
    """The switch, close up: training loss and color_random accuracy for the first
    SWITCH_WINDOW Phase-2 steps, one line per N (seed mean; control N = 0 in black)."""
    df = df if "setting" in df else _annotate(df)
    p2 = df[(df["phase"] == "phase2") & (df["test_set"] == "color_random")
            & (df["phase_step"] <= SWITCH_WINDOW)]
    ns = sorted(int(n) for n in p2["branch_n"].dropna().unique())
    settings = sorted(p2["setting"].unique())
    colors = _colors([n for n in ns if n != 0])
    colors[0] = "black"
    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(13, 4.5), sharex=True)
    for si, setting in enumerate(settings):
        ls = LINESTYLES[si % len(LINESTYLES)]
        for n in ns:
            sub = p2[(p2["setting"] == setting) & (p2["branch_n"] == n)]
            if sub.empty:
                continue
            name = "N=0 (control)" if n == 0 else f"N={n}"
            label = name if len(settings) == 1 else f"{name} ({setting})"
            _line(loss_ax, sub.dropna(subset=["train_loss_avg"]), "phase_step", "train_loss_avg",
                  label, colors[n], ls, band=False, log_x=False)
            _line(acc_ax, sub, "phase_step", "acc", label, colors[n], ls, log_x=False)
    _log_y(loss_ax)
    loss_ax.set_ylabel("training loss (mean since previous check)")
    loss_ax.set_title("Loss at the switch: confidently wrong, then recovery")
    acc_ax.axhline(CHANCE, color="gray", ls="--", lw=1, label="chance")
    acc_ax.set_ylabel("color_random accuracy (shape learning)")
    acc_ax.set_title("Shape accuracy after the switch")
    for ax in (loss_ax, acc_ax):
        ax.set_xlim(0, SWITCH_WINDOW)
        ax.set_xlabel("Phase-2 step (0 = switch to random colors)")
        ax.grid(alpha=0.3)
    acc_ax.legend(fontsize=8)
    return fig


def _first_reach(steps: np.ndarray, acc: np.ndarray, target: float) -> float:
    """First step where ``acc`` reaches ``target``, interpolated between checks.

    Between the last check below the target (s0, a0) and the first at or above it (s1, a1)
    the curve is taken as linear in log(step), so the answer is not limited to the check
    grid; if s0 is step 0 (log undefined) it is linear in step. NaN if never reached."""
    steps, acc = np.asarray(steps, dtype=float), np.asarray(acc, dtype=float)
    hit = np.flatnonzero(acc >= target - 1e-12)
    if not len(hit):
        return float("nan")
    i = hit[0]
    if i == 0:
        return float(steps[0])
    s0, s1, a0, a1 = steps[i - 1], steps[i], acc[i - 1], acc[i]
    frac = min(max((target - a0) / (a1 - a0), 0.0), 1.0)
    if frac >= 1.0:  # exactly on a check: no rounding from exp/log
        return float(s1)
    if s0 <= 0:
        return float(s0 + frac * (s1 - s0))
    return float(np.exp(np.log(s0) + frac * (np.log(s1) - np.log(s0))))


# ------------------------------------------------------------- baselines, simple switch
# The setting every finished run uses; the main figures show only this one, so the sweep,
# mixed-color and long runs that share logs/cmnist/ never change them.
REFERENCE = "resnet18_a1.0_lr0.05_wd0.0005_bs128"
REFERENCE_SETTING = REFERENCE + "_color1.00"
# (name, label, setting, phase): B5 is the N = 0 branch, i.e. a fresh network on random colors.
BASELINES = (
    ("B1", "color always matches", REFERENCE_SETTING, "phase1"),
    ("B2", "75% match, 25% random", REFERENCE + "_color0.75_p1ep20", "phase1"),
    ("B3", "50% match, 50% random", REFERENCE + "_color0.50_p1ep20", "phase1"),
    ("B4", "25% match, 75% random", REFERENCE + "_color0.25_p1ep20", "phase1"),
    ("B5", "random colors", REFERENCE_SETTING, "phase2"),
)
BASELINE_COLORS = {"B1": "#d1495b", "B2": "#e3953b", "B3": "#8a9a3b", "B4": "#7b5ea7",
                   "B5": "#2e6f95"}


def main_setting(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of the reference setting (or of the only Phase-2 setting, e.g. in smoke runs)."""
    if (df["setting"] == REFERENCE_SETTING).any():
        return df[df["setting"] == REFERENCE_SETTING]
    settings = df.loc[df["phase"] == "phase2", "setting"].unique()
    return df[df["setting"] == settings[0]] if len(settings) == 1 else df.iloc[0:0]


def _run_epochs(run: pd.DataFrame) -> float:
    return float(run["phase_step"].max()) / _steps_per_epoch(run)


def _cut_epochs(run: pd.DataFrame, epochs: float) -> pd.DataFrame:
    return run[run["phase_step"] <= epochs * _steps_per_epoch(run) + 1e-6]


def _common_length(p2: pd.DataFrame) -> pd.DataFrame:
    """Phase-2 runs of one setting, reduced so that no mean mixes run lengths or seeds.

    First keep the seeds that have every branch, then cut to the steps all those runs have. If
    no seed has every branch, use the seeds sharing the best set of branches (with the control
    if possible, then most branches, then most seeds) and only those branches."""
    if p2.empty:
        return p2
    seeds = p2["run_id"].str.extract(r"_seed(\d+)")[0].fillna("")
    have = {s: frozenset(g) for s, g in p2["branch_n"].groupby(seeds)}
    sets = list(have.values())
    best = max(set(sets), key=lambda b: (0 in b, len(b), sets.count(b), sorted(b)))
    keep = {s for s, b in have.items() if b >= best}
    p2 = p2[seeds.isin(keep) & p2["branch_n"].isin(best)]
    return p2[p2["phase_step"] <= p2.groupby("run_id")["phase_step"].max().min()]


def comparable(df: pd.DataFrame, max_epochs: int | None = None) -> pd.DataFrame:
    """One setting's rows, made comparable for the figures and the plasticity table.

    Phase-2 runs shorter than ``max_epochs`` (default: 20) are left out as unfinished, the rest
    are cut to ``max_epochs`` if given and then to their common steps and seeds; Phase 1 keeps
    the same seeds. If no run is that long (smoke runs), all are kept."""
    p2 = df[df["phase"] == "phase2"]
    if p2.empty:
        return df
    need = max_epochs or STANDARD_EPOCHS
    runs = {rid: g for rid, g in p2.groupby("run_id")}
    done = {rid: g for rid, g in runs.items() if _run_epochs(g) >= need - 1e-6}
    if done:
        for rid in sorted(set(runs) - set(done)):
            print(f"left out, under {need} epochs: {rid}")
        runs = done
    if max_epochs:
        runs = {rid: _cut_epochs(g, max_epochs) for rid, g in runs.items()}
    p2 = _common_length(pd.concat(runs.values()))
    seeds = set(p2["run_id"].str.extract(r"_seed(\d+)")[0])
    p1 = df[df["phase"] == "phase1"]
    p1 = p1[p1["run_id"].str.extract(r"_seed(\d+)")[0].isin(seeds)]
    return pd.concat([p1, p2])


def baseline_runs(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Shape-test rows of each baseline that has been run."""
    df = df if "setting" in df else _annotate(df)
    out = {}
    for name, _, setting, phase in BASELINES:
        sub = df[(df["setting"] == setting) & (df["phase"] == phase)
                 & (df["test_set"] == "color_random")]
        if phase == "phase2":
            sub = sub[sub["branch_n"] == 0]
        if not sub.empty:
            # B2-B5 are compared over their first 20 epochs (N = 0 may be extended to 40);
            # a seed that is still running is left out until it is as long as the others.
            sub = pd.concat([_cut_epochs(g, STANDARD_EPOCHS) for _, g in sub.groupby("run_id")])
            ends = sub.groupby("run_id")["phase_step"].transform("max")
            sub = sub[ends == ends.max()]
            out[name] = sub
    return out


def plot_baseline(df: pd.DataFrame, out: Path) -> Path:
    return _save(_draw_baseline(df), out)


def _draw_baseline(df: pd.DataFrame):
    """Training loss and shape test of fresh networks, one line per training color mix."""
    runs = baseline_runs(df)
    labels = {name: label for name, label, _, _ in BASELINES}
    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, sub in runs.items():
        color = BASELINE_COLORS[name]
        g = sub.groupby("phase_step")[["train_loss_avg", "acc"]].mean()
        loss = g.loc[g.index >= STARTUP_STEPS, "train_loss_avg"]
        acc = g.loc[g.index > 0, "acc"]
        loss_ax.plot(loss.index, loss, color=color, label=f"{name}: {labels[name]}")
        acc_ax.plot(acc.index, acc * 100, color=color)
    _log_y(loss_ax)
    loss_ax.set_title(f"Training loss (steps < {STARTUP_STEPS} not shown)")
    loss_ax.set_ylabel("loss, log scale")
    acc_ax.set_title("Shape test: digits with random colors")
    acc_ax.set_ylabel("accuracy (%)")
    acc_ax.set_ylim(0, 102)
    acc_ax.axhline(100 * CHANCE, color="gray", ls="--", lw=1)
    acc_ax.text(0.65, 0.03, "guessing = 10%", fontsize=8, color="gray",
                transform=acc_ax.transAxes)
    for ax in (loss_ax, acc_ax):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("training step")
        ax.spines[["top", "right"]].set_visible(False)
    if runs:
        loss_ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def plot_switch_simple(df: pd.DataFrame, n: int, out: Path) -> Path:
    return _save(_draw_switch_simple(df, n), out)


def _draw_switch_simple(df: pd.DataFrame, n: int):
    """Training loss and shape test vs epoch for one branch: one line each, seed mean."""
    df = df if "setting" in df else _annotate(df)
    df = df[df["test_set"] == "color_random"]
    p2 = df[(df["phase"] == "phase2") & (df["branch_n"] == n)]
    if p2.empty:
        raise ValueError(f"no Phase-2 rows for branch N={n}")
    switch = _switch(p2)
    spe = _steps_per_epoch(p2)
    p1 = df[(df["phase"] == "phase1") & (df["global_step"] <= switch)]
    a = p1.groupby("global_step")[["train_loss_avg", "acc"]].mean()
    b = p2.groupby("global_step")[["train_loss_avg", "acc"]].mean()
    loss = pd.concat([a.loc[a.index >= STARTUP_STEPS, "train_loss_avg"],
                      b["train_loss_avg"].dropna()])
    acc = pd.concat([a.loc[a.index < switch, "acc"], b["acc"]])
    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(10, 3.8))
    loss_ax.plot(loss.index / spe, loss, color="#2e6f95")
    acc_ax.plot(acc.index / spe, acc * 100, color="#e07b00")
    _log_y(loss_ax)
    lo, hi = loss_ax.get_ylim()
    loss_ax.set_ylim(lo, hi * 10)  # room for the phase names
    loss_ax.set_title(f"Training loss (steps < {STARTUP_STEPS} not shown)", fontsize=11)
    loss_ax.set_ylabel("loss, log scale")
    acc_ax.set_ylim(0, 118)
    acc_ax.set_yticks(range(0, 101, 20))
    acc_ax.set_title("Shape test: digits with random colors", fontsize=11)
    acc_ax.set_ylabel("accuracy (%)")
    acc_ax.axhline(100 * CHANCE, color="gray", ls=":", lw=1)
    acc_ax.text(0.68, 0.03, "guessing = 10%", fontsize=8, color="gray",
                transform=acc_ax.transAxes)
    end = float(b.index.max()) / spe
    for ax in (loss_ax, acc_ax):
        ax.axvline(switch / spe, color="gray", ls="--", lw=1)
        ax.set_xlim(0, end)
        ax.set_xlabel("epoch")
        ax.spines[["top", "right"]].set_visible(False)
        for x, text in ((switch / spe / 2, "trains on color"),
                        ((switch / spe + end) / 2, "trains on random colors")):
            ax.text(x, 0.95, text, transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=9, color="#444444")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------ flat loss
FLAT_WINDOW = 5  # epochs
FLAT_LOSS_CHANGE = 0.15
FLAT_ACC_POINTS = 0.5
BIG_JUMP = 2.0  # times the median over the window
SETTLED_LOSS = 0.01
_FLAT_COLUMNS = ["run_id", "phase", "rule", "judged_at_epoch", "max_loss_last5", "loss_change",
                 "acc_change_points", "train_jump", "shape_test_jump", "flat"]


def _steps_per_epoch(run: pd.DataFrame) -> int:
    r = run[run["epoch"] > 0]
    return int(round(float((r["global_step"] / r["epoch"]).median()))) if len(r) else 1


def _planned_phase1_epochs(rid: str) -> int:
    m = re.search(r"_p1ep(\d+)", rid)
    return int(m.group(1)) if m else DEFAULT_PHASE1_EPOCHS


def _half_epoch_loss(run: pd.DataFrame, spe: int) -> pd.Series:
    """Training loss of each half epoch, indexed by its last step.

    ``train_loss_avg`` covers the steps since the previous check, and power-of-two checks split
    some half epochs, so the pieces are averaged weighted by their number of steps."""
    d = run[run["phase_step"] > 0].sort_values("phase_step")
    steps = d["phase_step"].to_numpy()
    width = np.diff(np.concatenate([[0], steps]))
    ends = np.array([round(k * spe / 2) for k in range(1, int(2 * steps.max() / spe + 1e-9) + 1)])
    k = np.searchsorted(ends, steps)  # half epoch (end - 1, end] each interval belongs to
    total = np.bincount(k, weights=width * d["train_loss_avg"].to_numpy(dtype=float),
                        minlength=len(ends))[: len(ends)]
    n = np.bincount(k, weights=width, minlength=len(ends))[: len(ends)]
    with np.errstate(invalid="ignore"):  # a half epoch without a logged check is NaN
        return pd.Series(total / n, index=ends)


def flatness(run: pd.DataFrame, epochs: int | None = None) -> dict:
    """Is one run's loss flat at ``epochs`` (default: its end)? ``run``: one run's shape-test rows.

    Rule A (color always matches, before the switch): no logged training loss above
    SETTLED_LOSS in the last 5 epochs. Rule B (everything else): the last 5 epochs against the
    5 before, at the half-epoch checks: mean training loss within 15%, mean shape accuracy
    within 0.5 points, and no big jump (no training or shape-test loss above 2x its own median
    over the last 5 epochs; ``train_jump``/``shape_test_jump`` are max / median). Training loss
    is averaged per half epoch, weighted by steps. Non-finite losses and runs under 10 epochs
    (rule A: 5) are not flat; an unfinished Phase-1 run is not judged (``flat`` is None)."""
    run = run.sort_values("phase_step")
    spe = _steps_per_epoch(run)
    last = run["phase_step"].max() / spe
    end = last if epochs is None else epochs
    ep = run["phase_step"] / spe
    color = run["phase"].iloc[0] == "phase1" and "_color1.00" in run["run_id"].iloc[0]
    recent = run[(ep > end - FLAT_WINDOW) & (ep <= end)]
    res = {"run_id": run["run_id"].iloc[0], "phase": run["phase"].iloc[0],
           "rule": "A" if color else "B", "judged_at_epoch": round(float(end), 2),
           "max_loss_last5": recent["train_loss_avg"].max(),
           "loss_change": float("nan"), "acc_change_points": float("nan"),
           "train_jump": float("nan"), "shape_test_jump": float("nan"), "flat": False}
    if (epochs is None and res["phase"] == "phase1"
            and last < _planned_phase1_epochs(res["run_id"]) - 1e-6):
        res["flat"] = None
        return res
    if color:
        loss = recent["train_loss_avg"]
        res["flat"] = bool(end <= last and end >= FLAT_WINDOW and len(loss)
                           and np.isfinite(loss).all() and (loss <= SETTLED_LOSS).all())
        return res
    if end < 2 * FLAT_WINDOW or end > last + 1e-9:
        return res
    half_loss = _half_epoch_loss(run, spe)
    checks = run[run["phase_step"].isin(half_loss.index)]
    checks = checks.assign(train_loss_avg=checks["phase_step"].map(half_loss))
    ep = checks["phase_step"] / spe
    late = checks[(ep > end - FLAT_WINDOW) & (ep <= end)]
    early = checks[(ep > end - 2 * FLAT_WINDOW) & (ep <= end - FLAT_WINDOW)]
    values = pd.concat([late["train_loss_avg"], early["train_loss_avg"], late["loss"]])
    if late.empty or early.empty or not np.isfinite(values).all():
        return res
    res["loss_change"] = late["train_loss_avg"].mean() / early["train_loss_avg"].mean() - 1
    res["acc_change_points"] = 100 * (late["acc"].mean() - early["acc"].mean())
    res["train_jump"] = late["train_loss_avg"].max() / late["train_loss_avg"].median()
    res["shape_test_jump"] = late["loss"].max() / late["loss"].median()
    res["flat"] = bool(abs(res["loss_change"]) < FLAT_LOSS_CHANGE
                       and abs(res["acc_change_points"]) < FLAT_ACC_POINTS
                       and res["train_jump"] <= BIG_JUMP
                       and res["shape_test_jump"] <= BIG_JUMP)
    return res


def flatness_table(df: pd.DataFrame, epochs: int | None = None) -> pd.DataFrame:
    """One row per Colored-MNIST run at its last epoch (see ``flatness``), plus a row at 20
    epochs for rule-B runs that were trained longer."""
    d = df[(df["test_set"] == "color_random") & df["phase"].isin(["phase1", "phase2"])]
    rows = []
    for _, g in d.groupby("run_id"):
        res = flatness(g, epochs)
        if epochs is None and res["rule"] == "B" and _run_epochs(g) > STANDARD_EPOCHS:
            rows.append(flatness(g, STANDARD_EPOCHS))
        rows.append(res)
    return pd.DataFrame(rows, columns=_FLAT_COLUMNS)


# -------------------------------------------------------------------- settings table
SWEEP_ROWS = Path(__file__).resolve().parents[2] / "configs" / "sweep_rows.csv"
SWEEP_N = 16
UNSTABLE_ACC = 0.5
_SWEEP_COLUMNS = ["row", "round", "lr", "weight_decay", "batch_size", "batch_norm", "seeds",
                  "epochs",
                  "n0_final_acc", "steps_n0", "steps_n16", "ratio", "n0_flat", "n16_flat",
                  "color_settled", "unstable"]


def _unstable(run: pd.DataFrame) -> bool:
    """A NaN/inf loss anywhere, or (after the switch) final shape accuracy below 50%."""
    trained = run[run["phase_step"] > 0]
    if not np.isfinite(trained[["loss", "train_loss_avg"]].to_numpy(dtype=float)).all():
        return True
    return bool(run["phase"].iloc[0] == "phase2" and run["acc"].iloc[-1] < UNSTABLE_ACC)


def load_sweep_rows(path: Path = SWEEP_ROWS) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"row": str})


def _row_setting(r) -> str:
    """Run-id stem (no seed / branch) of one row of configs/sweep_rows.csv."""
    return (f"resnet18_a1.0_lr{float(r.lr)}_wd{float(r.weight_decay)}"
            f"_bs{int(r.batch_size)}_color1.00" + ("" if r.batch_norm == "on" else "_nobn"))


def sweep_table(df: pd.DataFrame, rows: pd.DataFrame,
                max_epochs: int | None = None) -> pd.DataFrame:
    """Settings table: N = 16 against its own N = 0, over the seeds that have both.

    Rows that have not been run (or lack either branch) keep blank results, and an unstable
    N = 0 gives a blank ratio, because its low accuracy would make the target meaningless.
    Runs under 20 epochs (or under ``max_epochs``) count as not run; ``epochs`` is the length
    all of a row's runs share, which is where accuracy, ratio and flatness are measured."""
    df = df if "setting" in df else _annotate(df)
    df = df[df["test_set"] == "color_random"].sort_values(["run_id", "phase_step"])
    out = []
    for r in rows.itertuples():
        setting = _row_setting(r)
        sdf = df[df["setting"] == setting]
        rec = {c: None for c in _SWEEP_COLUMNS}
        rec.update(row=r.row, round=r.round, lr=r.lr, weight_decay=r.weight_decay,
                   batch_size=r.batch_size, batch_norm=r.batch_norm)
        out.append(rec)
        p1 = [g for _, g in sdf[sdf["phase"] == "phase1"].groupby("run_id")]
        p2 = sdf[sdf["phase"] == "phase2"]
        branch = {n: {g["run_id"].iloc[0].replace(f"_N{n}ep", ""): g for _, g in
                      p2[p2["branch_n"] == n].groupby("run_id")
                      if _run_epochs(g) >= (max_epochs or STANDARD_EPOCHS) - 1e-6}
                  for n in (0, SWEEP_N)}
        runs = p1 + list(branch[0].values()) + list(branch[SWEEP_N].values())
        if max_epochs:  # judged at max_epochs: what happens later does not count
            runs = p1 + [_cut_epochs(g, max_epochs) for b in branch.values() for g in b.values()]
        if runs:
            rec["unstable"] = any(_unstable(g) for g in runs)
        if p1:
            settled = [flatness(g)["flat"] for g in p1]
            rec["color_settled"] = None if None in settled else all(settled)
        seeds = sorted(set(branch[0]) & set(branch[SWEEP_N]))
        if not seeds:
            continue
        n0 = [branch[0][s] for s in seeds]
        n16 = [branch[SWEEP_N][s] for s in seeds]
        epochs = max_epochs or min(_run_epochs(g) for g in n0 + n16)
        n0, n16 = ([_cut_epochs(g, epochs) for g in gs] for gs in (n0, n16))
        rec["seeds"], rec["epochs"] = len(seeds), round(epochs, 2)
        rec["n0_final_acc"] = float(np.mean([g["acc"].iloc[-1] for g in n0]))
        rec["n0_flat"] = all(flatness(g)["flat"] for g in n0)
        rec["n16_flat"] = all(flatness(g)["flat"] for g in n16)
        if any(_unstable(g) for g in n0):
            continue
        table = plasticity_table(pd.concat(n0 + n16)).set_index("branch_n")
        rec["steps_n0"] = table.loc[0, "steps_to_target"]
        rec["steps_n16"] = table.loc[SWEEP_N, "steps_to_target"]
        rec["ratio"] = table.loc[SWEEP_N, "ratio"]
    return pd.DataFrame(out, columns=_SWEEP_COLUMNS)


SWEEP_FIG_COLS = 4


def _sweep_curves(df: pd.DataFrame, rows: pd.DataFrame) -> list:
    """(row, phase-2 shape-test rows of N = 0 and N = 16) for every row with both, each cut to
    the 20-epoch length the settings table uses, over the seeds that have both branches."""
    df = df if "setting" in df else _annotate(df)
    df = df[(df["test_set"] == "color_random") & (df["phase"] == "phase2")]
    out = []
    for r in rows.itertuples():
        p2 = df[(df["setting"] == _row_setting(r)) & df["branch_n"].isin([0, SWEEP_N])]
        done = [_cut_epochs(g, STANDARD_EPOCHS) for _, g in p2.groupby("run_id")
                if _run_epochs(g) >= STANDARD_EPOCHS - 1e-6]
        if done:
            p2 = _common_length(pd.concat(done))
            if set(p2["branch_n"]) == {0, SWEEP_N}:
                out.append((r, p2))
    return out


def plot_sweep_rows(df: pd.DataFrame, rows: pd.DataFrame, out_dir: Path) -> list[Path]:
    """One panel per settings row that has N = 0 and N = 16: ``sweep_shape.png`` (shape-test
    accuracy after the switch) and ``sweep_loss.png`` (training loss after the switch).
    Empty list if no row has both yet."""
    curves = _sweep_curves(df, rows)
    if not curves:
        return []
    ratios = sweep_table(df, rows, STANDARD_EPOCHS).set_index("row")["ratio"]
    paths = []
    for name, col in (("sweep_shape.png", "acc"), ("sweep_loss.png", "train_loss_avg")):
        paths.append(_save(_draw_sweep_rows(curves, ratios, col), Path(out_dir) / name))
    return paths


def _draw_sweep_rows(curves: list, ratios: pd.Series, col: str):
    ncols = min(SWEEP_FIG_COLS, len(curves))
    nrows = -(-len(curves) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.0 * nrows), squeeze=False)
    for ax, (r, p2) in zip(axes.flat, curves):
        for n, color, label in ((0, "black", "N = 0 (fresh)"), (SWEEP_N, "#7b5ea7", f"N = {SWEEP_N}")):
            sub = p2[p2["branch_n"] == n].dropna(subset=[col])
            if col == "acc":
                sub = sub.assign(acc=sub["acc"] * 100)
            _line(ax, sub, "phase_step", col, label, color)
        _style_log2(ax, p2["phase_step"].max())
        ticks = [t for t in ax.get_xticks() if t == 0.5 or np.log2(t) % 2 == 0]  # 0, 1, 4, 16..
        ax.set_xticks(ticks)
        ax.set_xticklabels(["0"] + [f"{int(t)}" for t in ticks[1:]])
        ratio = ratios.get(r.row)
        bn = "" if r.batch_norm == "on" else ", BN off"
        ax.set_title(f"Row {r.row}: lr {r.lr}, wd {r.weight_decay}, batch {r.batch_size}{bn}\n"
                     + (f"ratio {ratio:.2f}" if pd.notna(ratio) else "ratio: none"), fontsize=9)
        if col == "acc":
            ax.set_ylim(0, 105)
            ax.axhline(100 * CHANCE, color="gray", ls=":", lw=1)
        else:
            _log_y(ax)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(curves):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("shape test accuracy (%)" if col == "acc" else "training loss, log scale")
    for ax in axes[-1, :]:
        ax.set_xlabel("steps after the switch (log2)")
    axes.flat[0].legend(fontsize=7)
    what = "Shape test" if col == "acc" else "Training loss"
    fig.suptitle(f"{what} after the switch, per settings row ({STANDARD_EPOCHS} shape epochs)",
                 fontsize=11)
    fig.tight_layout()
    return fig


def plasticity_table(df: pd.DataFrame, target_frac: float = 0.9) -> pd.DataFrame:
    """Steps for each branch to reach ``target_frac`` x the control's final color_random acc.

    Within a setting, only the steps and seeds that all its runs share are used."""
    df = df if "setting" in df else _annotate(df)
    p2 = df[(df["phase"] == "phase2") & (df["test_set"] == "color_random")]
    for setting, g in p2.groupby("setting"):
        if not (g["branch_n"] == 0).any():
            raise ValueError(f"no N=0 control run for setting {setting!r}")
    if not p2.empty:
        p2 = pd.concat([_common_length(g) for _, g in p2.groupby("setting")])
    curves = (p2.groupby(["setting", "branch_n", "phase_step"])["acc"].mean()
              .reset_index().sort_values("phase_step"))
    rows = []
    for setting, sdf in curves.groupby("setting"):
        ctrl = sdf[sdf["branch_n"] == 0]
        target = target_frac * float(ctrl["acc"].iloc[-1])
        control_steps = _first_reach(ctrl["phase_step"].to_numpy(), ctrl["acc"].to_numpy(), target)
        for n, g in sdf.groupby("branch_n"):
            steps = _first_reach(g["phase_step"].to_numpy(), g["acc"].to_numpy(), target)
            ratio = (steps / control_steps
                     if control_steps and not np.isnan(control_steps) else float("nan"))
            rows.append({"setting": setting, "branch_n": int(n), "steps_to_target": steps,
                         "control_steps": control_steps, "ratio": ratio,
                         "reached": not np.isnan(steps), "target_acc": target})
    return pd.DataFrame(rows, columns=["setting", "branch_n", "steps_to_target", "control_steps",
                                       "ratio", "reached", "target_acc"])


# ---------------------------------------------------- one figure per proposal question
# Every number here is measured after STANDARD_EPOCHS (20) shape epochs: longer runs are cut,
# shorter ones are still running and left out. Each figure is skipped (None) without its data.
RATIO_NOTE = ("ratio = steps to 90% of the fresh model's final shape accuracy, "
              f"N = {SWEEP_N} ÷ N = 0 (above 1: color slowed shape learning); "
              f"{STANDARD_EPOCHS} shape epochs")
Q1_NS = (1, 2, 4, 8, 16)
Q2_LRS = (0.001, 0.01, 0.1)
Q2_WDS = (0.0, 1e-4, 1e-3)
Q2_BATCHES = (64, 256)
ALPHAS = (0.5, 1.0, 2.0)
# (label, run-id suffix of the Phase-2 override; see config.run_id)
SWITCH_CHANGES = (("unchanged", ""), ("lr → 0.1", "_p2lr0.1"), ("wd → 5e-3", "_p2wd0.005"),
                  ("lr → 0.01", "_p2lr0.01"), ("wd → 0", "_p2wd0.0"))
SWITCH_NS = (4, 16)
# figure labels for SWITCH_CHANGES (the tables keep the short names)
Q3_LABELS = {"unchanged": "control\n(no change)"}
SWITCH_COLORS = {4: "#e3953b", 16: "#7b5ea7"}
COLOR_STRENGTHS = (0.25, 0.5, 0.75, 1.0)
_SWITCH_COLUMNS = ["change", "N", "seeds", "steps_fixed", "recovery_pct", "own_fresh_steps",
                   "ratio_vs_own_fresh", "target_acc", "ref_fresh_steps", "unchanged_steps",
                   "seed_steps", "seed_steps_mean", "seed_steps_sd", "seed_final_acc",
                   "ref_fresh_seed_mean"]


def _seed_of(run_id: str) -> int:
    m = re.search(r"_seed(\d+)", run_id)
    return int(m.group(1)) if m else -1


def _finished_runs(df: pd.DataFrame, setting: str, ns) -> dict:
    """{(seed, N): shape-test rows} of ``setting``'s Phase-2 runs at branches ``ns`` that have
    reached STANDARD_EPOCHS, each cut to that length."""
    d = df[(df["setting"] == setting) & (df["phase"] == "phase2")
           & (df["test_set"] == "color_random") & df["branch_n"].isin(list(ns))]
    out = {}
    for rid, g in d.groupby("run_id"):
        if _run_epochs(g) >= STANDARD_EPOCHS - 1e-6:
            out[_seed_of(rid), int(g["branch_n"].iloc[0])] = _cut_epochs(
                g.sort_values("phase_step"), STANDARD_EPOCHS)
    return out


def _both(runs: dict, n: int, m: int = 0) -> list[int]:
    return sorted({s for s, b in runs if b == m} & {s for s, b in runs if b == n})


def _mean_curve(runs: list) -> tuple[np.ndarray, np.ndarray]:
    """Seed-mean accuracy at the steps every run has."""
    g = pd.concat(runs).groupby("phase_step")["acc"].agg(["mean", "count"])
    g = g[g["count"] == len(runs)]
    return g.index.to_numpy(dtype=float), g["mean"].to_numpy(dtype=float)


def _reach(runs: list, target: float) -> float:
    return _first_reach(*_mean_curve(runs), target)


def pair_ratio(df: pd.DataFrame, setting: str, n: int = SWEEP_N) -> tuple[float, list[int]]:
    """(ratio of N = ``n`` against N = 0 of the same setting, seeds used), over the seeds that
    have both finished. NaN ratio if no seed has both or a fresh run is unstable."""
    df = df if "setting" in df else _annotate(df)
    runs = _finished_runs(df, setting, (0, n))
    seeds = _both(runs, n)
    if not seeds:
        return float("nan"), []
    n0 = [runs[s, 0] for s in seeds]
    if any(_unstable(g) for g in n0):
        return float("nan"), seeds
    t = plasticity_table(pd.concat(n0 + [runs[s, n] for s in seeds])).set_index("branch_n")
    return float(t.loc[n, "ratio"]), seeds


def _seeds_text(seeds) -> str:
    return ",".join(str(s) for s in seeds)


def _skip(name: str, why: str) -> None:
    print(f"{name} skipped: {why}")


# Q1 -----------------------------------------------------------------------------------
def plot_q1_main_effect(df: pd.DataFrame, out_dir: Path) -> Path | None:
    """Ref: shape test after the switch, fresh (N = 0) vs 16 color epochs, and ratio vs N."""
    df = df if "setting" in df else _annotate(df)
    if not _both(_finished_runs(df, REFERENCE_SETTING, (0, SWEEP_N)), SWEEP_N):
        _skip("q1_main_effect.png", f"no finished Ref N = 0 and N = {SWEEP_N} runs")
        return None
    return _save(_draw_q1(df), Path(out_dir) / "q1_main_effect.png")


def _draw_q1(df: pd.DataFrame):
    runs = _finished_runs(df, REFERENCE_SETTING, (0,) + Q1_NS)
    seeds = _both(runs, SWEEP_N)
    fig, (curve_ax, ratio_ax) = plt.subplots(1, 2, figsize=(12, 4.4))
    for n, color, label in ((0, "black", "N = 0 (fresh)"),
                            (SWEEP_N, "#7b5ea7", f"N = {SWEEP_N} color epochs")):
        sub = pd.concat([runs[s, n] for s in seeds])
        _line(curve_ax, sub.assign(acc=sub["acc"] * 100), "phase_step", "acc", label, color)
    _style_log2(curve_ax, max(g["phase_step"].max() for g in runs.values()))
    ticks = [t for t in curve_ax.get_xticks() if t == 0.5 or np.log2(t) % 2 == 0]  # 0, 1, 4..
    curve_ax.set_xticks(ticks)
    curve_ax.set_xticklabels(["0"] + [f"{int(t)}" for t in ticks[1:]])
    curve_ax.axhline(100 * CHANCE, color="gray", ls=":", lw=1)
    curve_ax.set_ylim(0, 102)
    curve_ax.set_xlabel("steps after the switch (log2; 0 drawn at 0.5)")
    curve_ax.set_ylabel("shape-test accuracy (%), random colors")
    curve_ax.set_title(f"Ref, seeds {_seeds_text(seeds)}: mean ± 1 std", fontsize=10)
    curve_ax.legend(fontsize=8, loc="lower right")
    table = plasticity_table(pd.concat(runs.values())).set_index("branch_n")
    ns = [n for n in Q1_NS if n in table.index]
    ratio_ax.plot(ns, [table.loc[n, "ratio"] for n in ns], "o-", color="#7b5ea7",
                  label="mean curve")
    xs, ys = [], []
    for s in sorted({s for s, b in runs if b == 0}):
        one = {k: g for k, g in runs.items() if k[0] == s}
        t = plasticity_table(pd.concat(one.values())).set_index("branch_n")
        for n in ns:
            if n in t.index:
                xs.append(n)
                ys.append(t.loc[n, "ratio"])
    ratio_ax.plot(xs, ys, ".", color="gray", alpha=0.6, label="single seeds")
    ratio_ax.axhline(1, color="black", ls="--", lw=1, label="no slowdown")
    ratio_ax.set_xscale("log", base=2)
    ratio_ax.set_xticks(list(Q1_NS))
    ratio_ax.set_xticklabels([str(n) for n in Q1_NS])
    ratio_ax.minorticks_off()
    ratio_ax.set_xlabel("color epochs N before the switch")
    ratio_ax.set_ylabel("ratio (steps vs fresh)")
    ratio_ax.set_title("Slowdown vs color-training length", fontsize=10)
    ratio_ax.legend(fontsize=8)
    for ax in (curve_ax, ratio_ax):
        ax.grid(alpha=0.3)
    fig.suptitle("Q1: Does training on color first slow later shape learning?", fontsize=12)
    fig.text(0.5, -0.01, RATIO_NOTE.replace(f"N = {SWEEP_N} ÷", "N ÷"),
             ha="center", fontsize=8, color="#444444")
    fig.tight_layout()
    return fig


# Q2 -----------------------------------------------------------------------------------
def _alpha_setting(alpha: float) -> str:
    return f"resnet18_a{float(alpha)}_lr0.05_wd0.0005_bs128_color1.00"


def _q2_data(df: pd.DataFrame, rows: pd.DataFrame):
    """({batch: (ratio grid lr x wd, seeds grid)}, {alpha: (ratio, seeds)})."""
    df = df if "setting" in df else _annotate(df)
    sweep = sweep_table(df, rows, STANDARD_EPOCHS) if len(rows) else pd.DataFrame()
    grids = {bs: (np.full((len(Q2_LRS), len(Q2_WDS)), np.nan),
                  np.zeros((len(Q2_LRS), len(Q2_WDS)), dtype=int)) for bs in Q2_BATCHES}
    for r in sweep.itertuples():
        if r.batch_norm != "on" or int(r.batch_size) not in grids:
            continue
        i = [k for k, v in enumerate(Q2_LRS) if np.isclose(v, float(r.lr))]
        j = [k for k, v in enumerate(Q2_WDS) if np.isclose(v, float(r.weight_decay))]
        if i and j and pd.notna(r.ratio):
            grids[int(r.batch_size)][0][i[0], j[0]] = float(r.ratio)
            grids[int(r.batch_size)][1][i[0], j[0]] = int(r.seeds)
    alpha = {a: pair_ratio(df, _alpha_setting(a)) for a in ALPHAS}
    return grids, alpha


def plot_q2_settings(df: pd.DataFrame, out_dir: Path, rows: pd.DataFrame | None = None
                     ) -> Path | None:
    """Ratio heat map lr x weight decay per batch size (settings rows), plus alpha bars."""
    if rows is None:
        rows = load_sweep_rows() if SWEEP_ROWS.exists() else pd.DataFrame()
    grids, alpha = _q2_data(df, rows)
    if (all(np.isnan(g).all() for g, _ in grids.values())
            and all(np.isnan(r) for r, _ in alpha.values())):
        _skip("q2_settings.png", "no settings row or alpha run has both N = 0 and N = 16")
        return None
    return _save(_draw_q2(grids, alpha), Path(out_dir) / "q2_settings.png")


def _ratio_norm(values):
    """Diverging norm on log2(ratio), centered at ratio 1, symmetric, at least 1/4 .. 4."""
    from matplotlib.colors import TwoSlopeNorm
    v = np.log2(np.asarray([x for x in values if np.isfinite(x) and x > 0], dtype=float))
    lim = max(2.0, float(np.ceil(np.abs(v).max())) if len(v) else 2.0)
    return TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim), lim


def _draw_q2(grids: dict, alpha: dict):
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#eeeeee")
    everything = [x for g, _ in grids.values() for x in g.ravel()] + [r for r, _ in alpha.values()]
    norm, lim = _ratio_norm(everything)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, 0.85]})
    im = None
    for ax, bs in zip(axes[:2], Q2_BATCHES):
        ratio, seeds = grids[bs]
        with np.errstate(divide="ignore", invalid="ignore"):
            logr = np.ma.masked_invalid(np.log2(ratio))
        im = ax.imshow(logr, cmap=cmap, norm=norm)
        for i in range(len(Q2_LRS)):
            for j in range(len(Q2_WDS)):
                if np.isfinite(ratio[i, j]):
                    dark = abs(np.log2(ratio[i, j])) > 0.6 * lim
                    ax.text(j, i, f"{ratio[i, j]:.2f}\n{seeds[i, j]} seed"
                            + ("s" if seeds[i, j] != 1 else ""), ha="center", va="center",
                            fontsize=10, color="white" if dark else "black")
                else:
                    ax.text(j, i, "not run", ha="center", va="center", fontsize=8,
                            color="gray")
        ax.set_xticks(range(len(Q2_WDS)))
        ax.set_xticklabels(["0", "1e-4", "1e-3"])
        ax.set_yticks(range(len(Q2_LRS)))
        ax.set_yticklabels([str(v) for v in Q2_LRS])
        ax.set_xlabel("weight decay")
        ax.set_ylabel("learning rate")
        ax.set_title(f"batch size {bs}", fontsize=10)
    ticks = [t for t in range(-int(lim), int(lim) + 1)]
    cb = fig.colorbar(im, ax=list(axes[:2]), ticks=ticks, shrink=0.85, pad=0.02)
    cb.ax.set_yticklabels([f"{2.0 ** t:g}" for t in ticks])
    cb.set_label("ratio (log scale; red = color slowed shape learning)")
    ax = axes[2]
    for k, a in enumerate(ALPHAS):
        r, seeds = alpha[a]
        if np.isfinite(r):
            ax.bar(k, r, color=cmap(norm(np.log2(r))), edgecolor="black", lw=0.6)
            ax.text(k, r, f"{r:.2f}\n{len(seeds)} seed" + ("s" if len(seeds) != 1 else ""),
                    ha="center", va="bottom", fontsize=9)
        else:
            ax.bar(k, 0, color="none", edgecolor="gray", ls="--")
            ax.text(k, 0.05, "not run", ha="center", va="bottom", fontsize=9, color="gray")
    ax.axhline(1, color="black", ls="--", lw=1)
    ax.set_xticks(range(len(ALPHAS)))
    ax.set_xticklabels([f"α = {a:g}" + (" (Ref)" if a == 1.0 else "") for a in ALPHAS])
    top = max([r for r, _ in alpha.values() if np.isfinite(r)] + [1.0])
    ax.set_ylim(0, top * 1.3)
    ax.set_ylabel("ratio")
    ax.set_title("initial weight scale α (Ref: lr 0.05, wd 5e-4, batch 128)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Q2: Do learning rate, weight decay and α (initial weight scale) change "
                 "the slowdown?", fontsize=12)
    fig.text(0.5, -0.03, RATIO_NOTE + "; same settings before and after the switch",
             ha="center", fontsize=8, color="#444444")
    return fig


# Q3 -----------------------------------------------------------------------------------
def switch_table(df: pd.DataFrame, target_frac: float = 0.9) -> pd.DataFrame:
    """Switch runs on Ref (one setting changed for the shape phase), per change and pause N.

    At each N, only seeds that have every run compared there (Ref fresh N = 0, unchanged at N,
    each change at N) are used, all cut to 20 shape epochs. Fixed target = ``target_frac`` x
    final shape accuracy of the Ref fresh mean curve; steps = first reach of a mean curve.
    recovery % = 100 x (unchanged - steps) / (unchanged - Ref fresh). Own fresh = N = 0 with the
    new setting, judged against its own target (the standard ratio); blank unless every seed
    used has it. A pause with no finished change yet keeps its "unchanged" row.

    Per-seed columns (the steadier read, since one mean curve moves a lot as seeds are added):
    each seed's run against its own target, ``target_frac`` x that seed's Ref fresh final
    accuracy; ``seed_steps`` lists them (seed order), with their mean and SD, and
    ``seed_final_acc`` is the mean final shape accuracy."""
    df = df if "setting" in df else _annotate(df)
    fresh = {s: g for (s, _), g in _finished_runs(df, REFERENCE_SETTING, (0,)).items()}
    rows = []
    for n in SWITCH_NS:
        groups = []
        for name, suffix in SWITCH_CHANGES:
            runs = {s: g for (s, _), g in
                    _finished_runs(df, REFERENCE_SETTING + suffix, (n,)).items()}
            if runs:
                groups.append((name, suffix, runs))
        if not groups:
            continue
        if groups[0][1] != "":
            print(f"switch table: no finished unchanged run at N = {n}; skipped")
            continue
        seeds = set(fresh)
        for _, _, runs in groups:
            seeds &= set(runs)
        seeds = sorted(seeds)
        if not seeds:
            print(f"switch table: no seed has every run at N = {n}; skipped")
            continue
        target = target_frac * _mean_curve([fresh[s] for s in seeds])[1][-1]
        fresh_steps = _reach([fresh[s] for s in seeds], target)
        unchanged = _reach([groups[0][2][s] for s in seeds], target)
        for name, suffix, runs in groups:
            curves = [runs[s] for s in seeds]
            steps = _reach(curves, target)
            gap = unchanged - fresh_steps
            recovery = 100 * (unchanged - steps) / gap if gap and np.isfinite(gap) else np.nan
            own = (fresh if not suffix else
                   {s: g for (s, _), g in
                    _finished_runs(df, REFERENCE_SETTING + suffix, (0,)).items()})
            own_steps = own_ratio = np.nan
            if all(s in own for s in seeds):
                own_target = target_frac * _mean_curve([own[s] for s in seeds])[1][-1]
                own_steps = _reach([own[s] for s in seeds], own_target)
                if own_steps and np.isfinite(own_steps):
                    own_ratio = _reach(curves, own_target) / own_steps
            fresh_seed = np.mean([_first_reach(fresh[s]["phase_step"].to_numpy(),
                                               fresh[s]["acc"].to_numpy(),
                                               target_frac * fresh[s]["acc"].iloc[-1])
                                  for s in seeds])
            per_seed = np.array([_first_reach(runs[s]["phase_step"].to_numpy(),
                                              runs[s]["acc"].to_numpy(),
                                              target_frac * fresh[s]["acc"].iloc[-1])
                                 for s in seeds], dtype=float)
            rows.append({"change": name, "N": n, "seeds": _seeds_text(seeds),
                         "steps_fixed": steps, "recovery_pct": recovery,
                         "own_fresh_steps": own_steps, "ratio_vs_own_fresh": own_ratio,
                         "target_acc": target, "ref_fresh_steps": fresh_steps,
                         "unchanged_steps": unchanged,
                         "seed_steps": " ".join(f"{v:.0f}" for v in per_seed),
                         "seed_steps_mean": float(np.nanmean(per_seed)),
                         "seed_steps_sd": (float(np.nanstd(per_seed, ddof=1))
                                           if len(per_seed) > 1 else float("nan")),
                         "seed_final_acc": float(np.mean([runs[s]["acc"].iloc[-1]
                                                          for s in seeds])),
                         "ref_fresh_seed_mean": float(fresh_seed)})
    return pd.DataFrame(rows, columns=_SWITCH_COLUMNS)


def plot_q3_switch(df: pd.DataFrame, out_dir: Path) -> Path | None:
    """Recovery % and steps to the fixed target for each change at the switch, N = 4 and 16;
    also writes ``switch_table.csv``."""
    table = switch_table(df)
    if not (table["change"] != "unchanged").any():
        _skip("q3_switch.png", "no finished switch run (Ref with a Phase-2 override) at "
              f"N = {' or '.join(map(str, SWITCH_NS))} with its controls")
        return None
    table.to_csv(Path(out_dir) / "switch_table.csv", index=False)
    print(table.to_string(index=False))
    return _save(_draw_q3(table), Path(out_dir) / "q3_switch.png")


def _draw_q3(table: pd.DataFrame):
    """A: steps to the target per seed (bar = mean over seeds, line = 1 SD), every change and
    both pauses, with the fresh-model level; the "unchanged" runs are drawn as the hatched
    "control (no change)" bars. B: final shape accuracy."""
    t = table.set_index(["change", "N"])
    names = [name for name, _ in SWITCH_CHANGES]
    fig, (steps_ax, acc_ax) = plt.subplots(1, 2, figsize=(14, 4.8),
                                           gridspec_kw={"width_ratios": [5, 3]})
    width = 0.38
    seeds = {n: t.xs(n, level="N")["seeds"].iloc[0] for n in SWITCH_NS
             if n in t.index.get_level_values("N")}
    for j, n in enumerate(SWITCH_NS):
        label = f"pause at epoch {n}" + (f" (seeds {seeds[n]})" if n in seeds else "")
        labelled = False  # put the legend entry on a plain (not hatched) bar
        for i, name in enumerate(names):
            x = i + (j - 0.5) * width
            if (name, n) not in t.index:
                steps_ax.text(x, 0, "not run", ha="center", va="bottom", fontsize=7,
                              color="gray", rotation=90)
                continue
            row = t.loc[(name, n)]
            m, sd = row["seed_steps_mean"], row["seed_steps_sd"]
            hatch = "//" if name == "unchanged" else None  # the control
            leg = None
            if hatch is None and not labelled:
                leg, labelled = label, True
            steps_ax.bar(x, m, width, color=SWITCH_COLORS[n], edgecolor="black", lw=0.5,
                         hatch=hatch, yerr=sd if np.isfinite(sd) else None, capsize=3,
                         label=leg)
            steps_ax.text(x, m + (sd if np.isfinite(sd) else 0) + 3, f"{m:.0f}",
                          ha="center", va="bottom", fontsize=8)
            acc_ax.bar(x, 100 * row["seed_final_acc"], width, color=SWITCH_COLORS[n],
                       edgecolor="black", lw=0.5, hatch=hatch, label=leg)
    ref = float(table["ref_fresh_seed_mean"].iloc[0]) if len(table) else float("nan")
    if np.isfinite(ref):
        steps_ax.axhline(ref, color="black", ls="--", lw=1,
                         label=f"fresh model (no color phase): {ref:.0f}")
    for ax in (steps_ax, acc_ax):
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([Q3_LABELS.get(name, name) for name in names])
        ax.spines[["top", "right"]].set_visible(False)
    hi = np.nanmax((t["seed_steps_mean"] + t["seed_steps_sd"].fillna(0)).to_numpy(dtype=float))
    steps_ax.set_ylim(0, hi * 1.3)
    steps_ax.set_ylabel("steps to 90% of the fresh model's final accuracy")
    steps_ax.set_title("A. Steps to learn shape after the switch (lower = faster)", fontsize=10)
    steps_ax.legend(fontsize=8, loc="upper left")
    acc_ax.set_ylim(85, 100)
    acc_ax.set_ylabel("final shape accuracy (%)")
    acc_ax.set_title("B. Final shape accuracy after 20 epochs", fontsize=10)
    fig.suptitle("Q3: Can changing a setting at the switch undo the slowdown? "
                 "Does an earlier pause recover more?", fontsize=12)
    fig.text(0.5, -0.04, "Ref color phase (lr 0.05, wd 5e-4, batch 128); one setting changed "
             f"for the shape phase, {STANDARD_EPOCHS} shape epochs. Each seed is judged against "
             "90% of its own fresh model's final shape accuracy.\nControl = the colour-trained model "
             "switched with its original settings. Bar = mean over 5 seeds, line = ±1 SD. "
             "A change helps only if its bar is clearly below the control at the same pause.", ha="center", fontsize=8, color="#444444")
    fig.tight_layout()
    return fig


# Q4 -----------------------------------------------------------------------------------
def _color_setting(c: float) -> str:
    return REFERENCE_SETTING if c == 1.0 else f"{REFERENCE}_color{c:.2f}_p1ep20"


def _q4_data(df: pd.DataFrame) -> dict:
    df = df if "setting" in df else _annotate(df)
    return {c: pair_ratio(df, _color_setting(c)) for c in COLOR_STRENGTHS}


def plot_q4_color_strength(df: pd.DataFrame, out_dir: Path) -> Path | None:
    """Ratio (N = 16 vs N = 0 of the same color strength) vs color strength."""
    data = _q4_data(df)
    if all(np.isnan(r) for r, _ in data.values()):
        _skip("q4_color_strength.png", "no color strength has both N = 0 and N = 16")
        return None
    return _save(_draw_q4(data), Path(out_dir) / "q4_color_strength.png")


def _draw_q4(data: dict):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    have = [c for c in COLOR_STRENGTHS if np.isfinite(data[c][0])]
    ax.plot(have, [data[c][0] for c in have], "o-", color="#7b5ea7", ms=7)
    for c in COLOR_STRENGTHS:
        r, seeds = data[c]
        if np.isfinite(r):
            n_seeds = f"{len(seeds)} seed" + ("s" if len(seeds) != 1 else "")
            # ratio 0: the colour-trained model is already at the target when the shape phase
            # starts (it learned shape during the colour phase), so no steps are needed
            label = (f"0: already learned\n({n_seeds})" if r == 0
                     else f"{r:.2f} ({n_seeds})")
            ax.annotate(label,
                        (c, r), textcoords="offset points", xytext=(0, 8), ha="center",
                        fontsize=9)
        else:
            ax.text(c, 0.05, "not run", ha="center", va="bottom", fontsize=9, color="gray",
                    transform=ax.get_xaxis_transform())
    ax.axhline(1, color="black", ls="--", lw=1, label="no slowdown")
    ax.set_xticks(list(COLOR_STRENGTHS))
    ax.set_xticklabels([f"{c:g}" + ("\n(Ref)" if c == 1.0 else "") for c in COLOR_STRENGTHS])
    ax.set_xlim(0.1, 1.1)
    ax.set_ylim(0, max([data[c][0] for c in have] + [1.0]) * 1.3)
    ax.set_xlabel("color strength: share of color-phase images whose color gives the label")
    ax.set_ylabel(f"ratio (N = {SWEEP_N} vs N = 0)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Q4: Does a weaker color cue slow shape learning less?", fontsize=12)
    fig.text(0.5, -0.06, "Color strength 1.0 is Ref: 16 color epochs. 0.25–0.75: color "
             "phases of 20 epochs, branched at epoch 16. 0 = shape already learned at the switch.\nEach ratio uses the N = 0 of "
             f"its own color strength; {STANDARD_EPOCHS} shape epochs, shape test on random "
             "colors.", ha="center", fontsize=8, color="#444444")
    fig.tight_layout()
    return fig


def question_figures(df: pd.DataFrame, fig_dir: Path) -> list[Path]:
    """The four question figures that have data (see doc/experiment-design.md)."""
    out = []
    for fn in (plot_q1_main_effect, plot_q2_settings, plot_q3_switch, plot_q4_color_strength):
        path = fn(df, fig_dir)
        if path is not None:
            print(path)
            out.append(path)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Plot training curves and the plasticity table.")
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--experiment", required=True, choices=("cifar_fresh", "cmnist"))
    ap.add_argument("--max-phase2-epochs", type=int, default=None,
                    help="judge Phase 2 at this many epochs and write only the tables, with an "
                         "_<E>ep suffix (20 reproduces the first round after the extension)")
    args = ap.parse_args(argv)
    try:
        df = load_runs(args.root / "logs", args.experiment)
    except FileNotFoundError as e:
        print(f"error: no metrics files found ({e})", file=sys.stderr)
        sys.exit(1)
    fig_dir = args.root / "figures" / args.experiment
    if args.experiment == "cifar_fresh":
        print(plot_cifar(df, fig_dir / "curves.png"))
        return
    fig_dir.mkdir(parents=True, exist_ok=True)
    cap = args.max_phase2_epochs
    if cap:
        sweep_table(df, load_sweep_rows(), cap).to_csv(fig_dir / f"sweep_table_{cap}ep.csv",
                                                       index=False)
        df = comparable(main_setting(df), cap)
        p2 = df[df["phase"] == "phase2"]
        if not (p2["branch_n"] == 0).any():
            print("no N = 0 run yet: plasticity table skipped")
            return
        table = plasticity_table(df)
        table.to_csv(fig_dir / f"plasticity_table_{cap}ep.csv", index=False)
        print(table.to_string(index=False))
        return
    flat = flatness_table(df)
    flat.to_csv(fig_dir / "flatness.csv", index=False)
    print(flat.to_string(index=False))
    if SWEEP_ROWS.exists():
        sweep = sweep_table(df, load_sweep_rows())
        sweep.to_csv(fig_dir / "sweep_table.csv", index=False)
        print(sweep.to_string(index=False))
        for p in plot_sweep_rows(df.replace([np.inf, -np.inf], np.nan), load_sweep_rows(),
                                 fig_dir):
            print(p)
    # A diverged run can log NaN/inf: the tables above use the raw log, figures skip the values.
    df = df.replace([np.inf, -np.inf], np.nan)
    if baseline_runs(df):
        print(plot_baseline(df, fig_dir / "baseline.png"))
    question_figures(df, fig_dir)
    df = comparable(main_setting(df))
    if not (df["phase"] == "phase2").any():
        print("no Phase-2 runs of the reference setting: switch figures skipped")
        return
    for n in sorted(int(n) for n in df["branch_n"].dropna().unique()):
        print(plot_cmnist_branch(df, n, fig_dir / f"branch_N{n}.png"))
    print(plot_cmnist_overlay(df, fig_dir / "overlay.png"))
    print(plot_cmnist_switch(df, fig_dir / "switch.png"))
    if (df["branch_n"] == 8).any():
        print(plot_switch_simple(df, 8, fig_dir / "switch_simple_N8.png"))
    if not (df["branch_n"] == 0).any():
        print("no N = 0 run yet: plasticity table skipped")
        return
    table = plasticity_table(df)
    table.to_csv(fig_dir / "plasticity_table.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
