"""Compare pause-and-switch interventions with the control at the colour -> shape switch.

    python -m plasticity.compare --roots /projectnb/ds598ns/projects/Team2project \
        /projectnb/ds598ns/projects/<other_runs_dir> --epochs 20

Arms are the reference setting (control: same lr / wd after the switch) and every Phase-2
override of it found in the logs (run ids ``..._p2lr<x>_N<n>ep``, ``..._p2wd<x>_N<n>ep``).
For each arm and seed, "steps to learn shape" is the first Phase-2 step at which accuracy on
the random-colour test set reaches 90% of the *control's* N = 0 final accuracy for that seed,
so every arm is judged against the same target. Reported per arm, over seeds:

* steps_n0, steps_n16      steps to the target from a fresh network and from N = 16
* ratio                    steps_n16 / steps_n0 within the arm (the usual plasticity ratio)
* speedup_vs_control       control steps_n16 / arm steps_n16 (> 1: the intervention helped)

Writes ``intervention_table_<E>ep.csv`` (per seed), ``intervention_summary_<E>ep.csv``
(mean, sd over seeds) and ``intervention_<E>ep.png`` to ``<out>``.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .plot import (REFERENCE_SETTING, _cut_epochs, _first_reach, _run_epochs, _save,  # noqa: E402
                   load_runs)

N_LATE = 16
TARGET_FRAC = 0.9
_ARM_RE = re.compile(r"_p2(lr|wd)([0-9.e-]+)")
_SEED_RE = re.compile(r"_seed(\d+)")


def arm_name(setting: str) -> str | None:
    """'control', 'lr 0.1', 'wd 0.005', ... for the reference setting and its overrides."""
    if setting == REFERENCE_SETTING:
        return "control"
    if not setting.startswith(REFERENCE_SETTING):
        return None
    rest = setting[len(REFERENCE_SETTING):]
    parts = _ARM_RE.findall(rest)
    if not parts or _ARM_RE.sub("", rest):
        return None  # other suffixes (p1ep, nobn, ...) are other experiments
    return " + ".join(f"{'LR' if k == 'lr' else 'WD'} {v}" for k, v in parts)


def load(roots: list[Path]) -> pd.DataFrame:
    """Shape-test Phase-2 rows of every arm, from all roots; a run found twice keeps its
    longer copy."""
    frames = []
    for root in roots:
        try:
            frames.append(load_runs(Path(root) / "logs", "cmnist"))
        except FileNotFoundError:
            print(f"no logs under {root}, skipped")
    df = pd.concat(frames, ignore_index=True)
    df = df[(df["phase"] == "phase2") & (df["test_set"] == "color_random")].copy()
    df["arm"] = df["setting"].map(arm_name)
    df = df[df["arm"].notna() & df["branch_n"].isin([0, N_LATE])]
    df["seed"] = df["run_id"].str.extract(_SEED_RE)[0].astype(int)
    # a run in both roots: its rows are merged, so the longer copy's steps are all kept
    df = df.drop_duplicates(["run_id", "phase_step"], keep="last")
    return df.sort_values(["run_id", "phase_step"])


def per_seed(df: pd.DataFrame, epochs: int) -> pd.DataFrame:
    runs = {}
    for rid, g in df.groupby("run_id"):
        if _run_epochs(g) < epochs - 1e-6:
            print(f"left out, under {epochs} epochs: {rid}")
            continue
        g = _cut_epochs(g, epochs)
        runs[(g["arm"].iloc[0], int(g["seed"].iloc[0]), int(g["branch_n"].iloc[0]))] = g
    rows = []
    for (arm, seed, n), g in runs.items():
        ctrl0 = runs.get(("control", seed, 0))
        if ctrl0 is None or n != N_LATE or (arm, seed, 0) not in runs:
            continue
        target = TARGET_FRAC * float(ctrl0["acc"].iloc[-1])
        steps = {k: _first_reach(runs[(arm, seed, k)]["phase_step"], runs[(arm, seed, k)]["acc"],
                                 target) for k in (0, N_LATE)}
        ctrl16 = runs.get(("control", seed, N_LATE))
        c16 = (_first_reach(ctrl16["phase_step"], ctrl16["acc"], target)
               if ctrl16 is not None else float("nan"))
        rows.append({"arm": arm, "seed": seed, "target_acc": target,
                     "steps_n0": steps[0], "steps_n16": steps[N_LATE],
                     "ratio": steps[N_LATE] / steps[0],
                     "speedup_vs_control": c16 / steps[N_LATE],
                     "final_acc_n16": float(g["acc"].iloc[-1])})
    return pd.DataFrame(rows).sort_values(["arm", "seed"]) if rows else pd.DataFrame(rows)


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    cols = ["steps_n0", "steps_n16", "ratio", "speedup_vs_control", "final_acc_n16"]
    g = table.groupby("arm")[cols]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd"))
    out.insert(0, "seeds", table.groupby("arm").size())
    order = ["control"] + sorted(a for a in out.index if a != "control")
    return out.loc[[a for a in order if a in out.index]]


def _order(arms) -> list[str]:
    return ["control"] + sorted(a for a in arms if a != "control")


def plot(df: pd.DataFrame, table: pd.DataFrame, epochs: int, out: Path) -> Path:
    arms = _order(table["arm"].unique())
    seeds = set(table["seed"])
    colors = dict(zip(arms, ["black", "#d1495b", "#2e6f95", "#e3953b", "#7b5ea7", "#8a9a3b"]))
    fig, (cur, bar) = plt.subplots(1, 2, figsize=(10, 3.8),
                                   gridspec_kw={"width_ratios": [1.5, 1]})
    for arm in arms:
        sub = df[(df["arm"] == arm) & (df["branch_n"] == N_LATE) & df["seed"].isin(seeds)]
        sub = pd.concat([_cut_epochs(g, epochs) for _, g in sub.groupby("run_id")])
        m = sub[sub["phase_step"] > 0].groupby("phase_step")["acc"].mean()
        cur.plot(m.index, m * 100, color=colors[arm], label=f"N = {N_LATE}, {arm}")
    ctrl0 = df[(df["arm"] == "control") & (df["branch_n"] == 0) & df["seed"].isin(seeds)]
    ctrl0 = pd.concat([_cut_epochs(g, epochs) for _, g in ctrl0.groupby("run_id")])
    m0 = ctrl0[ctrl0["phase_step"] > 0].groupby("phase_step")["acc"].mean()
    cur.plot(m0.index, m0 * 100, color="gray", ls="--", label="N = 0 (fresh), control")
    cur.set_xscale("log", base=2)
    cur.set_xlabel("steps after the switch (log scale)")
    cur.set_ylabel("shape accuracy, random colours (%)")
    cur.set_ylim(0, 102)
    cur.set_title(f"Shape learning after the switch (mean of {len(seeds)} seeds)")
    cur.legend(frameon=False, fontsize=8, loc="lower right")
    x = np.arange(len(arms))
    for i, arm in enumerate(arms):
        v = table.loc[table["arm"] == arm, "steps_n16"].to_numpy()
        bar.bar(i, np.nanmean(v), color=colors[arm], alpha=0.35, width=0.6)
        bar.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v,
                    color=colors[arm], s=14, zorder=3)
    c0 = table.loc[table["arm"] == "control", "steps_n0"].mean()
    bar.axhline(c0, color="gray", ls="--", lw=1)
    bar.text(len(arms) - 0.5, c0, " fresh (N = 0)", va="bottom", ha="right", fontsize=8,
             color="gray")
    bar.set_xticks(x, arms)
    bar.set_ylabel("steps to learn shape")
    bar.set_title(f"N = {N_LATE}: steps to {int(TARGET_FRAC * 100)}% of fresh accuracy")
    for ax in (cur, bar):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--roots", nargs="+", type=Path, required=True,
                    help="project roots whose logs/cmnist hold the runs (controls may be split)")
    ap.add_argument("--epochs", type=int, default=20,
                    help="judge every run at this many shape epochs (default 20)")
    ap.add_argument("--out", type=Path, default=Path("figures/cmnist"))
    args = ap.parse_args(argv)
    df = load(args.roots)
    table = per_seed(df, args.epochs)
    if table.empty:
        raise SystemExit("no seed has the control and an intervention at both N = 0 and N = 16")
    args.out.mkdir(parents=True, exist_ok=True)
    sfx = f"_{args.epochs}ep"
    table.to_csv(args.out / f"intervention_table{sfx}.csv", index=False)
    summary = summarize(table)
    summary.to_csv(args.out / f"intervention_summary{sfx}.csv")
    with pd.option_context("display.width", 160, "display.precision", 2):
        print(summary[["seeds", "steps_n0_mean", "steps_n16_mean", "steps_n16_sd", "ratio_mean",
                       "ratio_sd", "speedup_vs_control_mean", "final_acc_n16_mean"]])
    print(plot(df, table, args.epochs, args.out / f"intervention{sfx}.png"))


if __name__ == "__main__":
    main()
