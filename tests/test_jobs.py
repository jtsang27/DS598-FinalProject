"""Submit helpers in jobs/: run ids they expect and what they skip (no qsub is run)."""
import os
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from plasticity.config import RunConfig, run_id

REPO = Path(__file__).resolve().parents[1]
SPE = 60000 // 128


def _sh(script, *args, **env):
    return subprocess.run(["bash", f"jobs/{script}", *args], cwd=REPO, text=True,
                          capture_output=True, env={**os.environ, **env})


def _metrics(logs, rid, n, epochs):
    d = logs / rid
    d.mkdir(parents=True)
    steps = range(0, epochs * SPE + 1, SPE // 2)
    pd.DataFrame({"run_id": rid, "experiment": "cmnist_phase2", "phase": "phase2",
                  "global_step": [n * SPE + s for s in steps], "phase_step": list(steps),
                  "epoch": [(n * SPE + s) / SPE for s in steps], "test_set": "color_random",
                  "acc": 0.5}).to_csv(d / "metrics.csv", index=False)


def test_submit_switch_run_ids_match_the_trainer(tmp_path):
    out = _sh("submit_switch.sh", "--list", LOGS=str(tmp_path), SEEDS="0 2")
    assert out.returncode == 0, out.stderr
    listed = [line.split()[0] for line in out.stdout.splitlines()]
    want = [run_id(RunConfig("cmnist_phase2", seed=s, branch_n=n, **kw))
            for kw in ({"phase2_lr": 0.1}, {"phase2_weight_decay": 5e-3},
                       {"phase2_lr": 0.01}, {"phase2_weight_decay": 0.0})
            for s in (0, 2) for n in (0, 4, 16)]
    assert listed == want
    assert any(r.endswith("_p2wd0.0_N0ep") for r in listed)


def test_submit_switch_skips_finished_runs(tmp_path):
    ref = "resnet18_a1.0_lr0.05_wd0.0005_bs128_seed0_color1.00"
    _metrics(tmp_path, ref + "_p2wd0.0_N0ep", 0, 20)            # finished
    _metrics(tmp_path, ref + "_p2wd0.0_N4ep", 4, 12)            # still running: resubmit
    for n in (0, 4, 16):
        _metrics(tmp_path, ref + f"_p2lr0.1_N{n}ep", n, 40)     # extended: done
    out = _sh("submit_switch.sh", LOGS=str(tmp_path), SEEDS="0")
    assert out.returncode == 0, out.stderr
    lines = out.stdout.splitlines()
    assert len(lines) == 3                                      # wd 5e-3, lr 0.01, wd 0
    assert not any("P2LR=0.1" in line for line in lines)
    wd0 = [line for line in lines if "P2WD=0\\," in line]
    assert len(wd0) == 1 and "NS=4\\ 16" in wd0[0] and "gpus=2" in wd0[0]
    lr01 = [line for line in lines if "P2LR=0.01" in line]
    assert "NS=0\\ 4\\ 16" in lr01[0] and "gpus=3" in lr01[0]
    assert all(line.startswith("qsub ") and "jobs/cmnist_intervene.qsub" in line
               for line in lines)


def test_submit_switch_rejects_unknown_option():
    out = _sh("submit_switch.sh", "--submit")
    assert out.returncode != 0 and "usage" in out.stderr


def test_submit_seeds_prints_rows_and_seeds():
    out = _sh("submit_seeds.sh")
    assert out.returncode == 0, out.stderr
    lines = out.stdout.splitlines()
    assert len(lines) == 2
    for seed, line in zip((1, 2), lines):
        assert "ROWS=05\\ 11\\ 13\\ 18" in line and f"SEED={seed}" in line
        assert line.startswith("qsub -t 1-2 ") and line.rstrip().endswith("cmnist_sweep.qsub")


@pytest.mark.parametrize("script", ["cmnist_intervene.qsub", "cmnist_color_strength.qsub",
                                    "cmnist_alpha.qsub", "submit_switch.sh", "submit_seeds.sh"])
def test_job_scripts_parse(script):
    assert subprocess.run(["bash", "-n", f"jobs/{script}"], cwd=REPO).returncode == 0
