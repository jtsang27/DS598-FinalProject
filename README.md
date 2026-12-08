# DS598 Final Project: Does an easy shortcut make a network worse at learning later?

*DS598 Team 2 · ResNet-18 on Colored MNIST · all runs finished (Dec 2026)*

Networks learn simple patterns (like colour) before complex ones (like shape). We asked: **if a network first learns a perfect colour shortcut, is it slower to learn shape afterwards?** And do **hyperparameters** (learning rate, weight decay, starting weight size α) make that slowdown bigger, smaller, or undo it?

Built on [EleutherAI/features-across-time](https://github.com/EleutherAI/features-across-time) (Belrose et al. 2024, *Neural Networks Learn Statistics of Increasing Complexity*).

---

## Key takeaways

1. **Perfect colour slows shape learning.** After 16 epochs on a perfect colour shortcut, the network needs **2.4× more steps** to learn shape than a fresh network (5 seeds, range 2.1–3.1×).
2. **The learning rate sets how big the slowdown is.** A high learning rate (0.1) makes it **even slower, up to 3.5×**. A low one (0.001) gives **0.5×**, which looks like a head start, but only because the fresh network is also slow at that rate.
3. **Changing a setting at the switch does not fix it.** No change to the learning rate or weight decay beat the control, and two made it worse: a lower learning rate at the early pause, and more weight decay at the late pause.
4. **We only saw it with a perfect shortcut.** When colour matched the label only 25–75% of the time, the network had already learned shape before the switch (99% accuracy).

The full story, with every table and figure: **[doc/experiment-walkthrough.md](doc/experiment-walkthrough.md)**.

---

## The experiment in one picture

```
 Phase 1: colour gives the answer       |  Phase 2: random colours, only shape works
 [epoch 1][epoch 2] ... [epoch N]       |  SWITCH ->  count steps until shape is learned (20 epochs)
```

- **N** = colour epochs before the switch. **N = 0** is the fresh network (the baseline); **N = 16** is our main comparison.
- **Shape test** = test images with random colours. A colour-only network scores about 10% (guessing); a shape network about 99%.
- **Slowdown ratio** = steps for the colour-trained network ÷ steps for a fresh network with the same settings, to reach 90% of the fresh network's final shape accuracy. **1** = same speed, **above 1** = slower, **below 1** = faster.
- **Reference settings ("Ref"):** SGD with momentum, learning rate 0.05, weight decay 5e-4, batch 128.

---

## Results vs the proposal

| Proposal question | What we found | How strong |
|---|---|---|
| Does learning colour first slow later shape learning? | **Yes, 2.4× slower** (the network still reaches 99%) | **Strong**: all 5 seeds above 1 |
| Do hyperparameters change the slowdown? | **Learning rate does, in both directions** (0.5× at lr 0.001, up to 3.5× at lr 0.1) | **Fairly strong**: consistent pattern, most cells 1 seed |
| Does weight decay *reduce* it? | No consistent direction | Not supported |
| Do larger starting weights (α) *increase* it? | Seeds overlap | Not supported (3 seeds) |
| Can a change at the switch undo it? | No: none of 4 changes helped, 2 made it worse | **Clear negative result** (5 seeds) |
| Does a weaker shortcut give less slowdown? | Yes, none at all: shape is learned during the colour phase | Clear but qualitative (2 seeds) |

**Not tested yet:** *why* the network is slower (planned probes: dormant neurons, NTK alignment, CKA), onset effects, and the CIFAR-10 blur test.

---

## Figures

All in [`results/cmnist/`](results/cmnist/):

| Figure | Shows |
|---|---|
| [`q1_main_effect.png`](results/cmnist/q1_main_effect.png) | Slowdown grows with colour training; 2.4× at N = 16 |
| [`q2_settings.png`](results/cmnist/q2_settings.png) | Heat map, learning rate × weight decay: the learning rate sets the direction |
| [`q3_switch.png`](results/cmnist/q3_switch.png) | Changing lr or weight decay at the switch vs the control (no change) |
| [`q4_color_strength.png`](results/cmnist/q4_color_strength.png) | Weaker colour shortcut: no slowdown |
| [`baseline.png`](results/cmnist/baseline.png), [`switch.png`](results/cmnist/switch.png), [`sweep_shape.png`](results/cmnist/sweep_shape.png) | Supporting curves |

The numbers behind them are in `plasticity_table_20ep.csv`, `sweep_table_20ep.csv` and `switch_table_20ep.csv`; the raw per-run metrics are in `results/cmnist/metrics/`.

![Q2: the learning rate decides the direction](results/cmnist/q2_settings.png)

---

## Quick start: rebuild the figures from saved metrics

No GPU or torch needed, only numpy, pandas and matplotlib.

```bash
pip install numpy pandas matplotlib pytest
```

```bash
mkdir -p /tmp/ds598/logs && ln -s "$PWD/results/cmnist/metrics" /tmp/ds598/logs/cmnist
```

```bash
PYTHONPATH=src python -m plasticity.plot --root /tmp/ds598 --experiment cmnist
```

Figures are written to `/tmp/ds598/figures/cmnist/`. Run the plotting tests with:

```bash
PYTHONPATH=src python -m pytest -q --noconftest tests/test_plot.py
```

---

## Running the training on BU's SCC

The experiments ran in the shared folder **`/projectnb/ds598ns/projects/Team2project/`** (a clone of this repo). Datasets, checkpoints and the Python environment live only there and are not committed.

```bash
cd /projectnb/ds598ns/projects/Team2project && git pull
bash jobs/setup_env.sh        # once: venv in env/, torch (CUDA 12.4), datasets into data/
mkdir -p logs/sge
qsub jobs/smoke.qsub          # ~5 min check: tests + short runs
```

| Experiment | Job file | Example |
|---|---|---|
| Main effect: colour phase, then switch at N = 0…16 | `cmnist_phase1.qsub`, `cmnist_phase2.qsub` | `qsub -v SEEDS="0 1" jobs/cmnist_phase1.qsub`, then `qsub -hold_jid cmnist_p1 -v SEED=0 jobs/cmnist_phase2.qsub` |
| Settings grid (lr × weight decay × batch, batch norm) | `cmnist_sweep.qsub` via `submit_sweep.sh` | `DRY=1 bash jobs/submit_sweep.sh round 1` (prints), drop `DRY=1` to submit |
| More seeds for key settings cells | `submit_seeds.sh` | `bash jobs/submit_seeds.sh --go` |
| Starting weight size α | `cmnist_alpha.qsub` | `qsub -v ALPHA=2.0 jobs/cmnist_alpha.qsub` |
| Change a setting at the switch | `cmnist_intervene.qsub` via `submit_switch.sh` | `bash jobs/submit_switch.sh --list`, then `--go` |
| Colour strength 0.25 / 0.5 / 0.75 | `cmnist_color_strength.qsub` | `qsub -v COLOR=0.25,SEED=0 jobs/cmnist_color_strength.qsub` |
| Mixed-colour baselines (no switch) | `cmnist_baselines.qsub` | `qsub jobs/cmnist_baselines.qsub` |
| CIFAR-10 fresh run (sanity check) | `cifar_fresh.qsub` | `qsub -v SEEDS="0 1" jobs/cifar_fresh.qsub` |

**Tips:**
- **Avoid Blackwell GPUs** (scc-701/702/703/708, scc-b0*): the environment's torch build does not support them. Add `-l "h=!scc-701*&!scc-702*&!scc-703*&!scc-708*&!scc-b0*"` to `qsub`.
- **1-GPU jobs start much sooner** than 2-GPU jobs: use `-l gpus=1` where the job file allows it.
- **Check before resubmitting:** `qstat -u $USER`. Two jobs on the same run would write duplicate rows.
- **Resuming:** resubmit the same command; each run continues from its latest checkpoint, and finished runs exit at once.
- **Output:** job logs in `logs/sge/`, metrics in `logs/<experiment>/<run_id>/metrics.csv`, figures in `figures/<experiment>/`, checkpoints in `checkpoints/<experiment>/<run_id>/`.

---

## Colab notebook

| Notebook | What it does |
|---|---|
| [00 · Reproduce features-across-time](colab/00_reproduce_features_across_time.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jtsang27/DS598-FinalProject/blob/main/colab/00_reproduce_features_across_time.ipynb) | Trains ConvNeXt on real CIFAR-10 and on its Gaussian clone, and plots accuracy on the real and fake test sets over training. |

In Colab: **Runtime → Change runtime type → GPU**, then run all cells. `colab/patch_fat.py` makes the original training script run on one Colab GPU.

---

## Folder layout

```
README.md
doc/        results walkthrough, proposal summary, experiment design and handoff
results/    final figures, result tables and raw metrics (results/cmnist/)
src/        ResNet-18 training and plotting code (package: plasticity)
configs/    run settings (configs/sweep_rows.csv = the settings grid)
jobs/       SCC job files and submit scripts
tests/      pytest tests
probe/      planned probes (not run yet)
colab/      Colab reproduction of features-across-time
data/ checkpoints/ logs/ figures/   SCC only, not in git
```

## Documents

| Document | Read it for |
|---|---|
| [doc/experiment-walkthrough.md](doc/experiment-walkthrough.md) | **Start here.** The whole result as one story, with figures and methods |
| [doc/proposal-summary.md](doc/proposal-summary.md) | The research proposal in short bullets |
| [doc/experiment-design.md](doc/experiment-design.md) | The plan: which runs answer which proposal question |
| [doc/experiment-handoff.md](doc/experiment-handoff.md) | Settings, run tables and commands |
| [doc/technical-design.md](doc/technical-design.md) | Code design details |
