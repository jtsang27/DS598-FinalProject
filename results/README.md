# Results

> **Final results are in [doc/experiment-walkthrough.md](../doc/experiment-walkthrough.md).** The notes below are the 4 Dec run log (judged at 40 shape epochs, so ratios differ slightly from the final 20-epoch numbers, e.g. 2.94 vs 2.96).

Copies of the figures and `metrics.csv` logs from the SCC runs. The checkpoints themselves are on the SCC only, in `/projectnb/ds598ns/projects/Team2project/checkpoints/`.

All runs: ResNet18, SGD lr 0.05 (constant), weight decay 5e-4, batch size 128, α = 1, on V100 GPUs.

## Run 1: CIFAR-10, fresh network (`cifar_fresh/`)

- Seed 0, 65,536 steps, about 30 min.
- **Up to about step 128:** real, Gaussian-clone and independent-pixel accuracy rise together. Only low-order statistics are being used.
- **From step 256:** real keeps rising to 87–90%. Independent-pixel accuracy drops back to chance. The Gaussian clone peaks at about 57%, then settles around 30–36%.
- A brief start-up instability (steps 16–64, from starting at lr 0.05 with no warmup) is left out of the loss panels. It isn't part of the analysis; a short warmup will remove it next round.
- Figures:
  - `curves_annotated.png`: smoothed, with notes.
  - `curves.png`: raw accuracy, and loss on a log scale from step 64.

## Run 2: Colored MNIST, color phase → random colors (`cmnist/`)

- Seeds 0–4 (seeds 2–4 were run separately; their own figures are in `cmnist/seeds234/`).
- **Phase 1:** 16 epochs with color always matching the digit.
- **Phase 2:** 40 epochs with random colors (first 20, then continued to 40 on 3 Dec), branched after N = 0, 1, 2, 4, 8, 16 Phase-1 epochs. N = 0 is the control: a fresh network.
- **Phase 1:**
  - The network locks onto color within half an epoch.
  - Color-matched accuracy is about 100%; random-color accuracy stays near chance.
  - On color-conflict digits it follows the color, not the shape.
- **Phase 2:** every branch eventually learns shape (about 99%), but longer color phases learn it more slowly.

Plasticity ratio = Phase-2 steps to reach 90% of the control's final random-color accuracy (target 89.3%), divided by the control's steps. The step counts are interpolated between checks, on the mean curve of 5 seeds.

| Color phase N (epochs) | Steps to target | Ratio |
|---|---|---|
| 0 (control) | 58 | 1.00 |
| 1 | 95 | 1.62 |
| 2 | 98 | 1.68 |
| 4 | 88 | 1.50 |
| 8 | 75 | 1.28 |
| 16 | 172 | **2.94** |

Judged at 20 epochs, N = 16 is 2.96 (`plasticity_table_20ep.csv`). With seeds 0–1 only it was 3.79 (3.81 at 20 epochs).

- Figures:
  - **`switch.png`: the loss figure to present.** Training loss (log scale) and shape accuracy for the first 512 steps after the switch, one line per N. The loss starts at about 9–18: the network is still answering by color, so it is confidently wrong. Longer color phases (N = 16 most) recover more slowly.
  - `overlay.png`: shape learning in Phase 2 for every N, over the whole phase.
  - `branch_N{n}.png`: both phases for one branch, with the switch marked. The loss panel is on a log scale and leaves out the start-up steps < 64.
  - `baseline.png`: fresh networks trained on one color mix each, with no switch. B1 (color always matches) to B5 (random colors); B1 and B5 have seeds 0–4, B2–B4 seeds 0 and 1. Only B1 stays on color; B2–B5 all reach about 99% on the shape test.
  - `switch_simple_N8.png`: the switch at N = 8 with one line per panel (training loss, shape test).
  - `plasticity_table.csv`: the table above.
  - `plasticity_table_20ep.csv`: the same table judged at 20 shape epochs; it did not change when the runs were extended to 40.
  - `flatness.csv`: is each run's loss flat? After the switch (rule B), 25 of 30 reference runs are flat at 20 epochs and 25 of 30 at 40. Every failure is a jump in the shape-test loss (limit 2× the median); the largest is 5.9× (seed 1, N = 8). The settings rows are in this file too.
  - `sweep_table.csv`: the settings table (Ref at 40 epochs; `sweep_table_20ep.csv` judges every row at 20, use that one to compare). Rows 01, 03–06, 09–12 and 15–18 have results (seed 0); a blank ratio means not run yet, or N = 0 unstable. Explained in `doc/experiment-walkthrough.md` (Chapter 3).
  - `sweep_shape.png`, `sweep_loss.png`: one panel per settings row, shape test and training loss after the switch, N = 0 vs N = 16.
- **Caveats:**
  - Settings rows have 1 seed each.
  - The slowdown is temporary: every branch reaches about 99%.
  - N = 1–8 are not ordered.

`metrics/` holds one `metrics.csv` per run, in the format described in `doc/technical-design.md` §5.8.
