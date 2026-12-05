# Plasticity table: all results on the SCC (5 Dec 2026)

Pulled from `/projectnb/ds598ns/projects/Team2project/logs/cmnist` on 5 Dec 2026, 18:10.
What the settings mean: [settings-results.md](settings-results.md).

## How to read it

- **Ratio** = steps to reach 90% of the fresh model's final shape accuracy, color-trained (16 color epochs) ÷ fresh.
- **Above 1:** color training slowed shape learning. **Below 1:** it helped.
- All measured after **20 shape epochs**.

## 1. Settings rows (same settings before and after the switch)

All 18 batch-norm rows are done (1 seed each; Ref: 5 seeds). Rows 19–21 (batch norm off) are not run yet.

| Row | lr | wd | Batch | Fresh steps | Color-trained steps | **Ratio** |
|---|---|---|---|---|---|---|
| Ref | 0.05 | 5e-4 | 128 | 58 | 172 | **2.96** (5 seeds) |
| 01 | 0.001 | 0 | 64 | 350 | 177 | 0.51 |
| 02 | 0.001 | 0 | 256 | 315 | 185 | 0.59 |
| 03 | 0.001 | 1e-4 | 64 | 347 | 181 | 0.52 |
| 04 | 0.001 | 1e-4 | 256 | 315 | 184 | 0.58 |
| 05 | 0.001 | 1e-3 | 64 | 350 | 170 | 0.49 |
| 06 | 0.001 | 1e-3 | 256 | 317 | 179 | 0.56 |
| 07 | 0.01 | 0 | 64 | 77 | 62 | 0.82 |
| 08 | 0.01 | 0 | 256 | 61 | 50 | 0.81 |
| 09 | 0.01 | 1e-4 | 64 | 77 | 64 | 0.83 |
| 10 | 0.01 | 1e-4 | 256 | 63 | 49 | 0.78 |
| 11 | 0.01 | 1e-3 | 64 | 71 | 141 | **1.99** |
| 12 | 0.01 | 1e-3 | 256 | 62 | 56 | 0.91 |
| 13 | 0.1 | 0 | 64 | 138 | 541 | **3.92** |
| 14 | 0.1 | 0 | 256 | 51 | 113 | **2.23** |
| 15 | 0.1 | 1e-4 | 64 | 180 | 125 | 0.69 |
| 16 | 0.1 | 1e-4 | 256 | 47 | 104 | **2.23** |
| 17 | 0.1 | 1e-3 | 64 | 121 | 263 | **2.16** |
| 18 | 0.1 | 1e-3 | 256 | 45 | 175 | **3.91** |

Same table as a grid (ratio):

| lr ↓ / wd → | 0 | 1e-4 | 1e-3 |
|---|---|---|---|
| **0.001** (batch 64 / 256) | 0.51 / 0.59 | 0.52 / 0.58 | 0.49 / 0.56 |
| **0.01** (batch 64 / 256) | 0.82 / 0.81 | 0.83 / 0.78 | **1.99** / 0.91 |
| **0.1** (batch 64 / 256) | **3.92** / **2.23** | 0.69 / **2.23** | **2.16** / **3.91** |

![Shape test after the switch, all 18 rows + Ref](../results/cmnist/sweep_shape.png)

**What's new since the last update (rows 02, 07, 08, 13, 14 from Sophie):**
- Learning rate is still the main driver: 0.001 → about 0.5, 0.01 → about 0.8, 0.1 → mostly 2–4.
- **Weight decay pattern is weaker now.** Weight decay 0 at lr 0.1, batch 64 (row 13) gives 3.92, the biggest slowdown. So "more weight decay → more slowdown" no longer holds in every pair. Row 15 (0.69) is still the odd one.

## 2. Switch runs (pause and change a setting)

- Color phase: Ref (lr 0.05, wd 5e-4, batch 128, 16 epochs). At the switch, **one** setting changes for the shape phase.
- **Only seeds 0 and 1 are finished.** Seed 2 is running; seeds 3 and 4 haven't started. Treat these as early numbers.
- Two ways to score it:
  - **vs own fresh:** fresh model trained with the *new* setting (the standard ratio).
  - **vs Ref fresh:** same fixed target for every run (89.1% shape accuracy; a fresh Ref model needs 46 steps). **Recovery** = how much of the gap between "unchanged" (176 steps) and fresh (46 steps) the change closes.

| Change at the switch | Fresh steps (new setting) | Color-trained steps | **Ratio vs own fresh** (seed 0 / 1) | Steps to fixed target | **Ratio vs Ref fresh** | **Recovery** |
|---|---|---|---|---|---|---|
| Unchanged (control) | 46 | 176 | 3.81 (3.08 / 2.49) | 176 | 3.81 | 0% |
| lr 0.05 → **0.1** | 185 | 144 | **0.78** (1.02 / 0.91) | 173 | 3.75 | **2%** |
| wd 5e-4 → **5e-3** | 42 | 201 | 4.77 (2.91 / 4.39) | 204 | 4.42 | **−22%** (worse) |

**What it shows so far:**
- **Raising lr to 0.1 at the switch does not really help.** The color-trained model is about as slow as before (173 vs 176 steps). Its ratio looks good (0.78) only because a *fresh* model at lr 0.1 is much slower (185 steps).
- **10× weight decay at the switch makes it worse:** slower (204 steps) and lower final accuracy (about 94–95%).
- So the choice of baseline matters: always report both columns.

## Be careful

- Settings rows: 1 seed each. Ref varies from 2.1 to 3.1 across seeds.
- Switch runs: 2 seeds only. "Unchanged" is 3.81 here but 2.96 with all 5 seeds (seeds 0–1 happen to be slower). The 2-seed ratio comes from the mean curve, so it isn't the average of the per-seed numbers.
- Jonathan's color-correlation runs (color 0.25 / 0.50 / 0.75) have a color phase only, so they have no ratio yet.

## Files

- `results/cmnist/sweep_table_20ep.csv`: settings rows.
- `results/cmnist/intervention_table_20ep.csv`: switch runs.
- `results/cmnist/sweep_shape.png`, `sweep_loss.png`: all 18 rows.
- `results/cmnist/metrics/`: raw metrics for every run.
