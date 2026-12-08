# Results: does learning color first slow shape learning? (6 Dec 2026)

All runs finished. Follows the 4 steps in [experiment-design.md](experiment-design.md).
Pulled from `/projectnb/ds598ns/projects/Team2project/logs/cmnist` on 6 Dec 2026.

## Short answer

| Step | Question | Answer |
|---|---|---|
| 1 | Does color first slow shape learning? | **Yes, 2.4–3× slower** (2.4 = average of the 5 seeds' ratios; 2.96 = ratio of the seed-mean curve). Every seed is slowed. |
| 2 | Do the settings change it? | **Yes. Learning rate matters most.** Low lr: color even helps. High lr: 2–3.5× slower. No batch norm makes it worse. Starting weight size (α): no clear effect. |
| 3 | Can changing a setting at the switch undo it? | **No.** None of the 4 changes makes shape learning faster. |
| 4 | Does a weaker color cue slow it less? | **Yes, completely.** With a weaker cue the model learns shape during the color phase, so there's nothing left to slow down. |

## How to read the numbers

- **Phase 1 (color):** colored digits, where color gives away the label. **Phase 2 (shape):** random colors, so only shape works. 20 shape epochs.
- **Steps** = how fast the model reaches 90% of a fresh model's final shape accuracy.
- **Ratio** = steps for the color-trained model ÷ steps for a fresh model. **Above 1:** color slowed shape learning. **Below 1:** it helped.
- Every model ends at about 99% shape accuracy. Color makes it **slower**, not worse.

## Step 1. Main effect

Ref settings: lr 0.05, weight decay 5e-4, batch 128. 5 seeds.

| Color epochs before the switch | 0 (fresh) | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| Steps to learn shape | 58 | 95 | 98 | 88 | 75 | 172 |
| **Ratio** (seed-mean curve) | 1 | 1.62 | 1.68 | 1.50 | 1.28 | **2.96** |

- Slowed in all 5 seeds (2.1 to 3.1 at 16 color epochs). The average of the 5 per-seed ratios is **2.4**; the poster uses this number. Use one of the two everywhere.
- More color training → more slowdown. The big jump is between 8 and 16 epochs.

![Q1](../results/cmnist/q1_main_effect.png)

## Step 2. Settings (same settings before and after the switch)

**Learning rate × weight decay** (ratio; batch 64 / batch 256). Bold = 3 seeds, the rest 1 seed.

| lr ↓ / wd → | 0 | 1e-4 | 1e-3 |
|---|---|---|---|
| **0.001** | 0.51 / 0.59 | 0.52 / 0.58 | **0.48** / 0.56 |
| **0.01** | 0.82 / 0.81 | 0.83 / 0.78 | **2.12** / 0.91 |
| **0.1** | **2.69** / 2.23 | 0.69 / 2.23 | 2.16 / **3.51** |

**Initial weight size α** (Ref settings, 3 seeds each):

| α | 0.5 | 1 (Ref) | 2 |
|---|---|---|---|
| Ratio (seed-mean curve) | 3.15 | 2.96 | 4.04 |
| Ratio per seed | 3.18, 3.17, 1.64 | 3.08, 2.49, 2.16, 2.20, 2.14 | 3.18, 1.84, 4.33 |

**Batch norm off** (lr × wd 1e-4, batch 64, 1 seed), compared with the same row with batch norm on:

| lr | Batch norm on | Batch norm off |
|---|---|---|
| 0.001 | 0.52 | **1.53** |
| 0.01 | 0.83 | 0.98 |
| 0.1 | 0.69 | training blew up in the color phase (no result) |

What it shows:
- **Learning rate is the main driver.** lr 0.001 → color helps (about 0.5). lr 0.01 → small help (about 0.8). lr 0.1 → slowed (2–3.5).
- **Weight decay has no clear pattern.** Two odd cells: lr 0.01 / wd 1e-3 / batch 64 (2.12) and lr 0.1 / wd 1e-4 / batch 64 (0.69).
- **Starting weight size (α): no clear effect.** α = 2 looks higher on the mean curve (4.04), but the single seeds overlap (α = 0.5: 1.6–3.2; Ref: 2.1–3.1; α = 2: 1.8–4.3).
- **Without batch norm, color slows shape even at a low learning rate** (1.53 vs 0.52).

![Q2](../results/cmnist/q2_settings.png)

## Step 3. Fix at the switch

- Start from the Ref color model and pause at epoch 4 or 16.
- Change **one** setting for the shape phase only. 5 seeds per bar.
- A fresh model needs **53 steps**. A change helps only if it is clearly faster than "unchanged" at the same pause.

| Change at the switch | Steps, pause at epoch 4 | Steps, pause at epoch 16 | Final shape accuracy | Verdict |
|---|---|---|---|---|
| Unchanged (control) | 76 ± 16 | 127 ± 17 | 99.0% | – |
| lr 0.05 → 0.1 | 67 ± 14 | 133 ± 35 | 98.7% | No real help (within the noise) |
| wd 5e-4 → 5e-3 | 76 ± 14 | 151 ± 37 | **91–93%** | Worse: slower and lower accuracy |
| lr 0.05 → 0.01 | **140 ± 43** | 134 ± 40 | 99.3% | Worse when the pause is early |
| wd 5e-4 → 0 | 76 ± 15 | 129 ± 18 | 99.4% | No effect at all |

(Mean ± spread over 5 seeds. Each seed is scored against its own fresh model.)

What it shows:
- **No change at the switch undoes the slowdown.** None is clearly faster than "unchanged" (lr → 0.1 at epoch 4 is 67 vs 76, well within the spread).
- **Weight decay isn't the cause.** Turning it off gives exactly the same speed.
- **Pausing earlier helps, but only because there's less slowdown to begin with** (76 vs 127 steps). The changes don't work better early.
- **Careful with lr → 0.1:** its standard ratio looks good (1.19) only because a *fresh* model at lr 0.1 is slow (142 steps). In real steps it isn't faster.

![Q3](../results/cmnist/q3_switch.png)

## Step 4. Color strength

Color strength = share of color-phase images whose color gives the label. 2 seeds each (Ref: 5).

| Color strength | 0.25 | 0.50 | 0.75 | 1.0 (Ref) |
|---|---|---|---|---|
| Ratio | 0 | 0 | 0 | **2.96** |
| Shape accuracy at the switch | 99% | 99% | 99% | about 10% (chance) |

- **0 means the shape was already learned at the switch.** When color only sometimes gives the answer, the model has to learn shape during the color phase.
- So the slowdown only happens when color is a **perfect** shortcut.

![Q4](../results/cmnist/q4_color_strength.png)

## Extra checks

- **20 vs 40 shape epochs:** the 40-epoch runs (Ref; lr → 0.1 and wd → 5e-3 at the switch, 5 seeds; row 01) give the **same** ratios as 20 epochs. The slowdown happens in the first 1–3 epochs, so 40 epochs aren't needed.
- **Seeds:** Steps 1 and 3 have 5 seeds; Step 2 has 1 seed per cell (3 for the key cells and α); Step 4 has 2 seeds. Step 3 needs all 5 because the changes are small next to the seed noise.

## Be careful

- Step 2 cells with 1 seed: Ref alone varies from 2.1 to 3.1 across seeds, so don't read gaps smaller than about 1.
- Step 3: an earlier version used one mean curve for all seeds ("recovery %"). It moved a lot as seeds were added (lr → 0.01 went from −3% to +41%), so this table uses per-seed numbers instead.
- Batch norm off: 1 seed only.

## Files

- `results/cmnist/q1_main_effect.png` … `q4_color_strength.png`: one figure per step.
- `results/cmnist/plasticity_table_20ep.csv`: Step 1 (ratio by color epochs).
- `results/cmnist/sweep_table_20ep.csv`: Step 2 (all 21 settings rows).
- `results/cmnist/switch_table_20ep.csv`: Step 3 (with per-seed steps).
- `results/cmnist/metrics/`: raw metrics for every run.
