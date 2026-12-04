# What the settings results mean

How the runs work: [experiment-walkthrough.md](experiment-walkthrough.md). How to run them: [experiment-handoff.md](experiment-handoff.md).

## Main answer

- **Color training does not always slow shape learning.**
- **Big learning rate (0.05–0.1):** usually **2–4× slower**.
- **Small learning rate (0.001):** about **2× faster**.
- **More weight decay → more slowdown** (at learning rates 0.01 and 0.1).
- **Every model learns shape in the end** (96–99.5%).
- 13 rows done, 1 seed each (Ref: 5 seeds). Treat them as strong hints, not proof.

## How to read the ratio

- **Ratio** = steps to learn shape after 16 color epochs ÷ steps for a fresh model, same settings.
- **Above 1:** color training slowed it.
- **Below 1:** color training helped.

## Results

| Learning rate | Weight decay | Batch 64 | Batch 256 |
|---|---|---|---|
| 0.001 | 0 | 0.51 (row 01) | – |
| 0.001 | 1e-4 | 0.52 (03) | 0.58 (04) |
| 0.001 | 1e-3 | 0.49 (05) | 0.56 (06) |
| 0.01 | 1e-4 | 0.83 (09) | 0.78 (10) |
| 0.01 | 1e-3 | **1.99** (11) | 0.91 (12) |
| **0.05** (Ref, batch 128) | 5e-4 | **2.96** (5 seeds) | |
| 0.1 | 1e-4 | 0.69 (15) | **2.23** (16) |
| 0.1 | 1e-3 | **2.16** (17) | **3.91** (18) |

![Shape test after the switch, per settings row](../results/cmnist/sweep_shape.png)

- Black = fresh model. Purple = color-trained.
- Purple left of black = color training helped. Right = it slowed learning.

## What each setting does

### Learning rate (size of each step)

- **Training:** bigger steps usually let a fresh model learn shape faster: about 45–60 steps at 0.05 (and 0.1 with batch 256) vs about 330 at 0.001.
- **Plasticity:** the color-trained model takes about 175 steps at both 0.001 and 0.05. The fresh model takes 330 vs 58. So the ratio depends mostly on **how fast the fresh model is**:
  - Fresh model fast (big learning rate) → the color habit costs time → ratio above 1.
  - Fresh model slow (small learning rate) → color training's head start wins → ratio below 1.
- **Also:** bigger learning rates bring loss spikes and bumpy curves (Ref, rows 17, 18).

### Weight decay (pulls weights toward zero)

- **Training:** strong only with a big enough learning rate. At 0.001 it barely acts.
- **Plasticity:** at learning rates 0.01 and 0.1, more weight decay gave a **bigger** ratio in **4 of 4** pairs:
  - 0.01, batch 64: 0.83 → 1.99
  - 0.01, batch 256: 0.78 → 0.91
  - 0.1, batch 64: 0.69 → 2.16
  - 0.1, batch 256: 2.23 → 3.91
- **The proposal predicted the opposite** (weight decay should protect).

### Batch size (images per step)

- **Training:** batch 256 takes 4× fewer steps per epoch; final accuracy is about the same.
- **Plasticity:**
  - No effect at learning rate 0.001.
  - Mixed at 0.01.
  - At 0.1, batch 256 slowed more (2.23 vs 0.69; 3.91 vs 2.16).

## Proposal vs result

| Proposal said | We saw | Verdict |
|---|---|---|
| Simple training slows complex learning | Only at big learning rates | **Partly** |
| Weight decay reduces the damage | It increased it | **Opposite** (1 seed) |
| Larger initial weights (α) increase it | Not tested | – |
| The model recovers | Yes, every run | **Yes** |

## One paragraph for the poster

> Training on color first is not always harmful. With large learning rates (0.05–0.1), a model trained on color for 16 epochs usually needs 2–4 times as many steps to learn shape as a fresh model. With a small learning rate (0.001), it needs about half as many. More weight decay made the slowdown bigger, the opposite of what we predicted. Every model learned shape in the end.

## Be careful

- **1 seed per row.** Ratios can move a lot between seeds: Ref ranges from 2.1 to 3.1 across 5 seeds.
- **Row 15 is the odd one** (0.69 at learning rate 0.1): its fresh model was unusually slow (180 steps).
- **Row 17's fresh model ends at 96.1%,** so its target is lower and its ratio less reliable.
- **Batch 256 has coarser checks,** so its step counts are less precise.
- **Not "flat" by our rule:** most low-learning-rate rows still have a falling loss, but no big jumps. Rows 17 and 18 do have shape-test jumps (2.1–2.8×).

## Next

1. Repeat rows 11, 16, 18 and 05 with seeds 1–4: are the effects real?
2. Run rows 02, 07, 08, 13, 14 to fill the table.
3. Run rows 19–21 (batch norm off).
