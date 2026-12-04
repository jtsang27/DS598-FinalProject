# How our experiment works, step by step

*DS598 Team 2 · draft · 3 Dec 2026. This document explains **what** we do and **why**. Settings, run tables and commands are in [experiment-handoff.md](experiment-handoff.md).*

## The idea in one minute

A handwritten digit has two clues: its **color** (easy) and its **shape** (hard).

We let a model learn only the easy clue for a while. Then we take that clue away, so it must learn the hard one. **If it learns the hard clue more slowly than a fresh model, the easy training reduced its ability to learn.** That ability is called **plasticity**.

## The map: 3 milestones, 6 steps

```
MILESTONE 1: BASELINE
  Step 1   Train fresh models on different mixes of color and random

MILESTONE 2: PLASTICITY (main goal)     <- one connected experiment
  Step 2   Train on color, save copies
              |  each copy is the starting model of Step 3
  Step 3   Switch to random colors, so the model must learn shape
              |  keep training the same model
  Step 4   Stop when the loss is flat: no more big jumps
              |
  Step 5   Measure: how much slower than a fresh model?

MILESTONE 3: SETTINGS
  Step 6   Repeat Steps 2-5 with other learning rates, etc.
```

| Milestone | Question | Status |
|---|---|---|
| **1. Baseline** | Does color help fully, partly or not at all? | **Done** (2 seeds) |
| **2. Plasticity** | How does the model change from color to shape, and how slow is it? | 2 seeds done (40 epochs); seeds 2–4 to run |
| **3. Settings** | Which settings make the slowdown bigger or smaller? | Not run |

**How they connect:** Milestone 1 shows what "learned color" and "learned shape" look like. Milestone 2 moves one model from the first to the second. B1 is the color phase of Milestone 2, and B5 is its fresh model (N = 0).

---

## The data and the tests

| Kind of image | Color of a "7" | What it is used for |
|---|---|---|
| **Matched** | Always the "7" color | Training: color gives the answer |
| **Random** | Any of 10 colors | Training: only shape gives the answer |
| **Mixed** (e.g. 75/25) | Usually the "7" color, otherwise random | Training: color helps but is not always right |
| **Conflict** | Always a *different* digit's color | Testing only |

**How we tell what the model learned** (test images it has never seen):

| Test | Uses color only | Uses shape |
|---|---|---|
| Matched | About 100% | About 99% |
| Random ("**shape test**") | **About 10%** (guessing) | **About 99%** |
| Conflict | **Near 0%** (follows the wrong color) | **About 99%** |

The matched test cannot tell the two apart. **The shape test is our main number.**

*Training data* is what the model learns from. *Tests* are exams along the way; it does not learn from them.

---

# Milestone 1: Baseline (Step 1)

**Question:** does color help partly, fully or not at all? What does a fresh model learn from each kind of training data?

Here we compare **five training datasets**: five separate models, each trained on one color mix with **no switch**. 

| | Training colors | Epochs | Final training loss | Shape test | It learned | Status |
|---|---|---|---|---|---|---|
| **B1** | 100% matched | 16 | 0.0007–0.0026 | 11–12% | Color | Done |
| **B2** | 75% matched, 25% random | 20 | about 0.014 | about 99% | Shape | Done |
| **B3** | 50 / 50 | 20 | about 0.014 | about 99% | Shape | Done |
| **B4** | 25 / 75 | 20 | about 0.016 | about 99% | Shape | Done |
| **B5** | 100% random | 20 | about 0.016 | about 99% | Shape | Done |

Each is run with seeds 0 and 1. B5 is also the N = 0 model in the switch experiment.

**How to do it**
1. Start a new model with the same settings every time.
2. Train it on one color mix and save checkpoints.
3. At each check, give it the **same** tests: matched, random (shape test) and conflict.
4. Train until the loss is flat (the Step 4 rule; B1 is the exception, because its loss is near zero and has small spikes).
5. Draw two plots with five lines each: training loss and shape test.

**Result (average of 2 seeds)**

![Baselines B1 to B5](../results/cmnist/baseline.png)

| | Shape test at step 32 | At step 64 | Final | Conflict test |
|---|---|---|---|---|
| **B1** (100% match) | 12% | 14% | **11.5%** | 1.4% |
| **B2** (75%) | 52% | 84% | **99.0%** | 98.8% |
| **B3** (50%) | 60% | 88% | **99.1%** | 99.0% |
| **B4** (25%) | 78% | 93% | **99.2%** | 99.2% |
| **B5** (all random) | 74% | 95% | **99.0%** | 99.0% |

- **Only B1 stays on color.** Even 25% random colors (B2) was enough for the model to learn shape.
- **More matching color means a slower start,** but every mix ends at about 99%.
- **Likely reason (not tested):** in a mix, color is sometimes wrong, so the model needs shape.
- **Lesson:** a low loss does **not** mean the model learned shape. B1 has the lowest loss and fails the shape test.

**Be careful**
- Only 2 seeds, so small differences (such as B4 and B5) mean little. B1 has 16 epochs, the others 20.
- 5 of 6 mixed runs are flat. B3, seed 0 narrowly fails: one shape-test jump of 2.05× (limit 2×).
- The orange dip in the loss near step 8,192 averages only 2 training steps. It is not a real drop.
- The red loss spikes are brief jumps during color training; we have not proven what triggers them.
- Do not compare the Gaussian test across B1–B5: its fake images differ for each color mix.

---

# Milestone 2: Plasticity (Steps 2–5)

Steps 2, 3 and 4 are **one continuous training run**: color → switch → until flat. Step 5 turns it into a number.

## Step 2. Train on color

**Question:** what happens if the model trains on color for a longer time?

1. Start from a new model and train on **matched** colors (this is B1).
2. Save a copy after **N = 0, 1, 2, 4, 8 and 16 epochs**. One epoch means seeing all 60,000 training images once.

Small loss spikes can appear here. The flat check comes after the switch.

## Step 3. Switch to shape

**Question:** can each copy now learn shape?

1. Take each copy from Step 2.
2. Change **only the training data**: colors become random. Model, learning rate and batch size stay the same, and the optimizer restarts for every copy, including N = 0.
3. Give every copy the same images in the same order.
4. Check often at the start: every 16 steps for the first two epochs.

**One big jump at the switch is expected.** The model still trusts color, so it is confidently wrong.

**One copy, start to end (N = 8)**

![Simple switch figure, N = 8](../results/cmnist/switch_simple_N8.png)

- **Left:** the loss is near zero on color, jumps to about 9 at the switch, then falls and goes flat.
- **Right:** the shape test stays near guessing during color training (12%), then rises to 99%.
- The small accuracy dip near the end is the 5.9× jump (seed 1). The notch near epoch 43 averages only 4 training steps; it is not a real jump.
- Average of 2 seeds. The small bumps before epoch 8 look large only because of the log scale (the biggest is about 0.03).

**All copies, close up at the switch**

![Loss and shape accuracy after the switch](../results/cmnist/switch.png)

- **Left:** for the models trained on color, the loss starts at about 9–15, then drops.
- **Right:** the fresh model (black) learns shape first; N = 16 (purple) is the slowest and bounces the most. The shaded band is the spread of the two seeds.

## Step 4. Train until the loss has no big jump

**Question:** does the model recover if we give it enough time?

1. Train **40 epochs** after the switch, the same for every copy, so the comparison is fair.
2. Look at the last 5 epochs. The loss is **flat** when all three are true:
   - **stopped falling:** average training loss is within 15% of the 5 epochs before;
   - **accuracy is steady:** average shape accuracy changed by less than 0.5 points;
   - **no big jump:** no training or shape-test loss is above 2× its usual (median) value.
3. If a run still has a big jump at 40, report it as "not flat".

**Result (40 epochs, 2 seeds):** every copy ends at 98.8–99.4%, so the models are **slower, not permanently damaged**.

| | 20 epochs | 40 epochs |
|---|---|---|
| Training loss: no big jump | 12 of 12 | 12 of 12 |
| **Flat (all three checks)** | 11 of 12 | **9 of 12** |
| Biggest shape-test jump (limit 2×) | 2.5× | 5.9× |

- **Not flat at 40:** seed 0 N = 8 (2.2×), seed 1 N = 0 (2.1×) and seed 1 N = 8 (5.9×; shape accuracy fell briefly to 94.8%, then came back to 99.0%).
- **More epochs did not remove the jumps.** The fresh model (N = 0) has one too, so they are not proof of lost plasticity.
- **Cause: not known.** The constant learning rate is a guess; the settings rows will test it.

## Step 5. Measure the plasticity

**Question:** how much slower is each copy than the fresh model?

**How to do it**
1. Take the fresh model's final shape accuracy (epoch 40): **99.3%**.
2. The target is 90% of that: **89.4%**.
3. Count the steps after the switch until each copy reaches the target.
4. Divide by the fresh model's steps. This is the **plasticity ratio**.

> **Example, N = 16:** 176 steps ÷ 46 steps = **3.8**. It learns shape 3.8 times more slowly.

| N (color epochs) | 0 | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| Steps to target | 46 | 60 | 77 | 67 | 74 | 176 |
| Plasticity ratio (40 epochs) | 1.00 | 1.30 | 1.66 | 1.44 | 1.59 | **3.79** |
| Ratio judged at 20 epochs | 1.00 | 1.28 | 1.63 | 1.42 | 1.59 | 3.81 |

The ratio barely changes with longer training.

**How to read it:** 1 = no slowdown · 2 = twice as slow · never reaches the target = cannot learn shape in the time given.

**The plasticity point.** Our notes describe it as where the model moves from color to shape. To measure it we propose: the smallest N where the slowdown is clear, meaning the ratio is above 1.5, at that N and every larger N, in at least 4 of 5 seeds. **Thura should confirm this definition. We cannot name it yet**, because we have 2 seeds and N = 1–8 are not in order.

---

# Milestone 3: Settings (Step 6)

**Question:** which settings make the slowdown bigger or smaller?

**How to do it**
1. Choose one row of the settings table (learning rate, weight decay, batch size, batch norm).
2. Repeat Steps 2–5 for that row, with N = 0 and N = 16 only.
3. Compare N = 16 with **the N = 0 of the same row**.
4. Put all the ratios in one table. Below the original 3.81 (20 epochs, like the rows) means less slowdown; above means more.

**Why its own N = 0:** a small learning rate makes every model slow. Without its own fresh model, we would mistake "slow learning rate" for "lost plasticity".

---

# What to do next

| Order | Do this | Milestone | Owner | Finished when |
|---|---|---|---|---|
| 1 | ~~Run the mixed baselines B2, B3, B4~~ **Done** | 1 | – | Done |
| 2 | ~~Continue all 12 finished runs from 20 to 40 epochs~~ **Done** | 2 | – | Done: 9 of 12 flat |
| 3 | Run seeds 2–4 of Steps 2–4, with 40 shape epochs | 2 | Suggest Thura | Ratio with its spread for every N, 5 seeds |
| 4 | Run the settings table: 2-row pilot, then the rest | 3 | Maxine | Table filled in |
| 5 | Switch to a **new color code** after N = 0 and 16 (needs code) | 2 | Not assigned | We can say "only shape" or "everything" |
| 6 | CKA / PWCCA on saved models (needs code) | 2–3 | Thura | One figure comparing models |
| 7 | Poster | All | Thura leads | Dataset, settings, results |

**If time is short:** do row 3 and rounds 1–2 of the settings table.

**What each result would mean**

| If we see... | We can say... |
|---|---|
| Ratio grows with N in most of the 5 seeds | Longer color training slows shape learning |
| Ratio stays near 1 | No slowdown in this setup |
| New color code is learned quickly, but shape slowly | The damage is mainly to shape (our main claim) |
| Both are slow | The model is slower at everything, not only shape |
| A setting lowers the ratio | That setting may protect plasticity; repeat with more seeds |

---

# Appendix

## How to read the full switch figure (N = 8, all tests)

![Switch figure for N = 8](../results/cmnist/branch_N8.png)

- **Loss here is test loss**; the simple figure above shows training loss.
- **Every line is the same model** (average of 2 seeds) on a different test. The loss function is the same for all of them.
- **Dashed line:** the only change in training data, from matched to random. The model never trains on conflict images.

| Line | Test images | Before the switch | After the switch |
|---|---|---|---|
| Blue | Color matches the digit | About 100% | About 99% |
| Orange (**shape test**) | Random colors | About 12% | About 99% |
| Green | Color of a wrong digit | About 2% | About 99% |
| Green dotted | Same images as green; counts "answered by color" as correct | About 97% | About 0% |
| Red | Fake images with only simple patterns (Gaussian clone) | About 97–99% | Bounces, about 62–95% |

- **Before:** it answers by color. **After:** it answers by shape. Blue, orange and green overlap after the switch.
- **Red is not evidence of lost plasticity.** Before the switch, most of its rise comes from batch norm averages that do not fit the fake images (8 checkpoints tested). Its bouncing after the switch is not explained yet.
