# Our experiment and what we found, step by step

*DS598 Team 2 · 8 Dec 2026 · all runs finished. This document explains **what** we did, **why**, and **what we found**, with the figure behind every finding. How to run everything is in the [README](../README.md); the proposal is summarized in [proposal-summary.md](proposal-summary.md).*

**Contents**
1. The idea in one minute
2. Three words to know: N, step, faster / slower
3. **The whole result as one story** (the main part)
4. How we did it (methods, step by step)
5. Files
6. Key takeaways

---

## 1. The idea in one minute

A handwritten digit has two clues: its **color** (easy) and its **shape** (hard).

We let a model learn only the easy clue for a while. Then we take that clue away, so it must learn the hard one. **If it learns the hard clue more slowly than a fresh model, the easy training reduced its ability to learn.** That ability is called **plasticity**.

Our proposal asked two things: does this slowdown happen, and can **hyperparameters** make it bigger or smaller (or undo it)?

**The project in one paragraph (ready to say):**

> Our question is: if a model first learns an easy feature, colour (a low-order statistic), does it learn the harder feature, shape (a higher-order statistic), more slowly later than a fresh model? And can hyperparameters, or a change at the switch, reduce that slowdown?
>
> We use Colored MNIST with ResNet-18. In the colour phase, each digit has its own colour, so colour gives the answer. After N epochs we switch to random colours, so only shape works. The fresh model (N = 0) skips the colour phase. We measure how many steps each model needs to reach 90% of the fresh model's final shape accuracy, and divide by the fresh model's steps: that's the slowdown ratio.
>
> We tested three things:
> 1. **Settings:** learning rate, weight decay, batch size, starting weight size and batch norm, kept the same before and after the switch.
> 2. **A change at the switch:** we paused early (epoch 4) or late (epoch 16) and changed only the learning rate or weight decay.
> 3. **A weaker shortcut:** colour matched the digit only 25%, 50% or 75% of the time.

---

## 2. Three words to know

**N = the number of color epochs before the switch.** One epoch = the model sees all 60,000 training images once.

```
 Phase 1: color gives the answer       |  Phase 2: random colors, only shape works
 [epoch 1][epoch 2] ... [epoch N]      |  SWITCH ->  step 1, 2, 3 ... (20 epochs)
```

| N | Meaning |
|---|---|
| 0 | No color training: the **fresh model**, our baseline |
| 1, 2, 4, 8 | Short color training, then the switch |
| **16** | Long color training, then the switch: **our main comparison** |
| 4 and 16 (Chapter 4 only) | An **early** and a **late** pause, where we also change a setting |

**Step = one weight update** after the switch, on one batch of 128 images. We count steps, not epochs, because shape is learned fast: a fresh model needs about 58 steps, only about 1/8 of an epoch.

**Faster / slower:**
- "Learned shape" = reached **90% of the fresh model's final shape accuracy** (about 89%).
- **Ratio** = steps for the color-trained model ÷ steps for the fresh model **with the same settings**.

| Ratio | Meaning |
|---|---|
| 1 | Same speed: color training did nothing |
| Above 1 | **Slower** (2.4 = needs 2.4× as many steps) |
| Below 1 | **Faster**: color training gave a head start |

A setting **makes it slower or faster** when it moves the ratio clearly, in every seed. **No clear effect** means the difference is smaller than the normal seed-to-seed spread (Ref alone ranges 2.1–3.1), so we cannot tell the direction.

**The data and the tests** (test images the model never trains on):

| Kind of image | Color of a "7" | Used for |
|---|---|---|
| **Matched** | Always the "7" color | Training: color gives the answer |
| **Random** | Any of 10 colors | Training: only shape gives the answer |
| **Mixed** (e.g. 75/25) | Usually the "7" color, otherwise random | Training: color helps but is not always right |
| **Conflict** | Always a *different* digit's color | Testing only |

| Test | A model using color only | A model using shape |
|---|---|---|
| Matched | About 100% | About 99% |
| Random (**"shape test"**) | **About 10%** (guessing) | **About 99%** |
| Conflict | **Near 0%** (follows the wrong color) | **About 99%** |

The matched test cannot tell the two apart. **The shape test is our main number.**

---

## 3. The whole result as one story

Each chapter answers the question the previous one raises.

| Chapter | Question | Answer | Evidence |
|---|---|---|---|
| 1 | Does a perfect shortcut slow later learning? | – (the question) | – |
| 2 | Does it? | **Yes, 2.4× slower**, but it still gets to 99% | `q1_main_effect.png`, `switch.png` |
| 3 | What controls the size? | **Learning rate** (and batch norm) | `q2_settings.png`, `sweep_shape.png` |
| 4 | Can a change at the switch fix it? | **No** | `q3_switch.png` |
| 5 | When does it happen at all? | **Only with a perfect shortcut** | `q4_color_strength.png`, `baseline.png` |

### Chapter 1. The question

Networks learn easy features before hard ones. If a network first learns a **perfect shortcut** (color = digit), is it slower to learn the **real feature** (shape) later?

Setup: Colored MNIST, ResNet-18, SGD with momentum. Reference settings ("**Ref**"): learning rate 0.05, weight decay 5e-4, batch 128. 20 shape epochs after the switch.

### Chapter 2. Yes: the shortcut slows shape learning down

After 16 color epochs, the fresh model learns shape in **58 steps**; the color-trained model needs **172 steps**.

| Color epochs before the switch (N) | 0 (fresh) | 1 | 2 | 4 | 8 | **16** |
|---|---|---|---|---|---|---|
| Steps to learn shape | 58 | 95 | 98 | 88 | 75 | **172** |
| Ratio (seed-mean curve) | 1 | 1.62 | 1.68 | 1.50 | 1.28 | **2.96** |
| Seeds clearly slowed (ratio above 1.5) | – | 3 of 5 | 4 of 5 | 1 of 5 | 2 of 5 | **5 of 5** |

**Evidence:**

![Q1: shape learning after the switch, fresh vs 16 color epochs; slowdown vs N](../results/cmnist/q1_main_effect.png)

*Left: shape-test accuracy after the switch (mean ± 1 SD, 5 seeds); the purple N = 16 curve rises later than the black fresh curve. Right: the ratio for each N; grey dots are single seeds.*

![All copies close up at the switch](../results/cmnist/switch.png)

*Left: right after the switch the color-trained models' loss jumps to about 9–18: they are confidently wrong because they still trust color. Right: the fresh model (black) learns shape first; N = 16 (purple) is slowest.*

**What it shows:**
- **2.4× slower** on average over the 5 seeds (each seed between 2.1 and 3.1). The seed-mean curve gives 2.96; both are correct, the poster uses 2.4.
- **N = 16 is the only point where every seed is clearly slowed.** N = 1–8 are only a bit slower (1.3–1.7) and not in order, so N = 16 is the comparison used in Chapters 3–5.
- **Delayed, not blocked:** every model ends at about 99% shape accuracy (also at 40 epochs).

→ *If there is a delay, what controls how big it is?*

### Chapter 3. The learning rate controls it

We repeated the N = 0 vs N = 16 test for each setting, always comparing with the fresh model of **the same** setting.

| Setting | Effect on the slowdown | Seeds |
|---|---|---|
| **Learning rate 0.001** (low) | **Faster**: ratio about 0.5 | 1–3 per cell |
| **Learning rate 0.01** | Slightly faster: about 0.8 (one cell 2.12) | 1–3 |
| **Learning rate 0.1** (high) | **Slower**: mostly 2–3.5× (one cell 0.69) | 1–3 |
| **Batch norm off** | **Slower** at lr 0.001 (1.53 vs 0.52 with it on) | 1 |
| Weight decay | No clear effect (no consistent direction) | 1–3 |
| Batch size | No clear effect | 1–3 |
| Starting weight size α | No clear effect (seeds overlap) | 3 |

Full grid (ratio; batch 64 / batch 256; **bold = 3 seeds**, the rest 1 seed):

| lr ↓ / wd → | 0 | 1e-4 | 1e-3 |
|---|---|---|---|
| **0.001** | 0.51 / 0.59 | 0.52 / 0.58 | **0.48** / 0.56 |
| **0.01** | 0.82 / 0.81 | 0.83 / 0.78 | **2.12** / 0.91 |
| **0.1** | **2.69** / 2.23 | 0.69 / 2.23 | 2.16 / **3.51** |

| α (Ref settings) | 0.5 | 1 (Ref) | 2 |
|---|---|---|---|
| Ratio, seed-mean curve | 3.15 | 2.96 | 4.04 |
| Ratio per seed | 3.18, 3.17, 1.64 | 3.08, 2.49, 2.16, 2.20, 2.14 | 3.18, 1.84, 4.33 |

| Batch norm (lr × wd 1e-4, batch 64, 1 seed) | On | Off |
|---|---|---|
| lr 0.001 | 0.52 | **1.53** |
| lr 0.01 | 0.83 | 0.98 |
| lr 0.1 | 0.69 | blew up in the color phase (no result) |

**Evidence:**

![Q2: slowdown ratio by learning rate x weight decay, batch 64 and 256](../results/cmnist/q2_settings.png)

**How to read the figure:**
- **Each box = one setting.** The row is the learning rate, the column is the weight decay, and the big number is that setting's **slowdown ratio** (steps for the color-trained model ÷ steps for a fresh model with the same setting). The left map uses batch size 64, the right one 256.
- **The colors show the direction.** White = 1 = same speed as a fresh model. **Blue = below 1**: the color-trained model learns shape *faster* (a head start). **Red = above 1**: it learns shape *slower*. The darker the box, the bigger the effect. Bold numbers marked "3 seeds" were repeated 3 times; the others were run once, so trust the bold ones more.
- **Read it top to bottom.** The top row (lr 0.001) is blue in every box, the middle row (lr 0.01) is near white, and the bottom row (lr 0.1) is mostly red. That is the main message: the learning rate decides the direction. Left to right (weight decay) there is no such steady change.

*(α, the starting weight size, is not in the figure: its seeds overlap, so it is shown only in the α table above.)*

![Shape test after the switch, one panel per settings row](../results/cmnist/sweep_shape.png)

*One panel per settings row: fresh (N = 0) vs color-trained (N = 16).*

**How to explain it:**
- **Learning rate works in both directions.** Read the heat maps top to bottom: lr 0.001 is blue in every cell (0.5–0.6: color training gives a *head start*), lr 0.01 is near 1, and lr 0.1 is mostly red (2.2–3.5: *slower*). The same pattern appears at batch 64 and 256, so the learning rate decides whether color training helps or hurts.
- **Why lr 0.001 looks like a head start:** the color-trained model needs about 175 steps at both lr 0.001 and lr 0.05; what changes is the fresh model, which is slow at lr 0.001 (about 330 steps vs 58). So a low learning rate does not "protect" the color-trained model; it makes the fresh comparison slow.
- **Weight decay and α have no consistent direction.** Left to right (weight decay), the colors don't change the same way in every row: 2.1 at lr 0.01 and 0.7 at lr 0.1 break any pattern. In the α table the per-seed ratios overlap the Ref ones (α = 0.5: 1.6–3.2; α = 1: 2.1–3.1; α = 2: 1.8–4.3), so neither "more" nor "less" slowdown can be claimed.

**What this means for our proposal:**

The proposal predicted that hyperparameters change how much color training slows later shape learning, with two specific guesses: **more weight decay → less slowdown**, and **larger starting weights (α) → more slowdown**.

| Hyperparameter | Proposal prediction | Result | Meaning |
|---|---|---|---|
| **Learning rate** | A knob to test (no direction predicted) | **Changes it in both directions** | ✅ The main hypothesis holds: hyperparameters do change the slowdown, and the learning rate is the one that matters |
| Weight decay | Less slowdown | No consistent direction | ❌ Not supported |
| α (starting weight size) | More slowdown | Seeds overlap | ❌ Not supported (only 3 seeds, so a small effect could be hidden) |

1. **The slowdown is not fixed.** The same 16 epochs of color training can give a head start (lr 0.001, ratio about 0.5) or a 3.5× delay (lr 0.1). So losing plasticity depends on **how** the network is trained, not only on **what** it was trained on.
2. **The size of the training steps matters more than the size of the weights.** The learning rate sets how big each update is; weight decay and α control how big the weights are, and they did not change the result.
3. **A possible explanation (not tested yet):** with a high learning rate the network moves far during color training and settles deep into a "color solution" that is hard to leave; with a low learning rate it moves less in 16 epochs and stays closer to where it started, which is easier to redirect to shape. The planned probes (dormant neurons, NTK alignment) could test this.

> **For the poster:** The learning rate, not weight decay or starting weight size, decides whether a color shortcut helps or hurts later shape learning: low lr gives a head start (0.5×), high lr a delay (2–3.5×).

→ *If settings matter, can we fix the delay by changing a setting at the moment of the switch?*

### Chapter 4. No: changing a setting at the switch does not fix it

We took the Ref color model, paused it **early (epoch 4)** or **late (epoch 16)**, and changed **one** setting for the shape phase only. 5 seeds each. A fresh model needs **53 steps** in this per-seed count.

| Change at the switch | Steps, pause at 4 | Steps, pause at 16 | Final shape accuracy | Verdict |
|---|---|---|---|---|
| Nothing changed (control) | 76 ± 16 | 127 ± 17 | 99.0% | – |
| lr 0.05 → 0.1 (up) | 67 ± 14 | 133 ± 35 | 98.7% | No real help (within the spread) |
| lr 0.05 → 0.01 (down) | **140 ± 43** | 134 ± 40 | 99.3% | Worse when the pause is early |
| wd 5e-4 → 5e-3 (up) | 76 ± 14 | **151 ± 37** | **91–93%** | Worse: slower and less accurate |
| wd 5e-4 → 0 (off) | 76 ± 15 | 129 ± 18 | 99.4% | No effect at all |

*Mean ± spread over 5 seeds; each seed is scored against its own fresh model, so 127 / 53 = 2.4, the same slowdown as Chapter 2.*

**Evidence:**

![Q3: steps to learn shape for each change, pause at epoch 4 and 16](../results/cmnist/q3_switch.png)

*A: bars = mean steps over 5 seeds, lines = ±1 SD; dashed line = fresh model. The hatched bars are the **control**: the colour-trained model switched with its original settings (no change). A change helps only if its bar is clearly below the control at the same pause. B: final shape accuracy.*

**What it shows:**
- **None of the 4 changes is faster than "nothing changed."** Two are slower.
- **Weight decay is not the cause:** turning it off gives the same speed.
- **Pausing early means less delay** (76 vs 127 steps), but only because there was less color training. The changes don't work better early.
- Careful with lr → 0.1: its own ratio looks good (1.19) only because a *fresh* model at lr 0.1 is slow (142 steps). In real steps it is not faster.

→ *So when does the delay happen at all?*

### Chapter 5. Only when the shortcut is perfect

Color strength = the share of color-phase images whose color gives the label.

| Color strength | 0.25 | 0.50 | 0.75 | 1.0 (Ref) |
|---|---|---|---|---|
| Shape accuracy at the switch | 99% | 99% | 99% | about 10% (guessing) |
| Ratio | 0 (already learned) | 0 | 0 | **2.96** |
| Seeds | 2 | 2 | 2 | 5 |

**Evidence:**

![Q4: ratio vs color strength](../results/cmnist/q4_color_strength.png)

*0 = no steps needed: shape was already learned during the color phase.*

![Baselines B1 to B5: fresh models trained on each color mix](../results/cmnist/baseline.png)

*The same thing without any switch: only the 100%-matched model (B1) stays on color; every mix with some random colors learns shape (about 99%).*

**What it shows:**
- When color is only **sometimes** right, the model cannot rely on it, so it learns shape during the color phase. There is nothing left to slow down.
- **The delay appears only when color is a perfect shortcut.**

### The ending in one sentence

**A perfect shortcut makes a network about 2.4× slower to learn the real feature later. A high learning rate makes it worse, and changing the learning rate or weight decay at the switch does not undo it.**

### How strong is each result? (checked against the proposal)

| Proposal claim | Result | How strong |
|---|---|---|
| **Learning colour first slows later shape learning** | Yes: 2.4× slower | **Strong.** All 5 seeds are above 1 (2.1–3.1). A rough one-sample t-test on the log ratio gives p ≈ 0.0002 with 5 seeds. **This is the main significant result.** |
| **Hyperparameters change the slowdown** | Learning rate does, in both directions | **Fairly strong.** All 6 lr 0.001 cells are 0.48–0.59 and lr 0.1 is mostly 2–3.5. The direction is consistent, but most cells have 1 seed. |
| Weight decay *reduces* the slowdown | Not found | **Not supported.** No consistent direction. |
| Larger α *increases* the slowdown | Not found | **Not supported.** 3 seeds, which overlap. |
| An intervention at the switch can undo it | No | **Clear negative result** (5 seeds; none faster, two slower). Negative results count as findings, but only for these 4 changes. |
| Batch norm | Slower at low lr | **Suggestive only** (1 seed). |
| Weaker shortcut → less slowdown | Yes, none at all | **Very clear but qualitative** (99% at the switch, 2 seeds). |

*The t-test was not planned in advance and uses only 5 seeds; on the poster, "consistent across all 5 seeds" is the safer wording.*

Limitations: one dataset and one model; most settings cells have 1 seed; the mechanism (why the network is slower) is not tested yet.

---

## 4. How we did it (methods, step by step)

```
MILESTONE 1: BASELINE
  Step 1   Train fresh models on different mixes of color and random

MILESTONE 2: PLASTICITY (main goal)     <- one connected experiment
  Step 2   Train on color, save copies
              |  each copy is the starting model of Step 3
  Step 3   Switch to random colors, so the model must learn shape
              |  keep training the same model
  Step 4   Train until the loss is flat: no more big jumps
              |
  Step 5   Measure: how much slower than a fresh model?

MILESTONE 3: SETTINGS AND INTERVENTIONS
  Step 6   Repeat Steps 2-5 with other learning rates, etc.  (Chapter 3)
  Step 7   Pause, change one setting at the switch           (Chapter 4)
  Step 8   Weaker color cue                                  (Chapter 5)
```

| Milestone | Question | Status |
|---|---|---|
| **1. Baseline** | Does color help fully, partly or not at all? | **Done** (B1, B5: 5 seeds; B2–B4: 2 seeds) |
| **2. Plasticity** | How slow is shape learning after color? | **Done** (5 seeds, 20 and 40 shape epochs) |
| **3. Settings and interventions** | Which settings change the slowdown, and can we fix it? | **Done** (21 settings rows, α, 4 switch changes × 2 pauses, 3 color strengths) |

**How they connect:** Milestone 1 shows what "learned color" and "learned shape" look like. Milestone 2 moves one model from the first to the second. B1 is the color phase of Milestone 2, and B5 is its fresh model (N = 0).

### Step 1. Baseline: five color mixes, no switch

Five separate fresh models, each trained on one color mix with **no switch**:

| | Training colors | Epochs | Shape test at step 32 | At step 64 | Final | Conflict test | It learned |
|---|---|---|---|---|---|---|---|
| **B1** | 100% matched | 16 | 11% | 15% | **11.3%** | 1.1% | Color |
| **B2** | 75% matched | 20 | 52% | 84% | **99.0%** | 98.8% | Shape |
| **B3** | 50 / 50 | 20 | 60% | 88% | **99.1%** | 99.0% | Shape |
| **B4** | 25 / 75 | 20 | 78% | 93% | **99.2%** | 99.2% | Shape |
| **B5** | 100% random | 20 | 74% | 91% | **99.0%** | 99.0% | Shape |

- **Only B1 stays on color.** More matching color means a slower start, but every mix ends at about 99%.
- **A low loss does not mean the model learned shape:** B1 has the lowest loss and fails the shape test.

### Step 2. Train on color

Start a new model, train on **matched** colors (this is B1), and save a copy after **N = 0, 1, 2, 4, 8 and 16 epochs**. Small loss spikes can appear here.

### Step 3. Switch to shape

1. Take each copy from Step 2.
2. Change **only the training data**: colors become random. Model, learning rate and batch size stay the same; the optimizer restarts for every copy, including N = 0.
3. Give every copy the same images in the same order.
4. Check often at the start: every 16 steps for the first two epochs.

**One big jump at the switch is expected:** the model still trusts color, so it is confidently wrong.

![Simple switch figure, N = 8](../results/cmnist/switch_simple_N8.png)

*One copy start to end (N = 8, mean of 5 seeds). Left: the loss is near zero on color, jumps to about 9 at the switch, then falls. Right: the shape test stays near guessing during color training (12%), then rises to 99%.*

### Step 4. Train until the loss is flat

Look at the last 5 epochs. The loss is **flat** when all three hold: training loss within 15% of the 5 epochs before; shape accuracy changed by less than 0.5 points; no loss above 2× its usual (median) value.

| | 20 epochs | 40 epochs |
|---|---|---|
| Training loss: no big jump | 30 of 30 | 30 of 30 |
| **Flat (all three checks)** | 25 of 30 | **25 of 30** |
| Biggest shape-test jump (limit 2×) | 3.2× | 5.9× |

- Every copy ends at 98.6–99.4%: **slower, not permanently damaged.**
- The 5 runs that are not flat all have shape-test jumps; the fresh model has one too, so they are not proof of lost plasticity. They seem tied to large learning rates (0.05–0.1); runs at 0.001 and 0.01 have none.
- **20 vs 40 shape epochs give the same ratios** (also for the switch runs and row 01): the slowdown happens in the first 1–3 epochs, so 20 epochs are used everywhere.

### Step 5. Measure the slowdown

1. Take the fresh model's final shape accuracy (about 99.2%).
2. The target is 90% of that (about 89%).
3. Count the steps after the switch until each copy reaches the target.
4. Divide by the fresh model's steps: the **ratio** (Section 2).

**Two ways to average 5 seeds**, both used in this document:
- **Seed-mean curve:** average the 5 accuracy curves, then measure once → 172 ÷ 58 = **2.96**.
- **Per seed:** measure each seed against its own fresh model, then average → **2.4** (range 2.1–3.1). Chapter 4 and the poster use this one.

**The plasticity point** (proposed): the smallest N where the ratio is above 1.5 at that N and every larger N, in at least 4 of 5 seeds. By this definition it is **N = 16** (5 of 5 seeds); we tested no N between 8 and 16.

### Step 6. Settings (Chapter 3)

1. Pick one settings row (learning rate, weight decay, batch size, batch norm) or one α.
2. Repeat Steps 2–5 with **N = 0 and N = 16 only**.
3. Compare N = 16 with **the N = 0 of the same row.** A small learning rate makes every model slow; without its own fresh model we would mistake "slow learning rate" for "lost plasticity".
4. Seeds: 1 per row; 3 for the key rows (05, 11, 13, 18) and for α.

### Step 7. Pause and change a setting at the switch (Chapter 4)

1. Start from the **Ref color model** (no new color training needed).
2. Pause at epoch 4 or 16 and change **one** setting for the shape phase only: lr up (0.1), lr down (0.01), weight decay up (5e-3), weight decay off (0).
3. Each change also gets its own fresh model (N = 0 with the new setting).
4. 5 seeds, because these differences are small next to the seed spread.
5. Score per seed against the Ref fresh model. (A first version averaged the curves first; it swung too much as seeds were added: lr → 0.01 went from −3% to +41% "recovery".)

### Step 8. Weaker color cue (Chapter 5)

Use the color models from Milestone 1 with color strength 0.25, 0.50 and 0.75 (20 color epochs). Run the shape phase from N = 0 and N = 16. 2 seeds.

---

## 5. Files

| File | What |
|---|---|
| `results/cmnist/q1_main_effect.png` … `q4_color_strength.png` | One figure per chapter (2–5) |
| `results/cmnist/q2_settings.png` | Chapter 3 figure: slowdown ratio heat map, learning rate × weight decay, batch 64 and 256 |
| `results/cmnist/q2_settings_poster.png` | Older poster version (heat map plus α panel) |
| `results/cmnist/baseline.png`, `switch.png`, `switch_simple_N8.png`, `branch_N8.png` | Milestone 1–2 figures |
| `results/cmnist/sweep_shape.png`, `sweep_loss.png` | One panel per settings row |
| `results/cmnist/plasticity_table_20ep.csv` | Chapter 2: ratio by N |
| `results/cmnist/sweep_table_20ep.csv` | Chapter 3: all 21 settings rows |
| `results/cmnist/switch_table_20ep.csv` | Chapter 4: with per-seed steps |
| `results/cmnist/metrics/` | Raw metrics for every run |

---

## 6. Key takeaways

1. **Perfect colour slows shape learning.** After 16 epochs on a perfect colour shortcut, the network needs **2.4× more steps** to learn shape than a fresh network (5 seeds, range 2.1–3.1×).
2. **The learning rate sets how big the slowdown is.** A high learning rate (0.1) makes it **even slower, up to 3.5×**. A low one (0.001) gives **0.5×**, which looks like a head start, but only because the fresh network is also slow at that rate.
3. **Changing a setting at the switch does not fix it.** No change to the learning rate or weight decay beat the control, and two made it worse: a lower learning rate at the early pause, and more weight decay at the late pause.
4. **We only saw it with a perfect shortcut.** When colour matched the label only 25–75% of the time, the network had already learned shape before the switch (99% accuracy).
