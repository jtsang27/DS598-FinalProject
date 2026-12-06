# Experiment design: what's done, what's left (5 Dec 2026)

Follows the project proposal. Numbers: [plasticity-table.md](plasticity-table.md).

## The 4 questions

| Step | Proposal question | Status |
|---|---|---|
| **1. Main effect** (Milestone 2) | Does color first slow shape learning? | ✅ Done. Yes, about 3× slower (Ref, 5 seeds) |
| **2. Settings** (Milestone 3) | Do learning rate, weight decay and α (initial weight size) change the slowdown? | 🟡 Mostly done. 18 rows, 1 seed each. α not tested |
| **3. Fix at the switch** (interventions) | Can changing a setting at the switch undo the slowdown? Do early pauses recover more? | 🟡 Running: lr up and weight decay up, on Ref only |
| **4. Color strength** | Does a weaker color cue slow shape less? | 🟡 Color phase done, shape phase not yet |

## How every run works

- **Phase 1 (color):** train on colored digits, where color gives away the label.
- **Phase 2 (shape):** switch to random colors, so only shape works. 20 epochs. Reset the optimizer.
- **Ratio** = steps to 90% of the fresh model's final shape accuracy, N = 16 ÷ N = 0. Above 1 means slower.

## Step 2: finish the settings (same settings before and after the switch)

- **2a. α (initial weight size):** Ref with α = 0.5 and α = 2. Train the color phase, then N = 0 and N = 16. Seeds 0–2.
- **2b. More seeds:** seeds 1–2 for rows 05 (color helps), 11, 13 and 18 (color hurts).
- **Not needed:** switch runs on all 18 rows. Rows 19–21 (batch norm off) are optional.

## Step 3: fix at the switch (Ref only)

- Start from the **Ref color model**. Its checkpoints already exist, so no new color training is needed.
- At the pause, change **one** setting for the shape phase only.
- 3 seeds (0–2). 20 shape epochs.

| Change at the switch | Pause at epoch 16 | Pause at epoch 4 | Expected |
|---|---|---|---|
| Nothing changed (control) | ✅ done | ✅ done | Slowed |
| lr 0.05 → 0.1 | 🟡 running | ❌ to run | Might help |
| wd 5e-4 → 5e-3 | 🟡 running | ❌ to run | Might help |
| **lr 0.05 → 0.01** | ❌ to run | ❌ to run | Should not help (control) |
| **wd 5e-4 → 0** | ❌ to run | ❌ to run | Tests "weight decay causes the slowdown" |

- Each change also needs a **fresh model with the new setting** (N = 0), so the standard ratio can be computed.
- **Score each run two ways:**
  - **Ratio vs own fresh:** N = 16 ÷ N = 0 with the new setting.
  - **Recovery %** vs the Ref fresh model: one fixed target for all runs. 100% means as fast as a fresh model; 0% means no help.
- **Early vs late:** compare recovery at epoch 4 and at epoch 16.

## Step 4: color strength

- The color models at color 0.25 / 0.50 / 0.75 already exist (20 color epochs).
- Run the shape phase from them: N = 0 and N = 16. Seeds 0–1.

## Figures: one per question

| Figure | Answers | What it shows |
|---|---|---|
| `q1_main_effect.png` | Step 1 | Shape-test curves, fresh vs color-trained (Ref, 5 seeds), plus ratio vs color epochs N |
| `q2_settings.png` | Step 2 | Ratio heat map, lr × weight decay, one panel per batch size, plus α bars |
| `q3_switch.png` | Step 3 | Recovery % for each change, epoch-4 vs epoch-16 bars; also steps to target, with fresh and unchanged lines |
| `q4_color_strength.png` | Step 4 | Ratio vs color strength (0.25 → 1.0) |

All in `results/cmnist/`, made by the plotting script. Each figure title states its question.

## Order

1. Step 3: lr 0.01 and wd 0 at epoch 16, then all 4 changes at epoch 4.
2. Step 4: color-strength shape phase.
3. Step 2: α runs, then the extra seeds.
4. Make the 4 figures and write up.
