# Experiment handoff: Colored MNIST

*DS598 Team 2 · draft for team review · 4 Dec 2026. This document is **how to run it**: settings, run tables, rules and commands. The explanation, results and figures are in [experiment-walkthrough.md](experiment-walkthrough.md).*

**Question:** if a model trains a long time on color (easy, low-order), does it become slower at learning shape (hard, higher-order)?

**Terms**
- **Color phase / shape phase:** training where color matches the digit / training where colors are random.
- **N:** number of color-phase epochs before the switch.
- **Shape accuracy:** accuracy on test digits with random colors (`color_random` in the logs).
- **Plasticity ratio:** steps to learn shape after N color epochs ÷ steps for a fresh model (N = 0) with the same settings. 1 = no slowdown; 2 = twice as slow. "Learned" = 90% of the fresh model's final shape accuracy.

---

## 1. Who does what

| Milestone | Question it answers | Owner | Status |
|---|---|---|---|
| **1. Baseline** (Step 1) | What does the model learn from each kind of data? | Jonathan (Maxine helps) | **Done** (5 of 5; B1 and B5 have 5 seeds) |
| **2. Plasticity** (Steps 2–5) | How much does color training slow shape learning? | Thura | **Done** (5 seeds, 40 epochs; seeds 2–4 by Jonathan) |
| **3. Settings** (Step 6) | Which settings change the slowdown? | Maxine (Thura reviews, Jonathan helps) | 13 of 21 rows done (seed 0) |
| **Optional** | Pause and change a setting; color-only data | Not assigned | Not started |
| **Poster** | Left: dataset. Middle: problem and hyperparameters. Right: results | Thura | Not started |

---

## 2. Starting settings

"Start" is the value used in every finished run. Change **only** the settings a run table lists; keep the rest at Start.

| Setting | Start | Values to try | Why (from the proposal and notes) | Ready now? |
|---|---|---|---|---|
| **Learning rate** | 0.05, constant | 0.001, 0.01, 0.1 | Proposal knob; may also explain the loss spikes | Yes: `--lr` |
| **Weight decay** | 5e-4 | 0, 1e-4, 1e-3 | Proposal: should **reduce** the slowdown | Yes: `--weight-decay` |
| **Batch size** | 128 | 64, 256 | Notes: smaller batch = more noise, may help | Yes: `--batch-size` |
| **Batch norm** | On | Off | Meeting; Naomi asked if it causes the spikes | Yes: `--no-batch-norm` |
| **Initialization scale α** | 1.0 (Kaiming normal) | 0.5, 2 | Proposal: larger should **increase** the slowdown | Yes: `--alpha` |
| **Warmup / LR decay** | None | Short warmup | Naomi's feedback; may calm the start | **Needs code** |
| **Optimizer at the switch** | Reset (momentum starts at zero) | Keep it | Meeting: try last | **Needs code** |
| Optimizer | SGD, momentum 0.9 | Fixed | Keeps runs comparable | – |
| Model | ResNet18 for 32×32 images | Fixed | Same as finished runs | – |
| Color phase | Matched colors, 16 epochs | N = 0 and 16 | Largest contrast we have | Yes |
| Shape phase | Random colors, 20 epochs | **40 for Milestone 2**; settings rows 20, then 40 if not flat | Section 6 | Yes: `--phase2-epochs` |
| Image augmentation | None | Fixed | Keeps color and shape clean | – |
| Mixed precision | On | Fixed | Speed | – |
| Seeds | 0–4 (Milestone 2) | 0 first; 1–4 for the best rows | Save GPU time | Yes: `--seed` |
| Checkpoints | Dense | Dense | Thura needs them for CKA / PWCCA | Yes |

---

## 3. Milestone 1: Baseline runs

Train five **fresh** models. Change only the color mix.

| ID | Training colors | `--color-corr` | Epochs | Seeds | Status |
|---|---|---|---|---|---|
| B1 | 100% match the digit | 1.00 | 16 | 0–4 | **Done** (color-phase runs) |
| B2 | 75% match, 25% random | 0.75 | 20 | 0, 1 | **Done** |
| B3 | 50 / 50 | 0.50 | 20 | 0, 1 | **Done** |
| B4 | 25 / 75 | 0.25 | 20 | 0, 1 | **Done** |
| B5 | 100% random ("jumbled") | 0.00 | 20 | 0–4 | **Done** (N = 0 runs; use their first 20 epochs) |

- "Random" means one of 10 colors, so about 1 in 10 still matches by luck. 75% really means about 77.5% matching.
- Random colors are drawn again every time an image is seen.

---

## 4. Milestone 2: Plasticity runs

| Run | Color phase | Shape phase | Seeds | Status |
|---|---|---|---|---|
| N = 0, 1, 2, 4, 8, 16 | Done | 20 epochs | 0, 1 | **Done** |
| The same 12 runs | Not repeated | Continued from 20 to **40** epochs | 0, 1 | **Done** (job 9090200) |
| N = 0, 1, 2, 4, 8, 16 | N epochs | **40 epochs** | 2, 3, 4 | **Done** (Jonathan) |

- **Why 40:** every run gets the same time, and we can see whether big jumps come back. One run (N = 2, seed 1) had a jump at its last check, epoch 20; at 40 it passes, but three other runs do not (section 6).
- **Why all runs, not just that one:** runs of different lengths cannot be compared fairly, and the target comes from the final accuracy of the N = 0 runs.
- **The ratios barely changed with length:** for seeds 0–1, N = 16 is 3.79 at 40 epochs (3.81 at 20).
- **With all 5 seeds, N = 16 is 2.94** (2.96 at 20 epochs); every seed is between 2.1 and 3.1. N = 1–8 are 1.3–1.7. The main tables and figures in `results/cmnist/` now use all 5 seeds; `results/cmnist/seeds234/` keeps Jonathan's seeds 2–4 on their own.

---

## 5. Milestone 3: Settings runs

Runs 01–18 are the team's own table ("Test run" tab). Runs 19–21 are proposed here, to add the batch norm test from the meeting. They copy runs 03, 09 and 15 with batch norm off.

| Run | LR | Weight decay | Batch size | Batch norm | Ratio at N = 16 | Loss flat? | Status |
|---|---|---|---|---|---|---|---|
| Ref (20 epochs, 5 seeds) | 0.05 | 5e-4 | 128 | On | 2.96 (seed 0 alone: about 3.1) | N = 0 yes; N = 16 has jumps in 2 of 5 seeds | Done |
| 01 | 0.001 | 0 | 64 | On | 0.51 | No: loss still falling (no jump) | **Done** (Sophie) |
| 02 | 0.001 | 0 | 256 | On | | | To run |
| 03 | 0.001 | 1e-4 | 64 | On | 0.52 | No: loss still falling (no jump) | **Done** |
| 04 | 0.001 | 1e-4 | 256 | On | 0.58 | No: loss still falling (no jump) | **Done** |
| 05 | 0.001 | 1e-3 | 64 | On | 0.49 | No: loss still falling (no jump) | **Done** |
| 06 | 0.001 | 1e-3 | 256 | On | 0.56 | No: loss still falling (no jump) | **Done** |
| 07 | 0.01 | 0 | 64 | On | | | To run |
| 08 | 0.01 | 0 | 256 | On | | | To run |
| 09 | 0.01 | 1e-4 | 64 | On | 0.83 | No: loss still falling (no jump) | **Done** |
| 10 | 0.01 | 1e-4 | 256 | On | 0.78 | No: loss still falling (no jump) | **Done** |
| 11 | 0.01 | 1e-3 | 64 | On | **1.99** (N = 0 ends at 98.6%) | Yes | **Done** |
| 12 | 0.01 | 1e-3 | 256 | On | 0.91 | No: loss still falling (no jump) | **Done** |
| 13 | 0.1 | 0 | 64 | On | | | To run |
| 14 | 0.1 | 0 | 256 | On | | | To run |
| 15 | 0.1 | 1e-4 | 64 | On | 0.69 (fresh model slow: 180 steps) | Yes | **Done** |
| 16 | 0.1 | 1e-4 | 256 | On | **2.23** | No: loss still falling (no jump) | **Done** |
| 17 | 0.1 | 1e-3 | 64 | On | **2.16** (N = 0 ends at 96.1%) | No: shape-test jumps 2.6–2.8× | **Done** |
| 18 | 0.1 | 1e-3 | 256 | On | **3.91** | N = 0 yes; N = 16 jump 2.1× | **Done** |
| 19 | 0.001 | 1e-4 | 64 | **Off** | | | To run |
| 20 | 0.01 | 1e-4 | 64 | **Off** | | | To run |
| 21 | 0.1 | 1e-4 | 64 | **Off** | | | To run |

**Each row is 3 trainings:** color phase (16 epochs), then shape phase from N = 0 and from N = 16. Start with seed 0.

**Rules**
- Compare each N = 16 with **its own** N = 0. A lower learning rate is slower everywhere, so comparing with another row is unfair.
- Batch size changes the number of steps per epoch (937 at 64, 234 at 256). The ratio handles this, because both halves use the same batch size.
- A run that blows up is a result. Write "unstable"; don't delete it. LR 0.1 is the most likely: 0.05 already had loss spikes.
- Compare settings rows with the **20-epoch** Ref ratio (2.96 with 5 seeds), so the lengths match.
- **Results so far:** explained in [settings-results.md](settings-results.md). In short: big learning rates (0.05–0.1) usually slow shape learning 2–4×, 0.001 speeds it up about 2×, and more weight decay gives more slowdown.
- If N = 0 ends well below about 99% shape accuracy, write its final accuracy next to the ratio. A low target makes the ratio look better than it is.

### How to try the combinations

Do not try every combination of everything. Change one group at a time, in this order. Each round answers one question.

| Round | Question | Rows | What is compared | What we expect |
|---|---|---|---|---|
| **1** | Does the learning rate matter? | 01, 07, 13 | LR only (no weight decay, batch 64) | Lower LR: fewer spikes, slower learning. Effect on the ratio unknown |
| **2** | Does weight decay protect? | 09, 11, 15, 17, with 07 and 13 | Weight decay at LR 0.01 and 0.1 | Proposal: more weight decay → ratio closer to 1 |
| **3** | Does batch size matter? | 08, 14, with 07 and 13 | 64 vs 256 | Notes: smaller batch may help |
| **4** | Do the effects combine? | The other 9 of the 18 | Full 18-row table | Check that rounds 1–3 still hold |
| **5** | Is batch norm involved? | 19, 20, 21, with 03, 09, 15 | Batch norm on vs off | Unknown; may be unstable at 0.1 |
| **6** | Does α matter? | Best row with α = 0.5 and 2, batch norm **off** if it trains | α only | Proposal: larger α → larger slowdown |
| **7** | Last, if time | Warmup; keep the optimizer | One at a time on the best row | Unknown |

**Why this order:** LR and weight decay come first because they are the proposal's main knobs and need no code. α comes after batch norm because batch norm hides much of its effect: rescaling weights does not change what the layer outputs.

**Good to know**
- **LR 0.001:** weight decay barely acts in 16 epochs (by a rough estimate, about 100 times weaker than at LR 0.1). Expect rows 01, 03, 05 to look alike, and 02, 04, 06 too. This is why round 2 skips them.
- **Batch size also changes the number of steps:** 16 epochs is about 15,000 steps at 64 and 3,750 at 256. A batch-size difference may be a step-count difference.
- **Best row** = stable, flat, shape accuracy near 99%, and the ratio closest to 1. Also keep the **worst** stable row: the contrast is the result.
- **One seed is only a hint.** Repeat the best row, the worst row and Ref with seeds 0–4 before making a claim.

**If time is short:** rounds 1 and 2 only (7 rows, about 3–5 GPU hours, one seed).

**What the first rows changed in the plan**
- Round 2's question has a first answer: at LR 0.01 and 0.1, more weight decay made the ratio **bigger**, not smaller, in all 4 pairs (e.g. row 18: 3.91 vs row 16: 2.23). Repeat with seeds 1–4 before trusting it.
- "Loss flat?" is "No" for most rows only because the loss keeps falling at small learning rates; no row has a jump. We don't extend them to 40 for now, because the ratio uses the first epochs only. Decide as a team (section 9).

---

## 6. When is the loss "flat"?

**Main rule (after the switch).** Compare half-epoch checks from the last 5 epochs. Flat when **all three** hold:

| Check | Limit |
|---|---|
| Stopped falling | Average training loss within 15% of the 5 epochs before |
| Accuracy steady | Average shape accuracy changed by less than 0.5 points |
| No big jump | No training or shape-test loss above 2× its median |

- The jump **at** the switch is expected and does not count.
- Milestone 2: all runs train to 40 epochs. Not flat at 40: write "not flat at 40".
- Settings rows: 20 epochs. If one has a **big jump**, extend its N = 0 and N = 16 together to 40. If it is not flat only because the loss is still falling, see section 9, decision 6.
- **Result at 40 epochs (5 seeds):** 25 of 30 pass. Not flat at 40: seed 0 N = 8 (2.20×), seed 1 N = 0 (2.11×), seed 1 N = 8 (5.85×), seed 2 N = 0 (2.10×), seed 4 N = 4 (2.43×). All are shape-test jumps; no training loss goes above 1.52×.
- **Result at 20 epochs (5 seeds):** 25 of 30 pass; the five that fail are all shape-test jumps (2.2–3.2×).
- **Settings rows at lr 0.001 and 0.01:** no jump above 2× in any run. Most fail "stopped falling": the loss is still dropping more than 15% from an already tiny value (0.0002–0.03).
- **Settings rows at lr 0.1:** jumps come back (rows 17, 18: 2.1–2.8×). So the jumps seem tied to large learning rates (0.05–0.1).
- B2–B4 (20 epochs) use the same rule: 5 of 6 pass. B3 seed 0 fails narrowly (2.05×); we report it and do not rerun it unless the team wants to (40 epochs would be a new training). B1 does not: its loss is near zero, so percentages mean little.

**Optional extra test (before the switch).** The color loss is tiny but spikes, and its usual (median) value rises slightly. By the 0.01 rule below, seed 1 is settled and seed 0 is not:

| Epochs | 1–4 | 4–7 | 7–10 | 10–13 | 13–16 |
|---|---|---|---|---|---|
| Usual loss, seed 0 | 0.0002 | 0.0004 | 0.0004 | 0.0005 | 0.0007 |
| Usual loss, seed 1 | 0.0002 | 0.0004 | 0.0024 | 0.0007 | 0.0007 |
| Biggest loss, seed 0 | 0.001 | 0.015 | 0.001 | 0.001 | **0.147** |
| Biggest loss, seed 1 | **0.066** | 0.001 | **0.061** | 0.003 | 0.004 |

To see whether time or a lower learning rate helps, train a longer color phase, then switch at N = 0, 16, 32 and 64. A color run is **settled** if no logged training loss is above 0.01 in its last 5 epochs.

| Test | Color phase | LR | Other settings | Seeds | Question |
|---|---|---|---|---|---|
| **L1** | 64 epochs | 0.05 | Start values | 0, 1 | Does longer training settle the loss? |
| **L2** | 64 epochs | 0.01 | Start values | 0, 1 | Does a lower LR settle it? |

---

## 7. Order of work

| # | Milestone | Do this | Owner | After | GPU time (estimate) |
|---|---|---|---|---|---|
| 1 | All | Agree on the open decisions (section 9) | All | – | – |
| 2 | All | Update the SCC copy (`git pull`) | Maxine | – | – |
| 3 | 1 | ~~Run B2–B4, 2 seeds~~ **Done** (job 9089808) | – | – | took 17 min |
| 4 | 2 | ~~Continue all 12 finished runs to 40 epochs~~ **Done** (job 9090200) | – | – | took 14 min on 2 GPUs |
| 5 | 2 | ~~Run seeds 2–4 for every N, 40 epochs~~ **Done** (Jonathan) | – | – | – |
| 6 | 3 | ~~Pilot: row 01~~ **Done** (Sophie, job 9096892) | – | – | took 28 min |
| 7 | 3 | ~~Rows 03–06, 09–12, 15–18~~ **Done** (jobs 9097507, 9098229–32, 9102380–83); then 02, 07, 08, 13, 14 | Maxine | 6 | 10–30 min per row on 1 GPU |
| 8 | 3 | Rows 19–21 (batch norm off) | Maxine | 7 | 1–2 h |
| 9 | 3 | Fill in the table; repeat the 2–3 most interesting rows and Ref with more seeds | Maxine, Thura | 7, 8 | 2–4 h |
| 10 | 2 | New-color-code check (needs code) | Not assigned | 1 | – |
| 11 | 2–3 | CKA / PWCCA between saved models (needs code) | Thura | 3, 7 | – |
| 12 | 2 | Optional: long color phase L1, L2 (section 6) | Maxine (suggested) | 9 | 4–6 h |
| 13 | All | Put final figures on the poster | Thura leads | 9 | – |

Times are scaled from our logs (4–8 minutes per training at batch size 128 on a V100). Queue waiting is not included. If time is short, do rows 1, 2, 5, 6 and rounds 1–2 of row 7.

---

## 8. How to run

Log in to the SCC, then:

```bash
cd /projectnb/ds598ns/projects/Team2project && git pull
```

| Milestone | What | Command |
|---|---|---|
| 1 | Mixed baselines B2, B3, B4 (seeds 0 and 1) | `qsub jobs/cmnist_baselines.qsub` |
| 2 | Continue the 12 finished runs to 40 epochs (done) | `qsub jobs/cmnist_extend.qsub` |
| 2 | Seeds 2 and 3, color phase (then `SEEDS="4"`) | `qsub -v SEEDS="2 3" jobs/cmnist_phase1.qsub` |
| 2 | Seed 2, shape phase (also 3 and 4) | `qsub -hold_jid cmnist_p1 -v SEED=2,EPOCHS=40 jobs/cmnist_phase2.qsub` |
| 3 | Pilot | `bash jobs/submit_sweep.sh rows "01 13"` |
| 3 | One round (1 to 5) | `bash jobs/submit_sweep.sh round 1` |
| 3 | **One row on one GPU** (starts sooner when the queue is busy) | `qsub -N sweep_15 -l gpus=1 -pe smp 4 -t 1 -v ROWS=15,SEED=0,SCHEDULE=dense jobs/cmnist_sweep.qsub` |
| 3 | Extend one row to 40 epochs | `qsub -t 1 -v ROW=07,SEEDS=0 jobs/cmnist_extend.qsub` |
| Optional | Long color phase L1, L2 | `qsub jobs/cmnist_long.qsub` |

To see a sweep command without submitting it, put `DRY=1` in front. The sweep's rows are in `configs/sweep_rows.csv`.

**Busy queue:** `submit_sweep.sh` asks for 2 GPUs per task (2 rows). When the queue is busy, a task can wait a long time for 2 free GPUs on one node. Submitting each row on its own with 1 GPU (command above) usually starts sooner. On 4 Dec, rows 09–12 waited over 20 minutes as 2-GPU tasks; as 1-GPU jobs all four started within 17 minutes. Also note: in a 2-row task, if one row fails, the job stops the other row too (resubmit to resume).

**Reusing saved models**
- The 12 finished runs **continued from their saved epoch-20 checkpoints** to 40; nothing is retrained. Old checkpoints are kept.
- Seeds 2–4, the settings rows and the long color runs are **new trainings**: their seed, colors or settings differ, so no saved model fits.

**Before you start**
- **Permissions:** the folder is writable by group `ds598ns` (set 4 Dec). Job scripts use `umask 002`, so their files stay writable for the team. Add `umask 002` to your `~/.bashrc` too. Add new runs; never delete someone else's.
- Check `qstat -u $USER` first. Never submit a job that is already queued or running. Resubmitting a finished or stopped job resumes it.
- Check space (`df -h .`). One settings row (3 trainings) uses about 4 GB, so the remaining 8 rows need about 32 GB; the drive had 131 GB free on 4 Dec (it is shared with other projects).

**Where results go**
- Logs: `logs/cmnist/<run name>/metrics.csv`
- Saved models: `checkpoints/cmnist/<run name>/`
- Figures and tables: `figures/cmnist/` (`baseline.png`, `switch_simple_N8.png`, `flatness.csv`, `sweep_table.csv`, `plasticity_table.csv`, and **`sweep_shape.png`, `sweep_loss.png`**: one panel per settings row, N = 0 vs N = 16). The main figures use the starting settings only.
- 20-epoch tables, any time: `python -m plasticity.plot --root . --experiment cmnist --max-phase2-epochs 20`

---

## 9. Open decisions

| # | Decision | Suggestion |
|---|---|---|
| 1 | The meeting summary says both 16–25 runs and 6 (3 LRs × batch norm on/off). The team table has 18. | Keep the 18 and add 3 without batch norm (21) |
| 2 | Use only N = 0 and 16 in Milestone 3? | Yes. Add other N only for the interesting rows |
| 3 | Add warmup? | Not in this round, so we can compare with the finished runs |
| 4 | ~~Who can write to the SCC folder?~~ | **Done:** group `ds598ns` can write (4 Dec) |
| 5 | The meeting said "correct color" data. Does that mean 100% matching? | Assumed yes |
| 6 | Settings rows that are "not flat" only because the loss is still falling (no jump): extend to 40? | No for now: the ratio is decided in the first epochs. Extend only rows with a big jump |
| 7 | Which rows get seeds 1–4? | Rows 11, 16, 18 (the weight-decay effect) and 05 (the speed-up) |

---

## 10. Write each result the same way

1. **Question** – one sentence.
2. **What we changed** – one setting.
3. **Table and one figure.**
4. **What we saw** – two sentences with numbers.
5. **What we can't say yet** – seeds, unstable runs, not flat.
6. **Where the files are.**
