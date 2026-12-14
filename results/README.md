# Experiment records

## Block selection over 25 steps

[Per-step measurements](ddqn/steps.csv) · [Run instructions](../ddqn/) · [Plot script](../tools/plot_blocks.py)

![The selected block and the first-vector ratio at each step](ddqn/blocks.png)

The first two actions reduced rows 5–14 and 2–23, respectively. The first-vector ratio stayed at 1.617338 while the reward changed. The ratio fell on steps 3, 9 and 16. The reward also tracks changes in angles and orthogonality across the basis, so it can change while the first vector keeps the same length.

## Training on a 50-dimensional basis

[2,000 sampled episodes](ddqn/training.csv) · [Plot script](../tools/plot_training.py)

The training run used a P100 GPU, mixed precision, a replay batch of 256 and 25 steps per episode. The log records every fifth episode. The lowest printed ratio, **1.084385**, first appears at episode 360 and recurs at 425, 1,335, 1,815 and 1,820.

![First-vector ratio, reward and replay loss from the original training run](ddqn/training.png)

The first infinite loss appears at episode 1,755. Every recorded loss from episode 1,960 onward is NaN. From episode 1,965 through 10,000 the recorded reward stays at −0.100 and the ratio stays at 1.617338. The plot magnifies the early part of the run and the CSV retains the full record.

The `robust` columns use high-precision Gram–Schmidt measurements, sampled at reset and every five steps. The `fast` columns use floating-point measurements every step. The `min` and `last` columns give the lowest and final measured values in the episode. The historical `updates` field counts replay calls with a nonzero returned loss, each containing two optimizer steps.

## BGJ sieve records

[Eleven runs](bgj/runs.csv) · [Original measurements](bgj/raw/) · [Summary script](../tools/summarize_bgj.py)

![Reported pair counts by sieve variant and dimension](bgj/pairs.svg)

Each run recorded one sieve iteration. BGJ1 at dimension 80 reported nine candidate pairs. BGJ2 at dimension 20 reported 79. Nine other runs reported zero. These counts include repeated hits when a pair appears in multiple buckets. The [controlled examples](../bgj/) report disjoint replacements separately.

## Regenerate figures

Run these commands from the repository root.

```bash
python tools/plot_blocks.py
python tools/plot_training.py
python tools/summarize_bgj.py
```
