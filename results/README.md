# Experiment records

[Project overview](../README.md) · [Simplified Chinese](README.zh-CN.md)

[DDQN training](#training-on-a-50-dimensional-basis) · [CPU trace](#block-selection-over-25-steps) · [BGJ logs](#bgj-sieve-records)

## Training on a 50-dimensional basis

[Contiguous block training code](../ddqn/original/svpddqn-v3.ipynb) · [2,000 logged episodes](ddqn/training.csv) · [50D input](../examples/svpchallengedim50seed0.txt) · [Plot script](../tools/plot_training.py)

In December 2025 I ran 10,000 episodes on the same SVP Challenge basis with a P100 GPU, mixed precision and a replay batch of 256. Each episode began with LLL and allowed 25 block choices. I logged every fifth episode.

The ratio divides the first vector's length by the [asymptotic Gaussian heuristic](../ddqn/basis.py). Lattice reduction preserves the lattice volume, so the denominator stays constant. At the best sampled ratio, the first vector was **32.95% shorter** than after initial LLL ($1 - 1.084385 / 1.617338$).

| Measurement | First-vector ratio |
| --- | ---: |
| After initial LLL on this basis | 1.617338 |
| Median of the 350 logged episode minima before the first infinite loss | 1.159550 |
| Best sampled value across 10,000 episodes | 1.084385 |
| End of episode 10,000 | 1.617338 |

Episodes 360, 425, 1,335, 1,815 and 1,820 all ended at the minimum recorded ratio.

![Training minima, rewards and replay losses over the first 2,250 episodes, with the remaining interval summarized below](ddqn/training.png)

The first infinite loss appears at episode 1,755. Every logged loss from episode 1,960 onward is NaN. From episode 1,965 through 10,000 all 1,608 records show a reward of −0.100 and a ratio of 1.617338. The [current trainer](../ddqn/agent.py) uses float32 and stops on non-finite action values, loss or gradient norm.

The `robust` columns use high-precision Gram–Schmidt measurements at reset and every five steps. The `fast` columns use floating-point measurements every step. The `min` and `last` columns give the lowest and final measured values in the episode. The historical `updates` field counts replay calls returning a nonzero loss. Each call attempted two optimizer steps.

## Noncontiguous groups

[Version 4 code](../ddqn/original/svpddqn-v4.ipynb) · [853 saved records](ddqn/training-v4-partial.csv)

The run was configured for 5,000 episodes. It logged every fifth episode through episode 4,265 before cancellation. The minimum recorded ratio of **1.089756** occurred at episode 5 with zero network updates. The first infinite loss appeared at episode 1,495. Loss was NaN from episode 1,745 onward.

## Block selection over 25 steps

[Run configuration](ddqn/config.json) · [Per-step measurements](ddqn/steps.csv) · [Run instructions](../ddqn/) · [Plot script](../tools/plot_blocks.py)

This CPU run started with a fresh network and an empty replay buffer. After eight transitions the first batch was ready. The optimizer ran twice at the end of each step from 8 through 25, for 36 updates. The Python and C++ backends produced identical step records with seed 0.

![Rows selected for local reduction and the ratio before and after the first network update](ddqn/blocks.png)

The ratio fell three times. All 25 local blocks began after row 0. Each change to the first row therefore occurred during the full-basis LLL pass, before the local reduction at that step.

| Step | Rows selected, zero-based | Ratio after step | Global | Local | Angle | Width | Reward |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 4–5 | 1.359249 | +3.8591 | −0.0009 | −0.0063 | −0.0040 | +3.8479 |
| 9 | 4–17 | 1.287904 | +0.0174 | −0.1203 | −0.0126 | −0.0280 | −0.1435 |
| 16 | 5–14 | 1.228514 | −0.2359 | −0.0457 | −0.0040 | −0.0200 | −0.3056 |

The four [reward terms](../ddqn/README.md#one-environment-step) include their weights and signs. At step 9 the first vector shortened while the selected block's log orthogonality defect increased. The local penalty alone outweighed the gain in global orthogonality. The first-vector ratio is measured separately from the reward.

## 128-dimensional GPU sieve

[Python driver](../bgj/original/gpu/sma_bgj_stream_gpu_full.py) · [CUDA kernel](../bgj/original/gpu/bgj_kernel.cu) · [Vectors per call](bgj/gpu-buckets.csv)

On June 22, 2025, I ran SVPBGJ v8 on a Tesla P100. The log records **8,046 completed GPU calls**, each processing one bucket. Bucket sizes ranged from 125 to 2,735 vectors with a median of 500. The run was cancelled after 12 hours, before it reported a final shortest-vector length.

## BGJ sieve records

[Eleven runs](bgj/runs.csv) · [Original logs](bgj/raw/) · [Summary script](../tools/summarize_bgj.py)

These July 2025 logs come from earlier BGJ experiments. All eleven show fractional values among the first ten coordinates of the returned vector. The [8D NumPy examples](../bgj/README.md#reading-the-examples) construct vectors from integer combinations of integer basis rows.

![Reported pair counts by sieve variant and dimension](bgj/pairs.svg)

Each log covers one sieve iteration. BGJ1 at dimension 80 reported 9 reducing pairs, BGJ2 at dimension 20 reported 79, and the other nine runs reported zero. The logs give totals without pair identifiers or replacement counts. In the 8D NumPy examples, `pair_hits` counts detections across buckets and `applied_pairs` counts disjoint replacements.

## Regenerate figures

Run these commands from the repository root. The first two use the saved DDQN measurements. The third reads the eleven BGJ logs and rebuilds both the CSV and SVG.

```bash
python tools/plot_blocks.py
python tools/plot_training.py
python tools/summarize_bgj.py
```
