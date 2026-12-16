# Double DQN for lattice basis reduction

[Simplified Chinese](README.zh-CN.md) · [DDQN](ddqn/) · [BGJ sieving](bgj/) · [Experiment records](results/)

Which rows should an agent choose for lattice basis reduction? In the 2025 SURF project, I trained a Double DQN in PyTorch to make this choice and used C++ to call fplll for the reductions.

## Two ways to select rows

| Kaggle notebook | Action space | Order of reduction | Training log |
| --- | --- | --- | --- |
| [SVPDDQN v3](ddqn/original/svpddqn-v3.ipynb) | 310 contiguous blocks, each defined by a start row and width | Full-basis LLL, then local reduction | [10,000 episodes](results/ddqn/training.csv) |
| [SVPDDQN v4](ddqn/original/svpddqn-v4.ipynb) | 160 candidate groups that can include nonadjacent rows | Reduce the selected rows, write them back, then run full-basis LLL | [Through episode 4,265 before cancellation](results/ddqn/training-v4-partial.csv) |

Both runs used the [same 50-dimensional basis](examples/svpchallengedim50seed0.txt) and **1,277 input features**. In v4 I wanted to group vectors that point in similar directions even when their rows are far apart in the basis matrix.

## Training results

I divided the first vector's length by the Gaussian heuristic (GH). On the same lattice, a lower ratio means a shorter vector.

In v3 the ratio fell from **1.617338** after initial LLL to **1.084385**, a **32.95%** reduction in length. The training log first records this minimum at episode 360. The loss later diverged and the ratio returned to its starting value.

The lowest recorded ratio in v4 was **1.089756** at episode 5. The replay buffer held 125 transitions at that point, short of the 256 needed for the first network update. This minimum came during exploration.

[Training curves and loss history](results/README.md#training-on-a-50-dimensional-basis) · [How the agent builds candidate groups](ddqn/)

## Supplementary CPU example

This separate 25-step example starts with a newly initialized network. The ratio first fell at step 3, before the first network update at the end of step 8. It reached **1.228514** at step 16 and stayed there. Both backends produced identical [step records](results/ddqn/steps.csv).

![Selected rows, first network update and first-vector length over 25 steps](results/ddqn/blocks.png)

At step 9 the first vector got shorter, yet the reward was negative. The [reward breakdown](results/README.md#block-selection-over-25-steps) shows that the local penalty outweighed the gain in global orthogonality.

## BGJ sieving

I used BGJ sieving to find pairs of vectors whose sum or difference is shorter. In the 128-dimensional experiment, I used [Python](bgj/original/gpu/sma_bgj_stream_gpu_full.py) to group vectors into buckets and a [CUDA kernel](bgj/original/gpu/bgj_kernel.cu) to screen pairs in parallel within each bucket.

My [August Python implementation](bgj/original/august/bgj_sieve_complete_implementation.py) covers BGJ1, BGJ2 and BGJ3. In October I connected a [C++ LLL reducer](bgj/original/october/lll_reducer.cpp) built with fplll to a [Python sieve](bgj/original/october/bgj.py) that searches in a projected space.

[Kaggle experiments](bgj/README.md#2025-implementations) · [Run the October implementation](bgj/README.md#run-the-october-implementation) · [July experiment logs](results/README.md#bgj-sieve-records) · [Supplementary 8D NumPy examples](bgj/README.md#reading-the-examples)

## Run the examples

From the repository root in a Python 3.12 virtual environment, use a fresh output directory for each run.

```bash
python -m pip install -r requirements.txt
python -m ddqn --basis examples/svpchallengedim50seed0.txt --episodes 1 \
  --steps 25 --metrics-every 1 --batch-size 8 --seed 0 --output-dir runs/trace
python -m bgj --basis bgj/examples/diagonal8.txt --algorithm bgj3 --seed 2025
python -m unittest discover -s tests -v
```

[Build the C++ backend](ddqn/README.md#run-with-either-backend) · [NumPy sieve examples](bgj/) · [Regenerate the figures](results/README.md#regenerate-figures)
