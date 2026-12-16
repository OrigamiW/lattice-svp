# Double DQN for lattice basis reduction

[Simplified Chinese](README.zh-CN.md) · [DDQN](ddqn/) · [BGJ sieving](bgj/) · [Experiment records](results/)

Which rows of a lattice basis should we reduce next? In the 2025 SURF project on the shortest vector problem, I built a Double DQN agent to choose where a block starts and how many rows it spans. I implemented the policy in PyTorch and connected it to fplll through [Python bindings](ddqn/basis.py) and a [C++ executable](native/reduce.cpp).

## How the agent chooses a block

- **State.** I encoded the [50-dimensional basis](examples/svpchallengedim50seed0.txt) as **1,277 features**. These comprise 1,225 pairwise cosines, 50 standardized log Gram–Schmidt lengths, the smallest angle and the log orthogonality defect.
- **Decision.** The [dueling network](ddqn/agent.py) estimates the value of the current basis and the relative advantage of each of **310 blocks**. NoisyNet layers drive exploration. During replay, the online network selects the next block and the target network evaluates it.
- **Reduction.** The [environment](ddqn/environment.py) applies LLL to the full basis, then LLL to a two-row block or BKZ to a wider block. The reward favors lower global and local orthogonality defects, larger minimum angles and narrower blocks.

## Training on one 50-dimensional lattice

I tracked the first basis vector's length relative to the Gaussian heuristic (GH). On the same lattice, a lower ratio means a shorter vector.

Over **10,000 training episodes**, the best ratio was **1.084385**, down from **1.617338** after initial LLL. At that point the first vector was **32.95% shorter** than at the start of the episode. The [training log](results/ddqn/training.csv) first records the minimum at episode 360. The loss later diverged and the ratio returned to its starting value.

[Training curves and loss history](results/README.md#training-on-a-50-dimensional-basis)

## A single CPU episode, step by step

This separate 25-step example starts with a newly initialized network. The ratio first fell at step 3, before the first network update at the end of step 8. It reached **1.228514** at step 16 and stayed there. Both backends produced identical [step records](results/ddqn/steps.csv).

![Selected rows, first network update and first-vector length over 25 steps](results/ddqn/blocks.png)

At step 9 the first vector got shorter, yet the reward was negative. The [reward breakdown](results/README.md#block-selection-over-25-steps) shows that the local penalty outweighed the gain in global orthogonality.

## BGJ sieving

I used BGJ sieving to find pairs of vectors whose sum or difference is shorter. My [August Python implementation](bgj/original/august/bgj_sieve_complete_implementation.py) covers BGJ1, BGJ2 and BGJ3. In October I connected a [C++ LLL reducer](bgj/original/october/lll_reducer.cpp) built with fplll to a [Python sieve](bgj/original/october/bgj.py) that searches in a projected space.

[Run the October implementation](bgj/README.md#run-the-october-implementation) · [July experiment logs](results/README.md#bgj-sieve-records) · [Supplementary 8D NumPy examples](bgj/README.md#reading-the-examples)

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
