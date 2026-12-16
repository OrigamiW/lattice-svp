# Selecting lattice basis vectors with Double DQN

[Project overview](../README.md) · [简体中文](README.zh-CN.md)

Which basis vectors should be reduced together? I trained a Double DQN to choose rows of the [same 50-dimensional lattice basis](../examples/svpchallengedim50seed0.txt). I compared two ways of defining an action and tracked how the first basis vector changed throughout the search.

## Choosing rows

| Selection rule | Available actions | Order of reduction |
| --- | --- | --- |
| [Contiguous blocks](notebooks/contiguous-blocks.ipynb) | 310 combinations of starting row and width | Apply LLL to the full basis, then reduce the selected block |
| [Groups by cosine similarity](notebooks/similarity-groups.ipynb) | 160 groups, including nonadjacent rows | Reduce the group, write the rows back, then apply LLL to the full basis |

**Contiguous blocks.** The widths are 2, 6, 10, …, 38. For a width $w$, the agent can choose from $51-w$ starting positions.

**Similarity groups.** Two vectors can point in similar directions even when their rows are far apart. To let the agent select them together, I ranked rows by Gram–Schmidt length and took eight anchors from each end. For each anchor, I added rows in descending order of cosine similarity. I removed duplicate groups and filled any gaps with evenly spaced rows, yielding 16 choices for each of ten group sizes.

## What the training runs found

I divided the first vector’s length by the [Gaussian heuristic](basis.py) $\mathrm{GH}=|\det B|^{1/n}\sqrt{n/(2\pi e)}$. Reduction preserves the lattice volume, so on this basis a lower ratio means a shorter first vector. The ratio after initial LLL was **1.617338**.

| Training log | Logged episodes | Best recorded ratio | First recorded in episode |
| --- | ---: | ---: | ---: |
| [Contiguous blocks](../results/ddqn/training.csv) | 2,000 | 1.084385 | 360 |
| [Similarity groups](../results/ddqn/similarity-groups.csv) | 853 | 1.089756 | 5 |

### Contiguous blocks

I ran 10,000 episodes with mixed precision on a Tesla P100. Each episode started with LLL and allowed 25 choices. I logged every fifth episode. The best recorded length was **32.95% below the starting length**. Training became unstable, and all 1,608 records from episode 1,965 through 10,000 ended at the starting ratio with a reward of −0.100.

![First-vector ratios, episode rewards and replay loss during training with contiguous blocks](../results/ddqn/training.png)

### Similarity groups

By episode 5 the replay buffer held 125 transitions. The first network update required 256, so the search reached its best recorded ratio during exploration. The run ended early, with the last record at episode 4,265 of 5,000 planned.

The contiguous run lost its improvement, and the similarity run reached its minimum before learning began. I use these minima to describe the search. To evaluate the trained policy, I would measure how consistently it finds short vectors on fresh runs.

<details>
<summary>How to read the training logs</summary>

The `robust` columns use high-precision Gram–Schmidt measurements at reset and every five steps. The `fast` columns use floating-point measurements every step. The `min` and `last` columns report the minimum and final sampled values for each episode. The `updates` field counts replay calls that returned a nonzero loss. Each call attempted two optimizer steps.

Loss first reached infinity at episode 1,755 for contiguous blocks and 1,495 for similarity groups. All logged losses were NaN from episodes 1,960 and 1,745 onward, respectively.

In the contiguous run, the median of the first 350 logged episode minima was 1.159550. Episodes 360, 425, 1,335, 1,815 and 1,820 ended at 1.084385.

</details>

## How the agent chooses and scores a block

Both policies use 1,277 features. The [local PyTorch implementation](agent.py) follows the contiguous-block policy.

1. [Encode the basis](environment.py) using 1,225 pairwise cosines, 50 standardized log Gram–Schmidt lengths, the smallest pairwise angle and the log orthogonality defect.
2. [Select a block](agent.py) using a dueling network with factorized noise in the value and advantage streams. During replay, the online network picks the next action and the target network estimates its value.
3. Apply LLL to the whole basis. At the selected row index, apply LLL for width 2 or BKZ for a larger width. Each local block retains all 50 columns.
4. Record the reward and store the transition. The reward favors smaller global and local orthogonality defects, a larger minimum angle and narrower blocks.

Let $D$ and $D_b$ be the log orthogonality defects of the full basis and the selected rows. With $\Delta$ defined as the value after the step minus its value before the step, the reward is

$$
r = -\Delta D - 0.3\,\Delta D_b + 0.1\,\Delta\theta_{\min} - 0.002\,w.
$$

## Why a shorter first vector can earn a negative reward

[Run configuration](../results/ddqn/config.json) · [Per-step measurements](../results/ddqn/steps.csv) · [Plot script](../tools/plot_blocks.py)

This 25-step CPU run started with a fresh network and an empty replay buffer. After eight transitions the first batch was ready. The optimizer ran twice at the end of each step from 8 through 25, for 36 updates. The Python and C++ backends produced identical step records with seed 0.

![Rows selected for local reduction and the ratio before and after the first network update](../results/ddqn/blocks.png)

The ratio first fell at step 3, before the first network update. It reached **1.228514** at step 16 and stayed there. All 25 local blocks began after row 0. Each change to the first row therefore occurred during the full-basis LLL pass, before the local reduction at that step.

| Step | Rows selected, zero-based | Ratio after step | Global | Local | Angle | Width | Reward |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 4–5 | 1.359249 | +3.8591 | −0.0009 | −0.0063 | −0.0040 | +3.8479 |
| 9 | 4–17 | 1.287904 | +0.0174 | −0.1203 | −0.0126 | −0.0280 | −0.1435 |
| 16 | 5–14 | 1.228514 | −0.2359 | −0.0457 | −0.0040 | −0.0200 | −0.3056 |

At step 9 the first vector shortened, but the reward depends on geometry and block width. The full basis became more orthogonal (+0.0174) while the selected block became less orthogonal (−0.1203). Including the angle and width terms brought the reward to **−0.1435**.

## Running the contiguous policy locally

Install the [dependencies](../requirements.txt) and run the commands from the repository root. The default backend uses fpylll. Both commands run the [50-dimensional SVP Challenge instance](../examples/svpchallengedim50seed0.txt) with seed 0. For a smaller example, pass [an 8-dimensional basis](../examples/basis8.txt) with `--basis`. The loader accepts space-separated integer rows and bracketed matrices.

```bash
python -m pip install -r requirements.txt
python -m ddqn --basis examples/svpchallengedim50seed0.txt --episodes 1 \
  --steps 25 --metrics-every 1 --batch-size 8 --seed 0 --output-dir runs/python
```

The [C++ backend](../native/reduce.cpp) reads and writes arbitrary-precision integers. Build with a C++17 compiler, Make and the fplll, GMP and MPFR development libraries. On Debian or Ubuntu the packages are `g++`, `make`, `libfplll-dev`, `libgmp-dev` and `libmpfr-dev`.

```bash
make -C native
python -m ddqn --backend native --basis examples/svpchallengedim50seed0.txt \
  --episodes 1 --steps 25 --metrics-every 1 --batch-size 8 --seed 0 --output-dir runs/cpp
```

Use a fresh output directory for each run. The [local trainer](agent.py) uses float32 and stops on non-finite action values, loss or gradient norms. The CPU trace above used Python 3.12, NumPy 2.3.5, PyTorch 2.15.0, fpylll 0.6.4 and fplll 5.5.0.

| Output | Contents |
| --- | --- |
| `config.json` | Seed, basis name, action map, settings and initial ratio |
| `steps.csv` | Zero-based starting row, width, reward, ratio, four signed reward terms and the number of optimizer steps after that action. Unmeasured steps have an empty ratio field. |
| `episodes.csv` | Total reward, mean replay loss, optimizer steps, minimum sampled ratio including the initial state, and final ratio |
| `policy.pt` | Online network weights at the end of a completed run |

## Training input and plots

Both training notebooks read `/kaggle/input/svpchallenge-all/svpchallengedim50seed0.txt`. Check the path before running them because they generate a random basis if the file is missing.

From the repository root, rebuild the [training curves](../tools/plot_training.py) and block trace from the saved measurements and run the tests.

```bash
python tools/plot_training.py
python tools/plot_blocks.py
python -m unittest discover -s tests -v
```
