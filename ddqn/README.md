# Choosing a reduction block with Double DQN

[Project overview](../README.md) · [Simplified Chinese](README.zh-CN.md)

## Kaggle training code

[Version 3](original/svpddqn-v3.ipynb) selects contiguous blocks. [Version 4](original/svpddqn-v4.ipynb) allows nonadjacent rows. Both notebooks read [this basis](../examples/svpchallengedim50seed0.txt) at `/kaggle/input/svpchallenge-all/svpchallengedim50seed0.txt`. Check the printed training path when running them. If the file is missing, the notebooks generate a random basis.

In v4 I rank rows by their Gram–Schmidt lengths and take eight anchors from each end of the ranking. For each anchor I add rows in descending order of cosine similarity until the group reaches its target size. The code removes duplicates and fills gaps with evenly spaced rows. Sixteen choices for each of ten group sizes give 160 actions.

## Local implementation of the contiguous policy

A state describes the geometry of an integer row basis. The policy chooses a contiguous block. For a 50-dimensional basis, the action widths are 2, 6, 10, …, 38. A block of width $w$ has $51-w$ valid starting positions, for 310 actions in total.

## One environment step

1. [Encode the basis](environment.py) using 1,225 pairwise cosines, 50 standardized log Gram–Schmidt lengths, the smallest pairwise angle and the log orthogonality defect.
2. [Select a block](agent.py) using a dueling network with factorized noise in the value and advantage streams. During replay, the online network picks the next action and the target network estimates its value.
3. Apply LLL to the whole basis. At the selected row index, apply LLL for width 2 or BKZ for a larger width. Each local block retains all 50 columns.
4. Record the reward and store the transition. The reward favors smaller global and local orthogonality defects, a larger minimum angle and narrower blocks.

Let $D$ and $D_b$ be the log orthogonality defects of the full basis and the selected rows. With $\Delta$ defined as the value after the step minus its value before the step, the reward is

$$
r = -\Delta D - 0.3\,\Delta D_b + 0.1\,\Delta\theta_{\min} - 0.002\,w.
$$

The [length diagnostic](basis.py) uses the first row and the asymptotic Gaussian heuristic $\mathrm{GH}=|\det B|^{1/n}\sqrt{n/(2\pi e)}$. It is measured independently of the reward. Each step includes global and local reduction, so an observed change describes the whole step.

## Run with either backend

Run from the repository root after installing [requirements.txt](../requirements.txt). The default backend uses fpylll. Both commands run the [50-dimensional SVP Challenge instance](../examples/svpchallengedim50seed0.txt) with seed 0. For a smaller example, pass [an 8-dimensional basis](../examples/basis8.txt) with `--basis`. The loader accepts space-separated integer rows and bracketed matrices.

```bash
python -m ddqn --basis examples/svpchallengedim50seed0.txt --episodes 1 \
  --steps 25 --metrics-every 1 --batch-size 8 --seed 0 --output-dir runs/python
```

The [C++ backend](../native/reduce.cpp) reads and writes arbitrary-precision integers. Build with a C++17 compiler, Make and the fplll, GMP and MPFR development libraries. On Debian or Ubuntu the packages are `g++`, `make`, `libfplll-dev`, `libgmp-dev` and `libmpfr-dev`.

```bash
make -C native
python -m ddqn --backend native --basis examples/svpchallengedim50seed0.txt \
  --episodes 1 --steps 25 --metrics-every 1 --batch-size 8 --seed 0 --output-dir runs/cpp
```

Use a fresh output directory for each run. These examples start from a newly initialized network. With a batch size of eight, the network first updates after taking action eight. Each replay call performs two optimizer steps. Compare the [recorded configuration](../results/ddqn/config.json) and [step data](../results/ddqn/steps.csv) with your run. The recorded CPU trace used Python 3.12, NumPy 2.3.5, PyTorch 2.15.0, fpylll 0.6.4 and fplll 5.5.0.

| Output | Contents |
| --- | --- |
| `config.json` | Seed, basis name, action map, settings and initial ratio |
| `steps.csv` | Zero-based starting row, width, reward, ratio, four signed reward terms and the number of optimizer steps after that action. Unmeasured steps have an empty ratio field. |
| `episodes.csv` | Total reward, mean replay loss, optimizer steps, minimum sampled ratio including the initial state, and final ratio |
| `policy.pt` | Online network weights at the end of a completed run |

In `steps.csv`, the columns `reward_global`, `reward_local`, `reward_angle` and `reward_width` sum to `reward`. The [25-step example](../results/README.md#block-selection-over-25-steps) shows how the terms change when the first vector shortens.

The trainer uses float32 and stops on non-finite action values, loss or gradient norm. The [10,000-episode record](../results/) came from a separate mixed-precision run.
