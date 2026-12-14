# Lattice sieving and Double DQN

[中文](README.zh-CN.md) · [DDQN](ddqn/) · [BGJ sieving](bgj/) · [Experimental results](results/)

Which part of a lattice basis should we reduce next? I studied this question in the 2025 SURF project on the shortest vector problem. I built a Double DQN agent that chooses a starting row and block width, and implemented BGJ sieve experiments that search for shorter vectors by combining pairs.

## Inside one 50-dimensional episode

The agent chooses among **310 blocks** using **1,277 features** of the current basis. At each step, the environment runs LLL on the full basis and then reduces the selected rows. The upper panel shows those rows. The lower panel tracks the length of the first basis vector relative to the Gaussian heuristic (GH).

![Selected blocks and first-vector length over 25 steps](results/ddqn/blocks.png)

The ratio dropped at steps 3, 9 and 16, from **1.617338** after initial LLL to **1.228514** at the end of this episode. I ran the same seed through the Python bindings and the C++ executable. Both produced the same 25 actions, rewards and ratios.

[50D input](examples/svpchallengedim50seed0.txt) · [Step-by-step measurements](results/ddqn/steps.csv) · [State, actions and reward](ddqn/environment.py) · [Network and replay](ddqn/agent.py) · [C++ reducer](native/reduce.cpp)

## Run the experiments

The quick start uses two synthetic 8-dimensional bases. Run from the repository root with Python 3.12 in a virtual environment.

```bash
python -m pip install -r requirements.txt
python -m ddqn --basis examples/basis8.txt --episodes 1 \
  --steps 25 --metrics-every 1 --batch-size 8 --seed 0 --output-dir runs/trace
python -m bgj --basis bgj/examples/diagonal8.txt --algorithm bgj3 --seed 2025
python -m unittest discover -s tests -v
```

The DDQN run writes a policy and per-step measurements to `runs/trace/`. The BGJ example writes its candidate vector and pair counts to `runs/bgj/`. See the [DDQN guide](ddqn/) for the native backend and the [BGJ guide](bgj/) for the NumPy-only setup.

## What the runs showed

- **Block selection.** In a separate 10,000-episode training run, the lowest recorded first-vector ratio was **1.084385**. The loss later diverged. The [training curves](results/README.md#training-on-a-50-dimensional-basis) show when the reward and length ratio stopped changing.
- **Pair search.** A vector pair can occur in several sieve buckets. In the controlled 8-dimensional example, 48 hits led to one disjoint replacement. The [sieve implementation](bgj/sieve.py) counts both, so repeated hits are visible alongside actual updates.
