"""Train on one basis and record each block decision and episode summary."""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from .agent import DQNAgent
from .basis import read_basis
from .environment import LatticeEnv


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def options():
    parser = argparse.ArgumentParser(prog="python -m ddqn", description=__doc__)
    parser.add_argument("--basis", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/ddqn"))
    parser.add_argument("--backend", choices=("fpylll", "native"), default="fpylll")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--episodes", type=positive, default=3)
    parser.add_argument("--steps", type=positive, default=25)
    parser.add_argument("--metrics-every", type=positive, default=5)
    parser.add_argument("--batch-size", type=positive, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be a nonnegative 32-bit integer")
    if args.batch_size > min(200_000, args.episodes * args.steps):
        parser.error("Batch size exceeds the available replay transitions")
    return args


def prepare_output(output):
    output.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "episodes.csv", "steps.csv", "policy.pt"):
        if (output / name).exists():
            raise FileExistsError(
                f"{output / name} exists. Choose a fresh --output-dir."
            )


def train(env, agent, episodes, output):
    with (
        (output / "episodes.csv").open("w", newline="") as summary,
        (output / "steps.csv").open("w", newline="") as trace,
    ):
        metrics = csv.writer(summary)
        steps = csv.writer(trace)
        metrics.writerow(
            [
                "episode",
                "reward",
                "mean_loss",
                "optimizer_steps",
                "min_ratio",
                "final_ratio",
            ]
        )
        terms = ("reward_global", "reward_local", "reward_angle", "reward_width")
        steps.writerow(
            [
                "episode",
                "step",
                "start_row",
                "width",
                "reward",
                "ratio",
                *terms,
                "optimizer_steps",
            ]
        )
        for episode in range(1, episodes + 1):
            state = env.reset()
            total = 0.0
            losses = []
            ratios = [env.initial_ratio]
            done = False
            while not done:
                action = agent.act(state)
                next_state, reward, done, info = env.step(action)
                agent.memory.append((state, action, reward, next_state, done))
                loss = agent.replay()
                if loss is not None:
                    losses.append(loss)
                total += reward
                if info["ratio"] is not None:
                    ratios.append(info["ratio"])
                steps.writerow(
                    [
                        episode,
                        env.current_step,
                        info["start"],
                        info["width"],
                        reward,
                        info["ratio"],
                        *(info[name] for name in terms),
                        agent.updates_per_step if loss is not None else 0,
                    ]
                )
                state = next_state

            mean_loss = sum(losses) / len(losses) if losses else None
            metrics.writerow(
                [
                    episode,
                    total,
                    mean_loss,
                    len(losses) * agent.updates_per_step,
                    min(ratios),
                    ratios[-1],
                ]
            )
            summary.flush()
            trace.flush()
            print(
                f"Episode {episode}  reward {total:.3f}  min ratio {min(ratios):.6f}  final {ratios[-1]:.6f}"
            )
    torch.save(agent.q_net.state_dict(), output / "policy.pt")


def main():
    args = options()
    output = args.output_dir
    prepare_output(output)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cpu":
        torch.set_num_threads(1)
    env = LatticeEnv(
        read_basis(args.basis), args.steps, args.metrics_every, args.backend
    )
    agent = DQNAgent(env.state_dim, len(env.actions), args.device, args.batch_size)
    print(
        f"State size {env.state_dim}  actions {len(env.actions)}  initial ratio {env.initial_ratio:.6f}"
    )
    config = {
        **vars(args),
        "basis": args.basis.name,
        "dimension": env.dim,
        "initial_ratio": env.initial_ratio,
        "actions": env.actions,
    }
    del config["output_dir"]
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    train(env, agent, args.episodes, output)


if __name__ == "__main__":
    main()
