"""Exercise the reducer, block environment and Double DQN update on CPU."""

import csv
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from ddqn.__main__ import prepare_output, train
from ddqn.agent import DQNAgent, double_q_target
from ddqn.basis import NATIVE, first_vector_ratio, read_basis, reduce_rows
from ddqn.environment import LatticeEnv, encode, log_defect, scaled_rows

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class BasisTests(unittest.TestCase):
    def test_parse_whitespace_and_brackets(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "basis.txt"
            for text in (
                "2 0\n1 0\n0 2",
                "2\n1 0\n0 2",
                "1 0\n0 2",
                "[[1 0][0 2]]",
                "2 0\n[\n[1 0]\n[0 2]\n]",
            ):
                path.write_text(text)
                self.assertEqual(read_basis(path), [[1, 0], [0, 2]])
            for text in ("", "1 2\n1", "[[1 0][0 2]", "1.5 0\n0 2", "1 0\n0 bogus"):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    read_basis(path)

    def test_orthogonal_rows(self):
        rows = [[2, 0], [0, 2]]
        self.assertAlmostEqual(first_vector_ratio(rows), math.sqrt(math.pi * math.e))
        state, angle, defect = encode(rows)
        self.assertAlmostEqual(angle, math.pi / 2)
        self.assertAlmostEqual(defect, 0)
        self.assertEqual(len(state), 5)
        self.assertTrue(np.isfinite(state).all())

    def test_rectangular_block_and_large_integers(self):
        scale = 1 << 1200
        rows = [[scale, -scale, 0], [scale, scale, 0]]
        block = scaled_rows(rows)
        self.assertTrue(np.isfinite(block).all())
        self.assertEqual(block[0, 0], -block[0, 1])
        self.assertAlmostEqual(log_defect(block), 0)

    def test_recover_relative_row_scale(self):
        state, _, defect = encode([[2**50, 0], [0, 2**100]])
        np.testing.assert_allclose(state[1:3], [-1.0, 1.0], atol=1e-6)
        self.assertAlmostEqual(defect, 0)

    def test_rank_deficiency(self):
        with self.assertRaises(ValueError):
            LatticeEnv([[1, 1], [2, 2]])

    @unittest.skipUnless(
        NATIVE.is_file(), "Build with make -C native for backend parity"
    )
    def test_native_backend(self):
        rows = read_basis(EXAMPLES / "basis8.txt")
        for width, matrix in ((2, rows), (6, rows[1:7])):
            with self.subTest(width=width):
                self.assertEqual(
                    reduce_rows(matrix, width, "native"),
                    reduce_rows(matrix, width, "fpylll"),
                )


class EnvironmentTests(unittest.TestCase):
    def test_fifty_dimensional_state_and_actions(self):
        env = LatticeEnv(np.eye(50, dtype=int).tolist())
        self.assertEqual(env.state_dim, 1277)
        self.assertEqual(len(set(env.actions)), 310)
        self.assertTrue(all(start + width <= env.dim for width, start in env.actions))
        self.assertAlmostEqual(env.initial_ratio, math.sqrt(2 * math.pi * math.e / 50))

    def test_challenge_initial_reduction(self):
        basis = read_basis(EXAMPLES / "svpchallengedim50seed0.txt")
        self.assertEqual(len(basis), 50)
        self.assertAlmostEqual(LatticeEnv(basis).initial_ratio, 1.6173379635087637)

    def test_reward_terms_for_selected_rows(self):
        # After this first block, the next LLL improves the full basis but
        # increases the defect of the two selected rows (indices 1 and 2).
        env = LatticeEnv(read_basis(EXAMPLES / "basis8.txt"))
        env.step(env.actions.index((6, 2)))
        before = np.asarray(env.basis, dtype=float)
        _, reward, _, info = env.step(env.actions.index((2, 1)))
        after = np.asarray(env.basis, dtype=float)
        self.assertEqual((info["start"], info["width"]), (1, 2))

        def defect(rows):
            # Compute volume from the Gram determinant independently of GS.
            log_volume = np.linalg.slogdet(rows @ rows.T)[1] / 2
            return np.log(np.linalg.norm(rows, axis=1)).sum() - log_volume

        def angle(rows):
            unit = rows / np.linalg.norm(rows, axis=1, keepdims=True)
            return math.acos((unit @ unit.T)[np.triu_indices(len(rows), 1)].max())

        expected = {
            "reward_global": defect(before) - defect(after),
            "reward_local": 0.3 * (defect(before[1:3]) - defect(after[1:3])),
            "reward_angle": 0.1 * (angle(after) - angle(before)),
            "reward_width": -0.002 * 2,
        }
        self.assertGreater(expected["reward_global"], 0)
        self.assertLess(expected["reward_local"], 0)
        self.assertGreater(expected["reward_angle"], 0)
        for term, value in expected.items():
            self.assertAlmostEqual(info[term], value, msg=term)
        self.assertAlmostEqual(reward, sum(expected.values()))

    def test_steps_preserve_volume_and_reset(self):
        env = LatticeEnv(read_basis(EXAMPLES / "basis8.txt"), max_steps=2)
        initial = env.reset()
        with self.assertRaises(ValueError):
            env.step(-1)
        _, _, done, info = env.step(0)
        self.assertFalse(done)
        self.assertIsNone(info["ratio"])
        _, reward, done, info = env.step(len(env.actions) - 1)
        self.assertEqual(info["width"], 6)
        self.assertTrue(done)
        self.assertTrue(math.isfinite(reward))
        self.assertAlmostEqual(info["ratio"], first_vector_ratio(env.basis))
        self.assertEqual(round(abs(np.linalg.det(env.basis))), 148620526)
        with self.assertRaises(RuntimeError):
            env.step(0)
        np.testing.assert_array_equal(initial, env.reset())


class AgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_action_from_online_value_from_target(self):
        online = nn.Linear(1, 2, bias=False)
        target = nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            online.weight.copy_(torch.tensor([[4.0], [1.0]]))
            target.weight.copy_(torch.tensor([[2.0], [7.0]]))
        result = double_q_target(
            online,
            target,
            torch.ones(2, 1),
            torch.ones(2, 1),
            torch.tensor([[False], [True]]),
            0.5,
        )
        torch.testing.assert_close(result, torch.tensor([[2.0], [1.0]]))
        self.assertFalse(result.requires_grad)

    def test_nonfinite_loss_stops_before_update(self):
        agent = DQNAgent(5, 2, batch_size=1)
        state = np.zeros(5, dtype=np.float32)
        agent.memory.append((state, 0, float("nan"), state, True))
        with self.assertRaises(FloatingPointError):
            agent.replay()
        self.assertFalse(agent.optimizer.state)

    def test_existing_checkpoint_is_preserved(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            prepare_output(dest)
            (dest / "policy.pt").write_bytes(b"weights")
            with self.assertRaises(FileExistsError):
                prepare_output(dest)
            self.assertEqual((dest / "policy.pt").read_bytes(), b"weights")

    def test_trace_matches_optimizer_and_episode_totals_across_warmup(self):
        env = LatticeEnv(read_basis(EXAMPLES / "basis8.txt"), max_steps=3)
        agent = DQNAgent(
            env.state_dim, len(env.actions), batch_size=5, updates_per_step=3
        )
        updates = []

        def record_update(*_):
            updates.append(len(agent.memory))

        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            with agent.optimizer.register_step_post_hook(record_update):
                train(env, agent, 2, dest)
            with (dest / "steps.csv").open() as f:
                steps = list(csv.DictReader(f))
            with (dest / "episodes.csv").open() as f:
                episodes = list(csv.DictReader(f))

        self.assertEqual(updates, [5, 5, 5, 6, 6, 6])
        self.assertEqual(len(steps), 6)
        self.assertEqual(len(episodes), 2)
        terms = ("reward_global", "reward_local", "reward_angle", "reward_width")
        for i, step in enumerate(steps, 1):
            self.assertEqual(int(step["optimizer_steps"]), updates.count(i))
            self.assertAlmostEqual(
                float(step["reward_width"]), -0.002 * int(step["width"])
            )
            self.assertAlmostEqual(
                float(step["reward"]), sum(float(step[name]) for name in terms)
            )
        for i, summary in enumerate(episodes, 1):
            rows = [row for row in steps if int(row["episode"]) == i]
            self.assertEqual([int(row["step"]) for row in rows], [1, 2, 3])
            self.assertEqual(int(summary["episode"]), i)
            self.assertEqual(
                int(summary["optimizer_steps"]),
                sum(int(row["optimizer_steps"]) for row in rows),
            )
            self.assertAlmostEqual(
                float(summary["reward"]), sum(float(row["reward"]) for row in rows)
            )

    def test_training_writes_usable_checkpoint(self):
        env = LatticeEnv([[2, 0], [0, 2]], max_steps=3)
        agent = DQNAgent(env.state_dim, len(env.actions), batch_size=2)
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            train(env, agent, 1, dest)
            with (dest / "episodes.csv").open() as f:
                row = next(csv.DictReader(f))
            self.assertEqual(int(row["optimizer_steps"]), 4)
            self.assertTrue(math.isfinite(float(row["mean_loss"])))
            state = torch.load(
                dest / "policy.pt", weights_only=True, map_location="cpu"
            )
            agent.q_net.load_state_dict(state)
            self.assertEqual(agent.act(env.reset(), explore=False), 0)
