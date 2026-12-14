"""Regression checks for the local BGJ examples and input validation."""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bgj import BGJSieveComplete, gaussian_heuristic, load_basis
from bgj.sieve import PARAMETERS

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/basis8.txt"
DIAGONAL = ROOT / "bgj/examples/diagonal8.txt"


class BasisTests(unittest.TestCase):
    def test_bracketed_rows_preserve_lengths_and_orientation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "basis.txt"
            path.write_text("[[0 2]\n[3 0]]\n", encoding="utf-8")
            basis = load_basis(path)
        np.testing.assert_array_equal(basis, [[0, 2], [3, 0]])
        self.assertAlmostEqual(gaussian_heuristic(basis), math.sqrt(6 / math.pi))

    def test_invalid_matrices_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "basis.txt"
            with self.assertRaises(FileNotFoundError):
                load_basis(path)
            for text in ("", "1 2\n3", "1 2\n2 4", "1 0\nx 1", "9007199254740993"):
                with self.subTest(text=text):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_basis(path)


class SieveTests(unittest.TestCase):
    def test_reproducible_candidate_on_supplied_basis(self):
        basis = load_basis(EXAMPLE)
        sieve = BGJSieveComplete(seed=2025)
        result = sieve.sieving_algorithm(basis)
        self.assertEqual(result, sieve.sieving_algorithm(basis))
        self.assertEqual(result["sample_attempts"], 12)
        self.assertEqual(result["initial_inside_radius"], 0)
        self.assertEqual(result["iterations"], 1)
        self.assertEqual(result["stop_reason"], "insufficient_vectors_inside_radius")
        self.assertEqual(result["applied_pairs"], 0)
        self.assertAlmostEqual(result["norm"], math.sqrt(108))
        coefficients = np.linalg.solve(basis.T, result["candidate"])
        np.testing.assert_array_equal(
            np.rint(coefficients) @ basis, result["candidate"]
        )

    def test_pair_reduction_with_each_preset(self):
        basis = load_basis(DIAGONAL)
        for algorithm in PARAMETERS:
            with self.subTest(algorithm=algorithm):
                result = BGJSieveComplete(algorithm).sieving_algorithm(basis)
                self.assertGreaterEqual(result["pair_hits"], result["applied_pairs"])
                self.assertGreater(result["applied_pairs"], 0)
                self.assertEqual(result["norm"], 1.0)
                self.assertEqual(result["stop_reason"], "target_reached")

    def test_limits(self):
        basis = load_basis(EXAMPLE)
        sieve = BGJSieveComplete()
        self.assertEqual(
            sieve.sieving_algorithm(basis, max_vectors=4)["sample_attempts"], 4
        )
        with self.assertRaises(ValueError):
            sieve.sieving_algorithm(basis, max_iterations=0)

    def test_cli_writes_a_local_json_report(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "run"
            command = [
                sys.executable,
                "-B",
                "-m",
                "bgj",
                "--basis",
                str(DIAGONAL),
                "--algorithm",
                "bgj3",
                "--seed",
                "2025",
                "--output-dir",
                str(directory),
            ]
            subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
            report = directory / "bgj3_dim8_seed2025.json"
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(data["initial_inside_radius"], 6)
            self.assertEqual(data["initial_norm"], 1.0)
            self.assertEqual(data["pair_hits"], 48)
            self.assertEqual(data["applied_pairs"], 1)
            self.assertAlmostEqual(data["norm_over_gh"], 0.2504557697)


if __name__ == "__main__":
    unittest.main()
