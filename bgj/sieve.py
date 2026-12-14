"""Spherical-cap filters and pair reduction on a row basis."""

import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

# Each entry gives the cumulative number of buckets and the cosine threshold.
PARAMETERS = {
    "bgj1": ((64, 0.325),),
    "bgj2": ((64, 0.257), (128, 0.280)),
    "bgj3": ((64, 0.200), (128, 0.210), (256, 0.280)),
    "bgj3_amx": ((64, 0.210), (128, 0.215), (256, 0.285)),
    "bgj3_relaxed": ((64, 0.160), (128, 0.170), (256, 0.230)),
}


def load_basis(path):
    """Read one integer row per line, optionally enclosed in square brackets."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if text.startswith("[[") and text.endswith("]]"):
        text = text[1:-1]
    rows = []
    for line_number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            line = line[1:-1]
        try:
            row = [int(token) for token in line.split()]
        except ValueError as exc:
            raise ValueError(f"expected integers on line {line_number}") from exc
        if any(abs(value) > 2**53 for value in row):
            raise ValueError(
                "basis entries must be within the exact float64 integer range"
            )
        rows.append(row)
    if not rows or any(len(row) != len(rows) for row in rows):
        raise ValueError("the basis must be a nonempty square matrix")
    basis = np.asarray(rows, dtype=np.float64)
    if np.linalg.matrix_rank(basis) != len(basis):
        raise ValueError("the basis must have full rank in float64")
    return basis


def gaussian_heuristic(basis):
    """Radius of the Euclidean ball with volume equal to |det(basis)|."""
    n = len(basis)
    sign, log_volume = np.linalg.slogdet(basis)
    if sign == 0 or not math.isfinite(log_volume):
        raise ValueError("the basis must have a finite, nonzero determinant")
    return math.exp((log_volume + math.lgamma(n / 2 + 1)) / n) / math.sqrt(math.pi)


@dataclass(frozen=True)
class VectorData:
    vector: np.ndarray
    norm: float


@dataclass(frozen=True)
class ReducingPair:
    left: int
    right: int
    candidate: VectorData
    improvement: float


class BGJSieveComplete:
    """Run the recursive BGJ1 search or a two- or three-level filter tree."""

    def __init__(self, algorithm="bgj3", seed=2025):
        if algorithm not in PARAMETERS:
            raise ValueError(f"unknown algorithm: {algorithm}")
        self.algorithm = algorithm
        self.levels = PARAMETERS[algorithm]
        self.seed = seed

    @staticmethod
    def _random_center(rng, dimension):
        direction = rng.standard_normal(dimension)
        return direction / np.linalg.norm(direction)

    def generate_initial_vectors(self, basis, count, radius, rng):
        """Round the coordinates of random targets in the supplied basis."""
        inverse = np.linalg.pinv(basis)
        vectors = []
        for _ in range(count):
            direction = self._random_center(rng, len(basis))
            target = direction * (rng.random() * radius)
            coefficients = np.rint(target @ inverse)
            if not np.any(coefficients):
                continue
            vector = coefficients @ basis
            norm = float(np.linalg.norm(vector))
            if norm > 0 and math.isfinite(norm):
                vectors.append(VectorData(vector, norm))
        if not vectors:
            raise ValueError(
                "no nonzero candidate was sampled with this seed and basis"
            )
        return sorted(vectors, key=lambda item: item.norm)

    @staticmethod
    def _filter(vectors, indices, center, alpha):
        """Keep both spherical caps around a unit center and its negative."""
        return [
            i
            for i in indices
            if abs(vectors[i].vector @ center) >= alpha * vectors[i].norm
        ]

    @staticmethod
    def _find_reducing_pairs_in_bucket(vectors, indices, target=None):
        for i, j in combinations(indices, 2):
            a, b = vectors[i], vectors[j]
            shorter = min(a.norm, b.norm)
            difference = a.vector - b.vector
            if target is not None:
                # BGJ1 tests differences against the target length.
                options = [difference]
                threshold = min(target, shorter)
            else:
                options = [difference, a.vector + b.vector]
                threshold = 0.992 * shorter
            best = None
            for vector in options:
                norm = float(np.linalg.norm(vector))
                if 0 < norm < threshold:
                    best = VectorData(vector, norm)
                    threshold = norm
            if best is not None:
                yield ReducingPair(i, j, best, shorter - best.norm)

    def all_pair_search_bgj15(self, vectors, target, rng):
        """Recursively subdivide buckets using a shared set of centers."""
        count, alpha = self.levels[0]
        centers = [
            self._random_center(rng, len(vectors[0].vector)) for _ in range(count)
        ]
        visited = set()

        def search(indices, depth):
            if indices in visited:
                return
            visited.add(indices)
            if len(indices) <= 10 or depth >= 10:
                yield from self._find_reducing_pairs_in_bucket(vectors, indices, target)
                return
            for center in centers:
                bucket = tuple(self._filter(vectors, indices, center, alpha))
                if len(bucket) < 2:
                    continue
                if len(bucket) == len(indices):
                    # A repeated filter cannot shrink this bucket further.
                    yield from self._find_reducing_pairs_in_bucket(
                        vectors, indices, target
                    )
                    return
                yield from search(bucket, depth + 1)

        yield from search(tuple(range(len(vectors))), 0)

    def all_pair_search_bgj3(self, vectors, rng):
        """Resample centers at each level and check pairs in the leaf buckets."""
        dimension = len(vectors[0].vector)

        def search(indices, depth, parents):
            count, alpha = self.levels[depth]
            for _ in range(count // parents):
                center = self._random_center(rng, dimension)
                bucket = self._filter(vectors, indices, center, alpha)
                if len(bucket) < 2:
                    continue
                if depth + 1 == len(self.levels):
                    yield from self._find_reducing_pairs_in_bucket(vectors, bucket)
                else:
                    yield from search(bucket, depth + 1, count)

        yield from search(range(len(vectors)), 0, 1)

    @staticmethod
    def _apply_reducing_pairs(vectors, pairs):
        """Apply disjoint pairs in descending order of norm improvement."""
        used = set()
        reduced = []
        for pair in sorted(pairs, key=lambda item: item.improvement, reverse=True):
            if pair.left in used or pair.right in used:
                continue
            reduced.append(pair.candidate)
            used.update((pair.left, pair.right))
        applied = len(reduced)
        reduced.extend(vector for i, vector in enumerate(vectors) if i not in used)
        return reduced, applied

    def sieving_algorithm(self, basis, max_vectors=256, max_iterations=50):
        """Report the shortest sampled or reduced candidate and the search counters."""
        if max_vectors < 1 or max_iterations < 1:
            raise ValueError("max_vectors and max_iterations must be positive")
        n = len(basis)
        gh = gaussian_heuristic(basis)
        radius = gh * math.sqrt(4 / 3)
        target = gh * 1.05
        exponent = 0.2075 * n + 2
        cap = min(max_vectors, 1_000_000)
        attempts = cap if exponent >= math.log2(cap) else int(2**exponent)
        rng = np.random.default_rng(self.seed)
        vectors = self.generate_initial_vectors(basis, attempts, radius, rng)
        initial_count = len(vectors)
        initial_inside_radius = sum(item.norm <= radius for item in vectors)
        initial_norm = vectors[0].norm
        best = vectors[0]
        pair_hits = applied_pairs = 0
        stop_reason = "iteration_limit"
        for iteration in range(1, max_iterations + 1):
            active = [item for item in vectors if item.norm <= radius]
            if len(active) < 2:
                stop_reason = "insufficient_vectors_inside_radius"
                break
            if self.algorithm == "bgj1":
                pairs = list(self.all_pair_search_bgj15(active, target, rng))
            else:
                pairs = list(self.all_pair_search_bgj3(active, rng))
            if not pairs:
                stop_reason = "no_reducing_pairs"
                break
            pair_hits += len(pairs)
            vectors, applied = self._apply_reducing_pairs(active, pairs)
            applied_pairs += applied
            best = min(vectors, key=lambda item: item.norm)
            if best.norm <= target:
                stop_reason = "target_reached"
                break
        return {
            "algorithm": self.algorithm,
            "dimension": n,
            "seed": self.seed,
            "max_vectors": max_vectors,
            "max_iterations": max_iterations,
            "sample_attempts": attempts,
            "initial_vectors": initial_count,
            "initial_inside_radius": initial_inside_radius,
            "initial_norm": initial_norm,
            "iterations": iteration,
            "pair_hits": pair_hits,
            "applied_pairs": applied_pairs,
            "stop_reason": stop_reason,
            "candidate": best.vector.tolist(),
            "norm": best.norm,
            "gaussian_heuristic": gh,
            "norm_over_gh": best.norm / gh,
            "radius": radius,
        }
