"""Block selection on an integer lattice basis."""

import numpy as np

from .basis import first_vector_ratio, reduce_rows


def scaled_rows(basis, *, return_shifts=False):
    """Shift each integer row toward zero, retaining up to 50 significant bits."""
    matrix = np.empty((len(basis), len(basis[0])), dtype=np.float64)
    shifts = np.empty(len(basis), dtype=np.int64)
    for i, row in enumerate(basis):
        shift = max(0, max(abs(int(x)).bit_length() for x in row) - 50)
        shifts[i] = shift
        for j, x in enumerate(row):
            matrix[i, j] = (abs(int(x)) >> shift) * (-1 if x < 0 else 1)
    return (matrix, shifts) if return_shifts else matrix


def gs_log_lengths(matrix):
    """Return one log Gram–Schmidt length per row, including rectangular blocks."""
    orthogonal = np.zeros_like(matrix, dtype=np.float64)
    lengths = np.empty(len(matrix))
    for i, row in enumerate(matrix):
        v = row.astype(np.float64, copy=True)
        for prev in orthogonal[:i]:
            norm2 = prev @ prev
            if norm2 > 1e-300:
                v -= ((row @ prev) / norm2) * prev
        orthogonal[i] = v
        lengths[i] = 0.5 * np.log(max(v @ v, 1e-300))
    return lengths


def log_defect(matrix, gs=None):
    """Log of the product of row lengths divided by the spanned volume."""
    if gs is None:
        gs = gs_log_lengths(matrix)
    return float(np.log(np.linalg.norm(matrix, axis=1)).sum() - gs.sum())


def encode(basis):
    """State order: pairwise cosines, standardized GS lengths, angle, log defect."""
    rows, shifts = scaled_rows(basis, return_shifts=True)
    norms = np.linalg.norm(rows, axis=1)
    cosines = np.clip((rows @ rows.T) / np.outer(norms, norms), -1, 1)
    upper = cosines[np.triu_indices(len(rows), 1)].astype(np.float32)
    angle = float(np.arccos(float(upper.max())))
    gs = gs_log_lengths(rows)
    # The defect is scale invariant, but the relative GS lengths need their exponents.
    lengths = gs + shifts * np.log(2.0)
    features = (lengths - lengths.mean()) / (lengths.std() + 1e-6)
    defect = log_defect(rows, gs)
    state = np.concatenate((upper, features, [angle, defect])).astype(np.float32)
    if not np.isfinite(state).all():
        raise FloatingPointError("Non-finite basis features")
    return state, angle, defect


class LatticeEnv:
    """Each action selects a block width and a starting row."""

    def __init__(self, basis, max_steps=25, metrics_every=5, backend="fpylll"):
        n = len(basis)
        if n < 2 or any(len(row) != n for row in basis):
            raise ValueError("Expected a square integer basis with at least two rows")
        if max_steps < 1 or metrics_every < 1:
            raise ValueError("Step and metric intervals must be positive")
        self.dim = n
        self.max_steps = max_steps
        self.metrics_every = metrics_every
        self.backend = backend
        self.actions = [
            (width, start)
            for width in range(2, min(n, 38) + 1, 4)
            for start in range(n - width + 1)
        ]
        self.state_dim = n * (n - 1) // 2 + n + 2
        self.initial = reduce_rows(basis, 2, backend)
        self.initial_ratio = first_vector_ratio(self.initial)
        self.reset()

    def reset(self):
        self.basis = [row.copy() for row in self.initial]
        self.current_step = 0
        self.state, self.angle, self.defect = encode(self.basis)
        return self.state

    def step(self, action):
        if self.current_step >= self.max_steps:
            raise RuntimeError("Call reset() before starting the next episode")
        if not 0 <= action < len(self.actions):
            raise ValueError("Action outside the available block list")
        width, start = self.actions[action]
        block = slice(start, start + width)
        old_local = log_defect(scaled_rows(self.basis[block]))

        # The window is selected by index in the globally reduced basis.
        reduced = reduce_rows(self.basis, 2, self.backend)
        reduced[block] = reduce_rows(reduced[block], width, self.backend)
        state, angle, defect = encode(reduced)
        new_local = log_defect(scaled_rows(reduced[block]))

        # Each term includes its weight and sign, so the trace sums to the reward.
        global_gain = self.defect - defect
        local_gain = 0.3 * (old_local - new_local)
        angle_gain = 0.1 * (angle - self.angle)
        width_penalty = -0.002 * width
        reward = global_gain + local_gain + angle_gain + width_penalty
        self.basis = reduced
        self.state, self.angle, self.defect = state, angle, defect
        self.current_step += 1
        done = self.current_step == self.max_steps
        ratio = None
        if done or self.current_step % self.metrics_every == 0:
            ratio = first_vector_ratio(reduced)
        info = {
            "width": width,
            "start": start,
            "ratio": ratio,
            "reward_global": global_gain,
            "reward_local": local_gain,
            "reward_angle": angle_gain,
            "reward_width": width_penalty,
        }
        return state, reward, done, info
