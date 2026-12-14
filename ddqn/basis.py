"""Read integer row bases and run LLL or BKZ without casting the input to floats."""

import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from mpmath import mp

NATIVE = Path(__file__).resolve().parents[1] / "native" / "reduce"


def read_basis(path):
    """Accept whitespace-separated rows or bracketed SVP Challenge matrices."""
    text = Path(path).read_text(encoding="utf-8-sig").strip()
    header = ""
    if "[" in text:
        header, _, rest = text.partition("[")
        rows = re.findall(r"\[([^\[\]]+)\]", "[" + rest)
        if not rest.rstrip().endswith("]") or rest.count("[") + 1 != rest.count("]"):
            raise ValueError("Unbalanced matrix brackets")
        remainder = re.sub(r"\[[^\[\]]+\]", "", "[" + rest)
        if re.sub(r"[\s,]", "", remainder) not in ("", "[]"):
            raise ValueError("Unexpected characters outside the rows")
    else:
        rows = [line for line in text.splitlines() if line.strip()]
        if (
            len(rows) >= 3
            and len(rows[0].split()) <= 2
            and all(len(row.split()) == len(rows) - 1 for row in rows[1:])
        ):
            header = rows.pop(0)
    if header.strip():
        fields = header.split()
        if (
            len(fields) > 2
            or not all(field.isdecimal() for field in fields)
            or int(fields[0]) != len(rows)
        ):
            raise ValueError(
                "Expected the dimension and an optional seed before the matrix"
            )
    basis = [[int(s) for s in row.replace(",", " ").split()] for row in rows]
    if len(basis) < 2 or any(len(row) != len(basis) for row in basis):
        raise ValueError("Expected a square integer basis with at least two rows")
    return basis


def reduce_rows(rows, beta, backend="fpylll"):
    """Rows may form a rectangular block of a larger square basis."""
    if not 2 <= beta <= len(rows):
        raise ValueError("Block size must be between 2 and the number of rows")
    if backend == "fpylll":
        from fpylll import BKZ, LLL, IntegerMatrix

        matrix = IntegerMatrix.from_matrix(rows)
        if beta == 2:
            LLL.reduction(matrix, delta=0.99)
        else:
            BKZ.reduction(matrix, BKZ.Param(block_size=beta))
        reduced = [list(row) for row in matrix]
    elif backend == "native":
        if not NATIVE.is_file():
            raise FileNotFoundError("Build the C++ reducer with 'make -C native'")
        with TemporaryDirectory() as root:
            src, dst = Path(root) / "input", Path(root) / "output"
            src.write_text("".join(" ".join(map(str, row)) + "\n" for row in rows))
            subprocess.run([NATIVE, src, dst, str(beta)], check=True)
            reduced = [
                list(map(int, row.split())) for row in dst.read_text().splitlines()
            ]
    else:
        raise ValueError(f"Unknown reduction backend {backend!r}")
    if len(reduced) != len(rows) or any(len(row) != len(rows[0]) for row in reduced):
        raise ValueError("Reducer changed the matrix shape")
    if not all(any(row) for row in reduced):
        raise ValueError("The input rows must be linearly independent")
    return reduced


def first_vector_ratio(basis, precision=200):
    """Compute ||b₁|| / GH using the log volume of the integer row basis."""
    with mp.workdps(precision):
        n = len(basis)
        orthogonal = []
        squared_norms = []
        for row in basis:
            source = [mp.mpf(x) for x in row]
            vector = source.copy()
            for prev, norm2 in zip(orthogonal, squared_norms):
                coefficient = mp.fdot(source, prev) / norm2
                vector = [x - coefficient * y for x, y in zip(vector, prev)]
            norm2 = mp.fdot(vector, vector)
            if norm2 <= 0:
                raise ValueError("Zero Gram–Schmidt length")
            orthogonal.append(vector)
            squared_norms.append(norm2)
        log_volume = mp.fsum(mp.log(x) for x in squared_norms) / 2
        log_gh = log_volume / n + mp.log(n / (2 * mp.pi * mp.e)) / 2
        return float(mp.sqrt(squared_norms[0]) * mp.exp(-log_gh))
