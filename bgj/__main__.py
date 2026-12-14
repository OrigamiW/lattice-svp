"""Command-line entry point for one local sieve run."""

import argparse
import json
from pathlib import Path

import numpy as np

from .sieve import PARAMETERS, BGJSieveComplete, load_basis


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m bgj",
        description="Run a seeded BGJ experiment on a local row basis.",
    )
    parser.add_argument(
        "--basis",
        required=True,
        type=Path,
        help="square integer matrix, one row per line",
    )
    parser.add_argument(
        "--algorithm",
        choices=PARAMETERS,
        default="bgj3",
        help="filter preset (default: bgj3)",
    )
    parser.add_argument(
        "--seed", type=int, default=2025, help="NumPy seed (default: 2025)"
    )
    parser.add_argument(
        "--max-vectors",
        type=int,
        default=256,
        help="sampling attempt limit (default: 256)",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=50,
        help="sieve iteration limit (default: 50)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/bgj"),
        help="JSON directory (default: runs/bgj)",
    )
    args = parser.parse_args(argv)

    try:
        basis = load_basis(args.basis)
        sieve = BGJSieveComplete(algorithm=args.algorithm, seed=args.seed)
        result = sieve.sieving_algorithm(basis, args.max_vectors, args.max_iterations)
        filename = f"{args.algorithm}_dim{len(basis)}_seed{args.seed}.json"
        destination = args.output_dir / filename
        if destination.resolve() == args.basis.resolve():
            raise ValueError("choose a separate output directory for this input file")
        result["basis_file"] = args.basis.name
        args.output_dir.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError, np.linalg.LinAlgError, OverflowError) as exc:
        parser.error(str(exc))

    print(f"{args.algorithm} | dimension {len(basis)} | seed {args.seed}")
    print(
        f"Candidate norm {result['norm']:.6f} | GH {result['gaussian_heuristic']:.6f} "
        f"| Norm/GH {result['norm_over_gh']:.6f}"
    )
    print(
        f"Iterations {result['iterations']} | pair hits {result['pair_hits']} "
        f"| applied {result['applied_pairs']} | {result['stop_reason']}"
    )
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
