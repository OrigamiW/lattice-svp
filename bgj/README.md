# BGJ sieve experiments

[Project overview](../README.md) · [Simplified Chinese](README.zh-CN.md)

## 2025 implementations

- **June 22** · SVPBGJ v8 used a 128-dimensional SVP Challenge basis. The [Python driver](original/gpu/sma_bgj_stream_gpu_full.py) applied LLL, bucketed 16,384 initial vectors and quantized the vectors in each bucket to 8-bit integers. The [CUDA kernel](original/gpu/bgj_kernel.cu) screened candidate pairs with parallel dot products. The [run log](../results/README.md#128-dimensional-gpu-sieve) records each bucket size.
- **August 12** · The [Python sieve](original/august/bgj_sieve_complete_implementation.py) implements sampling, bucketing, pair search and replacement for BGJ1, BGJ2 and BGJ3.
- **August 27** · [BJGSVP v14](original/kaggle/bjgsvp-v14.ipynb) ran BGJ3 on randomly generated bases of dimensions 80, 100, 110 and 120. The [four runs](../results/bgj/bgj3-random-bases.csv) report the shortest sample length and its ratio to the full-dimensional GH before and after sieving.
- **September 22** · [BJGSVP v15](original/kaggle/bjgsvp-v15.ipynb) loaded a 100-dimensional SVP Challenge basis, ran LLL and sampled in a 90-dimensional projection. The last saved progress report before cancellation shows 40,000 of 50,000 initial samples.
- **October** · The [C++ program](original/october/lll_reducer.cpp) first applies LLL to an integer basis with fplll. The [Python sieve](original/october/bgj.py) then searches for short vectors in a projected space. Its `Norm/GH_eff` divides the projected length by the Gaussian heuristic in that same subspace.

## Run the October implementation

Install NumPy, a C++ compiler and the development libraries for fplll, MPFR and GMP. Run these commands from the repository root to use the [supplied 8D basis](../examples/basis8.txt).

```bash
(
  set -e
  cd bgj/original/october
  g++ -O2 -std=c++11 lll_reducer.cpp -o lll_reducer -lfplll -lmpfr -lgmp
  test -x ./lll_reducer
  python3 -c "from bgj import run_bgj_sieve_test; run_bgj_sieve_test(8, 'bgj3', '../../../examples/basis8.txt')"
)
```

The Python program looks for `./lll_reducer` in its working directory and falls back to a random matrix if the executable is missing. The shell checks for the binary first. Look for `LLL reduction completed.` in the log to confirm that the reducer ran.

## Supplementary 8D examples

The [simplified NumPy sieve](sieve.py) uses two small lattices to show how the screening radius and overlapping buckets affect pair counts. The commands, parameters and measurements below refer to these examples. Run the commands from the repository root.

```bash
python -m pip install numpy
python -m bgj --basis examples/basis8.txt --algorithm bgj3 --seed 2025 --output-dir runs/bgj
python -m bgj --basis bgj/examples/diagonal8.txt --algorithm bgj3 --seed 2025 --output-dir runs/diagonal
```

## Reading the examples

Both runs make 12 sampling attempts and enter the sieve loop once. The measurements below use Python 3.12 and NumPy 2.3.5.

| Synthetic basis | Nonzero samples | Pair hits | Applied pairs | Candidate norm | GH | Norm/GH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Dense 8 × 8](../examples/basis8.txt) | 12 | 0 | 0 | 10.392305 | 8.819852 | 1.178286 |
| [Diagonal 8 × 8](examples/diagonal8.txt) | 6 | 48 | 1 | 1.000000 | 3.992721 | 0.250456 |

On the dense basis, even the shortest sample lies outside the screening radius of 10.184288. The program returns that sample and records `insufficient_vectors_inside_radius`.

The diagonal basis has entries 1, 1, 8, 8, 8, 8, 8, 8. Every vector has integer coordinates and the first two rows are unit vectors, so the shortest nonzero norm is 1. The initial sample already contains unit vectors. All six nonzero samples pass the radius check. One replacement shortens a pair of longer vectors and leaves the best norm unchanged.

A pair can pass several filters. The counter `pair_hits` includes repeated detections, while `applied_pairs` counts disjoint replacements. Compare `initial_norm` with `norm` and check `stop_reason` to see what changed during a run.

The [July 2025 experiment logs](../results/README.md#bgj-sieve-records) report one pair total per run. The two counters above belong to the integer-basis examples.

## Input and output

Supply a full-rank square matrix using `--basis`. Write one row per line with space-separated integers and no header. Square brackets around individual rows are optional. The loader keeps the row lengths and checks numerical rank in float64. Use small, well-conditioned inputs. Entries with magnitude above 2⁵³ are rejected.

The report is written to `<output-dir>/<algorithm>_dim<n>_seed<seed>.json`. The default directory is `runs/bgj`. Repeating the same configuration replaces the report, so use separate directories for different inputs of the same dimension. The JSON includes the candidate coordinates, its Euclidean norm, the Gaussian heuristic (GH), the sampling and reduction counts, and the stopping condition.

## How the search works

For dimension $n$ and row basis $B$, the Gaussian heuristic is the radius of a ball with volume $|\det B|$.

$$
\mathrm{GH}(B) = \frac{\bigl(\Gamma(n/2+1)\,|\det B|\bigr)^{1/n}}{\sqrt{\pi}}.
$$

The sampler chooses a random unit direction and a radius uniform from zero to $R=\sqrt{4/3}\,\mathrm{GH}(B)$. It rounds the target's coordinates in the supplied basis, reconstructs the vector, and discards zero samples. Rounding can place a sample outside $R$. Only vectors within $R$ enter pair search.

- `bgj1` recursively partitions vectors with spherical caps and checks differences in small or terminal buckets.
- `bgj2` and `bgj3` use two and three levels of caps, respectively. They check sums and differences, retaining nonzero vectors shorter than 0.992 times the shorter input norm.
- `bgj3_amx` and `bgj3_relaxed` select alternative threshold settings for the same three-level NumPy code. All presets use CPU arithmetic.

The sieve applies disjoint pairs in descending order of norm improvement. It stops when too few vectors remain inside the radius, the search finds no reducing pairs, an updated candidate reaches $1.05\,\mathrm{GH}(B)$, or the iteration budget runs out. A returned candidate gives an observed length. Certifying optimality requires a separate argument, as in the diagonal example.

## Controls and tests

The defaults are `--algorithm bgj3`, `--seed 2025`, `--max-vectors 256`, and `--max-iterations 50`. The sampling budget is the smallest of the vector limit, $\lfloor 2^{0.2075n+2}\rfloor$, and one million attempts. Use `python -m bgj --help` for the full command.

```bash
python -m unittest discover -s tests -p test_bgj.py -v
```
