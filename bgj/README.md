# Finding shorter vectors with BGJ sieving

[Project overview](../README.md) · [简体中文](README.zh-CN.md)

Two long vectors pointing in nearly the same direction can have a short difference. If they point in opposite directions, their sum can be short. I implemented [BGJ1, BGJ2 and BGJ3 in Python](variants/bgj_sieve_complete_implementation.py) to search for such pairs. The sieve groups vectors into overlapping buckets so it can test promising pairs without comparing every vector with every other one.

## How much shorter did the vectors get?

I ran [BGJ3 on four random bases](notebooks/random-bases.ipynb). In each run I compared the shortest nonzero vector in the initial sample with the shortest one after sieving. The largest decrease was **10.91%** on the 110-dimensional basis.

| Dimension | Minimum length before sieving | Minimum length after sieving | Decrease |
| ---: | ---: | ---: | ---: |
| 80 | 52.611786 | 47.791213 | 9.16% |
| 100 | 58.463664 | 53.394756 | 8.67% |
| 110 | 63.158531 | 56.267220 | 10.91% |
| 120 | 65.107603 | 60.041652 | 7.78% |

The [measurements](../results/bgj/bgj3-random-bases.csv) also give each length relative to the Gaussian heuristic (GH) for the full lattice.

## Screening pairs on a GPU

For a 128-dimensional SVP Challenge basis, the [Python driver](cuda/sma_bgj_stream_gpu_full.py) applied LLL, grouped 16,384 initial vectors into buckets and quantized their coordinates to 8-bit integers. The [CUDA kernel](cuda/bgj_kernel.cu) computed dot products in parallel on a Tesla P100.

The [GPU log](../results/bgj/gpu-buckets.csv) records **8,046 buckets**, with a median size of 500 vectors and a range of 125 to 2,735. The run stopped after 12 hours, before it reported a final vector length.

## Sampling in a projected space

I reduced a 100-dimensional SVP Challenge basis with LLL and [sampled in a 90-dimensional projection](notebooks/projected-sampling.ipynb). The last progress report before the run stopped showed 40,000 of 50,000 planned initial samples.

The [C++ reducer](projected/lll_reducer.cpp) calls fplll on an integer basis. The [Python sieve](projected/bgj.py) then searches in the projected space. Here, `Norm/GH_eff` divides the projected length by the GH computed in that same subspace.

## How many pairs lead to a replacement?

[Pair counts](../results/bgj/runs.csv) · [Run logs](../results/bgj/raw/) · [Summary script](../tools/summarize_bgj.py)

![Reducing pairs by dimension and sieve algorithm](../results/bgj/pairs.svg)

Each of the eleven runs covered one sieve iteration. BGJ1 reported 9 reducing pairs in 80 dimensions and BGJ2 reported 79 in 20 dimensions. The other nine runs reported zero. The logs show fractional coordinates in the returned vectors and report a single pair count per run. They do not identify which pairs were used for replacements.

To count hits and replacements separately, I used the [NumPy sieve](sieve.py) on two 8-dimensional integer bases. Both runs made 12 sampling attempts and entered the sieve loop once, using Python 3.12 and NumPy 2.3.5.

| Synthetic basis | Nonzero samples | Pair hits | Applied pairs | Candidate norm | GH | Norm/GH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Dense 8 × 8](../examples/basis8.txt) | 12 | 0 | 0 | 10.392305 | 8.819852 | 1.178286 |
| [Diagonal 8 × 8](examples/diagonal8.txt) | 6 | 48 | 1 | 1.000000 | 3.992721 | 0.250456 |

On the dense basis, even the shortest sample lies outside the screening radius of 10.184288. The program returns that sample and records `insufficient_vectors_inside_radius`.

The diagonal basis has entries 1, 1, 8, 8, 8, 8, 8, 8. Every vector has integer coordinates and the first two rows are unit vectors, so the shortest nonzero norm is 1. The initial sample already contains unit vectors. All six nonzero samples pass the radius check. One replacement shortens a pair of longer vectors and leaves the best norm unchanged.

A pair can pass several filters. The counter `pair_hits` includes repeated detections, while `applied_pairs` counts disjoint replacements. Compare `initial_norm` with `norm` and check `stop_reason` to see what changed during a run.

## How the NumPy sieve searches for shorter vectors

For dimension $n$ and row basis $B$, the Gaussian heuristic is the radius of a ball with volume $|\det B|$.

$$
\mathrm{GH}(B) = \frac{\bigl(\Gamma(n/2+1)\,|\det B|\bigr)^{1/n}}{\sqrt{\pi}}.
$$

The sampler chooses a random unit direction and a radius uniform from zero to $R=\sqrt{4/3}\,\mathrm{GH}(B)$. It rounds the target's coordinates in the supplied basis, reconstructs the vector, and discards zero samples. Rounding can place a sample outside $R$. Only vectors within $R$ enter pair search.

- `bgj1` recursively partitions vectors with spherical caps and checks differences in small or terminal buckets.
- `bgj2` and `bgj3` use two and three levels of caps, respectively. They check sums and differences, retaining nonzero vectors shorter than 0.992 times the shorter input norm.
- `bgj3_amx` and `bgj3_relaxed` select alternative threshold settings for the same three-level NumPy code. All presets use CPU arithmetic.

The sieve applies disjoint pairs in descending order of norm improvement. It stops when too few vectors remain inside the radius, the search finds no reducing pairs, an updated candidate reaches $1.05\,\mathrm{GH}(B)$, or the iteration budget runs out.

## Running the experiments

### Reproducing the pair counts on two 8D integer bases

Run from the repository root.

```bash
python -m pip install numpy
python -m bgj --basis examples/basis8.txt --algorithm bgj3 --seed 2025 --output-dir runs/bgj
python -m bgj --basis bgj/examples/diagonal8.txt --algorithm bgj3 --seed 2025 --output-dir runs/diagonal
```

### Input and output

Supply a full-rank square matrix using `--basis`. Write one row per line with space-separated integers and no header. Square brackets around individual rows are optional. The loader keeps the row lengths and checks numerical rank in float64. Use small, well-conditioned inputs. Entries with magnitude above 2⁵³ are rejected.

The report is written to `<output-dir>/<algorithm>_dim<n>_seed<seed>.json`. The default directory is `runs/bgj`. Repeating the same configuration replaces the report, so use separate directories for different inputs of the same dimension. The JSON includes the candidate coordinates, its Euclidean norm, the Gaussian heuristic (GH), the sampling and reduction counts, and the stopping condition.

### Controls and tests

The defaults are `--algorithm bgj3`, `--seed 2025`, `--max-vectors 256`, and `--max-iterations 50`. The sampling budget is the smallest of the vector limit, $\lfloor 2^{0.2075n+2}\rfloor$, and one million attempts. Use `python -m bgj --help` for the full command.

```bash
python -m unittest discover -s tests -p test_bgj.py -v
```

### Rebuilding the pair counts and chart from the eleven logs

```bash
python tools/summarize_bgj.py
```

### Building the LLL reducer and running the projected sieve

Install NumPy, a C++ compiler and the development libraries for fplll, MPFR and GMP. Run these commands from the repository root to use the [supplied 8D basis](../examples/basis8.txt).

```bash
(
  set -e
  cd bgj/projected
  g++ -O2 -std=c++11 lll_reducer.cpp -o lll_reducer -lfplll -lmpfr -lgmp
  test -x ./lll_reducer
  python3 -c "from bgj import run_bgj_sieve_test; run_bgj_sieve_test(8, 'bgj3', '../../examples/basis8.txt')"
)
```

The Python program looks for `./lll_reducer` in its working directory and falls back to a random matrix if the executable is missing. The shell checks for the binary first. Look for `LLL reduction completed.` in the log to confirm that the reducer ran.
