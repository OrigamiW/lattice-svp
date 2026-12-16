# 用 BGJ 格筛寻找更短的向量

[项目首页](../README.zh-CN.md) · [English](README.md)

两个很长的向量如果方向接近，相减后可能得到一个很短的向量。方向相反时，相加也可能得到短向量。我用 Python 实现了 [BGJ1、BGJ2 和 BGJ3](variants/bgj_sieve_complete_implementation.py)，先把方向相近的向量分到同一个桶里，再在桶内寻找配对。一个向量可以进入多个桶。

## 筛选后，向量缩短了多少？

我在[四组随机格基上运行 BGJ3](notebooks/random-bases.ipynb)，分别记录筛选前后样本中最短非零向量的长度。降幅最大的是 110 维格基，最短向量从 63.16 缩短到 56.27，降幅为 **10.91%**。

| 维数 | 筛选前的最短长度 | 筛选后的最短长度 | 降幅 |
| ---: | ---: | ---: | ---: |
| 80 | 52.611786 | 47.791213 | 9.16% |
| 100 | 58.463664 | 53.394756 | 8.67% |
| 110 | 63.158531 | 56.267220 | 10.91% |
| 120 | 65.107603 | 60.041652 | 7.78% |

[实验数据](../results/bgj/bgj3-random-bases.csv)还记录了各次测量的长度与全维格的高斯启发式估计值（GH）之比。

## 在 GPU 上并行筛选配对

对于 SVP Challenge 的 128 维格基，[Python 程序](cuda/sma_bgj_stream_gpu_full.py)先做 LLL 规约，将 16,384 个初始向量分桶，再把桶内向量的坐标量化为 8 位整数。[CUDA 内核](cuda/bgj_kernel.cu)在 Tesla P100 上并行计算向量点积。

[GPU 运行记录](../results/bgj/gpu-buckets.csv)中共有 **8,046 个桶**，每桶包含 125 至 2,735 个向量，中位数为 500 个。实验在运行 12 小时后停止，当时还未输出最终向量长度。

## 在投影空间中采样

我对 SVP Challenge 的一组 100 维格基做 LLL 规约，再[投影到 90 维空间采样](notebooks/projected-sampling.ipynb)。计划采集 50,000 个初始样本，运行停止前最后一次记录的进度是 40,000 个。

[C++ 程序](projected/lll_reducer.cpp)调用 fplll 规约整数格基，[Python 格筛](projected/bgj.py)在投影空间中搜索短向量。这里的 `Norm/GH_eff` 用投影后的向量长度除以同一子空间中的高斯启发式估计值。

## 找到的配对中，有多少真正用于替换？

[配对统计](../results/bgj/runs.csv) · [运行日志](../results/bgj/raw/) · [汇总脚本](../tools/summarize_bgj.py)

![不同维数和格筛算法下能产生更短向量的配对数](../results/bgj/pairs.svg)

图中的 11 次实验各执行了一轮格筛。BGJ1 在 80 维格基上找到了 9 对能产生更短向量的配对，BGJ2 在 20 维格基上找到了 79 对，其余 9 次均为零。这些日志中的向量含有非整数坐标，配对统计只有总数，无法区分重复命中和实际替换。

为了分别统计命中次数和替换次数，我用 [NumPy 实现](sieve.py)在两组 8 维整数格基上做了对照。两次实验都尝试采样 12 次，执行一轮格筛，使用 Python 3.12 和 NumPy 2.3.5。

| 合成格基 | 非零样本数 | 配对命中次数 | 实际替换对数 | 候选向量范数 | GH | 范数与 GH 之比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [稠密矩阵 8 × 8](../examples/basis8.txt) | 12 | 0 | 0 | 10.392305 | 8.819852 | 1.178286 |
| [对角矩阵 8 × 8](examples/diagonal8.txt) | 6 | 48 | 1 | 1.000000 | 3.992721 | 0.250456 |

稠密格基的最短样本长度仍超过筛选半径 10.184288。程序返回这个样本，并将停止原因记录为 `insufficient_vectors_inside_radius`。

对角格基的对角元素依次为 1、1、8、8、8、8、8、8。格向量的所有坐标均为整数，且前两行都是单位向量，因此非零格向量的最小范数为 1。初始样本已包含单位向量。6 个非零样本都通过了半径筛选，程序对一对较长的向量执行了 1 次替换，得到更短的向量，但最小范数保持不变。

同一对向量可能通过多个筛选器。`pair_hits` 会重复计入这些命中，`applied_pairs` 则统计实际用于替换且彼此不共用向量的配对数。对照 `initial_norm` 和 `norm`，再查看 `stop_reason`，即可判断本次运行中的变化。

## NumPy 格筛如何搜索短向量

对于维数为 $n$、基向量按行排列的格基 $B$，高斯启发式估计值是体积等于 $|\det B|$ 的球的半径。

$$
\mathrm{GH}(B) = \frac{\bigl(\Gamma(n/2+1)\,|\det B|\bigr)^{1/n}}{\sqrt{\pi}}.
$$

采样器随机选取一个单位方向，在 0 到 $R=\sqrt{4/3}\,\mathrm{GH}(B)$ 之间均匀抽取半径。程序将目标点在给定格基下的坐标逐项取整，再重构格向量，并丢弃零向量。取整可能使样本落在半径 $R$ 之外。只有长度不超过 $R$ 的向量才进入配对搜索。

- `bgj1` 用球冠递归划分向量，在较小的筛桶或递归终止的筛桶内检查向量之差。
- `bgj2` 和 `bgj3` 分别使用两级和三级球冠，检查向量之和与差。取两个输入向量中较短者的范数乘以 0.992 作为阈值，只保留范数低于该阈值的非零向量。
- `bgj3_amx` 和 `bgj3_relaxed` 为同一套三级 NumPy 实现选择不同的阈值。所有预设均在 CPU 上计算。

程序按范数缩短量从大到小处理互不重叠的配对。半径内剩余向量过少、找不到能缩短向量的配对、更新后的候选向量长度达到 $1.05\,\mathrm{GH}(B)$ 或更低，或迭代次数达到上限时，格筛停止。

## 运行实验

### 复现两组 8 维整数格基的配对统计

在仓库根目录运行以下命令。

```bash
python -m pip install numpy
python -m bgj --basis examples/basis8.txt --algorithm bgj3 --seed 2025 --output-dir runs/bgj
python -m bgj --basis bgj/examples/diagonal8.txt --algorithm bgj3 --seed 2025 --output-dir runs/diagonal
```

### 输入与输出

通过 `--basis` 提供一个满秩方阵。每行写一个基向量，各整数以空格分隔，不加表头。每行可用方括号包围。读取时保留原始行向量的长度，并用 float64 检查数值秩。建议使用规模小、条件良好的矩阵。程序拒绝绝对值超过 2⁵³ 的元素。

报告保存在 `<output-dir>/<algorithm>_dim<n>_seed<seed>.json`，默认输出目录为 `runs/bgj`。使用相同配置再次运行会覆盖报告。对于维数相同的不同输入，请指定不同目录。JSON 报告包括候选向量的坐标、欧氏范数、高斯启发式估计值（GH）、采样和规约计数，以及停止条件。

### 参数与测试

默认参数为 `--algorithm bgj3`、`--seed 2025`、`--max-vectors 256` 和 `--max-iterations 50`。采样尝试次数上限取向量数限制、$\lfloor 2^{0.2075n+2}\rfloor$ 和 100 万三者中的最小值。运行 `python -m bgj --help` 可查看完整命令说明。

```bash
python -m unittest discover -s tests -p test_bgj.py -v
```

### 从 11 份日志重建配对统计表和图表

```bash
python tools/summarize_bgj.py
```

### 编译 LLL 规约程序并运行投影格筛

安装 NumPy、C++ 编译器以及 fplll、MPFR 和 GMP 开发库。在仓库根目录执行以下命令，使用[随仓库提供的 8 维格基](../examples/basis8.txt)。

```bash
(
  set -e
  cd bgj/projected
  g++ -O2 -std=c++11 lll_reducer.cpp -o lll_reducer -lfplll -lmpfr -lgmp
  test -x ./lll_reducer
  python3 -c "from bgj import run_bgj_sieve_test; run_bgj_sieve_test(8, 'bgj3', '../../examples/basis8.txt')"
)
```

程序会在当前目录查找 `./lll_reducer`。如果文件缺失，程序会改用随机矩阵，因此命令会先检查可执行文件。运行时可以从日志中的 `LLL reduction completed.` 确认规约已完成。
