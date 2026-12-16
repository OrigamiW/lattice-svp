# BGJ 格筛实验

[项目首页](../README.zh-CN.md) · [English](README.md)

## 2025 年的实现

- **6 月 22 日**　SVPBGJ 第 8 版使用 128 维 SVP Challenge 格基。[Python 程序](original/gpu/sma_bgj_stream_gpu_full.py)先做 LLL 规约，将 16,384 个初始向量分桶，再把桶内向量量化为 8 位整数。[CUDA 内核](original/gpu/bgj_kernel.cu)并行计算点积，筛选出候选配对。[运行记录](../results/README.zh-CN.md#128-维-gpu-格筛)包含每次调用时的桶大小。
- **8 月 12 日**　[Python 格筛](original/august/bgj_sieve_complete_implementation.py)实现了 BGJ1、BGJ2 和 BGJ3，包含向量采样、分桶、配对和替换。
- **8 月 27 日**　[BJGSVP 第 14 版](original/kaggle/bjgsvp-v14.ipynb)在 80、100、110 和 120 维的随机格基上运行 BGJ3。[四次运行记录](../results/bgj/bgj3-random-bases.csv)分别列出筛选前后的最短样本长度及其与全维 GH 的比值。
- **9 月 22 日**　[BJGSVP 第 15 版](original/kaggle/bjgsvp-v15.ipynb)读取 SVP Challenge 的 100 维格基，完成 LLL 规约后在 90 维投影空间中采样。运行取消前，最后保存的进度为 40,000 / 50,000 个初始样本。
- **10 月**　[C++ 程序](original/october/lll_reducer.cpp)先用 fplll 对整数格基做 LLL 规约。[Python 程序](original/october/bgj.py)随后在投影空间中搜索短向量。输出的 `Norm/GH_eff` 用投影向量的长度除以相同子空间中的高斯启发式估计值。

## 运行 10 月版

安装 NumPy、C++ 编译器以及 fplll、MPFR 和 GMP 开发库。在仓库根目录执行以下命令，使用[随仓库提供的 8 维格基](../examples/basis8.txt)。

```bash
(
  set -e
  cd bgj/original/october
  g++ -O2 -std=c++11 lll_reducer.cpp -o lll_reducer -lfplll -lmpfr -lgmp
  test -x ./lll_reducer
  python3 -c "from bgj import run_bgj_sieve_test; run_bgj_sieve_test(8, 'bgj3', '../../../examples/basis8.txt')"
)
```

程序会在当前目录查找 `./lll_reducer`。如果文件缺失，原程序会改用随机矩阵，因此命令会先检查可执行文件。运行时可以从日志中的 `LLL reduction completed.` 确认规约已完成。

## 补充示例 · 8 维格基

[简化的 NumPy 实现](sieve.py)用两个小规模格展示筛选半径和筛桶重叠对配对结果的影响。以下命令、参数和测量结果均对应这套示例。请在仓库根目录运行。

```bash
python -m pip install numpy
python -m bgj --basis examples/basis8.txt --algorithm bgj3 --seed 2025 --output-dir runs/bgj
python -m bgj --basis bgj/examples/diagonal8.txt --algorithm bgj3 --seed 2025 --output-dir runs/diagonal
```

## 如何解读样例

两次运行都尝试采样 12 次，进入格筛循环 1 次。下表数据由 Python 3.12 和 NumPy 2.3.5 测得。

| 合成格基 | 非零样本数 | 配对命中次数 | 实际替换对数 | 候选向量范数 | GH | 范数与 GH 之比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [稠密矩阵 8 × 8](../examples/basis8.txt) | 12 | 0 | 0 | 10.392305 | 8.819852 | 1.178286 |
| [对角矩阵 8 × 8](examples/diagonal8.txt) | 6 | 48 | 1 | 1.000000 | 3.992721 | 0.250456 |

稠密格基的最短样本长度仍超过筛选半径 10.184288。程序返回这个样本，并将停止原因记录为 `insufficient_vectors_inside_radius`。

对角格基的对角元素依次为 1、1、8、8、8、8、8、8。格向量的所有坐标均为整数，且前两行都是单位向量，因此非零格向量的最小范数为 1。初始样本已包含单位向量。6 个非零样本都通过了半径筛选，程序对一对较长的向量执行了 1 次替换，得到更短的向量，但最小范数保持不变。

同一对向量可能通过多个筛选器。`pair_hits` 会重复计入这些命中，`applied_pairs` 则统计实际用于替换且彼此不共用向量的配对数。对照 `initial_norm` 和 `norm`，再查看 `stop_reason`，即可判断本次运行中的变化。

[2025 年 7 月的实验日志](../results/README.zh-CN.md#bgj-格筛记录)每次运行只报告一个配对总数。上面两个计数器用于这里的整数格基样例。

## 输入与输出

通过 `--basis` 提供一个满秩方阵。每行写一个基向量，各整数以空格分隔，不加表头。每行可用方括号包围。读取时保留原始行向量的长度，并用 float64 检查数值秩。建议使用规模小、条件良好的矩阵。程序拒绝绝对值超过 2⁵³ 的元素。

报告保存在 `<output-dir>/<algorithm>_dim<n>_seed<seed>.json`，默认输出目录为 `runs/bgj`。使用相同配置再次运行会覆盖报告。对于维数相同的不同输入，请指定不同目录。JSON 报告包括候选向量的坐标、欧氏范数、高斯启发式估计值（GH）、采样和规约计数，以及停止条件。

## 搜索过程

对于维数为 $n$、基向量按行排列的格基 $B$，高斯启发式估计值是体积等于 $|\det B|$ 的球的半径。

$$
\mathrm{GH}(B) = \frac{\bigl(\Gamma(n/2+1)\,|\det B|\bigr)^{1/n}}{\sqrt{\pi}}.
$$

采样器随机选取一个单位方向，在 0 到 $R=\sqrt{4/3}\,\mathrm{GH}(B)$ 之间均匀抽取半径。程序将目标点在给定格基下的坐标逐项取整，再重构格向量，并丢弃零向量。取整可能使样本落在半径 $R$ 之外。只有长度不超过 $R$ 的向量才进入配对搜索。

- `bgj1` 用球冠递归划分向量，在较小的筛桶或递归终止的筛桶内检查向量之差。
- `bgj2` 和 `bgj3` 分别使用两级和三级球冠，检查向量之和与差。取两个输入向量中较短者的范数乘以 0.992 作为阈值，只保留范数低于该阈值的非零向量。
- `bgj3_amx` 和 `bgj3_relaxed` 为同一套三级 NumPy 实现选择不同的阈值。所有预设均在 CPU 上计算。

程序按范数缩短量从大到小处理互不重叠的配对。半径内剩余向量过少、找不到能缩短向量的配对、更新后的候选向量长度达到 $1.05\,\mathrm{GH}(B)$ 或更低，或迭代次数达到上限时，格筛停止。程序给出搜索过程中找到的候选向量及其长度。要证明它是最短向量，还需像对角格基样例那样另行论证。

## 参数与测试

默认参数为 `--algorithm bgj3`、`--seed 2025`、`--max-vectors 256` 和 `--max-iterations 50`。采样尝试次数上限取向量数限制、$\lfloor 2^{0.2075n+2}\rfloor$ 和 100 万三者中的最小值。运行 `python -m bgj --help` 可查看完整命令说明。

```bash
python -m unittest discover -s tests -p test_bgj.py -v
```
