# 用 Double DQN 选择格基规约区块

[English](README.md) · [DDQN](ddqn/README.zh-CN.md) · [BGJ 格筛](bgj/README.zh-CN.md) · [实验记录](results/README.zh-CN.md)

对格基做局部规约时，智能体应该选哪几行？在 2025 年暑期本科生科研项目（SURF）中，我用 PyTorch 训练 Double DQN，并通过 C++ 调用 fplll 执行规约。

## 两种选法

| Kaggle 代码 | 智能体的选择 | 规约顺序 | 训练记录 |
| --- | --- | --- | --- |
| [SVPDDQN 第 3 版](ddqn/original/svpddqn-v3.ipynb) | 从 310 个连续区块中选择起始行和宽度 | 先对整个格基做 LLL，再规约局部区块 | [10,000 回合](results/ddqn/training.csv) |
| [SVPDDQN 第 4 版](ddqn/original/svpddqn-v4.ipynb) | 从 160 组候选向量中选择一组，行号可以不连续 | 先规约选中的向量，写回后再对整个格基做 LLL | [取消前记录至第 4,265 回合](results/ddqn/training-v4-partial.csv) |

两次实验使用[同一组 50 维格基](examples/svpchallengedim50seed0.txt)，每次决策的输入都是 **1,277 个特征**。我在第 4 版中尝试把方向相近的向量放在一起。它们在格基矩阵里可能相隔很远，连续区块很难同时选中这些行。

## 训练结果

我用首向量长度除以高斯启发式估计值（GH）。在同一个格上，比值越小，首向量越短。

第 3 版从初始 LLL 规约后的 **1.617338** 降到 **1.084385**，首向量缩短了 **32.95%**。日志在第 360 回合首次记录到这个最低值。训练后期损失发散，比值回到初始水平。

第 4 版的最低记录为 **1.089756**，出现在第 5 回合。当时经验池里只有 125 条记录，还凑不够更新网络所需的 256 条。这次较低的比值出现在探索阶段。

[训练曲线和损失变化](results/README.zh-CN.md#50-维格基上的训练) · [候选向量的生成方法](ddqn/README.zh-CN.md)

## 补充示例 · 在 CPU 上观察 25 步决策

这个单独运行的 25 步样例从随机初始化的网络开始。首向量在第 3 步首次变短，网络在第 8 步结束时首次更新。比值在第 16 步降至 **1.228514**，此后保持不变。Python 和 C++ 两种后端的[逐步记录](results/ddqn/steps.csv)完全一致。

![25 步中的区块选择、首次网络更新和首向量长度变化](results/ddqn/blocks.png)

第 9 步，首向量变短了，奖励却是负数。[奖励分解](results/README.zh-CN.md#25-步区块选择)显示，这一步选中区块的正交缺陷增大了，抵消了全局正交性改善带来的收益。

## BGJ 格筛

我用 BGJ 格筛寻找相加或相减后能得到更短向量的配对。在 128 维实验中，我用 [Python](bgj/original/gpu/sma_bgj_stream_gpu_full.py) 将向量分桶，再用 [CUDA 内核](bgj/original/gpu/bgj_kernel.cu) 并行筛选桶内的向量对。

[8 月的 Python 实现](bgj/original/august/bgj_sieve_complete_implementation.py)包含 BGJ1、BGJ2 和 BGJ3。10 月，我用 [C++ 调用 fplll](bgj/original/october/lll_reducer.cpp) 对输入格基做 LLL 规约，再用 [Python](bgj/original/october/bgj.py) 在投影空间中筛选向量。

[Kaggle 实验](bgj/README.zh-CN.md#2025-年的实现) · [10 月版运行方法](bgj/README.zh-CN.md#运行-10-月版) · [7 月实验日志](results/README.zh-CN.md#bgj-格筛记录) · [8 维 NumPy 补充示例](bgj/README.zh-CN.md#如何解读样例)

## 运行样例

在仓库根目录使用 Python 3.12 虚拟环境运行。每次运行请指定新的输出目录。

```bash
python -m pip install -r requirements.txt
python -m ddqn --basis examples/svpchallengedim50seed0.txt --episodes 1 \
  --steps 25 --metrics-every 1 --batch-size 8 --seed 0 --output-dir runs/trace
python -m bgj --basis bgj/examples/diagonal8.txt --algorithm bgj3 --seed 2025
python -m unittest discover -s tests -v
```

[编译 C++ 后端](ddqn/README.zh-CN.md#使用两种规约后端) · [NumPy 格筛示例](bgj/README.zh-CN.md) · [重新生成图表](results/README.zh-CN.md#重新生成图表)
