# 用 Double DQN 选择规约区块

[项目首页](../README.zh-CN.md) · [English](README.md)

## Kaggle 训练代码

[第 3 版](original/svpddqn-v3.ipynb)选择连续区块。[第 4 版](original/svpddqn-v4.ipynb)允许跨行选择向量。两版都从 `/kaggle/input/svpchallenge-all/svpchallengedim50seed0.txt` 读取[这组格基](../examples/svpchallengedim50seed0.txt)。运行时请核对输出的训练文件路径。原程序在文件缺失时会生成随机格基。

在第 4 版中，我先按 Gram–Schmidt 正交化后的向量长度排序，从两端各取 8 个向量作为起点。对每个起点，按余弦相似度从高到低选择其他向量，凑成指定大小的一组。程序去掉重复的组，再用等间隔选行补足空缺。10 种组大小各有 16 个选项，共 160 个动作。

## 本地运行连续区块策略

格基矩阵的每一行都是一个整数基向量。状态描述这些向量的几何关系，策略据此选取一段连续的行。对于 50 维格基，可选的区块宽度为 2、6、10、…、38。宽度为 $w$ 的区块有 $51-w$ 个合法起始位置，合计 310 个动作。

## 环境中的一步

1. [编码格基](environment.py)。状态包括 1,225 个基向量两两夹角的余弦值、50 个经对数变换和标准化的 Gram–Schmidt 向量长度、最小夹角和正交缺陷的对数。
2. [选择区块](agent.py)。Dueling 网络的状态价值和动作优势两个分支均使用因子化噪声。经验回放时，在线网络选择下一动作，目标网络估计该动作的价值。
3. 先对整个格基做 LLL 规约，再从选定的起始行开始做局部规约。宽度为 2 时使用 LLL，宽度更大时使用 BKZ。每个局部区块都保留全部 50 列。
4. 记录奖励并存储本次状态转移。全局和局部正交缺陷减小、最小夹角增大或区块变窄，都会提高相应的奖励项。

令 $D$ 和 $D_b$ 分别为全局和局部正交缺陷的对数，其中局部只考虑选中区块的行。用 $\Delta$ 表示这一步结束时的值减去开始时的值。奖励为

$$
r = -\Delta D - 0.3\,\Delta D_b + 0.1\,\Delta\theta_{\min} - 0.002\,w.
$$

[长度指标](basis.py)为首个基向量的长度除以渐近高斯启发式估计值 $\mathrm{GH}=|\det B|^{1/n}\sqrt{n/(2\pi e)}$。这一指标独立于奖励计算。每步包含全局和局部两次规约，因此观察到的变化反映了整个步骤的结果。

## 使用两种规约后端

安装 [requirements.txt](../requirements.txt) 中的依赖后，在仓库根目录运行以下命令。默认后端为 fpylll。两种后端均以随机种子 0 运行[同一个 50 维 SVP Challenge 样例](../examples/svpchallengedim50seed0.txt)。如需更小的样例，可通过 `--basis` 指定[这组 8 维格基](../examples/basis8.txt)。输入支持以空格分隔的整数行和带方括号的矩阵。

```bash
python -m ddqn --basis examples/svpchallengedim50seed0.txt --episodes 1 \
  --steps 25 --metrics-every 1 --batch-size 8 --seed 0 --output-dir runs/python
```

[C++ 后端](../native/reduce.cpp)支持读写任意精度整数。编译需要支持 C++17 的编译器、Make 和 fplll、GMP、MPFR 的开发库。在 Debian 或 Ubuntu 上，对应的软件包为 `g++`、`make`、`libfplll-dev`、`libgmp-dev` 和 `libmpfr-dev`。

```bash
make -C native
python -m ddqn --backend native --basis examples/svpchallengedim50seed0.txt \
  --episodes 1 --steps 25 --metrics-every 1 --batch-size 8 --seed 0 --output-dir runs/cpp
```

每次运行请使用新的输出目录。两个样例在运行前都会重新初始化网络。批大小为 8，网络在执行第 8 个动作后首次更新。每次经验回放执行两步优化。可以将运行结果与[样例配置](../results/ddqn/config.json)和[逐步记录](../results/ddqn/steps.csv)对照。仓库中的 CPU 样例使用 Python 3.12、NumPy 2.3.5、PyTorch 2.15.0、fpylll 0.6.4 和 fplll 5.5.0。

| 输出文件 | 内容 |
| --- | --- |
| `config.json` | 随机种子、格基名称、动作映射、参数设置和初始比值 |
| `steps.csv` | 从 0 开始编号的起始行、区块宽度、奖励、比值、四个带符号的奖励项，以及该动作后执行的优化步数。未测量的步骤将比值字段留空。 |
| `episodes.csv` | 每回合的总奖励、平均回放损失、优化步数、包含初始状态在内的最低采样比值，以及最终比值 |
| `policy.pt` | 运行完成时在线网络的权重 |

在 `steps.csv` 中，`reward_global`、`reward_local`、`reward_angle` 和 `reward_width` 四列之和为 `reward`。[25 步样例](../results/README.zh-CN.md#25-步区块选择)展示了首向量变短时各项奖励的变化。

训练程序使用 float32。一旦动作价值、损失或梯度范数出现非有限值，程序就会停止。[10,000 回合的训练记录](../results/README.zh-CN.md#50-维格基上的训练)来自一次独立的混合精度训练。
