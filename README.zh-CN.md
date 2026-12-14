# 用 Double DQN 选择格基规约区块

[English](README.md) · [DDQN](ddqn/README.zh-CN.md) · [BGJ 格筛](bgj/README.zh-CN.md) · [实验记录](results/README.zh-CN.md)

在格中寻找短向量时，下一步该规约格基的哪几行？在 2025 年暑期本科生科研项目（SURF）中，我用 PyTorch 实现了 Double DQN 智能体，由它选择连续区块的起始行和宽度。格基规约由 fplll 完成，支持 [Python 接口](ddqn/basis.py)和 [C++ 可执行程序](native/reduce.cpp)两种调用方式。

## 智能体如何选择区块

- **状态**　我用 **1,277 个特征**描述[这组 50 维格基](examples/svpchallengedim50seed0.txt)，包括 1,225 个基向量两两夹角的余弦值、50 个经对数变换和标准化的 Gram–Schmidt 向量长度、最小夹角和正交缺陷的对数。
- **决策**　[Dueling 网络](ddqn/agent.py)分别估计当前格基的状态价值和 **310 个候选区块**各自的相对优势。训练时，NoisyNet 通过扰动网络参数来探索不同的区块。经验回放时，在线网络选择下一个区块，目标网络估计该动作的价值。
- **规约**　[环境](ddqn/environment.py)先对整个格基做 LLL 规约，再处理选中的区块。块宽为 2 时用 LLL，更宽时用 BKZ。全局或局部正交缺陷减小、最小夹角增大，都会使相应的奖励项为正。区块越宽，扣分越多。

## 在同一个 50 维格上训练 10,000 回合

我用首个基向量的长度除以高斯启发式估计值（GH）。在同一个格上，比值越低，首向量越短。

初始 LLL 规约后的比值为 **1.617338**，训练期间最低为 **1.084385**。此时首向量比回合开始时短 **32.95%**。[训练日志](results/ddqn/training.csv)在第 360 回合首次记录到这个最低值。训练后期损失发散，比值回到初始水平。

[查看训练曲线和损失变化](results/README.zh-CN.md#50-维格基上的训练)

## 在 CPU 上复现一个回合的 25 步决策

我重新初始化网络，单独运行了下面这个 25 步样例。首向量在第 3 步首次变短，网络在第 8 步结束时首次更新。比值在第 16 步降至 **1.228514**，此后保持不变。Python 和 C++ 两种后端的[逐步记录](results/ddqn/steps.csv)完全一致。

![25 步中的区块选择、首次网络更新和首向量长度变化](results/ddqn/blocks.png)

第 9 步，首向量变短了，奖励却是负数。[奖励分解](results/README.zh-CN.md#25-步区块选择)显示，这一步选中区块的正交缺陷增大了，抵消了全局正交性改善带来的收益。

## BGJ 格筛

我还实现了 [BGJ 格筛](bgj/sieve.py)，寻找相加或相减后能得到更短向量的配对。同一对向量可能在多个筛桶中反复出现。在 [8 维对角格基样例](bgj/README.zh-CN.md)中，BGJ3 记录了 48 次命中，实际执行了 1 次替换。初始样本中已有长度为 1 的最短向量。

## 运行样例

在仓库根目录使用 Python 3.12 虚拟环境运行。每次运行请指定新的输出目录。

```bash
python -m pip install -r requirements.txt
python -m ddqn --basis examples/svpchallengedim50seed0.txt --episodes 1 \
  --steps 25 --metrics-every 1 --batch-size 8 --seed 0 --output-dir runs/trace
python -m bgj --basis bgj/examples/diagonal8.txt --algorithm bgj3 --seed 2025
python -m unittest discover -s tests -v
```

[编译 C++ 后端](ddqn/README.zh-CN.md#使用两种规约后端) · [仅用 NumPy 运行 BGJ](bgj/README.zh-CN.md) · [重新生成图表](results/README.zh-CN.md#重新生成图表)
