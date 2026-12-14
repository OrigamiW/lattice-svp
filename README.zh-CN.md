# 格筛与 Double DQN

[English](README.md) · [DDQN](ddqn/) · [BGJ 格筛](bgj/) · [实验记录](results/)

在格中寻找短向量时，下一步应该规约哪一部分格基？我在 2025 年暑期本科生科研项目（SURF）中研究了这个问题。我用 Double DQN 选择规约的起始行和块宽，并实现了 BGJ 格筛实验，通过向量配对寻找更短的候选向量。

## 一次 50 维实验中的 25 步决策

智能体根据当前格基的 **1,277 个特征**，从 **310 个候选区块**中选择一个。每一步先对整个格基做 LLL 规约，再处理选中的局部区块。上图绿色区域表示每一步选中的行，下图显示首个基向量长度与高斯启发式估计值（GH）的比值。

![25 步中的区块选择和首个基向量长度变化](results/ddqn/blocks.png)

比值在第 3、9、16 步下降，从初始 LLL 规约后的 **1.617338** 降至本回合结束时的 **1.228514**。固定随机种子后，我分别通过 Python 接口和 C++ 可执行程序运行了这个样例。两次运行的 25 步动作、奖励和比值逐项一致。

[50 维输入](examples/svpchallengedim50seed0.txt) · [逐步数据](results/ddqn/steps.csv) · [状态、动作与奖励](ddqn/environment.py) · [网络与经验回放](ddqn/agent.py) · [C++ 规约程序](native/reduce.cpp)

## 运行实验

下面的快速演示使用两组人工生成的 8 维格基。在仓库根目录使用 Python 3.12 虚拟环境运行。

```bash
python -m pip install -r requirements.txt
python -m ddqn --basis examples/basis8.txt --episodes 1 \
  --steps 25 --metrics-every 1 --batch-size 8 --seed 0 --output-dir runs/trace
python -m bgj --basis bgj/examples/diagonal8.txt --algorithm bgj3 --seed 2025
python -m unittest discover -s tests -v
```

DDQN 将策略权重和每一步的记录写入 `runs/trace/`。BGJ 将候选向量和配对统计写入 `runs/bgj/`。[DDQN 说明](ddqn/)介绍了 C++ 后端的编译方式，[BGJ 说明](bgj/)提供了只依赖 NumPy 的运行方法。

## 实验观察

- **区块选择**　另一次训练共运行 10,000 个回合，记录到的最低首向量比值为 **1.084385**。训练后期损失发散，[训练曲线](results/README.md#training-on-a-50-dimensional-basis)展示了奖励与首向量比值何时开始保持不变。
- **向量配对**　同一对向量可能落入多个筛桶。8 维对角格基样例中，48 次命中最终执行了 1 次替换。[格筛代码](bgj/sieve.py)分别统计命中次数和实际执行的配对次数。
