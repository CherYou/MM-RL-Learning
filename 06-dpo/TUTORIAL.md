# 06｜DPO：从偏好对直接优化策略

<!-- NAV:TOP:BEGIN -->
[← 上一章：05 GSPO：序列级比率与裁剪](../05-gspo/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/01-policy-preference.md) · [下一章：07 Search-R1：学习检索与观察 mask →](../07-search-r1/TUTORIAL.md)
<!-- NAV:TOP:END -->

[学习路线](../docs/LEARNING_PATH.md) · [BCE 与偏好分差](../01-foundations/TUTORIAL.md) · [运行说明](README.md)

**本章学习任务：** 彻底理解 DPO（Direct Preference Optimization，直接偏好优化）如何用固定的成对偏好数据完成离线策略更新——先看清“分差 → 谁更好”的 logistic / BCE 目标，再推导为什么可以省去显式 Reward Model 与配分函数 $`Z(x)`$，掌握“隐式奖励、自适应梯度加权、长度偏差与概率双降”等核心现象，并打通 `trl` 与 `native` 两条真实代码通路。

**建议前置：** [损失函数详解 §4](../01-foundations/TUTORIAL.md)（二元交叉熵 / 偏好 margin）。不必先读完 PPO/GRPO；在线 RL 与离线偏好是两条数据条件不同的分支。

---

假设同一道题有两个回答，人工或规则告诉你回答 A 比回答 B 好。你手里既没有每个 Token 的精细分数，也未必想在训练循环里一边采样新答案、一边维护庞大的奖励模型和价值网络。

DPO 直接利用这种固定偏好对，用一次类似二分类交叉熵的离线更新，提高模型对 `chosen`（被偏好回答）相对 `rejected`（被拒绝回答）的相对概率，同时用冻结的 `reference` 模型作为锚点防止策略跑偏。

![固定数据中的 chosen/rejected 回答对与冻结 reference 一起决定学生偏好更新](../docs/assets/algorithms/dpo.png)

图中的数据箱是**固定的离线数据集**，不是每个更新步重新采样的在线 rollout。DPO 不需要单独拟合 Reward Model 来计算训练 Loss，来源见 [DPO 原论文](https://arxiv.org/abs/2305.18290)（Rafailov et al., 2023）。

---

## 1. 为什么需要 DPO？从“SFT 的盲区”与“RLHF 的繁重”谈起

DPO 全称 **Direct Preference Optimization（直接偏好优化）**：`Preference` 指“同一问题下更希望模型输出哪条回答”，`Direct` 指不必先单独训练一个奖励网络再用在线 RL 去优化它。

### 为什么只做 SFT 不够？
如果手上只有好回答（`chosen`），我们可以直接做 SFT（Supervised Fine-Tuning，监督微调）提高好答案的概率。但 SFT 存在明显盲区：**它没有显式利用 `rejected` 所传递的负向边界信息**——模型知道“应该像这样答”，却不知道“哪些常见错法或坏风格必须拉开差距”。

### 为什么不直接全上 PPO / RLHF？
经典 RLHF 流程需要两阶段、四模型：先用偏好对拟合一个独立的 Reward Model，再在 PPO 循环中同时维护 Actor、Critic、Reference、RM 四个模型并不断在线采样。显存开销大、超参敏感且工程链路长。DPO 证明：在固定偏好数据条件下，可以用一个简洁的闭式变换直接优化语言模型本身。

### 明确监督边界：DPO 不提供逐词定位
使用偏好对并不意味着必须惩罚 `rejected` 的每一个词。例如两份回答前半句都正确写出“3 盒，每盒 6 支”，只是 `rejected` 在最后一步把 18 算成了 9。整段偏好标签没有标出错误位置，DPO 的监督单位仍是**完整回答**，细粒度的对错定位不会自动出现在标签里。

---

## 2. 架构对比：SFT vs DPO vs PPO/GRPO

选择算法前，先看清你手上拥有的是“示范答案”、“固定偏好对”，还是“可在线交互并打分的环境/校验器”：

| 机制维度 | SFT（监督微调） | DPO（本章，标准离线） | PPO / GRPO（第 02–03 章，在线 RL） |
| :--- | :--- | :--- | :--- |
| **训练数据形态** | `(prompt, chosen)` 单条示范 | `(prompt, chosen, rejected)` 固定成对偏好 | `prompt` + 实时生成的 rollout + 奖励函数 |
| **是否需要在线生成** | 不需要（纯 teacher forcing） | **不需要**（纯 teacher forcing） | **必须**（每步由当前策略采样新轨迹） |
| **需要驻留的网络** | 1 个（可训练 Policy） | **2 个**（可训练 Policy + 冻结 Reference） | PPO：4 个；GRPO：2～3 个（无 Critic） |
| **学习信号来源** | 极大似然提高示范词概率 | 同题偏好对的相对 logprob 差 | 环境/规则奖励与组内优势（或 GAE） |
| **核心优势** | 最简单稳定 | 无需 RM、无需在线采样、显存轻量 | 能自主探索数据集中未出现的新解法 |
| **常见风险与短板** | 无负向对比，易泛化不足 | 数据覆盖受限、标注噪声、长度偏差、概率双降 | 采样成本高、退化组、Reward Hacking |

---

## 3. DPO 的完整数学推导：从 BCE 桥到隐式奖励闭式解

### 积木一：先从“分差预测谁更好”开始（BCE 桥）
在引入任何语言模型符号之前，先看最朴素的成对比较。设回答 A 与回答 B 各有一个标量打分 $`s_A, s_B`$，分差为 $`d = s_A - s_B`$。若标注告诉我们 A 更好，则二元逻辑回归（BCE）损失为：

```math
\sigma(d) = \frac{1}{1 + e^{-d}}, \qquad L = -\log\sigma(d)
```

当 $`d = 0`$（两回答打平）时，$`\sigma(0) = 0.5`$，损失 $`L = \log 2 \approx 0.6931`$，对 $`d`$ 的导数为 $`\sigma(0) - 1 = -0.5`$：梯度下降会直接**增大 A 相对 B 的分差**。

DPO 真正做的额外设计只有一件事：**不再训练独立的打分网络来产出 $`s_A, s_B`$，而是用当前策略与冻结 Reference 的对数概率差来构造这个分差。**

### 积木二：Teacher Forcing 序列 logprob 与 Reference 校正分差 $`z`$
先检查一行标准 DPO 数据的结构——`chosen` 和 `rejected` 必须对应**同一个 `prompt`**：

```json
{"prompt": "3盒，每盒6支，共多少支？", "chosen": "3×6=18，所以18支。", "rejected": "共有9支。"}
```

训练时我们并不让模型自由生成，而是把已知的 `prompt + chosen` 和 `prompt + rejected` 分别送进模型做 **Teacher Forcing**，读取每个有效回答 Token 的条件对数概率并**求和**（严格排除 Prompt 与 Padding 位置）：

```math
\ell_\theta^+ = \log \pi_\theta(y^+ \mid x) = \sum_{t=1}^{|y^+|} \log \pi_\theta(y_t^+ \mid x, y_{1:t-1}^+)
```

同理得到 $`\ell_\theta^-`$ 以及冻结参考模型的 $`\ell_{ref}^+, \ell_{ref}^-`$。用系数 $`\beta \gt 0`$ 缩放后，定义**隐式奖励（Implicit Reward）**与**偏好间隔（Margin）** $`z`$：

```math
\widehat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{ref}(y \mid x)} = \beta\left(\ell_\theta(y \mid x) - \ell_{ref}(y \mid x)\right)
```

```math
z = \widehat{r}_\theta(x, y^+) - \widehat{r}_\theta(x, y^-) = \beta\left[\left(\ell_\theta^+ - \ell_\theta^-\right) - \left(\ell_{ref}^+ - \ell_{ref}^-\right)\right]
```

```math
L_{DPO}(\theta) = -\mathbb{E}_{(x, y^+, y^-)} \left[ \log \sigma(z) \right]
```

看清括号里的两层减法：Reference 校正问的是**“相对于初始参考模型，你有没有更偏向 chosen”**，而不是机械地要求 chosen 的原始绝对概率大于 rejected。

### 积木三：为什么可以省去显式奖励模型？（三步闭式推导）
这套公式并非拍脑袋拼出来的，它来自经典的 KL 约束强化学习目标。下面三步展示假设存在的真实奖励 $`r(x, y)`$ 与难以计算的配分函数 $`Z(x)`$ 是如何被精确消去的：

1. **Bradley–Terry 成对偏好模型**：假设人类偏好服从奖励差值的 sigmoid 分布：

```math
P(y^+ \succ y^- \mid x) = \sigma\left(r(x, y^+) - r(x, y^-)\right)
```

2. **KL 约束奖励最大化的闭式最优策略**：最大化 $`\mathbb{E}[r(x,y)] - \beta D_{KL}(\pi_\theta \parallel \pi_{ref})`$ 的理想最优策略 $`\pi^*`$ 具有解析解：

```math
\pi^*(y \mid x) = \frac{\pi_{ref}(y \mid x)\exp\left(r(x, y) / \beta\right)}{Z(x)}, \qquad Z(x) = \sum_{y} \pi_{ref}(y \mid x)\exp\left(r(x, y) / \beta\right)
```

3. **反解奖励并消去配分函数 $`Z(x)`$**：两边取对数并移项，得到真实奖励关于最优策略的重参数化表达：

```math
r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{ref}(y \mid x)} + \beta \log Z(x)
```

把上式代入第一步的成对差值 $`r(x, y^+) - r(x, y^-)`$——因为 $`y^+`$ 和 $`y^-`$ 共享同一个题目 $`x`$，**极难计算的配分函数项 $`\beta \log Z(x)`$ 一加一减精确抵消！** 再用可训练策略 $`\pi_\theta`$ 替换 $`\pi^*`$，就得到了前面完整的 $`L_{DPO}`$。

> [!NOTE]
> **严谨边界：**  
> 这一等价性建立在 Bradley–Terry 假设与理想最优解之上，绝不意味着“不需要关心偏好质量”。DPO 只是把难度从“拟合稳定的奖励网络”转移到了“偏好对的覆盖面、标注一致性与长度分布控制”上。

### 积木四：DPO 梯度的精妙“自适应加权”特性
对 $`L_{DPO} = -\log\sigma(z)`$ 求导，利用恒等式 $`1 - \sigma(z) = \sigma(-z)`$：

```math
\frac{\partial L_{DPO}}{\partial z} = \sigma(z) - 1 = -\sigma(-z)
```

展开到当前策略的 `chosen` 与 `rejected` 对数概率上：

```math
\frac{\partial L_{DPO}}{\partial \ell_\theta^+} = -\beta\,\sigma(-z) \lt 0, \qquad \frac{\partial L_{DPO}}{\partial \ell_\theta^-} = +\beta\,\sigma(-z) \gt 0
```

请留意这个极其优雅的自适应权重系数 $`\sigma(-z)`$：
* **当模型把好坏搞反时（$`z \lt 0`$）**：$`\sigma(-z)`$ 趋近于 1，梯度火力全开，大力拉升 `chosen`、压低 `rejected`；
* **当模型已经明确偏爱 `chosen` 时（$`z \gg 0`$）**：$`\sigma(-z)`$ 趋近于 0，梯度自动衰减收手，防止在简单样本上过度拟合。

---

## 4. 全链路手算：三组核心数值追踪

### 场景一：初始步 vs 正常偏好 vs 搞反偏好（默认 `dpo_beta = 0.1`）
固定 $`\beta = 0.1`$，对比三种典型状态下的前向损失与反向梯度：

| 场景 | 当前 $`(\ell_\theta^+, \ell_\theta^-)`$ | 参考 $`(\ell_{ref}^+, \ell_{ref}^-)`$ | Margin $`z`$ | 偏好概率 $`\sigma(z)`$ | 损失 $`L = -\log\sigma(z)`$ | 权重 $`\sigma(-z)`$ | $`\partial L / \partial \ell_\theta^+`$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 初始步（$`\pi_\theta=\pi_{ref}`$）** | `(-3.0, -4.0)` | `(-3.0, -4.0)` | **`0.00`** | `0.5000` | **`0.6931`** ($`\log 2`$) | `0.5000` | **`-0.0500`**（非零！） |
| **2. 略偏向 chosen** | `(-2.0, -4.0)` | `(-3.0, -4.0)` | **`+0.10`** | `0.5250` | **`0.6444`** | `0.4750` | **`-0.0475`**（温和推进） |
| **3. 严重搞反偏好** | `(-22.0, -3.0)` | `(-3.0, -4.0)` | **`-2.00`** | `0.1192` | **`2.1269`** | `0.8808` | **`-0.0881`**（强力纠偏） |

验证第 2 行的算术过程：
```math
z = 0.1 \times \left[(-2 - (-4)) - (-3 - (-4))\right] = 0.1 \times (2 - 1) = 0.1, \qquad L = -\log\sigma(0.1) \approx 0.6444
```

### 场景二：互换偏好对 vs 完全相同的两条回答
1. **互换 `chosen` 与 `rejected`**：$`z`$ 精确变为 $`-z`$，梯度符号完全反转，优化方向掉头。
2. **两条回答完全相同（$`y^+ \equiv y^-`$）**：此时 $`\ell_\theta^+ \equiv \ell_\theta^-`$ 且 $`\ell_{ref}^+ \equiv \ell_{ref}^-`$，因此 $`z = 0`$、前向损失依然等于 $`\log 2 \approx 0.6931`$——**看似和初始步一模一样**！但反向传播到模型权重 $`\theta`$ 时，因为 $`\nabla_\theta \ell_\theta^+ - \nabla_\theta \ell_\theta^- \equiv 0`$，对参数的净梯度严格为 **0**，模型从这条样本中学不到任何区分信息。

### 场景三：长度陷阱（Length Bias）的直觉验算
标准 DPO 使用的是整段回答的 **logprob 求和**（而非平均）。看一组常见对比：
* **详细正确的 `chosen`**：长 20 个 Token，平均每个词对数概率 $`-0.3`$ → 总 logprob = $`20 \times (-0.3) = \mathbf{-6.0}`$；
* **简短错误的 `rejected`**：长 5 个 Token，平均每个词对数概率 $`-0.4`$ → 总 logprob = $`5 \times (-0.4) = \mathbf{-2.0}`$。

虽然 `chosen` 的平均每词置信度更高，但因为篇幅更长，它的**原始序列总 logprob 反而比短错答案低了 4.0**！这就是为什么：
* 训练时必须依赖 Reference 校正看相对变化，而不能只看原始 logprob 谁更高；
* 本仓库的 GSM8K 派生数据（`rejected` 为数值答案 +1 的合成负例）如果与 `chosen` 存在明显长度或格式差异，模型极易学到“靠长度猜偏好”的捷径。

---

## 5. 顺着真实代码读一遍

推导里的奖励函数与 $`Z(x)`$ 都消去了，落到代码里就只剩**四个张量**：当前策略的 `chosen / rejected` 序列 logprob 和，以及冻结参考模型的 `chosen / rejected` 序列 logprob 和。

| 训练后端 | 对应入口命令 | 核心实现位置 | 关键配置与实现说明 |
| :--- | :--- | :--- | :--- |
| **TRL（默认教学路径）** | `.venv/bin/arl train 06-dpo/config.yaml --smoke --backend trl` | [trl_backend.py](../src/agentic_rl/trl_backend.py) | 调用官方 `DPOTrainer`，独立 `deepcopy` 冻结 `ref_model` |
| **Native（原生 PyTorch）** | `python 06-dpo/train.py --smoke --backend native` | [trainers.py](../src/agentic_rl/trainers.py) · [losses.py](../src/agentic_rl/losses.py) | 显式拼接 `chosen + rejected` 做 teacher forcing，逐行透明 |

> [!IMPORTANT]
> **读配置必看细节：`dpo_beta` 才是真正生效的 $`\beta`$！**  
> 打开 [06-dpo/config.yaml](config.yaml) 会看到 `beta: 0.0`（这是多算法共用的外置 KL 惩罚槽位）。但翻看 [trl_backend.py](../src/agentic_rl/trl_backend.py) 与 [trainers.py](../src/agentic_rl/trainers.py) 可以发现，DPO 分支实际读取的是 **`config.get("dpo_beta", 0.1)`**！因此本章默认生效的 DPO 系数是 **`0.1`**，并非 `0.0`。

### 核心代码片段 1：Native 的 Teacher Forcing 拼接打分（[trainers.py](../src/agentic_rl/trainers.py)）
```python
chosen = [supervised_sample(policy, r, "chosen", config["max_new_tokens"]) for r in selected]
rejected = [supervised_sample(policy, r, "rejected", config["max_new_tokens"]) for r in selected]
samples = chosen + rejected

lp, mask, _ = policy.score(samples)          # 可训练策略前向，保留梯度图
with torch.no_grad():
    rp, _, _ = reference.score(samples)      # 冻结参考策略，不求导

# 仅对有效回答 Token（mask == 1）求 logprob 总和，排除 prompt 与 padding
sums = (lp * mask).sum(-1)
refs = (rp * mask).sum(-1)
n = len(chosen)
loss, margin = dpo_loss(sums[:n], sums[n:], refs[:n], refs[n:], config.get("dpo_beta", 0.1))
```

### 核心代码片段 2：两行极简 `dpo_loss`（[losses.py](../src/agentic_rl/losses.py)）
```python
def dpo_loss(chosen_logp, rejected_logp, ref_chosen, ref_rejected, beta=0.1):
    margin = beta * ((chosen_logp - rejected_logp) - (ref_chosen - ref_rejected).detach())
    return -F.logsigmoid(margin).mean(), margin.detach()
```
注意两处工程细节：
1. 只对 `(ref_chosen - ref_rejected)` 调用 `.detach()`，绝不对 `chosen_logp / rejected_logp` 截断梯度；
2. 使用 `F.logsigmoid(margin)` 而非先算 `torch.sigmoid(margin).log()`，避免当 `margin` 为较大负数时出现 `log(0) = -inf` 的数值溢出。

### 核心代码片段 3：TRL 官方 `DPOTrainer` 接入（[trl_backend.py](../src/agentic_rl/trl_backend.py)）
```python
args = DPOConfig(
    **common,
    beta=config.get("dpo_beta", 0.1),
    max_length=config.get("max_context_tokens", 4096),
    max_completion_length=config["max_new_tokens"],
)
trainer = DPOTrainer(
    model=policy.lm,
    ref_model=copy.deepcopy(policy.lm),
    processing_class=tok,
    args=args,
    train_dataset=cols(rows),
)
```

---

## 6. 如何阅读训练曲线与实战避坑

### 核心指标观察表
* **`loss/total`**：初始步应紧贴 $`\log 2 \approx 0.6931`$，随后随训练稳步下降。如果第一步就远偏离 `0.6931`，先检查 `ref_model` 是否确实是初始策略的拷贝。
* **`dpo/margin`（或 TRL 中的 `rewards/margins`）**：隐式奖励差 $`z`$ 的均值，理想情况下应从 `0` 附近稳定上升。
* **`rewards/chosen` 与 `rewards/rejected`（TRL 日志）**：分别跟踪两条回答的隐式奖励 $`\widehat{r}_\theta`$，用于排查“概率双降”。
* **`rewards/accuracies`**：批次内满足 $`z \gt 0`$ 的样本比例，但仅反映离线成对排序能力，不能直接等同于自由生成准确率。

### 实战四大陷阱
1. **陷阱一：Chosen 与 Rejected 概率双降（Likelihood Displacement）**  
   DPO 只优化两者之差 $`\ell_\theta^+ - \ell_\theta^-`$。实战中经常出现 `dpo/margin` 不断升高、但 `chosen` 的绝对概率也在悄悄下降（只是 `rejected` 掉得更快）的现象，导致模型自由生成时吐字变差甚至乱码。排查方法是同时盯紧 `rewards/chosen`，必要时减小学习率或引入少量 SFT NLL 正则项。
2. **陷阱二：把 `config.yaml` 里的 `beta: 0.0` 当成 DPO 的 $`\beta`$**  
   如第 5 节所述，实际生效的是 `dpo_beta`（默认 `0.1`）。调参做消融时务必修改 `dpo_beta`，而不是改 `beta`。
3. **陷阱三：把离线 Margin 提升误当成真实解题准确率提升**  
   本仓库的 DPO 评测包含长度敏感的 `chosen / rejected` logprob 比较，并不能直接等同于自由生成后的数学解题正确率；务必抽查长度相近的困难负例，并配合独立自由生成评测校验。
4. **陷阱四：随手把序列 logprob 求和改成长度平均仍称标准 DPO**  
   把 `(lp * mask).sum(-1)` 改成 `mean` 会彻底改变隐式奖励与 KL 约束的数学对应关系（更接近长度归一化变体如 SimPO）。若改动归约方式，必须在配置与实验记录中显式标明。

---

## 7. 动手实验与校验命令

在仓库根目录下直接运行 TRL 默认路径与 Native 逐行路径（`--smoke` 在 CPU 上即可快速验证）：

```bash
# 激活环境
source .venv/bin/activate

# 1. 默认教学入口：运行 TRL DPOTrainer（与 config.yaml 一致）
.venv/bin/arl train 06-dpo/config.yaml --smoke --backend trl

# 2. 等价薄入口
python 06-dpo/train.py --smoke

# 3. 源码对照：运行原生 PyTorch 逐行展开路径
python 06-dpo/train.py --smoke --backend native

# 4. 独立评测（把 RUN_NAME 替换为终端输出的实际目录名）
RUN_DIR="runs/RUN_NAME"
python 06-dpo/eval.py --checkpoint "$RUN_DIR/checkpoint-final" --limit 32
```

**运行前先做两项可预测验证**（可对照 [机制测试](../tests/test_mechanisms.py)）：
1. 初始步 `policy == reference` 时，验证 `loss/total` 精确接近 `0.6931`，且一步反传后 `chosen` 相对 `rejected` 的 margin 严格增大；
2. 构造 `chosen == rejected` 的退化样本对，验证前向 loss 仍约为 `0.6931`，但模型参数梯度严格为 0。

---

## 8. 复习精要速查卡（Cheat Sheet）

| 核心术语 / 符号 | 数学定义 / 默认配置 | 核心算法意义 | 代码 / 配置位置 |
| :--- | :--- | :--- | :--- |
| **隐式奖励 $`\widehat{r}_\theta`$** | $`\beta(\ell_\theta(y\mid x) - \ell_{ref}(y\mid x))`$ | 用策略相对参考模型的对数概率比替代显式 RM | `losses.py -> dpo_loss` |
| **偏好间隔 Margin $`z`$** | $`\widehat{r}_\theta(x, y^+) - \widehat{r}_\theta(x, y^-)`$ | 经 Reference 校正后的偏好分差，衡量相对偏向程度 | `metrics["dpo/margin"]` |
| **DPO 目标 $`L_{DPO}`$** | $`-\mathbb{E}[\log\sigma(z)]`$ | 成对偏好上的二元逻辑损失，配分函数 $`Z(x)`$ 已消去 | `-F.logsigmoid(margin).mean()` |
| **自适应梯度权重** | $`\sigma(-z) = 1 - \sigma(z)`$ | 搞反偏好时重锤纠偏，已大幅领先时自动收手 | `dL/dz = sigmoid(z) - 1` |
| **DPO 温度系数** | `dpo_beta = 0.1`（非 `beta: 0.0`） | 缩放 margin 并对应原目标中的 KL 偏离惩罚强度 | `config.get("dpo_beta", 0.1)` |
| **序列对数概率** | $`\sum_{t} m_t \log\pi(y_t\mid x, y_{\lt t})`$ | 仅对有效回答 Token **求和**，排除 Prompt 与 Padding | `(lp * mask).sum(-1)` |

---

## 9. 新手自测：你能讲清楚这些原理吗？

在进入下一章（多轮工具与 Agentic RL 篇）之前，先不看解析检验以下四个问题：

1. **为什么 DPO 中的 `reference` 模型必须冻结、不能和学生策略一起更新？**  
   *解析*：`reference` 充当固定的行为锚点与比较标尺。如果让它跟着学生策略一起移动，$`\ell_\theta - \ell_{ref}`$ 会始终贴近 0，KL 锚定保护就会彻底失效。
2. **推导中极难计算的配分函数 $`Z(x)`$ 是怎么消失的？如果把两道不同题目的回答强行拼成一对，还能抵消吗？**  
   *解析*：在 Bradley–Terry 模型里，我们对同一道题 $`x`$ 的两个回答作差 $`r(x, y^+) - r(x, y^-)`$，两项都包含相同的 $`\beta\log Z(x)`$，因此精确抵消。如果 `chosen` 和 `rejected` 来自不同题目 $`x_1 \neq x_2`$，$`Z(x_1) \neq Z(x_2)`$，推导前提直接崩塌。
3. **“DPO 不需要单独训练奖励模型”是否等于“DPO 对偏好数据质量要求更低”？**  
   *解析*：恰恰相反。DPO 没有在线探索与环境校验器兜底，策略完全依赖离线偏好对的覆盖面、标注准确度和长度平衡；一旦偏好对存在系统性偏差（如短错例），模型就会直接把偏差学进策略。
4. **为什么初始步 `policy == reference` 时 `loss = log(2)` 有梯度，而 `chosen == rejected` 时 `loss` 同样等于 `log(2)` 却没有参数梯度？**  
   *解析*：两者虽然前向标量 $`z = 0`$ 相同，但计算图不同。前者 $`\nabla_\theta \ell_\theta^+ \neq \nabla_\theta \ell_\theta^-`$，差值梯度非零；后者两条回答完全一致，$`\nabla_\theta \ell_\theta^+ - \nabla_\theta \ell_\theta^- \equiv 0`$，对网络权重净梯度严格为零。

---

<!-- NAV:BOTTOM:BEGIN -->
[← 上一章：05 GSPO：序列级比率与裁剪](../05-gspo/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/01-policy-preference.md) · [下一章：07 Search-R1：学习检索与观察 mask →](../07-search-r1/TUTORIAL.md)
<!-- NAV:BOTTOM:END -->
