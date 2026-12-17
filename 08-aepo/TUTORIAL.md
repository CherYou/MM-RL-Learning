# 08｜AEPO：熵平衡的智能体策略优化

<!-- NAV:TOP:BEGIN -->
[← 上一章：07 ARPO：工具后的高熵分支采样与步级信用](../07-arpo/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/02-tools-multimodal.md) · [下一章：09 Search-R1：学习检索与观察 mask →](../09-search-r1/TUTORIAL.md)
<!-- NAV:TOP:END -->

[学习路线](../docs/LEARNING_PATH.md) · [ARPO 硬前置](../07-arpo/TUTORIAL.md) · [ReTool 观察掩码](../10-retool/TUTORIAL.md) · [运行说明](README.md)

**本章默认教学后端：verl（`verl.yaml`）。** 硬前置：[ARPO](../07-arpo/TUTORIAL.md)（熵分支与步级信用）；工具轨迹约定见 [ReTool](../10-retool/TUTORIAL.md)。

**本章学习任务：** 彻底理解为什么「只靠高熵无脑分支」会在多轮工具训练中翻车，掌握 AEPO（Agentic Entropy-Balanced Policy Optimization，[arXiv:2510.14545](https://arxiv.org/abs/2510.14545) · [作者实现](https://github.com/RUC-NLPIR/ARPO/tree/main/AEPO)）在 **Rollout 采样侧** 与 **策略更新侧** 同时维持熵平衡的三项核心设计——动态熵预算与连续分支惩罚、高熵 Token 的 stop-grad 裁剪权重、熵感知优势缩放，并能逐位复算本地教学模块 [aepo.py](../src/agentic_rl/aepo.py) 的数值输出。

---

上一章的 ARPO 提出了一个非常优雅的直觉：工具返回后模型最犹豫的地方（高熵步），就是最值得投入额外分支探索的地方。

但在真实的多轮工具强化学习训练中，如果把“熵高就多采、更新照搬标准 PPO 裁剪”一跑到底，很快就会发现**熵是极佳的探索信号，却是个糟糕的绝对老板**。AEPO 正是在 ARPO 的基础上，把熵信号同时引入**采样预算控制**与**梯度整形**两端，用三把精准的平衡尺稳住长程工具训练。

---

## 1. ARPO 的隐患：为什么“只靠熵做分支”会翻车？

当任务进入连续多轮工具交互时，单纯按高熵触发分支会暴露出三个典型隐患：

1. **预算被少数连环高熵轨迹烧光（Over-Branching）**  
   如果模型在一道难题上连续三四轮工具返回后都处于高熵状态，说明它正在同一个不确定问题上原地打转。此时继续按“熵越高分得越多”加倍开叉，不仅会迅速耗尽采样预算，还会产生大量高度相关、信息重复的同源轨迹。
2. **高熵探索梯度被 PPO 平台裁剪直接剪没**  
   在标准 PPO/GRPO 裁剪中，一旦正优势 Token 的概率比率 $`\rho \gt 1 + \epsilon_h`$，梯度就会在裁剪平台区骤降为 0。对于原本就稀缺的高熵工具决策 Token，这恰恰在模型刚摸到新解法时切断了继续强化的梯度，容易引发策略熵塌缩或剧烈抖动。
3. **高低熵位置混用同一尺度优势**  
   即便是同一条轨迹内，常规模板词（低熵）与关键工具分叉词（高熵）的探索价值并不相同；缺乏温和的熵感知调节时，大量低熵填充词会稀释关键高熵决策位的学习权重。

---

## 2. 架构对比：GRPO vs ARPO vs AEPO

从 03 章到 08 章，策略优化在多轮智能体上的演进脉络非常清晰：

| 机制维度 | GRPO（第 03 章） | ARPO（第 07 章） | AEPO（本章） |
| :--- | :--- | :--- | :--- |
| **Rollout 预算分配** | 每题固定 $`G`$ 条独立轨迹 | 工具后高熵步按超阈值熵比例分支 | **熵预监测 + 连续高熵分支惩罚**，防止连环开叉 |
| **策略裁剪（Clipping）** | 所有 Token 统一 PPO 裁剪 | 所有 Token 统一 PPO 裁剪 | **低熵照常 PPO 裁剪；高熵采用 stop-grad 裁剪权重保留 $`\log\pi`$ 梯度** |
| **优势塑造** | 终局组内相对优势整轨广播 | 步级优势归因（步信号 + 归一化熵） | **熵感知优势缩放** $`A_t(1 + w\tanh(H_t - \bar H))`$（可叠加在步级归因之上） |
| **核心工程目标** | 省去 Critic 价值网络 | 在工具后高不确定步加强探索 | **探索与稳定的双向熵平衡**，抑制过分支与训练崩溃 |

---

## 3. AEPO 的三大核心积木

### 积木一：动态熵平衡 Rollout + 连续高熵分支惩罚
对轨迹上各工具步预估熵 $`H_t`$，先标记高于阈值 $`\tau_H`$（默认 `entropy_high = 1.0`）的步骤作为初始额外分支候选：

```math
\mathrm{extra}_t^{(0)} = \mathbf{1}[H_t \gt \tau_H]
```

如果第 $`t-1`$ 步和第 $`t`$ 步**连续高熵**，则对第 $`t`$ 步施加随步号递增的分支惩罚 $`\lambda_{pen}`$（默认 `branch_penalty = 0.1`）：

```math
\mathrm{extra}_t \leftarrow \max\bigl(0,\; \mathrm{extra}_t^{(0)} - \lambda_{pen}\cdot t\bigr) \quad (\text{若 } H_t \gt \tau_H \text{ 且 } H_{t-1} \gt \tau_H)
```

随后把惩罚后的权重归一化，将剩余预算 $`B - T`$ 按比例分配并四舍五入，最后用 `max_branch` 封顶：

```math
\tilde e_t = \frac{\mathrm{extra}_t}{\max\bigl(1,\; \sum_j \mathrm{extra}_j\bigr)}, \qquad
n_t = \min\Bigl(\mathrm{max\_branch},\; 1 + \mathrm{round}\bigl((B - T)\,\tilde e_t\bigr)\Bigr)
```

直觉非常清楚：**单次工具返回后的高熵是宝贵的分叉口，值得加预算；但连续多步高熵往往意味着模型在原地打转，必须逐轮收紧分支权重，而不是越迷茫越加倍分叉。**

### 积木二：熵平衡裁剪（Entropy-Balanced Clipping）
令单个 Token 位置的熵为 $`H`$、重要性比率为 $`\rho = \exp(\ell - \ell^{old})`$、优势为 $`A`$、当前对数概率为 $`\ell = \log\pi_\theta`$。AEPO 对低熵与高熵 Token 采取分轨处理：

1. **低熵 Token（$`H \le \tau_H`$）**：维持标准 PPO 裁剪损失：

```math
L_{low} = -\min\bigl(\rho A,\; \mathrm{clip}(\rho, 1-\epsilon_l, 1+\epsilon_h)\,A\bigr)
```

2. **高熵 Token（$`H \gt \tau_H`$）**：将裁剪后的比率做 **stop-gradient（$`\mathrm{sg}`$）** 当作固定标量权重，显式保留对 $`\ell`$ 的梯度通路（这一设计与第 01 章/源码中 CISPO 的截断权重思想完全同构，只是 AEPO 仅对高熵探索位精准启用）：

```math
L_{high} = -\underbrace{\mathrm{sg}\bigl(\mathrm{clip}(\rho, 1-\epsilon_l, 1+\epsilon_h)\bigr)}_{\text{固定标量权重，不截断 }\ell\text{ 梯度}} \cdot A \cdot \ell
```

两者在平台区的梯度差异一目了然：

| 对比维度 | 低熵 Token（$`H \le \tau_H`$） | 高熵 Token（$`H \gt \tau_H`$） |
| :--- | :--- | :--- |
| **比率进入裁剪平台区时** | 梯度被彻底置为 **`0`** | **仍保留受控梯度** $`\frac{\partial L_{high}}{\partial \ell} = -\mathrm{sg}(\mathrm{clip}(\rho))\,A`$ |
| **步长安全边界** | 靠 `min` 截断超界部分 | 标量权重依然被夹在 $`[1-\epsilon_l, 1+\epsilon_h]`$ 内，既不丢梯度也防爆炸 |

### 积木三：熵感知优势缩放（Entropy-Aware Advantage）
在已有优势 $`A_t`$（可以是 GRPO 组优势，也可以叠加在 ARPO 步级归因之上）的基础上，按该位置相对行内平均熵 $`\bar H`$ 的偏离程度做平滑缩放：

```math
\widetilde A_t = A_t \cdot \Bigl(1 + w \tanh\bigl(H_t - \bar H\bigr)\Bigr)
```

其中默认 $`w = 0.2`$（`entropy_adv_weight`）：
* 当 $`H_t \gt \bar H`$（高于平均熵）：$`\tanh(H_t - \bar H) \gt 0`$，优势温和放大（最高不超过 $`1 + w`$ 倍）；
* 当 $`H_t \lt \bar H`$（低于平均熵）：$`\tanh(H_t - \bar H) \lt 0`$，优势温和缩小（最低不低于 $`1 - w`$ 倍）；
* **有界且保号**：因为 $`\tanh(\cdot) \in (-1, 1)`$，只要 $`0 \le w \lt 1`$，缩放系数 $`1 + w\tanh(\cdot)`$ 就**严格大于 0**——它既能防止极端高熵单点主导整个 batch，又绝不会翻转原有优势的正负号！

---

## 4. 全链路手算：三组数值追踪（与本地 Demo 逐位对齐）

下面三组手算与 `python -m agentic_rl.aepo` 的默认参数完全一致，可以直接运行脚本逐位核对。

### 场景一：四步连续高熵轨迹的动态预算分配
配置 `tau_H = 1.0`、`base_budget = 10`、`T = 4`（剩余预算 $`B - T = 6`$）、`max_branch = 4`、`lambda_pen = 0.1`，四步熵为 $`H = [0.3,\, 1.4,\, 2.1,\, 2.3]`$：

| 步号 $`t`$ | 熵 $`H_t`$ | 高熵？ | 连续高熵惩罚后 $`\mathrm{extra}_t`$ | 归一化权重 $`\tilde e_t`$ | 分配增量 $`6\tilde e_t`$ | 四舍五入 + 保底 1 → 最终预算 $`n_t`$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `0.3` | 否 | `0.0` | `0.00` | `0.00` | **`1`** |
| `1` | `1.4` | 是（首次） | `1.0` | `1.0 / 2.5 = 0.40` | `2.40` | $`1 + 2 = \mathbf{3}`$ |
| `2` | `2.1` | 是（连续） | $`1.0 - 0.1\times 2 = \mathbf{0.8}`$ | `0.8 / 2.5 = 0.32` | `1.92` | $`1 + 2 = \mathbf{3}`$ |
| `3` | `2.3` | 是（连续） | $`1.0 - 0.1\times 3 = \mathbf{0.7}`$ | `0.7 / 2.5 = 0.28` | `1.68` | $`1 + 2 = \mathbf{3}`$ |

最终得到 **`[1, 3, 3, 3]`**（总和恰好为 10）。对比 ARPO「熵越高分得越多」的规则，虽然第 2、3 步的熵更高（`2.1, 2.3 > 1.4`），但因为处于连续高熵区间，AEPO 通过分支惩罚把它们的额外权重压回了 `0.8` 和 `0.7`，有效刹住了后半程的无限膨胀。

### 场景二：高熵 vs 低熵 Token 的裁剪与梯度手算
取 `demo()` 中的两个 Token（裁剪区间 `[0.8, 1.2]`）：
* **Token 0（高熵探索位）**：$`\rho = 1.5,\; A = +1.0,\; \ell = -1.0,\; H = 2.0 \gt 1.0`$
  * **标准 PPO 裁剪**：$`\min(1.5, 1.2) = 1.2`$，落入上界平台区，对 $`\ell`$ 的梯度为 **`0`**（探索中断）；
  * **AEPO 熵平衡裁剪**：权重 $`\mathrm{sg}(\mathrm{clip}(1.5, 0.8, 1.2)) = 1.2`$，损失 $`L_0 = -1.2 \times 1.0 \times (-1.0) = \mathbf{+1.2}`$，对 $`\ell`$ 的偏导 $`\frac{\partial L_0}{\partial \ell} = \mathbf{-1.2}`$，继续以受控步长推高该高熵探索词的概率！
* **Token 1（低熵常规位）**：$`\rho = 1.5,\; A = -1.0,\; \ell = -1.2,\; H = 0.2 \le 1.0`$
  * 走标准 PPO 分支：$`\min(1.5\times(-1.0),\; 1.2\times(-1.0)) = \min(-1.5, -1.2) = -1.5`$（坏词概率反而涨了，选中未裁剪项强力纠偏），损失 $`L_1 = -(-1.5) = \mathbf{+1.5}`$，对 $`\ell`$ 的偏导为 **`+1.5`**。

### 场景三：熵感知优势缩放的精确验算
设 $`A = [1.0,\, -1.0]`$，对应熵 $`H = [2.0,\, 0.1]`$，默认 $`w = 0.2`$：
1. 行内平均熵：$`\bar H = (2.0 + 0.1) / 2 = 1.05`$；
2. 相对偏差：$`H - \bar H = [+0.95,\, -0.95]`$；
3. 双曲正切压缩：$`\tanh(+0.95) \approx +0.7398`$，$`\tanh(-0.95) \approx -0.7398`$；
4. 缩放因子：$`1 + 0.2 \times (+0.7398) = \mathbf{1.1480}`$，$`1 + 0.2 \times (-0.7398) = \mathbf{0.8520}`$；
5. 最终熵感知优势：$`\widetilde A = [\mathbf{+1.1480},\; \mathbf{-0.8520}]`$。

注意观察第二个位置：低熵负优势从 `-1.0` 温和收窄到了 `-0.852`——**不是翻正**，而是减轻了对低熵常规词的过度惩罚，让更新火力更聚焦在高熵决策点上。

---

## 5. 顺着真实代码读一遍（三大消融开关与源码对照）

AEPO 的三项机制由三个完全独立的布尔开关控制，与官方脚本中的大写环境变量一一对应，非常适合做逐项消融实验：

| 本仓库 `AepoConfig` 开关 | 官方脚本对应环境变量 | 开启时的作用 | 关闭后的退化行为 |
| :--- | :--- | :--- | :--- |
| `enable_dynamic_rollouts` | `ENABLE_DYNAMIC_ROLLOUTS` | 熵预监测预算 + 连续高熵分支惩罚 | 近似均匀分配预算 |
| `enable_entropy_balanced_clipping` | `ENABLE_ENTROPY_BALANCED_CLIPPING` | 高熵 Token 使用 stop-grad 裁剪权重保留 $`\ell`$ 梯度 | 所有 Token 退回标准 PPO 裁剪 |
| `enable_entropy_balanced_advantage` | `ENABLE_ENTROPY_BALANCED_ADVANTAGE` | 按 $`1 + w\tanh(H - \bar H)`$ 做熵感知优势缩放 | 保持原始优势不变 |

阅读代码时的文件分工：
* **核心机制精读**：[src/agentic_rl/aepo.py](../src/agentic_rl/aepo.py)（包含以下三段完整实现与 `demo()`）；
* **共用 verl 训练管线**：[08-aepo/verl.yaml](verl.yaml)（演示多轮工具采样与组内更新流程）；
* **上游完整工程**：[官方 AEPO 仓库](https://github.com/RUC-NLPIR/ARPO/tree/main/AEPO)（完整分布式 verl 分支、工具缓存与多卡脚本）。

### 核心代码片段 1：连续高熵分支惩罚（[aepo.py](../src/agentic_rl/aepo.py)）
```python
high = entropies > cfg.entropy_high
extra = torch.zeros(t)
extra[high] = 1.0
# 连续高熵工具步 => 逐轮施加分支惩罚
for i in range(1, t):
    if bool(high[i]) and bool(high[i - 1]):
        extra[i] = max(0.0, float(extra[i]) - cfg.branch_penalty * i)
extra = extra / extra.sum().clamp_min(1.0)
alloc = (extra * (base_budget - t)).clamp_min(0)
budget = (budget + alloc.round().long()).clamp_max(max_branch)
```

### 核心代码片段 2：高熵 stop-grad 裁剪权重（[aepo.py](../src/agentic_rl/aepo.py)）
```python
unclipped = ratio * advantage
clipped = ratio.clamp(1 - eps_l, 1 + eps_h) * advantage
chosen = torch.minimum(unclipped, clipped)
if cfg.enable_entropy_balanced_clipping:
    high = entropy > cfg.entropy_high
    # 高熵位置：裁剪后的比率 detach 当标量权重，显式保留 logp 梯度通路
    weight = torch.where(high, ratio.clamp(1 - eps_l, 1 + eps_h).detach(), torch.ones_like(ratio))
    chosen = torch.where(high, weight * advantage * logp, chosen)
return -chosen
```

### 核心代码片段 3：熵感知优势缩放（[aepo.py](../src/agentic_rl/aepo.py)）
```python
def entropy_aware_advantage(advantage, entropy, *, cfg):
    if not cfg.enable_entropy_balanced_advantage:
        return advantage
    e = entropy - entropy.mean(dim=-1, keepdim=True)
    scale = 1.0 + cfg.entropy_adv_weight * torch.tanh(e)
    return advantage * scale
```

---

## 6. 常见误读与实战避坑

1. **陷阱一：误以为高熵 stop-grad 裁剪等于“彻底取消裁剪保护”**  
   并非如此！高熵分支的标量权重依然经过了 `.clamp(1 - eps_l, 1 + eps_h)` 截断，只是不再把梯度直接置零。它解决的是“探索关键步梯度归零”的问题，同时仍把单步梯度幅度稳稳锁在安全区间内。
2. **陷阱二：把熵感知优势当成可以独立制造监督的奖励源**  
   看公式 $`\widetilde A_t = A_t (1 + w\tanh(H_t - \bar H))`$：如果遇到全对或全错的退化组（$`A_t = 0`$），无论熵有多高，乘出来依然严格等于 **0**。熵只负责调节已有优势的相对分配，绝不能替代真实任务奖励。
3. **陷阱三：把 `entropy_adv_weight` 设得过大（例如 $`w \ge 1.0`$）**  
   一旦 $`w \ge 1.0`$，在极低熵位置（$`\tanh(H_t - \bar H) \to -1`$）可能出现 $`1 + w\tanh(\cdot) \lt 0`$，导致正优势被意外翻成负优势！实践中 $`w`$ 通常保持在 `0.1 ~ 0.3` 的温和区间。
4. **陷阱四：把“策略熵保持健康”误当成“准确率一定更高”**  
   熵只是探索多样性的指示器，而不是解题正确率本身。做三大开关消融时，务必在**相同总生成 Token 预算**下用独立评测集检验真实准确率。

---

## 7. 动手实验与消融命令

在仓库根目录下，先运行 CPU 数值 Demo 核对第 4 节的三组手算结果，再运行 verl smoke 体验完整管线：

```bash
# 1. 独立 CPU 数值 demo（直接打印 dynamic_budget、高低熵 token loss 与缩放后优势）
python examples/math/agentic_rl_demo.py --algorithm aepo

# 2. 直接运行教学模块（激活环境后）
source .venv/bin/activate
python -m agentic_rl.aepo

# 3. 仓库 verl smoke（tiny 模型 + 工具样例，2 个 CPU worker）
.venv/bin/arl train 08-aepo/verl.yaml --smoke --verl-workers 2

# 4. 等价薄入口
python 08-aepo/train.py --smoke
```

---

## 8. 复习精要速查卡（Cheat Sheet）

| 核心术语 / 机制 | 数学定义 / 默认配置 | 核心算法意义 | 代码位置 |
| :--- | :--- | :--- | :--- |
| **连续高熵分支惩罚** | $`\max(0, \mathrm{extra}_t - \lambda_{pen}\cdot t)`$，`branch_penalty=0.1` | 抑制连环高熵步无限分叉，防止预算被原地打转耗尽 | `aepo.py -> dynamic_entropy_budget` |
| **高熵 stop-grad 裁剪** | $`-\mathrm{sg}(\mathrm{clip}(\rho)) \cdot A \cdot \ell`$（$`H \gt \tau_H`$） | 避免 PPO 平台把高熵探索位梯度清零，同时锁住权重幅度 | `aepo.py -> entropy_balanced_clip` |
| **熵感知优势缩放** | $`A_t(1 + w\tanh(H_t - \bar H))`$，`w=0.2` | 温和聚焦高不确定决策位，有界平滑且绝不翻转符号 | `aepo.py -> entropy_aware_advantage` |
| **三大消融开关** | `enable_dynamic_rollouts` / `..._clipping` / `..._advantage` | 与官方脚本环境变量一一对应，支持逐项独立消融 | `aepo.py -> AepoConfig` |

---

## 9. 新手自测：你能讲清楚这些原理吗？

在进入下一章（Search-R1 真实检索环境）之前，先不看解析回答以下四个问题：

1. **关闭 `enable_entropy_balanced_clipping` 开关后，$`\rho = 1.5, A = +1.0`$ 的高熵 Token 梯度会变成多少？这对应第 01 章四象限中的哪一格？**  
   *解析*：关闭开关后退回标准 PPO 裁剪，因为 $`A \gt 0`$ 且 $`\rho = 1.5 \gt 1 + 0.2`$，落入「正优势 + 比率超上界」的裁剪平台区，对 $`\ell`$ 的梯度直接变为 **`0`**。
2. **为什么连续高熵步要施加惩罚，而不是像普通树搜索那样每步 $`\times 2`$ 扩张 beam？请从预算守恒角度解释。**  
   *解析*：总 rollout 预算 $`B`$ 是有限且守恒的。如果连续 $`k`$ 步每步都 $`\times 2`$，分支数会按 $`2^k`$ 指数爆炸，单条卡壳的难题轨迹就会瞬间吃光整个 batch 的算力，挤占其它题目的正常探索预算，并引入大量高度相关的重复样本。
3. **熵感知优势能否单独制造监督信号？当某一组全对或全错导致 $`A = 0`$ 时，$`\widetilde A`$ 是多少？**  
   *解析*：不能。因为 $`\widetilde A_t = A_t(1 + w\tanh(H_t - \bar H))`$ 是乘法缩放，当 $`A_t = 0`$ 时，无论熵有多高，$`\widetilde A_t`$ 依然严格等于 **`0`**。
4. **ARPO 的步级归因与 AEPO 的熵感知优势缩放是互相替换，还是可以前后叠加？请写出一次 batch 的串联顺序。**  
   *解析*：两者是**前后叠加**的。ARPO 先把终局组优势 $`A_i`$ 按步信号与熵分配到各工具步（保持总量守恒），AEPO 再在 Token/步级对这些优势做相对平均熵的平滑缩放，最后送入熵平衡裁剪损失：
   ```python
   # 1) ARPO 步级归因：终局优势 -> 各工具步优势
   step_adv = attribute_step_advantages(traj_rewards, step_rewards, entropy=step_ent)
   # 2) AEPO 熵感知缩放：按相对平均熵温和调节幅度
   scaled_adv = entropy_aware_advantage(step_adv, step_ent, cfg=aepo_cfg)
   # 3) AEPO 熵平衡裁剪：高熵保留 stop-grad 权重梯度，低熵走标准 PPO 裁剪
   loss = (entropy_balanced_clip(ratio, scaled_adv, logp, tok_ent, cfg=aepo_cfg) * mask).sum() / mask.sum()
   ```

---

## 边界与下一步

- 想直观比较动态预算、高低熵裁剪与优势缩放，运行 `python -m agentic_rl.aepo`；章节 `train.py` 演示 verl 共用的工具采样与组内更新路径。作者公开发布的模型与数据见 [AEPO Collection](https://huggingface.co/collections/dongguanting/aepo-68ef6832c99697ee03d5e1c7)。
- 熵是**探索指示**而非正确率，任何熵平衡策略都必须以独立评测集表现为准。
- **下一章（真实工具环境）：** [09 Search-R1：学习检索与观察 mask](../09-search-r1/TUTORIAL.md) 或 [11 ALFWorld](../11-alfworld/TUTORIAL.md)；蒸馏分支见 [13 General OPD](../13-general-opd/TUTORIAL.md)。

<!-- NAV:BOTTOM:BEGIN -->
[← 上一章：07 ARPO：工具后的高熵分支采样与步级信用](../07-arpo/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/02-tools-multimodal.md) · [下一章：09 Search-R1：学习检索与观察 mask →](../09-search-r1/TUTORIAL.md)
<!-- NAV:BOTTOM:END -->
