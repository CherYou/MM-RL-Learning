# 07｜ARPO：工具后的高熵分支采样与步级信用

<!-- NAV:TOP:BEGIN -->
[← 上一章：06 DPO：从偏好对直接优化策略](../06-dpo/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/02-tools-multimodal.md) · [下一章：08 AEPO：熵平衡的智能体策略优化 →](../08-aepo/TUTORIAL.md)
<!-- NAV:TOP:END -->

[学习路线](../docs/LEARNING_PATH.md) · [GRPO 前置知识](../03-grpo/TUTORIAL.md) · [ReTool 观察掩码](../10-retool/TUTORIAL.md) · [运行说明](README.md)

**本章默认教学后端：verl（`verl.yaml`）。** 建议先掌握 [GRPO](../03-grpo/TUTORIAL.md) 的组内优势，以及 [ReTool](../10-retool/TUTORIAL.md) 中「工具观察 `mask = 0`」的约定。

**本章学习任务：** 彻底理解多轮工具智能体在“工具返回之后”为何会出现显著的熵跃升，掌握 ARPO（Agentic Reinforced Policy Optimization，[arXiv:2507.19849](https://arxiv.org/abs/2507.19849) · [官方仓库](https://github.com/RUC-NLPIR/ARPO)）相对「普通多轮工具 + GRPO」新增的两大机制——（1）在**工具反馈后的高不确定步**自适应分配分支采样预算；（2）把终局组优势**按工具步归因**再接入 Token 级裁剪损失，并能逐位复算本地教学模块 [arpo.py](../src/agentic_rl/arpo.py) 的输出。

---

在前几章中，模型面对一道数学题一口气生成完整回答，只在结尾拿到一个对错分数。但进入**多轮工具智能体（Tool-Use Agent）**后，推理过程变成了“思考 → 调工具 → 读外部反馈 → 再思考 → 再调工具”的交织循环。

如果你直接把普通 GRPO 套到多轮工具任务上，很快会撞上两个结构性短板：
1. **探索预算分配盲目**：整条轨迹只从根节点独立采样 $`G`$ 条，在模型本来很笃定的步骤浪费算力，而在真正决定成败的“工具返回后第一步”却探索不足；
2. **信用归因过于粗放**：一段 5 轮工具调用的轨迹，最终只靠一个标量组优势 $`A_i`$ 均摊广播给全部生成 Token，很难凸显出关键的高不确定工具决策步。

ARPO 给出的破局思路非常直观：**哪里更不确定，就在哪里多采几个分支；把终局优势按步级信号与熵权重精准归因到关键工具步。**

---

## 1. 核心现象：工具返回之后，模型为什么突然“犹豫”了？

用温度为 1 的分类分布模拟语言模型在某一时刻的“下一决策分布”。假设智能体正在查证一道多跳问答：“《红楼梦》的作者出生在哪里？”

**第一轮：工具尚未返回时**，问题目标单一，分布较集中（熵较低）：

| 候选查询 | 概率 $`p`$ | $`-p\log p`$（nat） |
| :--- | :---: | :---: |
| `search 谁写了红楼梦` | `0.70` | `0.2497` |
| `search 红楼梦 作者` | `0.20` | `0.3219` |
| `search 曹雪芹 生卒` | `0.10` | `0.2303` |

香农熵 $`H = -\sum p\log p \approx \mathbf{0.80}`$ nat（较低，模型很清楚第一步该搜什么）。

**第二轮：工具返回「作者：曹雪芹」之后**，外部信息带来了新的分支可能（搜中文出生地、搜籍贯、搜英文维基、或者先核对版本），分布立刻变散（熵显著升高）：

| 候选查询 | 概率 $`p`$ | $`-p\log p`$（nat） |
| :--- | :---: | :---: |
| `search 曹雪芹 出生地` | `0.35` | `0.3674` |
| `search 曹雪芹 出生于` | `0.25` | `0.3466` |
| `search Cao Xueqin birthplace` | `0.25` | `0.3466` |
| 其它候选 | `0.15` | `0.2846` |

香农熵跃升至 $`H \approx \mathbf{1.35}`$ nat！

ARPO 原论文的一项关键实证观察正是：**每轮工具反馈（Tool Feedback）之后生成的首批 Token，其预测熵往往会出现尖峰（Post-Tool Entropy Spike）**。外部结果把推理推到了新的决策分叉口，如果此时不加探索，模型很容易草率选定一条次优查询并把后面几轮全带偏。

---

## 2. 架构对比：普通多轮工具 GRPO vs ARPO

先通过一张对照表，看清 ARPO 相对“多轮工具 + GRPO”改了什么、保留了什么：

| 机制维度 | 普通多轮工具 GRPO | ARPO（本章） | 设计动机 |
| :--- | :--- | :--- | :--- |
| **Rollout 采样方式** | 每题从头独立采样 $`G`$ 条完整轨迹 | 全局采样 + **工具后高熵步自适应分支**（Entropy Pre-Monitor） | 把额外探索预算精准投向高不确定决策分叉口 |
| **预算控制机制** | 固定轨迹条数 $`G`$ | 阈值 $`\tau`$ + 分支概率 $`p_{branch}`$ + 每步上限 `beam_size * max_branches` | 防止把预算浪费在低熵常规步 |
| **优势归因粒度** | 终局组优势 $`A_i`$ 原样广播给整条轨迹 | **步级优势归因** $`\widetilde A_{i,t} = A_i \alpha_{i,t}`$（融合步信号与熵权重） | 让关键工具步获得更集中的学习信号 |
| **工具观察 Token** | `mask = 0`（仅作上下文条件） | **仍是 `mask = 0`** | 外部工具返回文本不是模型动作，绝不参与策略梯度 |
| **主要工程风险** | 工具后关键决策点探索不足 | 连续高熵步可能过度分支（下一章 AEPO 重点解决）；归因不等价于因果真值 | 需配合分支上限与熵平衡机制 |

---

## 3. ARPO 的数学机制与三大积木

### 积木一：熵预监测与自适应分支采样（Entropy-Based Adaptive Rollout）
在工具返回观察结果后，计算模型下一步预测分布的香农熵：

```math
H_t = -\sum_{v \in \mathcal{V}} p_t(v) \log p_t(v)
```

1. **单步是否触发分支**：设熵阈值为 $`\tau`$（默认 `entropy_threshold = 1.0`），分支触发概率为 $`p_{branch}`$（默认 `branch_probability = 0.5`），且单轮已分支次数不超过 `max_branches_per_turn`：

```math
\mathrm{branch}(H) = 0 \quad (\text{若 } H \lt \tau), \qquad
\mathrm{branch}(H) \sim \mathrm{Bernoulli}(p_{branch}) \quad (\text{若 } H \ge \tau)
```

2. **多步之间的预算分配**：设总 rollout 预算为 $`B`$、工具步数为 $`T`$（每步先保底分配 1 条）。根据各步超出阈值的熵余量构造权重 $`w_i`$，把剩余预算 $`B - T`$ 按比例分配并向下取整，同时受 `cap = beam_size * max_branches_per_turn` 封顶：

```math
w_i = \max(0,\, H_i - \tau) + \varepsilon, \qquad
n_i = 1 + \min\left(\mathrm{cap},\; \left\lfloor (B - T)\frac{w_i}{\sum_{j=1}^T w_j} \right\rfloor\right)
```

> [!TIP]
> **为什么必须加封顶 `cap`？**  
> 如果模型在连续多轮工具返回后都处于高熵状态，不加限制的树状分叉会让轨迹数呈指数级膨胀。即便有了硬上限，连续高熵下的过度探索仍会拖慢训练——这正是下一章 [08 AEPO](../08-aepo/TUTORIAL.md) 提出熵平衡 rollout 与裁剪的直接动机。

### 积木二：步级优势归因（Step-Level Advantage Attribution）
设第 $`i`$ 条轨迹的终局奖励为 $`R_i`$，同组均值为 $`b = \frac{1}{G}\sum_j R_j`$，终局组优势为 $`A_i = R_i - b`$。若我们拥有每一步的稀疏反馈信号 $`s_{i,t}`$（例如工具调用成功指示、子目标匹配）以及该步熵 $`H_{i,t}`$，则先对熵做行内 min-max 归一化得到 $`\widehat{H}_{i,t} \in [0, 1]`$，再构造步级权重并归一化为概率单纯形：

```math
\tilde w_{i,t} = |s_{i,t}| + \varepsilon_{step} + \lambda_H\,\widehat{H}_{i,t}, \qquad
\alpha_{i,t} = \frac{\tilde w_{i,t}}{\sum_{t'=1}^T \tilde w_{i,t'}}
```

最终每一步的归因优势为：

```math
\widetilde A_{i,t} = A_i\,\alpha_{i,t}, \qquad \sum_{t=1}^T \alpha_{i,t} = 1
```

请牢记这条极其重要的**守恒与保号性质**：
* **总量守恒**：同一条轨迹所有工具步的优势之和严格等于终局优势，即 $`\sum_t \widetilde A_{i,t} = A_i`$；
* **符号不翻转**：因为 $`\alpha_{i,t} \gt 0`$ 恒正，**成功轨迹的每一步均为正优势，失败轨迹的每一步均为负优势**；归因只调整各步的**幅度分配**，绝不会把失败轨迹里的某一步凭空翻成正监督！

### 积木三：观察 Mask 与 Token 级 Clipped Surrogate Loss
将每一步的归因优势 $`\widetilde A_{i,k(t)}`$（$`k(t)`$ 表示第 $`t`$ 个 Token 所属的工具步）广播到该步模型自己生成的有效 Token 上，同时严格保持所有工具返回观察位置的 $`m_{i,t} = 0`$，送入与 GRPO/DAPO 同型的 Token 级裁剪代理损失（与本仓库 [arpo.py](../src/agentic_rl/arpo.py) 及 [verl_backend/losses.py](../src/agentic_rl/verl_backend/losses.py) 一致）：

```math
L_{ARPO}(\theta) = -\frac{\sum_{i,t} m_{i,t} \min\left(r_{i,t}\widetilde A_{i,k(t)},\; \mathrm{clip}(r_{i,t}, 1-\epsilon_l, 1+\epsilon_h)\widetilde A_{i,k(t)}\right)}{\sum_{i,t} m_{i,t}}
```

其中概率比率 $`r_{i,t} = \exp(\ell_{i,t} - \ell_{i,t}^{old})`$，定义见 [第 01 章](../01-foundations/TUTORIAL.md#behavior-ratio)。

---

## 4. 全链路手算：三组数值追踪（与本地 Demo 逐位对齐）

下面三组手算完全对齐 `python -m agentic_rl.arpo` 的默认输入，你可以运行脚本逐位核对。

### 场景一：三步工具轨迹的分支预算分配
默认配置 `tau = 1.0`、`beam_size = 2`、`max_branches_per_turn = 2`（故单步额外预算封顶 `cap = 4`）、总预算 $`B = 10`$、工具步数 $`T = 3`$（剩余待分配预算 $`B - T = 7`$），三步熵为 $`H = [0.4,\, 1.8,\, 2.2]`$：

1. **计算超阈值权重**（$`\varepsilon = 10^{-6}`$）：
   * Step 0（$`0.4 \lt 1.0`$）：$`w_0 = 0 + 10^{-6} = 10^{-6}`$
   * Step 1（$`1.8 \ge 1.0`$）：$`w_1 = 0.8 + 10^{-6}`$
   * Step 2（$`2.2 \ge 1.0`$）：$`w_2 = 1.2 + 10^{-6}`$
   * 总权重：$`\sum w \approx 2.000003`$
2. **按比例分配并向下取整**：
   * Step 0：$`\lfloor 7 \times 10^{-6} / 2.0 \rfloor = 0`$ → 总条数 $`1 + 0 = \mathbf{1}`$
   * Step 1：$`\lfloor 7 \times 0.8 / 2.0 \rfloor = \lfloor 2.8 \rfloor = 2`$ → 总条数 $`1 + 2 = \mathbf{3}`$
   * Step 2：$`\lfloor 7 \times 1.2 / 2.0 \rfloor = \lfloor 4.2 \rfloor = 4`$（未超 `cap = 4`）→ 总条数 $`1 + 4 = \mathbf{5}`$

最终预算分配为 **`[1, 3, 5]`**（总和为 9，因两次向下取整 `2.8 -> 2`、`4.2 -> 4` 留下 1 条余量）。低熵步只拿保底 1 条，高熵步分走全部额外预算。

### 场景二：两条轨迹的步级优势归因全流程
设两条轨迹终局奖励 $`R = [1.0, 0.0]`$，组均值 $`b = 0.5`$，终局优势 $`A = [+0.5, -0.5]`$，$`\varepsilon_{step} = 10^{-3}`$，$`\lambda_H = 0.2`$：

| 轨迹 | 步号 $`t`$ | 步信号 $`s_{i,t}`$ | 原始熵 $`H_{i,t}`$ | 行内归一化熵 $`\widehat{H}_{i,t}`$ | 原始权重 $`\tilde w_{i,t}`$ | 归一化权重 $`\alpha_{i,t}`$ | 步级优势 $`\widetilde A_{i,t}`$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **i=0（成功，$`A=+0.5`$）** | `t=0` | `0` | `0.2` | `0.0526` | `0.0115` | `0.0095` | **`+0.0048`** |
| | `t=1` | **`1`** | **`2.0`** | **`1.0000`** | **`1.2010`** | **`0.9897`** | **`+0.4948`** |
| | `t=2` | `0` | `0.1` | `0.0000` | `0.0010` | `0.0008` | **`+0.0004`** |
| **i=1（失败，$`A=-0.5`$）** | `t=0` | `0` | **`1.5`** | `0.8000` | `0.1610` | `0.1181` | **`-0.0591`** |
| | `t=1` | `0` | `0.3` | `0.0000` | `0.0010` | `0.0007` | **`-0.0004`** |
| | `t=2` | **`1`** | **`1.8`** | **`1.0000`** | **`1.2010`** | **`0.8811`** | **`-0.4406`** |

验算要点：
* 轨迹 `i=0` 三步优势之和：$`0.0048 + 0.4948 + 0.0004 = \mathbf{+0.5000}`$，几乎全部正激励精准落在了高熵且有步信号的 `t=1`；
* 轨迹 `i=1` 三步优势之和：$`-0.0591 - 0.0004 - 0.4406 = \mathbf{-0.5001}`$（舍入误差），且即使 `t=2` 步信号为 1，因为整条轨迹失败，它分到的仍是负号（`-0.4406`）。

### 场景三：两个边界退化检验
1. **所有步熵都低于阈值**（如 $`H = [0.5, 0.5, 0.5] \lt \tau = 1.0`$）：所有 $`\max(0, H_i - \tau) = 0`$，权重退化为全相等的 $`[\varepsilon, \varepsilon, \varepsilon]`$，剩余预算被均匀平摊到每一步。
2. **关闭熵权重且无步级信号**（$`\lambda_H = 0, s_{i,t} \equiv 0`$）：所有步权重均为 $`\varepsilon_{step}`$，归一化后 $`\alpha_{i,t} = 1/T`$，每一步拿到完全相同的 $`A_i / T`$，与普通 GRPO 整轨等权广播方向一致。

---

## 5. 顺着真实代码读一遍

阅读本章代码时，先分清**教学机制模块**与**共用 verl 训练入口**的职责边界：

| 入口 / 文件 | 对应命令 | 职责与学习重点 |
| :--- | :--- | :--- |
| [src/agentic_rl/arpo.py](../src/agentic_rl/arpo.py) | `python -m agentic_rl.arpo` 或 `python examples/math/agentic_rl_demo.py --algorithm arpo` | **精读 ARPO 核心算法**：`token_entropy`、`should_branch_after_tool`、`allocate_branch_budget`、`attribute_step_advantages`、`arpo_surrogate_loss` |
| [07-arpo/verl.yaml](verl.yaml) · [algorithms.py](../src/agentic_rl/verl_backend/algorithms.py) | `.venv/bin/arl train 07-arpo/verl.yaml --smoke --verl-workers 2` | 演示 verl 框架中共用的多轮工具采样、观察掩码与 Token 级组内更新管线 |
| [RUC-NLPIR/ARPO](https://github.com/RUC-NLPIR/ARPO) | 上游官方完整工程 | 真实搜索 API、多卡异步带工具分支 rollout，典型超参如 `initial_rollouts=8`、`beam_size=2`、`branch_probability=0.5`、`entropy_weight=0.2`、`G=16` |

### 核心代码片段 1：按超阈值熵分配分支预算（[arpo.py](../src/agentic_rl/arpo.py)）
```python
def allocate_branch_budget(entropies, *, cfg, total_budget=None):
    budget = total_budget if total_budget is not None else cfg.initial_rollouts
    base = [1] * len(entropies)
    remaining = max(0, budget - len(entropies))
    weights = [max(0.0, e - cfg.entropy_threshold) + 1e-6 for e in entropies]
    total_w = sum(weights)
    extra = [int(remaining * w / total_w) for w in weights]
    cap = cfg.beam_size * cfg.max_branches_per_turn
    for i in range(len(entropies)):
        base[i] += min(extra[i], cap)
    return base
```

### 核心代码片段 2：融合步信号与归一化熵的步级归因（[arpo.py](../src/agentic_rl/arpo.py)）
```python
traj_adv = trajectory_rewards - baseline         # [B]
weights = step_rewards.abs() + 1e-3              # [B, T]，基础保底防止全零
if entropy is not None:
    e = entropy - entropy.amin(dim=-1, keepdim=True)
    denom = e.amax(dim=-1, keepdim=True).clamp_min(1e-6)
    weights = weights + entropy_weight * (e / denom)
weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
return traj_adv.unsqueeze(-1) * weights          # [B, T]，每行求和恒等于 traj_adv
```

### 核心代码片段 3：接入 Token 级 Clipped PG（[arpo.py](../src/agentic_rl/arpo.py)）
```python
def arpo_surrogate_loss(logp, old_logp, advantages, mask, *, clip_low=0.2, clip_high=0.2):
    from .losses import policy_loss

    if advantages.ndim == 1:
        advantages = advantages.unsqueeze(-1)
    loss, _ = policy_loss(
        logp, old_logp, advantages, mask,
        kind="clipped_pg", clip_low=clip_low, clip_high=clip_high, reduction="token_mean",
    )
    return loss
```

---

## 6. 常见误读与实战避坑

### 四组常见误读对照

| 常见误读 | 正确理解 |
| :--- | :--- |
| 高熵步权重最大 ⇒ 该步在因果上“最重要” | 熵高只说明模型在该步**更不确定 / 更值得探索**，归因权重不等价于严格的因果反事实贡献 |
| 成功轨迹里每一步都要给同样大的正奖励 | 成功轨迹各步符号均为正，但幅度由 $`\alpha_{i,t}`$ 动态聚焦到关键工具步 |
| 失败轨迹里的某一步只要熵高或工具执行成功，就能翻成正优势 | 本地实现中 $`\alpha_{i,t} \gt 0`$ 恒正，**绝不翻转**终局优势方向 |
| 工具返回的网页/代码输出文本也应该一起进 Loss | 工具观察是环境状态而非模型动作，必须保持 `mask = 0`，只作前向上下文条件 |

### 实战四大陷阱
1. **陷阱一：连续高熵步引发分支爆炸（Over-Branching）**  
   当任务极难或策略尚未收敛时，几乎每轮工具返回后熵都高于 $`\tau`$，导致采样树迅速膨胀、吞噬大量推理算力。除了设置 `max_branches_per_turn` 硬上限，更系统化的解法见下一章 **08 AEPO**。
2. **陷阱二：误把工具观察 Token 的 `mask` 设为 1**  
   如果工具返回的长段检索正文进入了 `mask == 1`，一方面会把模型往“背诵外部不可控文本”的方向硬推，另一方面会把步级归因的梯度大量稀释在非动作 Token 上，严重污染策略更新。
3. **陷阱三：在 `allocate_branch_budget` 忽略整数截断余量**  
   当总预算 $`B`$ 较小且步数 $`T`$ 较多时，向下取整会让实际用掉的总条数略小于 $`B`$（如手算例中 `9 < 10`）。做预算敏感消融时应记录实际 rollout 条数，而非仅看配置的 `total_budget`。
4. **陷阱四：不控制总采样预算就对比 ARPO 与 GRPO**  
   高熵分支本身会增加前向生成 Token 数。对比算法优劣时，应固定相同的总生成 Token 预算（而不是只固定相同的题目数或 optimizer step 数）。

---

## 7. 动手实验与运行命令

在仓库根目录下，先运行独立 CPU 数值 Demo 核对第 4 节的手算结果，再运行 verl smoke 体验多轮工具管线：

```bash
# 1. 独立 CPU 数值 demo（无需完整训练环境，直接验证预算分配与步级归因）
python examples/math/agentic_rl_demo.py --algorithm arpo

# 2. 直接运行教学模块打印 JSON 结果（激活环境后）
source .venv/bin/activate
python -m agentic_rl.arpo

# 3. 仓库 verl smoke（tiny 模型 + 工具样例，2 个 CPU worker）
.venv/bin/arl train 07-arpo/verl.yaml --smoke --verl-workers 2

# 4. 等价薄入口
python 07-arpo/train.py --smoke
```

---

## 8. 复习精要速查卡（Cheat Sheet）

| 核心术语 / 符号 | 数学定义 / 默认配置 | 核心算法意义 | 代码位置 |
| :--- | :--- | :--- | :--- |
| **工具后熵 $`H_t`$** | $`-\sum_v p_t(v)\log p_t(v)`$ | 监测工具反馈后决策分叉口的不确定性尖峰 | `arpo.py -> token_entropy` |
| **分支阈值与概率** | `entropy_threshold=1.0`, `branch_probability=0.5` | 仅在高熵工具步以一定概率触发分支采样 | `arpo.py -> should_branch_after_tool` |
| **预算分配 $`n_i`$** | $`1 + \min(\mathrm{cap}, \lfloor(B-T)w_i/\sum w_j\rfloor)`$ | 低熵步保底 1 条，高熵步优先分得额外探索预算 | `arpo.py -> allocate_branch_budget` |
| **步级归因 $`\widetilde A_{i,t}`$** | $`A_i \cdot \alpha_{i,t}`$，且 $`\sum_t \alpha_{i,t} = 1`$ | 按步信号与归一化熵重分配终局优势，总量守恒且不翻号 | `arpo.py -> attribute_step_advantages` |
| **观察掩码** | 工具观察位置 `mask = 0` | 隔离外部环境文本，保证梯度只更新智能体自身动作 | `arpo_surrogate_loss()` |

---

## 9. 新手自测：你能讲清楚这些原理吗？

在进入下一章（08 AEPO）之前，先不看解析回答以下四个核心问题：

1. **当三步工具反馈后的熵全为 $`0.5 \lt \tau = 1.0`$ 时，`allocate_branch_budget` 的结果与「每步保底 1 条、剩余预算平均摊分」有何差别？**  
   *解析*：几乎没有差别。所有步的 $`\max(0, H_i - \tau)`$ 均为 0，加上微小常数 $`\varepsilon = 10^{-6}`$ 后各步权重完全相等，剩余预算会被均匀平摊（受向下取整和 `cap` 限制）。
2. **如果把 $`\lambda_H`$（`entropy_weight`）改为 0，步级优势变成什么？什么情况下它与普通 GRPO 整轨广播等价？**  
   *解析*：$`\lambda_H = 0`$ 时，归因权重仅由 $`|s_{i,t}| + \varepsilon_{step}`$ 决定，不再向高熵步倾斜；若此时也不提供任何步级信号（$`s_{i,t} \equiv 0`$），则所有步权重相等（$`\alpha_{i,t} = 1/T`$），退化为整条轨迹均匀分配。
3. **一条最终答错的轨迹中，某一步工具调用不仅熵极高，而且工具返回“看起来执行成功”，它的步级优势 $`\widetilde A_{i,t}`$ 会变成正数吗？为什么？**  
   *解析*：不会。本地 ARPO 实现中归一化权重 $`\alpha_{i,t} \gt 0`$ 恒为正，而失败轨迹的终局优势 $`A_i \lt 0`$，两者相乘必然仍为负数。高熵与步信号在这里只影响负向归因的权重占比，绝不会把失败轨迹翻成正监督。
4. **如果在实现中不小心把工具观察 Token 的 `mask` 设成了 1，ARPO 的归因会怎样污染学习目标？**  
   *解析*：外部检索结果或代码运行输出并非模型自己生成的动作。把它们设成 `mask = 1` 后，一方面会强迫策略去拟合不可控的环境输出分布，另一方面会按步级优势给大量非动作 Token 施加梯度并稀释有效分母，导致策略严重偏离工具决策本身。

---

## 边界与下一步

- 想直观查看分支标志与每步归因数值，运行 `python -m agentic_rl.arpo`；章节 `train.py` 演示 verl 共用的工具采样与组内更新路径。
- **下一章：** [08 AEPO：熵平衡的智能体策略优化](../08-aepo/TUTORIAL.md)——在 ARPO 熵分支的基础上，进一步解决连续高熵过分支与高熵 Token 梯度被过早裁剪的问题。
- 如需补充多轮检索与代码执行轨迹格式，可对照阅读 [09 Search-R1](../09-search-r1/TUTORIAL.md) 与 [10 ReTool](../10-retool/TUTORIAL.md)。

<!-- NAV:BOTTOM:BEGIN -->
[← 上一章：06 DPO：从偏好对直接优化策略](../06-dpo/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/02-tools-multimodal.md) · [下一章：08 AEPO：熵平衡的智能体策略优化 →](../08-aepo/TUTORIAL.md)
<!-- NAV:BOTTOM:END -->
