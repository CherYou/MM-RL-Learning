# 13｜AgentOPSD：自教师辅助的轮次信用

<!-- NAV:TOP:BEGIN -->
[← 上一章：12 OPSD：特权信息与自教师](../12-opsd/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/03-distillation.md) · [下一章：14 TEMPO：短分支、估值与状态恢复 →](../14-tempo/TUTORIAL.md)
<!-- NAV:TOP:END -->

[学习路线](../docs/LEARNING_PATH.md) · [ALFWorld 环境](../09-alfworld/TUTORIAL.md) · [General OPD / OPSD 角色](../11-general-opd/TUTORIAL.md) · [运行入口](README.md)

**本章默认教学后端：verl（`verl.yaml`）。** 本章交汇了 [09 ALFWorld](../09-alfworld/TUTORIAL.md) 的多轮环境交互与 [12 OPSD](../12-opsd/TUTORIAL.md) 的特权自教师思想——Loss 仍是 GRPO 型裁剪策略梯度，真正新增的是**由带 Skill 的自教师驱动的有界轮次信用重加权**。

**本章学习任务：** 理解为什么多轮长程任务中“终局 GRPO 整轨广播”不够精细；彻底掌握 AgentOPSD（[原论文](https://arxiv.org/html/2608.05987v1)）将逐 Token 概率差汇总为**轮次证据 → 递推 Belief → 标准化信用 → 有界倍率**的四步完整链路；牢记“改变轮次力度、绝不翻转终局方向、退化组仍为零”三大安全边界，并读懂 [agentopsd.py](../src/agentic_rl/agentopsd.py) 与 `algorithms.py` 中的 `start - 1 : end - 1` 对齐细节。

---

一个家庭任务用了十轮才成功，真正决定成败的可能只有“打开柜子发现苹果”那一轮；反过来，一条失败轨迹里模型明明顺利找齐并拿起了苹果，只是最后一步放错了容器。普通 GRPO 只能把一个终局标量广播给整条轨迹的每一轮，无法表达这种轮次间的轻重差别。

AgentOPSD 引入一个**读取训练期 Skill 文本的当前策略自教师视角**，为每一轮动作提供对数概率证据，再把终局组优势**有界地重新分配**到各个轮次。

![带 Skill 的额外评价视角检查每轮，整段正向结果被分配成不同强度的正向信用](../docs/assets/algorithms/agentopsd.png)

图中大小不同的绿色标记表示同一正向结果下的轮次重加权；不能据此断言某一步在严格因果意义上必然最重要。本章按本仓库确定性实现 [agentopsd.py](../src/agentic_rl/agentopsd.py) 逐步展开。

---

## 1. 架构对比：GRPO（ALFWorld） vs OPSD vs AgentOPSD

先把三章极易混淆的角色、权重生命周期与损失形态放在同一张表里对齐：

| 机制维度 | GRPO / ALFWorld（第 09 章） | OPSD（第 12 章） | AgentOPSD（本章） |
| :--- | :--- | :--- | :--- |
| **优势粒度** | 整条轨迹共享同一个标量 $`A`$ | 逐 Token 反向 KL 差值 $`d_t`$ | **每轮独立优势 $`\widetilde A_k`$**（同轮 Token 共享） |
| **Teacher 权重** | 无 Teacher | **固定 step-0 副本 $`\theta_0`$** | **当前批次、更新前的同一策略快照** |
| **特权信息内容** | 无 | 数学参考解 `solution` | **`data/skills/` 通用与任务类型 Skill 文本** |
| **终局奖励角色** | 决定全部学习方向 | 不使用任务奖励 | **保留环境终局 GRPO 优势方向，仅做有界重加权** |
| **退化组（$`A = 0`$）** | 优势为 0 | 不适用 | **依然严格为 0**，Skill 不能凭空制造监督 |
| **Loss 形式** | 裁剪 Policy Gradient | Token 级反向 KL 代理损失 | **仍是裁剪 Policy Gradient**（代入 $`\widetilde A_{i,k(t)}`$） |

> [!CAUTION]
> **特权隔离红线：**  
> `Skill` 是训练期仅供给自教师视角的操作策略文本（不是隐藏的奖励数值，也不是模型内部的“技能开关”）。Student 与环境交互采样以及最终独立评测时，**严禁**向 Student 注入 `Skill` 文本。

---

## 2. 为什么需要有界轮次信用？（Credit Assignment）

考虑前面提到的失败例子：模型在前几轮成功找到并拿起了苹果，但最后一轮把苹果放进了错误的容器，终局奖励 `R = 0`。
* **普通 GRPO**：整条轨迹拿到同一个负优势，前序合理的“找苹果”与末轮失误的“放错容器”承受完全一样的惩罚；
* **直接把教师打分当奖励（无保护）**：如果 Skill 提示本身有偏差或模型误解了 Skill，容易把失败轨迹硬生生掰成正向强化，导致策略跑偏；
* **AgentOPSD 的折中**：以环境真实结果决定的终局 GRPO 优势 $`A`$ 为主干方向，用自教师的 Skill 视角提供**有界倍率 $`m_k \in [0.9, 1.1]`$**——在失败轨迹里减轻合理轮次的惩罚、加重失误轮次的惩罚；在成功轨迹里聚焦强化关键轮次、弱化冗余轮次。

---

## 3. 四步数学机制：从 Token Gap 到有界轮次优势

### 第一步：把 Token Gap 累计为轮次证据 $`e_k`$
Student 在无 Skill 条件下完成整条环境交互后，在 optimizer 更新前，用同一参数快照加上 `Skill` 前缀，对 Student 实际生成的动作 Token 做一次无梯度复评（不重新跑环境，也不改动作）。对第 $`k`$ 轮模型生成的动作 Token 集合 $`\mathcal{T}_k`$：

```math
e_k = \sum_{t \in \mathcal{T}_k} \left(\ell_t^T - \ell_t^{old}\right)
```

注意这里采用**求和**而非平均，因为对数概率之和对应整轮动作序列的对数概率比。当带 Skill 的自教师更支持这轮动作时 $`e_k \gt 0`$，反之 $`e_k \lt 0`$。

### 第二步：在 Log-Odds 空间递推带记忆衰减的 Belief
单轮证据噪声大且缺乏上下文背景。我们以同题组的平均成功率作为初始信念 $`b_0`$（先夹紧到 $`(\varepsilon, 1-\varepsilon)`$ 防止无穷 logit），设初始累计证据 $`u_0 = 0`$，在 log-odds 空间逐轮累加并施加证据记忆衰减 $`\gamma`$（默认 `0.95`）：

```math
u_k = \gamma u_{k-1} + e_k, \qquad
b_k = \sigma\left(\log\frac{b_0}{1 - b_0} + u_k\right), \qquad
\Delta b_k = b_k - b_{k-1}
```

直观理解 log-odds 加法：若 $`b_0 = 0.5`$（odds = 1），加入 $`e_1 = \log 3`$ 相当于 odds 乘 3 变为 3，换回概率尺度即 $`b_1 = 3 / (1 + 3) = 0.75`$。

> [!TIP]
> **两个易错直觉：**  
> 1. 这里的 $`\gamma = 0.95`$ 是**证据记忆衰减**，不是环境奖励折扣；即使某一轮 $`e_k = 0`$（教师与学生完全一致），只要之前累计过非零证据 $`u_{k-1} \neq 0`$，衰减依然会让 $`b_k`$ 缓慢回落，因此 $`\Delta b_k \neq 0`$！  
> 2. $`b_k`$ 只是用于相对重加权的内部估计分数，不是严格校准的真实环境成功概率。

### 第三步：按终局方向标准化并施加双层有界缩放
设该轨迹的终局 GRPO 优势为 $`A`$。先按结果方向构造轮次信用 $`c_k = \mathrm{sign}(A)\,\Delta b_k`$，对同一条轨迹内的所有轮次做零均值单位方差标准化得到 $`z_k = (c_k - \bar c) / (\sigma_c + \varepsilon)`$，再经两层有界映射（默认 `weight_bound` $`\rho = 0.2`$、`reshape_lambda` $`\lambda = 0.5`$）：

```math
w_k = \mathrm{clip}\bigl(1 + \rho z_k,\; 1 - \rho,\; 1 + \rho\bigr), \qquad
m_k = (1 - \lambda) + \lambda w_k, \qquad
\widetilde A_k = A\,m_k
```

务必分清这两层区间，**绝不能写混**：
* 裁剪权重 $`w_k`$ 的范围是 **`[0.8, 1.2]`**（`1 ± 0.2`，不要误把 `w` 的上界写成 `1.1`）；
* 与原始优势混合后的最终倍率 $`m_k`$ 的范围才是 **`[0.9, 1.1]`**（`0.5 + 0.5 × [0.8, 1.2]`）。

### 第四步：代入裁剪 Policy Loss
将每条轨迹每个有效动作 Token 原本共享的 $`A_i`$ 替换为所属轮次的 $`\widetilde A_{i,k(t)}`$（环境观察 Token 仍保持 $`m_{i,t} = 0`$），送入标准序列平均裁剪损失：

```math
L_{AgentOPSD}(\theta) = -\frac{1}{B}\sum_{i=1}^{B} \frac{1}{T_i}\sum_{t} m_{i,t} \min\left(r_{i,t}\widetilde A_{i,k(t)},\; \mathrm{clip}(r_{i,t}, 1-\epsilon_l, 1+\epsilon_h)\widetilde A_{i,k(t)}\right)
```

---

## 4. 全链路手算：三组核心数值追踪（逐位对齐源码）

### 场景一：成功轨迹的五量串联总表
设同题 4 条轨迹奖励为 `[1, 1, 0, 0]`，取其中一条**成功轨迹**，则终局组优势 $`A = 0.5 / (0.5 + 10^{-4}) \approx \mathbf{+0.999800}`$，初始信念 $`b_0 = 0.5`$，超参 $`\gamma = 0.95,\; \rho = 0.2,\; \lambda = 0.5`$。设三轮证据为 $`e = [\log 3,\, 0,\, -1]`$：

| 轮次 $`k`$ | 证据 $`e_k`$ | 累计 $`u_k`$ | 信念 $`b_k`$ | 变化 $`\Delta b_k`$ | 信用 $`c_k`$ | 标准化 $`z_k`$ | 权重 $`w_k`$（`[0.8,1.2]`） | 倍率 $`m_k`$（`[0.9,1.1]`） | 轮次优势 $`\widetilde A_k`$ |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `1.098612` | `1.098612` | `0.750000` | `+0.250000` | `+0.250000` | `+1.247631` | **`1.200000`** | **`1.100000`** | **`+1.099780`** |
| **2** | `0.000000` | `1.043682` | `0.739560` | `-0.010440` | `-0.010440` | `-0.048429` | `0.990314` | `0.995157` | `+0.994958` |
| **3** | `-1.000000` | `-0.008502` | `0.497874` | `-0.241685` | `-0.241685` | `-1.199202` | **`0.800000`** | **`0.900000`** | **`+0.899820`** |

观察第 2 轮：尽管 $`e_2 = 0`$，但 $`u_2 = 0.95 \times 1.098612 = 1.043682`$，因此 $`b_2`$ 从 `0.750000` 轻微回落到 `0.739560`（$`\Delta b_2 = -0.010440`$）。

### 场景二：失败轨迹（$`A \approx -0.999800`$）下 `sign(A) = -1` 的精妙反转
保持完全相同的三轮证据 $`e = [\log 3,\, 0,\, -1]`$，但现在换成同组里的一条**失败轨迹**（$`A \approx -0.999800,\; \mathrm{sign}(A) = -1`$）：

| 轮次 $`k`$ | $`\Delta b_k`$ | 信用 $`c_k = -\Delta b_k`$ | 标准化 $`z_k`$ | 权重 $`w_k`$ | 倍率 $`m_k`$ | 轮次优势 $`\widetilde A_k = A m_k`$ | 直观解读 |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **1** | `+0.250000` | `-0.250000` | `-1.247631` | **`0.800000`** | **`0.900000`** | **`-0.899820`** | 教师最支持的好轮次 → **减轻惩罚（但不翻正）** |
| **2** | `-0.010440` | `+0.010440` | `+0.048429` | `1.009686` | `1.004843` | `-1.004642` | 中性轮次 → 接近原始负优势 |
| **3** | `-0.241685` | `+0.241685` | `+1.199202` | **`1.200000`** | **`1.100000`** | **`-1.099780`** | 教师最反对的失误轮 → **加重惩罚！** |

这就是 $`c_k = \mathrm{sign}(A)\,\Delta b_k`$ 的精妙之处：在失败轨迹里，让 belief 上升的好步骤获得更小的负向倍率（`0.90`），让 belief 暴跌的坏步骤获得更大的负向倍率（`1.10`），同时全轨严格保持负号！

### 场景三：退化组与幅值边界自检
* **退化组（$`A = 0`$）**：无论三轮 Skill 证据有多大，`turn_advantage = 0.0 * m_k = 0.0`，Skill 绝不会凭空造出正负监督；
* **幅值硬边界**：若 $`A = +2.0`$，所有轮次优势必被锁在 `[+1.8, +2.2]` 内；若 $`A = -2.0`$，所有轮次优势必被锁在 `[-2.2, -1.8]` 内。

---

## 5. 顺着真实代码读一遍

按“Skill 注入复评 → 轮次证据求和 → 确定性信用重塑”三段读代码：

| 文件位置 | 核心函数 / 类 | 职责与阅读重点 |
| :--- | :--- | :--- |
| [src/agentic_rl/trainers.py](../src/agentic_rl/trainers.py) | `teacher_logprobs(..., "skill")` | 读取 `data/skills/` 通用与任务技能文本拼到前缀，按偏移对齐回学生坐标 |
| [src/agentic_rl/verl_backend/algorithms.py](../src/agentic_rl/verl_backend/algorithms.py) | `AlgorithmBatchBuilder.build` | 用当前 `policy` 快照做 Skill 复评，按 `(start - 1 : end - 1)` 汇总每轮证据并回填 `turn_adv` |
| [src/agentic_rl/agentopsd.py](../src/agentic_rl/agentopsd.py) | `reshape_turn_advantages` · `TurnCredit` | 纯确定性 NumPy/Python 计算全部 5 个中间量，完整记录便于逐项核查 |

### 核心代码片段 1：轮次证据汇总与 `start - 1 : end - 1` 偏移对齐（[algorithms.py](../src/agentic_rl/verl_backend/algorithms.py)）
```python
if algo == "agentopsd":
    # 关键：使用当前更新前的 policy 快照作为自教师，仅注入 Skill 特权上下文
    tlp = teacher_logprobs(policy, policy, samples, batch_rows, "skill")
    turn_adv = torch.zeros_like(old)
    for i, (sample, a) in enumerate(zip(samples, advantages, strict=True)):
        # 注意：logprob 数组长度比 tokens 少 1，因此 turn span 索引必须减 1！
        evidence = [
            float((tlp[i, start - 1 : end - 1] - old[i, start - 1 : end - 1]).sum())
            for start, end in sample.turns
        ]
        begin = i // group_size * group_size
        credit = reshape_turn_advantages(
            float(a), float(rewards[begin : begin + group_size].mean()), evidence
        )
        for (start, end), turn in zip(sample.turns, credit.turns, strict=True):
            turn_adv[i, start - 1 : end - 1] = turn.advantage
```

### 核心代码片段 2：递推 Belief 与双层有界重塑（[agentopsd.py](../src/agentic_rl/agentopsd.py)）
```python
for evidence in evidences:
    cumulative = config.gamma * cumulative + evidence
    belief_after = _sigmoid(logit_b0 + cumulative)
    raw.append((evidence, cumulative, belief_before, belief_after))
    belief_before = belief_after

sign = 1.0 if sequence_advantage > 0.0 else (-1.0 if sequence_advantage < 0.0 else 0.0)
outcome_credits = [sign * (after - before) for _, _, before, after in raw]
normalized = [(c - credit_mean) / (credit_std + config.epsilon) for c in outcome_credits]
for normalized_credit in normalized:
    weight = min(max(1.0 + config.weight_bound * normalized_credit, 1.0 - config.weight_bound), 1.0 + config.weight_bound)
    multiplier = (1.0 - config.reshape_lambda) + config.reshape_lambda * weight
    turn_advantage = sequence_advantage * multiplier
```

---

## 6. 动手实验与校验命令

本章默认运行在 ALFWorld 文本环境上（`--smoke` 使用显式 `ToyHousehold` 验证整条链路），运行后建议同时查看 `turn_evidence`、`turn_advantages` 以及 `eval-unseen` 成功率：

```bash
# 激活环境
source .venv/bin/activate

# 1. 默认教学入口：运行 AgentOPSD 的 verl 路径（2 个 CPU worker）
.venv/bin/arl train 13-agentopsd/verl.yaml --smoke --verl-workers 2

# 2. 等价薄入口
python 13-agentopsd/train.py --smoke

# 3. 原生逐行对照路径（在 trajectories.jsonl 查看每轮 turn_evidence 与 turn_advantages）
python 13-agentopsd/train.py --smoke --backend native

# 4. 独立评测（绝不注入 Skill；把 RUN_NAME 替换为终端输出的实际目录名）
RUN_DIR="runs/RUN_NAME"
python 13-agentopsd/eval.py --checkpoint "$RUN_DIR/checkpoint-final" --limit 32
```

---

## 7. 实战四大陷阱

1. **陷阱一：把 `w_k` 的 `[0.8, 1.2]` 与最终倍率 `m_k` 的 `[0.9, 1.1]` 混淆**  
   阅读代码和写实验报告时务必分清：`weight_bound = 0.2` 限制的是 `w_k`，再经 `reshape_lambda = 0.5` 与 1.0 线性混合后，最终乘在优势 $`A`$ 上的才是 `[0.9, 1.1]`。
2. **陷阱二：按 `sample.turns` 切分概率数组时漏掉 `- 1`**  
   `old_log_probs` 与 `tlp` 对应预测下一个 Token 的概率，长度比完整 `tokens` 少 1；漏掉 `start - 1 : end - 1` 会把每轮证据整体向右错开 1 格，污染相邻轮次的信用。
3. **陷阱三：把 `belief` 当成校准好的真实通关概率，或把重加权当成因果真值**  
   单轮 gap 既受任务本质影响，也受 Skill 文案写法影响；正因如此才必须通过有界倍率限制其最大扰动幅度。
4. **陷阱四：在评测脚本里忘了拿掉 `Skill` 提示**  
   对比“开启 vs 关闭 AgentOPSD 重塑”的真实收益时，Student 在评测阶段必须严格在无 Skill 的原始环境中独立完成任务。

---

## 8. 复习精要速查卡（Cheat Sheet）

| 核心术语 / 符号 | 数学定义 / 默认配置 | 核心算法意义 | 代码位置 |
| :--- | :--- | :--- | :--- |
| **轮次证据 $`e_k`$** | $`\sum_{t\in\mathcal{T}_k}(\ell_t^T - \ell_t^{old})`$ | 当前快照加 Skill 后对整轮动作的对数概率比 | `algorithms.py` · `trainers.py` |
| **递推 Belief** | $`u_k = \gamma u_{k-1} + e_k,\; b_k = \sigma(\mathrm{logit}(b_0) + u_k)`$ | 以 $`\gamma = 0.95`$ 记忆衰减累计多轮证据并映射到 `(0, 1)` | `agentopsd.py -> reshape_turn_advantages` |
| **方向对齐信用** | $`c_k = \mathrm{sign}(A)\,\Delta b_k`$ | 成功轨聚焦正向增量，失败轨聚焦负向骤降 | `agentopsd.py -> outcome_credits` |
| **双层有界缩放** | $`w_k \in [0.8, 1.2]`$ → $`m_k \in [0.9, 1.1]`$ | 精细调节轮次力度，**绝不翻转终局正负号** | `agentopsd.py -> AgentOPSDConfig` |
| **零监督退化保护** | $`A = 0 \implies \widetilde A_k \equiv 0`$ | 防止 Skill 在全对/全错组上凭空制造伪监督 | `agentopsd.py -> assign_agentopsd_advantages` |

---

## 9. 新手自测：你能讲清楚这些原理吗？

在进入下一篇（「长程 Agent 进阶」篇，14 TEMPO）之前，先不看解析检验以下四个问题：

1. **在场景一的手算表里，第 2 轮的证据 $`e_2 = 0`$（带 Skill 教师与学生完全一致），为什么第 2 轮的 belief 依然从 `0.7500` 下降到了 `0.7396`（$`\Delta b_2 \neq 0`$）？**  
   *解析*：因为累计证据采用记忆衰减递推 $`u_k = \gamma u_{k-1} + e_k`$（$`\gamma = 0.95`$）。即便本轮没有新证据，第 1 轮留下的正向累计证据也会乘以 `0.95` 衰减，从而带动 belief 略微回落。
2. **一条失败轨迹（$`A \lt 0`$）中，某一轮动作看起来非常有助于任务，AgentOPSD 的本地有界重加权会把这一轮的优势改成正数吗？**  
   *解析*：**不会**。最终倍率 $`m_k \in [0.9, 1.1]`$ 严格为正，它只会把这一轮的负向惩罚减轻到原来的 `0.9` 倍，同时把导致失败的关键轮加重到 `1.1` 倍，始终守住终局结果的负向大方向。
3. **如果一个组 4 条轨迹全部失败（$`R = [0, 0, 0, 0]`$，终局优势 $`A = 0`$），给自教师喂入极高质量的 `Skill` 文本后，AgentOPSD 能否产生非零的轮次优势？**  
   *解析*：**不能**。因为 $`\widetilde A_k = A \cdot m_k`$，当 $`A = 0`$ 时所有轮次优势严格为 0，Skill 只能重分配已有任务优势，不能替代环境奖励凭空造出监督。
4. **为什么 `algorithms.py` 在从 `tlp` 和 `old` 切片汇总每轮证据时，用的是 `start - 1 : end - 1` 而不是 `start : end`？**  
   *解析*：自回归语言模型用前 $`t`$ 个 Token 预测第 $`t`$ 个 Token（0-based），因此存储预测概率的 `old_log_probs` 与 `tlp` 长度比完整 `tokens` 序列少 1 位；`sample.turns` 记录的是完整序列坐标，索引概率数组时必须统一减 1 才能逐位对齐。

---

**延伸资料：** 阅读 [AgentOPSD 原论文](https://arxiv.org/html/2608.05987v1) 时可重点对照 *recursive belief* 与 *advantage reshaping* 两节；本章具体的有界范围、零方差保护与确定性实现以本仓库 [agentopsd.py](../src/agentic_rl/agentopsd.py) 为准。

<!-- NAV:BOTTOM:BEGIN -->
[← 上一章：12 OPSD：特权信息与自教师](../12-opsd/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/03-distillation.md) · [下一章：14 TEMPO：短分支、估值与状态恢复 →](../14-tempo/TUTORIAL.md)
<!-- NAV:BOTTOM:END -->
