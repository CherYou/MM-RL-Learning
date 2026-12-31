# 14｜TEMPO：短分支、估值与状态恢复

<!-- NAV:TOP:BEGIN -->
[← 上一章：13 AgentOPSD：自教师辅助的轮次信用](../13-agentopsd/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/04-long-horizon.md) · [下一章：15 Harness-RL：调用记录与参数分区 →](../15-harness-rl/TUTORIAL.md)
<!-- NAV:TOP:END -->

> 先熟悉 GRPO 的组内比较和 ALFWorld 的环境状态，再看这里的短分支如何从同一起点恢复。[GRPO](../03-grpo/TUTORIAL.md) · [ALFWorld](../09-alfworld/TUTORIAL.md)

[学习路线](../docs/LEARNING_PATH.md) · [PPO/GAE（价值与 bootstrap）](../02-ppo/TUTORIAL.md) · [ALFWorld 环境](../09-alfworld/TUTORIAL.md) · [运行入口](README.md)

**本章默认教学后端：verl（`verl.yaml`）；注意 `native` 与 `verl` 的 replay 语义不完全等价（verl 含前缀重要性修正）。**

**本章学习任务：** 理解超长程智能体任务为什么不能总靠“从头走到尾”的完整 rollout；掌握 TEMPO（方法出处：[Dots 团队 TEMPO 博客](https://studio.dots.ai/dots/tempo-blog.html)）的四大核心组件——**Macro-step 短分支、生成式 Critic 估值（`<value>`）、非终局状态重放（ReplayStore）与前缀分布修正（`w_prefix`）**，分清“恢复旧状态采新段”与“拿旧数据反复更新”的本质区别，并能逐位手算分支回报、Critic 优势与前缀权重。

---

一个复杂的家庭或网页长程任务往往要交互 30～50 轮才能走到终点。如果每次采样都必须让全部 $`G`$ 条候选从第 0 步硬走到第 50 步，不仅推理代价极高，早期关键决策也极难拿到清晰反馈。

TEMPO 的解法是把长轨迹切成**短分支（Macro-step）**：先走几轮，在非终局段末用**生成式 Critic** 估计剩余未来价值（Bootstrap），并把到达的非终局边界存进 `ReplayStore`，后续直接恢复真实环境状态、从半路继续向外展开短分支！

![从保存的边界展开短分支，在非终局估值，并回到保存状态继续采样](../docs/assets/algorithms/tempo.png)

图中 `REPLAY` 表示**恢复先前保存的非终局状态继续采样新段**，绝不表示可以从已经成功结束的终局继续行动。

---

## 1. 架构对比：整轨 GRPO vs TEMPO（本地实现）

| 机制维度 | GRPO / ALFWorld 整轨 rollout | TEMPO（本章本地实现） | 解决的痛点与新增风险 |
| :--- | :--- | :--- | :--- |
| **采样单位** | 从 `reset()` 一次性走到终局 | **Macro-step 短分支**（默认 `macro_horizon = 2` 轮） | 显著降低单步采样长度，但引入段末估值依赖 |
| **回报与优势** | 仅看终局奖励 $`R_i`$ 做组内标准化 | **段内奖励 + 段末 bootstrap 估值**（终局未来值为 0） | 缩短反馈延迟，但受 Critic 估值噪声影响 |
| **Critic 形态** | 无学习式 Critic | **同一语言模型**切换提示生成 `<value>p</value>` 字符串 | 无需独立线性 Value Head，但需监控解析失败率 |
| **采样起点** | 总是从环境初始 `reset()` 起步 | 可从 `ReplayStore` 恢复的**非终局边界**继续 | 复用已探索到的深层状态，但必须核对真实环境状态 |
| **前缀分布偏移** | 不存在（起点一致） | verl 路径用 `w_prefix`（stop-grad）修正历史策略偏移 | 缓解旧前缀分布漂移；native 对照路径不含此修正 |

### 先立一条铁律：恢复旧状态 ≠ 用旧数据更新

| 概念 | 实际上在做什么 | 绝不是什么 |
| :--- | :--- | :--- |
| **状态恢复 Replay** | `reset` 环境并**逐条重放历史动作**，核对观察一致后从边界采**全新分支** | 不是把旧聊天记录塞回模型上下文就完事 |
| **离线经验回放** | 直接把历史旧轨迹拿出来重算 Loss | 本章 Replay 主路径**不是**这种离线更新 |
| **历史前缀 Token** | 仅作为条件上下文（`mask = 0`），不重复进 Loss | 只有**新展开的短分支**模型 Token 参与训练 |
| **前缀权重 `w_prefix`** | 对历史助手 Token 的 log-ratio 求和取指数并 stop-grad，加权新段 | 只做统计权重修正，不改变环境恢复流程 |

---

## 2. 四大核心积木与数学公式

### 积木一：Macro-step 回报与共享起点 TD 目标
从同一个起点（初始状态或恢复的非终局边界）展开 $`n`$ 条短分支。第 $`i`$ 条分支在宏步段内获得奖励 $`r_i`$，设 $`d_i \in \{0, 1\}`$ 标记是否已到达真实终局（`d_i = 1` 表示终局或 Warmup 整轨，此时未来价值严格为 **0**），非终局段末由 Critic 估计未来成功概率 $`v_i \in [0, 1]`$：

```math
q_i = r_i + (1 - d_i)\,v_i, \qquad
\bar q = \frac{1}{n}\sum_{i=1}^{n} q_i, \qquad
A_i = q_i - \bar q
```

这里 $`\bar q`$ 一举两得：既作为 Actor 组内去中心化的基线，又作为该共享起点的 **TD（Temporal Difference，时序差分）目标**，用来监督起点处的生成式 Critic！本地采用不折扣的任务成功设定（不额外乘 $`\gamma^H`$）。

### 积木二：生成式 Critic 怎样通过 RL 训练？
不同于第 02 章 PPO 在语言模型顶部外接一个线性回归头，TEMPO 让**同一个语言模型**扮演两种 Prompt 角色（共享全部权重）：
* **Actor 角色**：看到环境历史，输出 `<action>...</action>`；
* **Critic 角色**：看到状态摘要提示，输出一段简短推理加 `<value>0到1之间的数</value>`，由外部正则 `parse_value` 解析出浮点数 $`v_j`$。

因为正则解析出的 Python 浮点数已经脱离了可导计算图，不能直接对其做 MSE 反向传播！TEMPO 把 Critic 同样当成一条强化学习采样策略：在同一共享起点采样多份 Critic 估值 $`v_j`$，按与 TD 目标 $`\bar q`$ 的绝对误差打分（解析失败直接给 `-1.0`），中心化后对生成数值字符串的 **Token 概率**做裁剪策略梯度：

```math
r_j^V = -|v_j - \bar q| \quad (\text{解析失败则 } r_j^V = -1), \qquad
A_j^V = r_j^V - \overline{r^V}
```

最终把 Actor 短分支与 Critic 生成拼入同一个 batch，统一使用序列平均裁剪损失（下式双下标 $`r_{i,t}`$ 为当前/采样概率比，不是上面的段内奖励）：

```math
L_{TEMPO}(\theta) = -\frac{1}{B}\sum_{i=1}^{B} \frac{1}{T_i}\sum_{t} m_{i,t} \min\left(r_{i,t} A_{i,t},\; \mathrm{clip}(r_{i,t}, 1-\epsilon_l, 1+\epsilon_h) A_{i,t}\right)
```

> [!NOTE]
> **Fallback 监控提醒：**  
> 在本地实现中，如果某条非终局分支段末采出的所有 Critic 回复都解析失败，`tempo.py` 会以 **`0.5`** 作为兜底 bootstrap 估值。这只是保证管线不崩的教学兜底，实战中必须盯紧 `tempo/critic_parse_failures`，绝不能把满屏 `0.5` 误认为 Critic 很稳定！

### 积木三：Warmup、保存与真实环境状态重放
* **Warmup 预热阶段**（`step < warmup_steps`）：先运行完整 Episode 拿到真实终局回报，为刚初始化的生成式 Critic 提供初始监督信号，避免“随机估值指导随机策略”的互相放大噪声；
* **ReplayStore 入池条件**：仅保存 `stop_reason == "macro_boundary"` 的非终局边界（保存完整 `tokens`、`actions`、`observations`）；已终局或耗尽 `max_turns / context_limit` 的轨迹绝不入池；
* **状态恢复核对**：弹出旧边界后，`agent_rollout` 先 `env.reset()`，再把保存的 `actions` 逐条回放进环境，并断言每一步返回的新观察与保存的 `observations` 严格一致，确认物理状态无误后才继续采样新段！

### 积木四：verl 路径的前缀分布修正（`w_prefix`）
旧边界是过去策略走出来的，今天的策略访问该历史前缀的概率可能已经变了。为修正起点分布偏移，`verl` 路径保存历史助手 Token 的行为对数概率并在复评时计算前缀重要性权重：

```math
w_{prefix} = \exp\left(\sum_{t \in \mathcal{M}_{prefix}} \left(\ell_t^{current} - \ell_t^{behavior}\right)\right)
```

该权重经 `prefix_is_clip` 截断并 **stop-grad** 后，乘到新段的代理目标上（用户与环境观察 Token 不计入求和）。原生 `native` 路径不包含此项修正。

---

## 3. 全链路手算：三组核心数值追踪

### 场景一：三条短分支的回报与 Actor 优势（终局未来值必须为 0！）
从同一非终局起点展开 3 条短分支：

| 分支 $`i`$ | 段内奖励 $`r_i`$ | 是否终局 $`d_i`$ | 段末 Critic 估值 $`v_i`$ | 有效回报 $`q_i = r_i + (1 - d_i)v_i`$ | Actor 优势 $`A_i = q_i - \bar q`$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `0.0` | `0`（未终局） | `0.2` | `0.0 + 1 × 0.2 =` **`0.2`** | `0.2 - 0.6 =` **`-0.4`** |
| **1** | `0.0` | `0`（未终局） | `0.6` | `0.0 + 1 × 0.6 =` **`0.6`** | `0.6 - 0.6 =` **`0.0`** |
| **2** | **`1.0`** | **`1`（已通关）** | `0.9`（忽略！） | `1.0 + 0 × 0.9 =` **`1.0`**（绝不是 `1.9`！） | `1.0 - 0.6 =` **`+0.4`** |

共享起点 TD 目标 $`\bar q = (0.2 + 0.6 + 1.0) / 3 = \mathbf{0.6}`$。如果误把终局分支的 `0.9` 加进去变成 `1.9`，不仅会扭曲 TD 目标，还会人为制造对已终局分支的虚假偏好。

### 场景二：同一共享起点的生成式 Critic 优势手算
承接上例的 TD 目标 $`\bar q = 0.6`$，假设 Critic 在该起点生成了 3 条估价回复：
* 回复 0：解析出 `v_0 = 0.5` → $`r_0^V = -|0.5 - 0.6| = -0.10`$
* 回复 1：解析出 `v_1 = 0.1` → $`r_1^V = -|0.1 - 0.6| = -0.50`$
* 回复 2：格式损坏未解析出 `<value>` → 惩罚 $`r_2^V = -1.00`$

如果只有前两条合法回复，均值 $`\overline{r^V} = -0.30`$，优势为 **`[+0.20, -0.20]`**；包含第 3 条解析失败时，均值 $`\overline{r^V} = -1.60 / 3 \approx -0.5333`$，优势为 **`[+0.4333, +0.0333, -0.4667]`**——更贴近 `0.6` 的表述获得正激励，格式损坏的表述被强力压低。

### 场景三：前缀重要性权重 `w_prefix` 验算
某条重放轨迹的历史前缀包含 3 个旧策略生成的模型动作 Token，当前策略相对行为策略的 log-ratio 依次为 `[+0.30, +0.20, +0.1931]`，求和得 $`0.6931 \approx \ln 2`$，因此：
```math
w_{prefix} = \exp(\ln 2) = \mathbf{2.0}
```
该标量停止梯度后作为乘数加权新段 surrogate；若 `prefix_is_clip = 1.5`，则截断为 `1.5` 以防极端方差。

---

## 4. 顺着真实代码读一遍

建议按“数学信号 → 批次编排 → 真实环境重放 → verl 前缀修正”四步精读：

| 文件位置 | 核心函数 / 类 | 职责与阅读重点 |
| :--- | :--- | :--- |
| [src/agentic_rl/tempo.py](../src/agentic_rl/tempo.py) | `parse_value` · `signals` · `critic_rollouts` · `StateStore` · `tempo_batch` | 完整本地教学核心：严格单标签解析、终局屏蔽 bootstrap、Critic 采样与合并 batch |
| [src/agentic_rl/verl_backend/tempo.py](../src/agentic_rl/verl_backend/tempo.py) | `ReplayStore` · `prefix_correction` · `tempo_batch` | verl 扩展：保存行为对数概率并计算 `prefix_is_weights` |
| [src/agentic_rl/rollout.py](../src/agentic_rl/rollout.py) | `agent_rollout(..., initial=state, turn_limit=horizon)` | 重放历史 `actions` 并逐条断言 `observation == expected`，确保物理状态严格还原 |

### 核心代码片段 1：终局未来值清零与 Critic 估值（[tempo.py](../src/agentic_rl/tempo.py)）
```python
def parse_value(text):
    matches = re.findall(r"<value>\s*(0(?:\.\d+)?|1(?:\.0+)?)\s*</value>", text)
    return float(matches[0]) if len(matches) == 1 else None

def signals(rewards, values, terminals):
    r = torch.as_tensor(rewards, dtype=torch.float32)
    v = torch.as_tensor(values, dtype=torch.float32)
    returns = r + v * (1 - torch.as_tensor(terminals, dtype=torch.float32))
    target = returns.mean()
    return returns, returns - target, target
```

### 核心代码片段 2：真实环境动作重放核对（[rollout.py](../src/agentic_rl/rollout.py)）
```python
if initial:
    for action, expected in zip(initial["actions"], initial["observations"], strict=True):
        observation, _, _ = env.step(action)
        if observation != expected:
            raise ValueError("TEMPO replay observation mismatch")
    ids = list(initial["tokens"])
```
只要有一步重放后的环境观察与保存的不一致，代码立刻抛出 `TEMPO replay observation mismatch`，绝不容忍在错位状态上继续采样！

---

## 5. 动手实验与校验命令

本章 smoke 跑三步，依次覆盖 Warmup、Macro-step 短分支与 Replay 重放。运行后不要只看退出码，务必检查 `tempo/replayed`、`tempo/state_store_size`、`tempo/critic_parse_failures` 与 `tempo/prefix_is_weight`：

```bash
# 激活环境
source .venv/bin/activate

# 1. 默认教学入口：运行 TEMPO 的 verl 路径（含前缀重要性修正）
.venv/bin/arl train 14-tempo/verl.yaml --smoke --verl-workers 2

# 2. 等价薄入口
python 14-tempo/train.py --smoke

# 3. 原生对照路径（不含 verl 前缀重要性修正）
python 14-tempo/train.py --smoke --backend native

# 4. 独立评测（把 RUN_NAME 替换为终端输出的实际目录名）
RUN_DIR="runs/RUN_NAME"
python 14-tempo/eval.py --checkpoint "$RUN_DIR/checkpoint-final" --limit 32
```

---

## 6. 实战四大陷阱

1. **陷阱一：给已终局的分支多加了一项 Critic 估值**  
   如场景一所算，终局分支未来已不存在，必须乘以 `1 - d_i = 0`；漏掉清零会导致 `1.0 + 0.9 = 1.9` 的虚假回报。
2. **陷阱二：把满屏 `0.5` Fallback 估值当成 Critic 表现稳定**  
   微型或未预热模型常常输出不合法的 `<value>` 标签；若 `tempo/critic_parse_failures` 居高不下，所有非终局分支都会回落到 `0.5`，必须先排查提示格式与 Warmup 步数。
3. **陷阱三：只恢复旧聊天文本，不重放环境动作**  
   在有状态环境（如 ALFWorld）中，不重放动作会导致上下文描述“已拿起苹果”，但环境内部苹果还在桌上，所有后续交互彻底错位。
4. **陷阱四：把 `native` 与 `verl` 的重放语义混为一谈**  
   `verl` 路径带有 `prefix_correction`（`w_prefix`），而 `native` 对照路径没有；此外比较不同 `macro_horizon` 时必须固定总环境交互预算，同时记录估值误差与最终成功率。

---

## 7. 复习精要速查卡（Cheat Sheet）

| 核心术语 / 机制 | 数学定义 / 工程约定 | 核心算法与工程意义 | 代码位置 |
| :--- | :--- | :--- | :--- |
| **Macro-step 回报** | $`q_i = r_i + (1 - d_i)v_i`$，$`\bar q = \frac{1}{n}\sum q_i`$ | 用段末估值缩短反馈延迟，终局未来值严格清零 | `tempo.py -> signals` |
| **生成式 Critic** | 同模型生成 `<value>p</value>`，$`r_j^V = -|v_j - \bar q|`$ | 用裁剪 PG 训练数值字符串概率，无需额外回归头 | `tempo.py -> critic_rollouts` |
| **状态恢复 Replay** | `reset` + 重放 `actions` + 断言 `obs == expected` | 从非终局边界继续采新段，历史前缀 `mask = 0` | `rollout.py` · `StateStore` |
| **前缀分布修正** | $`w_{prefix} = \exp\sum_{t\in\mathcal{M}_{prefix}}(\ell_t^{cur}-\ell_t^{beh})`$ | stop-grad 后加权新段，缓解旧前缀分布漂移（verl 专属） | `verl_backend/tempo.py` |
| **Warmup 预热** | 前 `warmup_steps` 跑完整 Episode | 给初始 Critic 提供真实终局回报，避免噪声互放大 | `tempo.py -> tempo_batch` |

---

## 8. 新手自测：你能讲清楚这些原理吗？

在进入下一章（15 Harness-RL：复杂接口调用账本与参数分区 CAPO）之前，先不看解析检验以下四个问题：

1. **一条在宏步内已经通关（`r_i = 1, d_i = 1`）的分支，如果段末 Critic 恰好输出 `0.9`，应该把 `0.9` 加到 `1.0` 上变成 `1.9` 吗？**  
   *解析*：**绝对不加**。真实终局之后已不存在未来回报，必须乘以 `1 - d_i = 0`；多算这一项会扭曲 TD 目标并人为偏袒已结束的分支。
2. **生成式 Critic 输出了 `<value>0.5</value>`，为什么不直接对解析出来的 Python 浮点数 `0.5` 计算 MSE 损失并反向传播？**  
   *解析*：正则解析出浮点数这一步是离散、不可微的，已经脱离了神经网络计算图。TEMPO 的学习对象是**生成这段数值字符串的 Token 概率**，通过 `r_j^V = -|v_j - \bar q|` 与裁剪 Policy Gradient 来更新策略权重。
3. **从 `ReplayStore` 恢复一个非终局起点时，能不能只把保存的旧聊天文本塞回模型，而跳过重放环境动作？**  
   *解析*：**不能**。文本历史与真实环境状态是两本账；跳过环境动作重放会让上下文与真实物理状态脱节，后续所有动作都在一个不存在的状态上执行。
4. **日志里 `tempo/endpoint_value` 一直非常平稳地停在 `0.5`，能否说明 Critic 已经学得很准？**  
   *解析*：**不能**。本地实现在段末全部 Critic 回复都解析失败时会回退到默认 `0.5`；必须先看 `tempo/critic_parse_failures` 确认解析率健康，再用独立评测验证估值误差。

---

<!-- NAV:BOTTOM:BEGIN -->
[← 上一章：13 AgentOPSD：自教师辅助的轮次信用](../13-agentopsd/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/04-long-horizon.md) · [下一章：15 Harness-RL：调用记录与参数分区 →](../15-harness-rl/TUTORIAL.md)
<!-- NAV:BOTTOM:END -->
