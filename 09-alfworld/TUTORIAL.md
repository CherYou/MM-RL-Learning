# 09｜ALFWorld：有状态环境中的策略学习

<!-- NAV:TOP:BEGIN -->
[← 上一章：08 ReTool：真实执行与工具决策](../08-retool/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/02-tools-multimodal.md) · [下一章：10 Vision-GRPO：图像条件下的策略学习 →](../10-vision-grpo/TUTORIAL.md)
<!-- NAV:TOP:END -->

[学习路线](../docs/LEARNING_PATH.md) · [GRPO 基础](../03-grpo/TUTORIAL.md) · [MDP 与 POMDP 基础](../01-foundations/FOUNDATIONS.md) · [运行入口](README.md)

**本章默认教学后端：verl（`verl.yaml`）。** 请先牢记：**ALFWorld 是一个有状态的交互环境，而不是一种新的 Loss**；策略更新仍可沿用 GRPO 型组内优势与观察掩码。

**本章学习任务：** 理解从“无状态工具调用（Search-R1 / ReTool）”迈向“有状态部分可观测环境（POMDP）”的本质跃迁；分清**环境状态账本**与**模型聊天历史**两本账，严格区分 `done` 与 `won`，掌握同题多轨迹并行采样必须隔离环境实例的工程铁律，并读懂本仓库 ALFWorld 适配器与 `agent_rollout` 的协作链路。

---

在前两章中，无论是检索文档还是执行一段数值 Python，工具本身都没有持久化世界状态——你查完一篇文章，书架上的书不会凭空消失。但在家庭任务环境 ALFWorld（[原论文](https://arxiv.org/abs/2010.03768)）中，模型需要完成“把苹果放进冰箱”这类多步具身任务：每一次“打开柜子”或“拿起苹果”都会**真实改变世界状态**。

![机器人从有限观察中寻找物体，执行动作，再读取变化后的场景](../docs/assets/algorithms/alfworld.png)

插图用于直观理解家庭具身任务。本仓库实际接入的是官方 ALFWorld + TextWorld 的**文字交互接口**，并未由该插图驱动视觉控制；也不要把文字环境的任务成功率直接等同于真实物理机器人的成功率。

---

## 1. 架构对比：基础 GRPO vs 无状态工具 vs 有状态环境

| 机制维度 | 基础 GRPO（第 03 章） | Search-R1 / ReTool（第 07–08 章） | ALFWorld（本章） |
| :--- | :--- | :--- | :--- |
| **经历来源** | 模型单次连续生成 | 多轮查询/代码与无状态工具返回 | **环境 `reset / step` 的长程多轮交互** |
| **外部世界状态** | 无外部状态 | 基本无持久化状态 | **真实环境状态随每个动作持续演进** |
| **并行组采样** | 同题独立生成 $`G`$ 份文本 | 同题并发调只读检索/独立沙箱 | **每条候选轨迹必须拥有各自独立的 `env` 实例** |
| **成功判定** | 终局答案匹配 | 终局答案匹配 | **环境内部 `won` 标志**（严格区分 `done` 与 `won`） |
| **训练 Mask** | 回答 Token = `1` | 模型动作 = `1`，工具输出 = `0` | **模型 `<action>` 文本 = `1`，环境观察与可用动作列表 = `0`** |

---

## 2. 环境状态账本 vs 模型聊天历史（两本账绝不能混）

初学者接入交互环境时最容易犯的错误，是以为“把聊天记录存下来，就等于保存了环境状态”。实际上，系统里同时存在**两本完全不同的账**：

| 状态维度 | 环境状态账本（真实世界真相） | 模型聊天历史（上下文文本） |
| :--- | :--- | :--- |
| **手中物体** | 环境内部状态：`apple in hand` | 仅当某轮观察文字写明时模型才得知 |
| **容器开合** | 环境内部状态：`fridge open` | 模型只能靠记忆历史上下文去推断 |
| **任务是否完成** | 环境内部标志 `won = True` | 模型自己在回复里写“任务已完成”**完全无效** |
| **并行多条候选** | **必须各自初始化独立 `env`** | 仅拷贝初始聊天文本而不重置环境会引发状态串扰 |

先明确四个高频交互术语：
* **Episode（回合）**：从环境 `reset()` 创建初始状态开始，到任务成功、失败终局或预算耗尽为止的完整过程；
* **Reset / Step**：`reset()` 重置并给出初始观察与任务目标，`step(action)` 执行动作并返回新观察、奖励、结束标志与成功标志；
* **Observation（观察）**：环境允许智能体看到的局部文字描述，**不等于完整内部状态**；
* **Admissible Actions（可用动作）**：当前状态下环境合法接受的动作提示清单，**但不保证其中每个动作都有助于完成任务**。

---

## 3. 从 MDP 到部分可观测历史（POMDP）与终止方式

### 3.1 为什么模型必须依赖历史（POMDP 视角）
在 **MDP（马尔可夫决策过程）** 中，当前状态 $`s_k`$ 包含做出最优决策所需的全部信息；但在 ALFWorld 这类 **POMDP（部分可观测马尔可夫决策过程）** 中，真实物理状态 $`s_k`$（每个物体在哪个抽屉、门是否开着）隐藏在环境内部，智能体每轮只能读到局部观察 $`o_k`$。

例如任务是“把苹果放进冰箱”，初始观察只告诉你厨房里有柜子和冰箱，并未透露苹果藏在哪个柜子里。模型必须先执行 `<action>open cabinet 1</action>` 才能看到里面的苹果——**开柜子本身没有成功奖励，却既改变了物理世界（柜门开了），又带来了关键信息（发现了苹果）**。

因此策略必须以累积的完整交互历史 $`h_k = (o_0, a_0, o_1, \ldots, o_k)`$ 为条件输出文本动作：

```math
a_k \sim \pi_\theta(\cdot \mid h_k), \qquad
s_{k+1} \sim P(\cdot \mid s_k, a_k), \qquad
o_{k+1} \sim O(\cdot \mid s_{k+1})
```

其中 $`P`$ 是环境状态转移规则，$`O`$ 是观察发射函数，两者均不含策略参数 $`\theta`$。更多基础定义见 [FOUNDATIONS.md](../01-foundations/FOUNDATIONS.md)。

### 3.2 一个回合的四种停止方式（严防把 `done` 当成 `won`）
在代码和日志中，必须把“回合结束了”和“任务成功了”彻底拆开：

| 停止情形 | 真实含义 | 是否记为任务成功（`reward = 1`） |
| :--- | :--- | :---: |
| **环境 `won = True`** | 环境状态机判定目标条件已达成 | **是** |
| **环境 `done = True` 但 `won = False`** | 回合因环境步数上限或失败终局结束 | **否** |
| **达到 `max_turns`（默认 50）** | 训练循环的交互轮数预算耗尽 | **否** |
| **达到 `max_context_tokens`（默认 4096）** | 上下文窗口装不下新观察与动作 | **否** |

---

## 4. 稀疏终局奖励下的 GRPO 更新

环境负责执行动作并判定 `won`，学习层则复用第 03 章的 GRPO：针对同一道游戏，初始化 $`G`$ 份**彼此独立的环境实例**，跑出 $`G`$ 条完整轨迹并获得终局奖励 $`R_i \in \{0, 1\}`$（由环境 `won` 转换而来）。在同题组内计算标准化优势：

```math
A_i = \frac{R_i - \bar R}{\sigma_R + 10^{-4}}
```

随后仅对模型自己生成的动作文本位置置 $`m_{i,t} = 1`$（所有环境观察与 `admissible actions` 提示均置 $`m_{i,t} = 0`$），代入序列平均裁剪损失：

```math
L_{ALFWorld}(\theta) = -\frac{1}{B}\sum_{i=1}^{B} \frac{1}{T_i}\sum_{t} m_{i,t} \min\left(r_{i,t} A_i,\; \mathrm{clip}(r_{i,t}, 1-\epsilon_l, 1+\epsilon_h) A_i\right)
```

其中 $`T_i = \sum_t m_{i,t}`$ 只统计模型生成的动作 Token 数，$`r_{i,t} = \exp(\ell_{i,t} - \ell_{i,t}^{old})`$。

---

## 5. 全链路手算：三组核心场景追踪

### 场景一：两步状态一致性检查与“共享 Env 串扰”反例
* **最小状态校验**：追踪两步 transcript——第 1 步 `<action>open cabinet 1</action>` 返回“里面有苹果”；第 2 步 `<action>take apple 1 from cabinet 1</action>`。检查环境状态账本，此时内部必须记录 `apple in hand`；若没有更新，说明动作解析或环境 `step` 链路断开。
* **共享 Env 的灾难**：假设同题并行采样 2 条候选轨迹却误用了同一个环境实例。轨迹 0 执行 `take apple from table` 后苹果已被拿走；轨迹 1 紧接着在同一实例上起步时，桌子上已经没有苹果了！即使所有 `mask` 和 `old_logp` 全对，两条轨迹面对的已不是同一道题，组内比较彻底失去意义。

### 场景二：稀疏成功组 `R = [1, 0, 0, 0]` 的组优势与信用分配局限
家庭多步任务通常奖励稀疏，经常出现 4 条独立轨迹里仅有 1 条误打误撞成功（$`R = [1, 0, 0, 0]`$）：
1. **组均值**：$`\bar R = 1 / 4 = 0.25`$；
2. **总体标准差**：$`\sigma_R = \sqrt{\frac{1}{4}\left[(0.75)^2 + 3\times(-0.25)^2\right]} = \sqrt{0.1875} \approx 0.4330`$；
3. **标准化组优势**（分母 $`\sigma_R + 10^{-4} \approx 0.4331`$）：
   * 成功轨迹 0：$`A_0 = +0.75 / 0.4331 \approx \mathbf{+1.7317}`$；
   * 失败轨迹 1、2、3：$`A_{1,2,3} = -0.25 / 0.4331 \approx \mathbf{-0.5772}`$。

**关键局限**：哪怕成功轨迹 0 前三步连续输出了 3 次无效动作（`Nothing happens.`）才走上正轨，纯终局 GRPO 依然会把 `+1.7317` 广播给该轨迹的所有动作 Token（包括那三次无效动作）；反过来，失败轨迹里正确的“开柜子找苹果”步骤也会吃下 `-0.5772`。这正是后续 [13 AgentOPSD](../13-agentopsd/TUTORIAL.md)（轮次级信用分配）与 [14 TEMPO](../14-tempo/TUTORIAL.md)（状态重放与分支探索）要解决的核心痛点。

### 场景三：长程交互的上下文预算账
看本章 [config.yaml](config.yaml) 的配置：`max_new_tokens: 96`、`max_turns: 50`。若每轮模型生成约 20 Token 动作，而环境返回的观察 + 可行动作列表占约 80 Token，则每轮消耗约 100 Token——运行到第 40 轮左右就会逼近 `max_context_tokens = 4096` 并触发 `context_limit` 提前终止。因此长程环境里不仅要看步数，还要盯紧上下文长度与精简观察格式。

---

## 6. 顺着真实代码读一遍

按“游戏清单 → 环境包装 → 多轮交互 → 生命周期回收”四层读代码：

| 文件位置 | 核心函数 / 类 | 职责与阅读重点 |
| :--- | :--- | :--- |
| [src/agentic_rl/alfworld_data.py](../src/agentic_rl/alfworld_data.py) | `GameExample` 等 | 管理 `train / valid_seen / valid_unseen` 游戏清单，确保 `game_id` 不跨划分泄漏 |
| [src/agentic_rl/alfworld_env.py](../src/agentic_rl/alfworld_env.py) | `EnvironmentState` · `EnvironmentStep` · `ALFWorldGroup` | 将同一 `game.tw-pddl` 实例化为独立 TextWorld 环境，显式拆开 `done` 与 `won` 字段 |
| [src/agentic_rl/environments.py](../src/agentic_rl/environments.py) | `make_household` · `ToyHousehold` · `ALFWorld` | 根据配置选择真实 ALFWorld 或显式命名的 CPU `ToyHousehold`（永不伪报为真实 ALFWorld） |
| [src/agentic_rl/rollout.py](../src/agentic_rl/rollout.py) | `agent_rollout` | 提取 `<action>`、规范化文本、推进 `env.step`、记录 `invalid_actions` 并在 `finally` 关闭环境 |

### 核心代码片段 1：动作提取、无效计数与环境回收（[rollout.py](../src/agentic_rl/rollout.py)）
```python
env = make_household(config, row)
try:
    ...
    for turn in range(turn_limit or config["max_turns"]):
        out = policy.generate(ids, config["max_new_tokens"], greedy=greedy)
        text = policy.tokenizer.decode(out, skip_special_tokens=True)
        ids.extend(out)
        mask.extend([1.0] * len(out))                      # 仅模型动作 mask = 1

        parsed_action = extract_tag(text, "action")
        invalid_actions += parsed_action is None            # 格式失败显式计入诊断
        action = canonical_action(parsed_action or "invalid action")
        observation, r, done = env.step(action)
        actions.append(action)
        observations.append(observation)
        total_reward = max(total_reward, r)
        if done:
            stop_reason = "terminal"
            break
        obs_ids = policy.encode("\n<observation>" + observation + "</observation>\nAssistant: ")
        ids.extend(obs_ids)
        mask.extend([0.0] * len(obs_ids))                  # 环境观察与模板 mask = 0
finally:
    if env:
        env.close()                                        # 防止并发环境句柄泄漏或污染
```

### 核心代码片段 2：`EnvironmentStep` 中 `done` 与 `won` 的严格分离（[alfworld_env.py](../src/agentic_rl/alfworld_env.py)）
```python
@dataclass(frozen=True)
class EnvironmentStep:
    observation: str
    score: float
    done: bool
    won: bool
    admissible: bool
    admissible_actions: tuple[str, ...]
```
每一步都清晰携带 `done`、`won` 与 `admissible`，既方便区分“超时停止”与“真正通关”，也方便统计合法动作率。

---

## 7. 动手实验与校验命令

先用 `--smoke`（显式 `ToyHousehold` 环境）验证交互、掩码与独立回收链路，再在真实 TextWorld 的 `valid_seen` 与 `valid_unseen` 上做正式评估：

```bash
# 激活环境
source .venv/bin/activate

# 1. 默认教学入口：运行 ALFWorld 的 verl 路径（--smoke 使用显式 toy 环境）
.venv/bin/arl train 09-alfworld/verl.yaml --smoke --verl-workers 2

# 2. 等价薄入口
python 09-alfworld/train.py --smoke

# 3. 原生逐行对照路径（可在 trajectories.jsonl 查看 actions、observations 与 mask）
python 09-alfworld/train.py --smoke --backend native

# 4. 独立评测（默认使用 config.yaml 中的 eval-unseen.jsonl，把 RUN_NAME 替换为实际目录名）
RUN_DIR="runs/RUN_NAME"
python 09-alfworld/eval.py --checkpoint "$RUN_DIR/checkpoint-final" --limit 32
```

正式实验请同时记录四项指标：**`valid_seen / valid_unseen` 成功率、合法动作率、平均交互步数、以及失败轨迹的 `stop_reason` 分布**。

---

## 8. 实战四大陷阱

1. **陷阱一：同组多条候选共享同一个环境实例**  
   第 1 条轨迹改变了房间物体状态，导致后续候选起点不一致，组内相对比较彻底失效。
2. **陷阱二：把 `done = True` 或模型自称“完成”当成任务成功**  
   任务是否通关只能以环境状态机的 `won = True` 为准，绝不能采信模型口头宣称或超时结束标志。
3. **陷阱三：只在训练游戏上换采样种子当评测**  
   家庭任务极易背诵固定房间布局；必须像 [config.yaml](config.yaml) 那样在隔离的 `eval-unseen.jsonl` 上检验真正的泛化决策能力。
4. **陷阱四：模型反复搜同一个空柜子时盲目调裁剪超参**  
   重复探索空容器通常是**历史上下文截断、观察缺失或状态记忆不足**导致的；应先并排打印环境状态账本与模型输入文本，定位从哪一轮开始错位，而不是一上来就改 `clip_high` 或学习率。

---

## 9. 复习精要速查卡（Cheat Sheet）

| 核心术语 / 机制 | 数学定义 / 工程约定 | 核心算法与工程意义 | 代码位置 |
| :--- | :--- | :--- | :--- |
| **POMDP 历史策略** | $`a_k \sim \pi_\theta(\cdot \mid h_k)`$ | 观察不等于完整状态，模型需依赖交互历史推断隐藏状态 | `rollout.py -> agent_rollout` |
| **环境状态账本** | 独立 `env` 实例维护真实物理状态 | 聊天记录 ≠ 环境状态；每条并行候选必须独立 `reset()` | `alfworld_env.py -> ALFWorldGroup` |
| **`done` vs `won`** | `done` 表示回合结束，`won` 表示通关 | 杜绝把超时或失败终局误记为 `reward = 1` | `alfworld_env.py -> EnvironmentStep` |
| **动作与观察 Mask** | `<action>` 文本 `mask = 1`，观察 `mask = 0` | 只对智能体发出的动作求策略梯度，隔离环境文本 | `rollout.py` · `algorithms.py` |
| **长程信用局限** | 终局 `won` 经 GRPO 广播给整条轨迹 | 成功轨迹里的无效动作也会被连带正向激励，需后续方法细化 | [AgentOPSD](../13-agentopsd/TUTORIAL.md) · [TEMPO](../14-tempo/TUTORIAL.md) |

---

## 10. 新手自测：你能讲清楚这些原理吗？

在进入下一章（10 Vision-GRPO：多模态图像条件下的策略学习）之前，先不看解析检验以下四个问题：

1. **同一道任务里，模型先执行了 3 次无效动作，随后顺利完成任务拿到 `won = True`。纯终局 GRPO 会自动惩罚前 3 次无效动作吗？**  
   *解析*：**不会**。纯终局 GRPO 只有一个整轨标量优势 $`A_i \gt 0`$，会一视同仁地广播给该轨迹上的全部动作 Token；要精细区分有效步与无效步，需要引入过程/长度惩罚，或使用 [AgentOPSD](../13-agentopsd/TUTORIAL.md) / [TEMPO](../14-tempo/TUTORIAL.md) 等细粒度信用分配方法。
2. **模型在回复文字里自信地写着“我已经把苹果放进冰箱，任务完成！”，但并没有发出对应的合法 `<action>`，任务算完成吗？**  
   *解析*：**不算**。任务是否成功完全由环境状态账本的 `won` 标志决定，模型嘴上自称完成无法改变环境物理状态。
3. **把一份旧的聊天记录重新加载进模型上下文，环境里的柜门开合状态和手中苹果会自动恢复到那一刻吗？**  
   *解析*：**不会**。文本历史与环境内部状态是两本独立的账，恢复聊天记录绝不会自动恢复 TextWorld 引擎的物理状态，必须分别同步重放或重建环境状态（详见第 14 章 TEMPO）。
4. **如果在评测中发现模型反复打开同一个已经查过的空柜子，排查第一步应该去改 PPO/GRPO 的裁剪系数吗？**  
   *解析*：**不应该**。重复搜索空容器的首要怀疑对象是历史管理（如上下文截断丢掉了早期观察）或部分可观测性下的记忆能力，应先并排核对环境真实状态与模型实际读到的上下文文本。

---

**延伸资料：** 方法背景见 [ALFWorld 原论文](https://arxiv.org/abs/2010.03768)。本章的苹果故事用于直观解释状态与观察的分离，并非论文轨迹转载或仓库正式评测分数；后续可衔接 [13 AgentOPSD](../13-agentopsd/TUTORIAL.md) 与 [14 TEMPO](../14-tempo/TUTORIAL.md) 深入长程信用分配与状态重放。

<!-- NAV:BOTTOM:BEGIN -->
[← 上一章：08 ReTool：真实执行与工具决策](../08-retool/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/02-tools-multimodal.md) · [下一章：10 Vision-GRPO：图像条件下的策略学习 →](../10-vision-grpo/TUTORIAL.md)
<!-- NAV:BOTTOM:END -->
