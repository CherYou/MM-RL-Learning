# 16｜TD3：确定性策略与双 Q 稳定化

<!-- NAV:TOP:BEGIN -->
[← 上一章：15 Harness-RL：调用记录与参数分区](../15-harness-rl/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/05-control-offline.md) · [下一章：17 SAC：随机策略与最大熵目标 →](../17-sac/TUTORIAL.md)
<!-- NAV:TOP:END -->

[学习路线](../docs/LEARNING_PATH.md) · [FOUNDATIONS：MDP/Q/回放](../01-foundations/FOUNDATIONS.md#foundations-map) · [SAC（可对照）](../17-sac/TUTORIAL.md) · [运行说明](README.md)

**本章默认教学入口：PyTorch embodied（真实 MuJoCo `FetchReach-v4` 机械臂）。** 建议先读 [FOUNDATIONS](../01-foundations/FOUNDATIONS.md) 复习 MDP、Q 函数与经验回放；先看 DDPG 的确定性策略思路，再看 TD3 给它加了哪三项稳定机制。

**本章学习任务：** 理解连续控制任务为什么无法像离散词表一样枚举动作概率；掌握 TD3（Twin Delayed Deep Deterministic Policy Gradient，[原论文](https://arxiv.org/abs/1802.09477) · [Spinning Up 指南](https://spinningup.openai.com/en/latest/algorithms/td3.html)）应对 Actor-Critic 价值高估与误差放大的三把钥匙——**目标动作平滑、双 Critic 取小、延迟 Actor 与目标网络软更新**；分清“探索噪声 vs 目标平滑噪声”以及“环境步数 vs Critic 更新次数”，并顺着 `embodied/agents.py` 走通完整 PyTorch 实现。

---

从本章起，我们进入「连续控制与离线强化学习」篇。与前面十几章在离散词表上输出 Token 不同，在 `FetchReach-v4` 机械臂控制中，策略输入是 10 维机械观察 + 3 维目标坐标（共 13 维），输出则是 **4 维连续归一化动作向量**（范围 `[-1, 1]`）。

![TD3 的双 critic、延迟更新和目标平滑](../docs/assets/algorithms/td3.png)

图中的双表盘代表两个独立初始化的 Critic 价值网络，用来压制单一价值估计在连续动作空间里的偶然高估尖峰。

---

## 1. 架构对比：SAC vs TD3 vs LLM GRPO

先用一张总表把连续控制（TD3 / SAC）与前面刚学完的语言模型 RL（GRPO）拉通对比：

| 机制维度 | SAC（第 17 章，随机软策略） | TD3（本章，确定性策略） | LLM GRPO（第 03 章） |
| :--- | :--- | :--- | :--- |
| **Actor 输出** | 随机高斯密度 + `tanh` 压缩 | **确定性动作** $`a = \mu_\theta(s)`$ + 外部探索噪声 | 离散词表 Token 概率分布 |
| **熵正则目标** | 有（自动温度 $`\alpha`$） | **无**（靠外部噪声探索与平滑稳态） | 通常无（或加参考 KL） |
| **Critic 结构** | 双 Q 取小 | **双 Q 取小 + 目标动作平滑** | 无学习式 Critic（用组内优势） |
| **Actor 更新节奏** | 通常每步更新 | **延迟更新**：每 $`K`$ 次 Critic 后更新一次 | 每次策略更新步 |
| **梯度反传路径** | 重参数化采样 | **$`\partial Q / \partial a`$ 链式直连 $`\mu_\theta`$** | 重新打分 `logprob` 比率 |

---

## 2. 从 DDPG 切入：一个高估尖峰怎样把策略带偏？

**DDPG（Deep Deterministic Policy Gradient）**直接用神经网络 $`a = \mu_\theta(s)`$ 吐出连续动作向量，同时训练一个对动作可导的评论家 $`Q_\phi(s, a)`$ 估计长期回报。Actor 的目标就是把动作往让 Critic 打分更高的方向推，借助链式法则直接反传梯度（无需对物理引擎求导，也不涉及离散 `logprob` 比率）：

```math
\nabla_\theta Q_\phi\bigl(s, \mu_\theta(s)\bigr)
= \left.\nabla_a Q_\phi(s, a)\right|_{a = \mu_\theta(s)} \cdot \nabla_\theta \mu_\theta(s)
```

但 DDPG 有一个极其危险的正反馈失稳回路：
1. 假设 Critic 在动作 `a = 0.42` 附近因为采样稀疏，偶然拟合出了一座虚假的**高估尖峰**；
2. Actor 的天职就是寻找让 $`Q`$ 最大的动作，于是会迅速钻进 `0.42` 这个误差尖峰；
3. 下一次 Bellman Bootstrap 计算标签时又会引用这个虚高估值，导致误差滚雪球式放大、策略崩溃。

TD3 不靠增加熵项，而是从**标签构造**与**更新节奏**上精准堵住了这条正反馈链。

---

## 3. TD3 三大稳定积木与公式

### 积木一：目标动作平滑（Target Policy Smoothing）
在构造 Critic 目标标签时，给慢速目标 Actor $`\mu_{\bar\theta}(s')`$ 的输出叠加有界截断高斯噪声，避免标签过度依赖单一极窄尖峰：

```math
\epsilon \sim \mathcal{N}(0, \sigma^2 I), \qquad
\tilde a' = \mathrm{clip}\Bigl(\mu_{\bar\theta}(s') + \mathrm{clip}(\epsilon, -c, c),\; -1,\; 1\Bigr)
```

本地默认 `target_noise` $`\sigma = 0.2`$、`noise_clip` $`c = 0.5`$。每次更新只采一个扰动，靠多步随机抽样在动作邻域内平滑价值面。

### 积木二：双 Critic 取小（Clipped Double Q-Learning）
维护两套**结构相同、但初始化与权重完全独立**的 Critic 网络 $`Q_{\phi_1}, Q_{\phi_2}`$ 及其慢速目标副本 $`Q_{\bar\phi_1}, Q_{\bar\phi_2}`$，构造 Bellman 标签时取两者较小值：

```math
y = r + \gamma(1 - d)\min\Bigl(Q_{\bar\phi_1}(s', \tilde a'),\; Q_{\bar\phi_2}(s', \tilde a')\Bigr)
```

```math
L_Q(\phi_1, \phi_2) = \mathbb{E}_{(s,a,r,s',d)\sim\mathcal{B}}\Bigl[\bigl(Q_{\phi_1}(s, a) - y\bigr)^2 + \bigl(Q_{\phi_2}(s, a) - y\bigr)^2\Bigr]
```

其中 $`\gamma`$ 为折扣因子（[config.yaml](config.yaml) 默认 `0.98`），$`d \in \{0, 1\}`$ 仅在**真正终止（`terminated`）**时为 1，超时截断（`truncated`）不清零 bootstrap。

### 积木三：延迟 Actor 更新与 Polyak 软更新（Delayed Policy Updates）
每执行 $`K`$（`policy_delay = 2`）次 Critic 更新，才更新一次 Actor（**仅最大化第一个 Critic $`Q_{\phi_1}`$**），并同步用 Polyak 软更新（`tau = 0.005`）把 Actor 与双 Critic 目标副本向当前权重缓慢挪动：

```math
L_\pi(\theta) = -\mathbb{E}_{s\sim\mathcal{B}}\Bigl[Q_{\phi_1}\bigl(s, \mu_\theta(s)\bigr)\Bigr], \qquad
\bar\theta \leftarrow (1 - \tau)\bar\theta + \tau\theta, \quad
\bar\phi_i \leftarrow (1 - \tau)\bar\phi_i + \tau\phi_i
```

延迟更新的节拍表（$`K = 2`$）：

| Critic 更新次数 `updates` | Critic 更新？ | Actor 更新？ | Actor + 双 Critic 目标网络软更新？ |
| :---: | :---: | :---: | :---: |
| `1` | 是 | 否 | 否 |
| `2` | 是 | **是** | **是** |
| `3` | 是 | 否 | 否 |
| `4` | 是 | **是** | **是** |

> [!TIP]
> 验证第 1 步 Actor 确实没更新时，不要只检查 `.grad == 0`，应直接比较更新前后的**参数数值差**（参见 [test_embodied.py](../tests/test_embodied.py)）。

---

## 4. 全链路手算：三组核心场景追踪

### 场景一：双 Q 取小如何拦截价值高估
设即时奖励 $`r = -1`$、折扣 $`\gamma = 0.9`$、未终止 $`d = 0`$，平滑目标动作 $`\tilde a'`$ 经两个目标 Critic 打分得到 **`5.0`** 和 **`8.0`**：
* **TD3 双 Q 取小**：$`y = -1 + 0.9 \times \min(5.0, 8.0) = -1 + 4.5 = \mathbf{3.5}`$；
* **若误用较高的 `8.0`**：$`y_{over} = -1 + 0.9 \times 8.0 = \mathbf{6.2}`$——单步就凭空多出 **`+2.7`** 的高估误差！

取小虽然可能引入轻微低估，但它精准压制了 Actor 最容易钻空子的**正向高估方向**。

### 场景二：目标动作平滑的“两次裁剪”顺序
设目标 Actor 输出 $`\mu_{\bar\theta}(s') = 0.9`$，采到高斯噪声 $`\epsilon = +0.4`$，噪声截断界 $`c = 0.2`$：
1. **先截断噪声**：$`\mathrm{clip}(0.4, -0.2, 0.2) = \mathbf{0.2}`$；
2. **相加后再截断动作**：$`\mathrm{clip}(0.9 + 0.2, -1, 1) = \mathrm{clip}(1.1, -1, 1) = \mathbf{1.0}`$。

注意顺序绝对不能倒过来（如果先截动作再无界加噪声，会直接超出机械臂 `[-1, 1]` 合法动作范围）。

### 场景三：分清两种噪声与两种时间轴
初学者调参最常混淆以下两组概念：
* **两种噪声**：
  * `exploration_noise = 0.1`：加在当前 Actor 输出上，**仅用于与 MuJoCo 环境交互采样**以探索新状态；
  * `target_noise = 0.2` / `noise_clip = 0.5`：**仅用于训练期计算 Critic 目标标签**，绝不送进环境；
  * **评测阶段**：两种噪声**全部关闭**，直接执行确定性动作 $`\mu_\theta(s)`$。
* **两种时间轴**：
  * `steps` 是环境交互步数（正式配置 `5000`，前 `warmup_steps = 1000` 步纯随机采集、不更新网络）；
  * `Agent.updates` 是 Critic 更新次数，`policy_delay = 2` 按 `Agent.updates % 2 == 0` 触发，而不是无条件按环境步数取模。

---

## 5. 顺着真实代码读一遍

| 文件位置 | 核心函数 / 类 | 职责与阅读重点 |
| :--- | :--- | :--- |
| [embodied/networks.py](../src/agentic_rl/embodied/networks.py) | `DeterministicPolicy` · `TwinQ` | MLP + `tanh` 输出归一化 4 维动作；两套独立 Q 网络及 `.minimum()` |
| [embodied/agents.py](../src/agentic_rl/embodied/agents.py) | `bellman_target` · `Agent.update_online` · `polyak` | 目标动作平滑、双 Q 取小、冻结 Critic 权重反传 Actor、延迟软更新 |
| [embodied/runner.py](../src/agentic_rl/embodied/runner.py) | `train` | 随机预热、带探索噪声采集、Replay 抽样、检查点重载一致性校验 |
| [tests/test_embodied.py](../tests/test_embodied.py) | TD3 单元测试 | 断言第 1 步仅改 Critic、第 2 步才改 Actor 与目标副本 |

### 核心代码片段 1：目标动作平滑与双 Q 取小（[agents.py](../src/agentic_rl/embodied/agents.py)）
```python
with torch.no_grad():
    noise = torch.randn_like(actions) * self.config.get("target_noise", 0.2)
    noise = noise.clamp(-self.config.get("noise_clip", 0.5), self.config.get("noise_clip", 0.5))
    next_actions = (self.target_actor(following) + noise).clamp(-1, 1)
    values = self.target_critic.minimum(following, next_actions)
    target = bellman_target(rewards, terminated, values, self.discount)
```

### 核心代码片段 2：延迟 Actor 更新与冻结 Critic 权重保 `dQ/da`（[agents.py](../src/agentic_rl/embodied/agents.py)）
```python
actor_due = stochastic or self.updates % self.config.get("policy_delay", 2) == 0
if actor_due:
    # 关键：冻结 Q 网络参数避免浪费梯度计算，同时保留 dQ/da 链式回传给 Actor！
    self.critic.requires_grad_(False)
    actor_loss = -self.critic(states, self.actor(states))[0].mean()  # 明确使用第一个 Q
    metrics["loss/actor"] = self.optimize("actor", actor_loss)
    self.critic.requires_grad_(True)
    polyak(self.critic, self.target_critic, self.tau)
    polyak(self.actor, self.target_actor, self.tau)
```

---

## 6. 动手实验与校验命令

环境安装见 [16-td3/README.md](README.md) 与 [EMBODIED.md](../docs/EMBODIED.md)，在仓库根目录直接运行真实 `FetchReach-v4` 物理仿真（纯 CPU 即可，无需图形界面）：

```bash
# 1. CPU 短实验（300 环境步，64 隐藏维，自动校验检查点重载一致性）
.venv/bin/python 16-td3/train.py --smoke --output runs/my-td3-smoke

# 2. 独立确定性评测（固定评估种子，无噪声）
.venv/bin/python 16-td3/eval.py --checkpoint runs/my-td3-smoke/checkpoint-final --episodes 10 --seed 20000

# 3. 正式默认配置（5000 环境步，含 1000 步随机预热，128 隐藏维）
.venv/bin/python 16-td3/train.py --output runs/my-td3-full
```

看日志时重点核对：预热结束后 `train/actor_updated` 的区间均值应贴近 `0.5`；评测时注意区分“episode 内曾到达目标”与“最后一步仍在目标内”两项成功率，不要混为一谈。

---

## 7. 实战四大陷阱

1. **陷阱一：把回合超时（`truncated`）误当成真正终止（`terminated`）清零 bootstrap**  
   FetchReach 达到最大步数超时只是环境时间界限，并非吸收态；按本仓库 `bellman_target` 约定，仅在 `terminated` 时清零未来价值。
2. **陷阱二：把 `target_noise` 或 `exploration_noise` 带进评测阶段**  
   目标平滑噪声只属于训练标签计算，探索噪声只属于交互采集；评测确定性策略时两者都必须关闭。
3. **陷阱三：看到 `loss/critic` 非常小就以为机械臂已经学会了**  
   在稀疏奖励（大多步都是 `-1`）下，Critic 很容易迅速拟合出一条平庸的常数负值曲线、`loss/critic` 极低，但策略根本没碰到过目标。务必以独立评测成功率为准。
4. **陷阱四：把两个 Critic 误写成同一个网络调用两次**  
   若不独立初始化两套参数，双 Q 取小将彻底退化回单 Q DDPG。

---

## 8. 复习精要速查卡（Cheat Sheet）

| 核心术语 / 机制 | 数学定义 / 默认配置 | 核心算法与工程意义 | 代码位置 |
| :--- | :--- | :--- | :--- |
| **确定性策略梯度** | $`\nabla_\theta Q(s, \mu_\theta(s)) = \nabla_a Q \cdot \nabla_\theta \mu_\theta`$ | 连续动作空间直接沿 $`\partial Q / \partial a`$ 移动，无需离散 `logprob` | `agents.py -> update_online` |
| **目标动作平滑** | $`\tilde a' = \mathrm{clip}(\mu_{\bar\theta}(s') + \mathrm{clip}(\epsilon, -0.5, 0.5), -1, 1)`$ | 平滑动作邻域价值，防 Actor 钻进孤立误差尖峰 | `target_noise=0.2, noise_clip=0.5` |
| **双 Q 取小** | $`y = r + \gamma(1-d)\min(Q_{\bar\phi_1}, Q_{\bar\phi_2})`$ | 压制正向高估误差在 Bellman bootstrap 中滚雪球 | `TwinQ.minimum()` |
| **延迟更新 + Polyak** | 每 `policy_delay = 2` 步更新 Actor（用 $`Q_1`$）并软更新目标（`\tau = 0.005`） | 让 Critic 先收敛平稳，再移动策略与目标副本 | `agents.py -> polyak` |
| **两类噪声隔离** | `exploration_noise=0.1`（交互）vs `target_noise=0.2`（标签） | 评测时两者皆关闭，互不混用 | `Agent.act` · `update_online` |

---

## 9. 新手自测：你能讲清楚这些原理吗？

在进入下一章（[17 SAC](../17-sac/TUTORIAL.md)：随机最大熵策略）或对比 [18 HER](../18-her/TUTORIAL.md)（保留 TD3 更新、只改回放目标）之前，先不看解析检验以下四个问题：

1. **当 `policy_delay` $`K = 2`$ 时，第 5 次 Critic 更新会更新 Actor 吗？**  
   *解析*：**不更新**。`5 % 2 != 0`，要等到第 6 次 Critic 更新时才更新 Actor 并同步软更新目标网络。
2. **TD3 的 Actor Loss 是用两个 Critic 的平均值或最小值吗？**  
   *解析*：**都不是，本实现明确使用第一个 Critic $`Q_{\phi_1}`$**（`self.critic(states, self.actor(states))[0]`）；不要从 Target 的 `min` 写法误推 Actor Loss 的写法。
3. **在独立评测机械臂策略时，应该添加 `target_noise`（目标平滑噪声）吗？**  
   *解析*：**不添加**。目标动作平滑仅用于训练期构造 Critic 的 Bellman 标签，评估时直接输出确定性动作 $`\mu_\theta(s)`$。
4. **在 FetchReach 中，一个 Episode 因为步数超时（`truncated`）而结束，是否要把该步 transition 的 bootstrap 未来价值清零？**  
   *解析*：**不清零**。超时只是人为的时间边界而非吸收态，本仓库 `bellman_target` 仅在真正终止（`terminated = 1`）时将未来价值清零。

---

<!-- NAV:BOTTOM:BEGIN -->
[← 上一章：15 Harness-RL：调用记录与参数分区](../15-harness-rl/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/05-control-offline.md) · [下一章：17 SAC：随机策略与最大熵目标 →](../17-sac/TUTORIAL.md)
<!-- NAV:BOTTOM:END -->
