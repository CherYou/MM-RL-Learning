# 05｜GSPO：序列级比率与裁剪

<!-- NAV:TOP:BEGIN -->
[← 上一章：04 DAPO：动态采样、裁剪与长度处理](../04-dapo/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/01-policy-preference.md) · [下一章：06 DPO：从偏好对直接优化策略 →](../06-dpo/TUTORIAL.md)
<!-- NAV:TOP:END -->

[学习路线](../docs/BEGINNER_GUIDE.md) · [GRPO](../03-grpo/TUTORIAL.md) · [运行说明](README.md)

**本章学习任务：** 彻底理解 GSPO（Group Sequence Policy Optimization，组序列策略优化）为什么将重要性比率与裁剪从 **Token 级**提升到**序列级**；分清“长度归一化几何平均、算术平均、未归一化整段乘积”三种极易混淆的计算方式；掌握序列级裁剪目标对单个 Token 的精确梯度，并顺着 `trl` / `native` / `verl` 三后端源码核对张量形状与超小裁剪区间背后的数学原理。

---

如果奖励只告诉你“整段解答是对的”，更新时应该逐 Token 判断变化是否过大，还是让整段回答共享一个变化尺度？GSPO 选择后者。它延续了 GRPO 的同题分组与组内相对优势，但改变了**重要性权重和裁剪的粒度**。[GSPO 原论文](https://arxiv.org/abs/2507.18071)（Qwen 团队提出）给出了这一简洁而深刻的设计。

![逐 token 的多个局部尺度，与整条回答共享一个尺度和裁剪判断的对比](../docs/assets/algorithms/gspo.png)

图中的单个仪表表示**整条序列共享一个变化尺度与裁剪开关**，并不表示模型只在整句末尾预测一次。前向计算与梯度反向传播依然发生在每一个有效生成 Token 位置上。

---

## 1. 为什么奖励按回答给，裁剪却还要选择粒度？

GSPO 全称 **Group Sequence Policy Optimization（组序列策略优化）**。`Group` 仍指同题采样多条回答计算组内相对优势，`Sequence` 指以整条生成序列为单位衡量策略相对旧策略的偏离程度。它没有跳过自回归逐 Token 生成，也没有新增价值模型，真正改变的是**如何刻画一条回答偏离 `old policy` 的幅度**。

### 痛点一：奖励粒度与重要性采样粒度的错配
在可验证推理任务（RLVR）中，奖励 $`R_i`$ 是针对**整条回答**打出的；组内优势 $`\widehat{A}_i`$ 同样是序列级的。但在 GRPO 与 DAPO 中，重要性采样比率 $`r_{i,t}`$ 和 PPO 裁剪却是在**每个 Token 位置**独立执行的。这就导致了一个结构性错配：
* 同一条回答里，某些 Token 可能因为局部概率波动过大进入裁剪平台（梯度归零），另一些 Token 却仍在继续更新；
* 整条回答的语义是一个连贯整体，但梯度却被局部 Token 的噪声撕得支离破碎。

### 痛点二：长序列与 MoE 架构下的局部比率剧烈抖动
在大规模强化学习（尤其是混合专家 MoE 模型）中，微小的参数更新就可能改变某个 Token 的专家路由（Expert Routing），导致该位置上的单 Token 比率 $`r_{i,t}`$ 瞬间飙升或骤降。Token 级裁剪在面对高频局部噪声时容易引发训练不稳定甚至崩溃；而把整条回答的 log-ratio 先聚合到序列级，就能天然平滑掉单个位置的偶然抖动，让“序列级奖励”与“序列级更新尺度”保持一致。

> [!NOTE]
> **先分清三个绝不能混淆的量：**  
> 1. **任务分数 $`R_i`$**：评判这条回答本身对不对；  
> 2. **组内优势 $`\widehat{A}_i`$**：评判这条回答在同题一组里相对好不好；  
> 3. **序列比率 $`s_i`$**：衡量当前策略生成这条回答的概率相对采样旧策略变化了多少。  
> $`\widehat{A}_i`$ 与 $`s_i`$ 来源完全独立：**即使 $`s_i`$ 恰好等于 1，只要 $`\widehat{A}_i \neq 0`$，策略依然在正常学习！**

---

## 2. 架构对比：GRPO vs DAPO vs GSPO

很多初学者读完第 03～05 章容易把各种“平均”混为一谈。实际上，**平均 log-ratio**、**平均 token loss** 和 **平均 sequence loss** 是三个不同环节的操作：

| 机制维度 | GRPO（第 03 章） | DAPO（第 04 章） | GSPO（本章） |
| :--- | :--- | :--- | :--- |
| **重要性比率定义** | 逐 Token：$`r_{i,t} = \exp(\ell_{i,t} - \ell_{i,t}^{old})`$ | 逐 Token：$`r_{i,t} = \exp(\ell_{i,t} - \ell_{i,t}^{old})`$ | **整条序列几何平均**：$`s_i = \exp\left(\frac{1}{T_i}\sum_t m_{i,t}(\ell_{i,t}-\ell_{i,t}^{old})\right)`$ |
| **裁剪判断粒度** | 逐 Token 独立裁剪 | 逐 Token 独立非对称裁剪 | **整条序列统一裁剪**（要么全句保留，要么全句进裁剪平台） |
| **默认裁剪区间** | `[0.8, 1.2]`（$`\epsilon = 0.2`$） | `[0.8, 1.28]`（$`\epsilon_l=0.2, \epsilon_h=0.28`$） | **`[0.9997, 1.0004]`**（$`\epsilon_l=0.0003, \epsilon_h=0.0004`$） |
| **Loss 归约方式** | 序列级平均（先句内平均再跨句平均） | Token 级平均（全局有效 Token 求和均摊） | 序列级平均（每条回答作为一个裁剪单元求平均） |
| **核心解决的问题** | 去掉 Critic 价值网络 | 退化组、熵坍塌、长短权重失衡、截断噪声 | **奖励与裁剪粒度错配、局部比率高方差与 MoE 路由抖动** |
| **本仓库默认后端** | TRL `GRPOTrainer` | verl `WorkerGroup` | TRL `GRPOTrainer`（`importance_sampling_level="sequence"`） |

---

## 3. GSPO 的数学目标函数与三大积木

### 积木一：长度归一化的序列级重要性比率 $`s_i`$（几何平均）
为什么不能直接把整条回答的概率相除（即未归一化的整段概率比 $`\prod_{t=1}^{T_i} r_{i,t}`$）？  
算一笔极简单的账：假设每个 Token 的策略变化都极其温和，只有 $`r_{i,t} = 1.01`$（仅涨了 1%）：
* 当回答长度 $`T = 100`$ 时，整段连乘比率为 $`1.01^{100} \approx 2.70`$；
* 当回答长度 $`T = 1000`$ 时，整段连乘比率暴涨到 $`1.01^{1000} \approx 20959`$！

每一步的变化幅度完全一样，但直接连乘的结果却随序列长度呈指数级爆炸，根本无法设置统一的裁剪阈值。

因此，GSPO 对有效生成位置 $`m_{i,t} \in \{0, 1\}`$（有效长度 $`T_i = \sum_t m_{i,t}`$）先求 **log-ratio 的算术平均**，再取指数：

```math
s_i = \exp\left(\frac{1}{T_i}\sum_{t} m_{i,t}\left(\ell_{i,t} - \ell_{i,t}^{old}\right)\right) = \left(\prod_{t:\, m_{i,t}=1} r_{i,t}\right)^{1/T_i}
```

其中 $`\ell_{i,t} = \log \pi_\theta(o_{i,t} \mid q, o_{i,1:t-1})`$。从等号右侧可以一眼看出：**$`s_i`$ 本质上是整条回答所有有效 Token 概率比的几何平均**。

请务必区分下面三种看起来很像、数值却大相径庭的量：
1. **GSPO 序列比率（几何平均）**：$`\left(\prod_t r_{i,t}\right)^{1/T_i}`$ —— 对数空间先平均再指数化，数值尺度与单步变化同量级；
2. **算术平均**：$`\frac{1}{T_i}\sum_t r_{i,t}`$ —— 受极端大值拖累，不等价于整段概率的几何缩放；
3. **未归一化整段比率**：$`\prod_t r_{i,t}`$ —— 随序列长度指数爆炸或下溢。

> [!TIP]
> **理论严谨性提示：**  
> 经过 $`1/T_i`$ 长度归一化后的 $`s_i`$ 是一种兼顾数值稳定与序列一致性的代理目标（surrogate）设计，不应将其宣称为任意序列期望下的严格无偏重要性采样权重。

### 积木二：序列级裁剪目标与超小裁剪区间
将序列比率 $`s_i`$ 与组内优势 $`\widehat{A}_i`$ 代入 PPO 裁剪框架，设批次内有效回答数为 $`B`$（忽略可选的 KL 正则项），最小化损失写作：

```math
L_{GSPO}(\theta) = -\frac{1}{B}\sum_{i=1}^{B} \min\left( s_i \widehat{A}_i,\; \mathrm{clip}\left(s_i, 1-\epsilon_l, 1+\epsilon_h\right)\widehat{A}_i \right)
```

初学者打开 [05-gspo/config.yaml](config.yaml) 时，常常会被这两个超小数字吓一跳：
* `clip_low: 0.0003`
* `clip_high: 0.0004`

对应的有效裁剪区间是 **`[0.9997, 1.0004]`**——比 GRPO 的 `[0.8, 1.2]` 小了整整 **500 倍**！为什么必须这么小？  
因为 $`s_i`$ 是跨 $`T_i`$ 个 Token 取几何平均后的结果。反推回去看整条回答的真实联合概率变化 $`s_i^{T_i}`$：
* 对一条长度为 $`T = 200`$ 的回答，当 $`s_i = 1.0004`$ 时，整条序列的联合概率比已经达到了 $`1.0004^{200} \approx 1.0833`$（整体上升约 8.3%）；
* 如果误把 GRPO 的 $`\epsilon = 0.2`$ 照搬到 GSPO 上，$`s_i = 1.2`$ 对应的整段联合概率比高达 $`1.2^{200} \approx 6.8 \times 10^{15}`$，裁剪机制会彻底形同虚设！

### 积木三：对单个 Token 的精确梯度推导
很多人看到“序列级损失”，会误以为梯度只流向最后一个 Token。我们直接对未裁剪分支中的 $`L_{GSPO}`$ 关于第 $`i`$ 条回答的第 $`t`$ 个有效 Token 对数概率 $`\ell_{i,t}`$ 求偏导：

先求 $`s_i`$ 对 $`\ell_{i,t}`$ 的导数（链式法则）：

```math
\frac{\partial s_i}{\partial \ell_{i,t}} = s_i \cdot \frac{\partial}{\partial \ell_{i,t}}\left(\frac{1}{T_i}\sum_{k} m_{i,k}(\ell_{i,k} - \ell_{i,k}^{old})\right) = \frac{s_i}{T_i} \quad (m_{i,t} = 1)
```

代入未裁剪的 $`L_{GSPO}`$，得到对单个有效 Token 对数概率的偏导：

```math
\frac{\partial L_{GSPO}}{\partial \ell_{i,t}} = -\frac{\widehat{A}_i s_i}{B T_i}
```

请细品这个极其干净的公式：
1. **整句共享标量权重**：同一条回答内，每个有效 Token 分到的上游梯度系数完全相同，均为 $`-\frac{\widehat{A}_i s_i}{B T_i}`$；
2. **网络参数梯度依然逐位置不同**：反向传播到模型权重 $`\theta`$ 时，乘上的是各自位置的 $`\nabla_\theta \ell_{i,t}`$，每个 Token 仍然实打实地贡献着各自位置的梯度；
3. **`ratio = 1` 照样在学习**：当 $`s_i = 1`$ 且未裁剪时，导数为 $`-\frac{\widehat{A}_i}{B T_i} \neq 0`$。

---

## 4. 全链路手算：三组核心数值追踪

### 场景一：一升一降两 Token（$`r = [2.0, 0.5]`$）——GRPO vs GSPO 现场对照
假设某条回答只有 2 个有效 Token，组优势 $`\widehat{A}_i = +1.0`$，当前两个位置的单 Token 比率分别为 $`r_1 = 2.0`$（大幅上升）和 $`r_2 = 0.5`$（大幅下降）：

| 计算方案 | 计算公式与数值 | 裁剪结果（以各自典型区间为例） | 直观行为差异 |
| :--- | :--- | :--- | :--- |
| **GSPO 几何平均** | $`s = \sqrt{2.0 \times 0.5} = \mathbf{1.00}`$ | 位于 `[0.9997, 1.0004]` 内，**整句未裁剪** | 一升一降在序列尺度相互抵消，两个位置均获得平滑更新 |
| **错误算法：算术平均** | $`\frac{2.0 + 0.5}{2} = \mathbf{1.25}`$ | 严重越界，整句被截断 | 并非 GSPO！算术平均被极大值拉偏，与对数概率加和无关 |
| **GRPO 逐 Token 裁剪** | 分别看 $`r_1 = 2.0`$ 与 $`r_2 = 0.5`$ | 设 $`\epsilon = 0.2`$：Token 1 被截断在 $`1.2`$（**梯度归 0**），Token 2 保留未截断 | 同一条回答内部出现“一半锁死、一半继续更新”的局部割裂 |

> [!IMPORTANT]
> **辩证看待抵消效应：**  
> 不要误解为“GSPO 证明了 `[2.0, 0.5]` 这种剧烈局部波动毫无害处”。局部一升一降在序列尺度上相互抵消，只是切换粒度带来的固有性质与工程权衡，实战中仍需配合监控策略熵与独立评测集准确率。

### 场景二：长度归一化与裁剪阈值的尺度直觉
1. **等比三 Token**：设 3 个 Token 的比率均为 $`1.1`$：
   * 未归一化整段概率比：$`1.1^3 = 1.331`$；
   * GSPO 长度归一化几何平均：$`(1.1 \times 1.1 \times 1.1)^{1/3} = \mathbf{1.1}`$，不受长度膨胀影响。
2. **为什么 `clip_high = 0.0004` 刚好够用**：
   * 回答长 $`T = 50`$ 时，触发上界 $`s = 1.0004`$ 对应整段联合概率比 $`1.0004^{50} \approx 1.0202`$（+2.0%）；
   * 回答长 $`T = 200`$ 时，触发上界 $`s = 1.0004`$ 对应整段联合概率比 $`1.0004^{200} \approx 1.0833`$（+8.3%）。

### 场景三：Padding 污染分母的灾难手算
假设一条回答有 **10 个有效生成 Token**，每个 Token 的 log-ratio 均为 $`\Delta \ell = +0.004`$，同时序列里还包含 **90 个 Prompt / Padding Token**（在非生成位置 $`\Delta \ell = 0`$）：
* **正确计算（分母只数有效生成 Token，$`T = 10`$）**：  
  平均 log-ratio = $`(10 \times 0.004) / 10 = 0.004`$，$`s = e^{0.004} \approx \mathbf{1.0040}`$。  
  明显越过 `1.0004` 上界，**正确触发裁剪保护**。
* **错误计算（分母误把 Prompt/Padding 算进去，总长 = 100）**：  
  平均 log-ratio = $`(10 \times 0.004) / 100 = 0.0004`$，$`s_{wrong} = e^{0.0004} \approx \mathbf{1.0004}`$。  
  变化幅度被硬生生稀释了 10 倍，原本该被拦截的过激更新竟然悄悄放行了！多轮工具调用中的 Observation Token 同理，绝不能进入分母。

---

## 5. 顺着真实代码读一遍

判断一个代码库是不是真的实现了 GSPO，只需盯住一个位置：**聚合操作是不是发生在 `.exp()` 之前，且张量形状是否从 `[batch, positions]` 压成了 `[batch, 1]`**。先看本仓库三条后端通路的对应关系：

| 训练后端 | 对应入口命令 | 核心实现位置 | 实现方式说明 |
| :--- | :--- | :--- | :--- |
| **TRL（默认教学路径）** | `python 05-gspo/train.py --smoke` | [trl_backend.py](../src/agentic_rl/trl_backend.py) | `GRPOConfig` 中设置 `importance_sampling_level="sequence"` 与 `loss_type="grpo"` |
| **Native（原生 PyTorch）** | `python 05-gspo/train.py --smoke --backend native` | [losses.py](../src/agentic_rl/losses.py) | `policy_loss(..., kind="gspo")` 显式先均值再指数化，逐行透明 |
| **verl（分布式多 Worker）** | `.venv/bin/arl train 05-gspo/verl.yaml --smoke --verl-workers 2` | [verl losses.py](../src/agentic_rl/verl_backend/losses.py) · [algorithms.py](../src/agentic_rl/verl_backend/algorithms.py) | 注册 `lab_gspo` 损失函数，跨 Worker 使用 `global_sequences` 归一化 |

### 核心代码片段 1：决定成败的三行张量变换（[losses.py](../src/agentic_rl/losses.py) · [verl losses.py](../src/agentic_rl/verl_backend/losses.py)）
在 `native` 与 `verl` 两个后端中，GSPO 与 GRPO 的分叉都在这完全一致的三行代码里：

```python
delta = logp - old_logp.detach()  # 形状: [batch, positions]
if kind == "gspo":
    # 关键：仅在 mask == 1 的有效生成位置求 log-ratio 均值，形状变为 [batch, 1]
    delta = (delta * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp_min(1)
ratio = delta.exp()               # 形状: [batch, 1]，后续广播到该回答的所有有效位置
```

随后进入完全相同的 PPO 裁剪公式与序列级归约（`reduction="sequence_mean"`）：
```python
objective = torch.minimum(
    ratio * advantage,
    ratio.clamp(1 - clip_low, 1 + clip_high) * advantage,
)
per_token = -objective
lengths = mask.sum(-1)
seq_loss = (per_token * mask).sum(-1) / lengths.clamp_min(1)
loss = (seq_loss * (lengths > 0)).sum() / (lengths > 0).sum().clamp_min(1)
```
因为 `per_token` 在同一条回答的每个有效位置上都是同一个常数，`(per_token * mask).sum(-1) / lengths` 就精确还原出了公式中的每条回答序列损失，最终再对有效回答数 $`B`$ 取平均。

### 核心代码片段 2：TRL 默认入口的开关组合（[trl_backend.py](../src/agentic_rl/trl_backend.py)）
```python
args = GRPOConfig(
    **common,
    num_generations=config["group_size"],
    loss_type="dapo" if algo == "dapo" else config.get("loss", "grpo"),
    importance_sampling_level="sequence" if algo == "gspo" else "token",
    epsilon=config.get("clip_low", 0.2),        # 05-gspo 中为 0.0003
    epsilon_high=config.get("clip_high", 0.2),  # 05-gspo 中为 0.0004
    beta=config.get("beta", 0.0),
    scale_rewards="group",
)
```
注意：`05-gspo/config.yaml` 中写着 `loss: grpo`，但这**不代表**比率还是 Token 级——真正把算法切换成 GSPO 的核心字段是 `importance_sampling_level="sequence"`！

---

## 6. 如何阅读训练曲线与实战避坑

### 核心指标观察表
* **`policy/ratio`**：GSPO 下报告的是序列几何平均比率 $`s_i`$ 的均值。健康训练中它应当紧贴 `1.0000` 附近微小波动（例如 `0.9995 ~ 1.0005`）。
* **`policy/clip_fraction` / `policy/surrogate_clipped_fraction`**：统计进入 `[0.9997, 1.0004]` 之外或真正触发截断的比例。因为是整条序列一起裁剪，一旦某个 batch 只有少量序列，该指标在单步上可能呈现阶梯状跳变（例如 4 条里截断 1 条就是 0.25），应看多步滑动平均。
* **`reward/mean` 与独立评测准确率**：判断序列级裁剪是否真正带来更平稳的策略提升。

### 实战四大陷阱
1. **陷阱一：把 GRPO 的 `clip = 0.2` 直接套在 GSPO 上**  
   如第 3 节所算，序列几何平均尺度远小于单 Token 尺度。用 `0.2` 会让 `clip_fraction` 长期为 0，策略失去裁剪保护，极易发散。
2. **陷阱二：看到配置里 `loss: grpo` 就误以为没启用 GSPO**  
   在 TRL 中，`loss_type="grpo"` 管的是序列平均归约形式，`importance_sampling_level="sequence"` 才管比率聚合粒度。对照实验时必须同时核对这两个参数。
3. **陷阱三：把 Prompt、Padding 或工具 Observation 算进长度分母**  
   如场景三手算所示，非生成位置掺入分母会人为把 `delta` 往 0 压缩，让裁剪阈值悄悄失灵。多轮工具任务中尤为致命。
4. **陷阱四：把“平均 log-ratio”和“平均 token loss”混为一谈**  
   阅读论文和代码时，每次看到“平均”务必写清对象：GSPO 改的是**指数化之前对 token log-ratio 的平均**，DAPO 改的是**裁剪之后对 token loss 的全局平均**，两者完全处于计算图的不同位置。

---

## 7. 动手实验与机制验证命令

在仓库根目录下，可以分别运行 TRL 默认路径、Native 逐行路径与 verl 分布式路径进行对照实验（`--smoke` 在 CPU 上即可快速跑通）：

```bash
# 激活环境
source .venv/bin/activate

# 1. 默认推荐：运行 TRL 序列级重要性采样路径
python 05-gspo/train.py --smoke

# 2. 源码对照：运行原生 PyTorch 逐行展开路径
python 05-gspo/train.py --smoke --backend native

# 3. 分布式进阶：运行 verl 多 Worker 路径（2 个实际 CPU worker）
.venv/bin/arl train 05-gspo/verl.yaml --smoke --verl-workers 2

# 4. 独立评测检查准确率（把 RUN_NAME 替换为终端输出的实际目录名）
RUN_DIR="runs/RUN_NAME"
python 05-gspo/eval.py --checkpoint "$RUN_DIR/checkpoint-final" --limit 32
```

**推荐三项最小机制验证**（比直接看大模型 Loss 曲线更容易定位 Bug，可对照 [机制测试](../tests/test_mechanisms.py)）：
1. 构造两个 Token 比率为 `[2.0, 0.5]`，验证 GSPO 算出的序列比率严格等于 `1.0`；
2. 在回答末尾追加任意长度的 Padding（`mask = 0`），验证 $`s_i`$ 纹丝不动；
3. 检查未裁剪分支下单个有效 Token 的梯度，验证其按 $`1 / T_i`$ 均匀分配且与 $`\widehat{A}_i s_i`$ 成正比。

---

## 8. 复习精要速查卡（Cheat Sheet）

| 核心术语 / 符号 | 数学定义 / 默认配置 | 核心算法意义 | 代码 / 配置位置 |
| :--- | :--- | :--- | :--- |
| **序列比率 $`s_i`$** | $`\exp\left(\frac{1}{T_i}\sum_t m_{i,t}(\ell_{i,t}-\ell_{i,t}^{old})\right)`$ | 整条回答有效 Token 比率的几何平均，消除长度指数爆炸 | `losses.py -> kind == "gspo"` |
| **超小裁剪区间** | $`[1-\epsilon_l, 1+\epsilon_h] = [0.9997, 1.0004]`$ | 适配几何平均后的极小数值尺度，防止整段概率比失控 | `config.yaml -> clip_low / clip_high` |
| **Token 梯度** | $`\frac{\partial L_{GSPO}}{\partial \ell_{i,t}} = -\frac{\widehat{A}_i s_i}{B T_i}`$ | 同一回答有效 Token 共享序列权重，但各自向参数反传 | `policy_loss()` / `objective()` |
| **有效掩码分母** | $`T_i = \sum_t m_{i,t}`$ | 严格排除 Prompt、Padding 与工具 Observation，防稀释 | `mask.sum(-1, keepdim=True)` |
| **TRL 关键开关** | `importance_sampling_level="sequence"` | 在 TRL `GRPOTrainer` 中正式启用 GSPO 序列级比率 | `trl_backend.py -> run_trl` |

---

## 9. 新手自测：你能讲清楚这些原理吗？

在进入下一章之前，先不看解析，检验一下自己是否真正吃透了 GSPO：

1. **三个有效 Token 的概率比率都是 `1.1`，GSPO 的序列比率 $`s_i`$ 是多少？未经长度归一化的整段概率比又是多少？**  
   *解析*：GSPO 序列比率是几何平均 $`(1.1^3)^{1/3} = 1.1`$；未经长度归一化的整段概率比是 $`1.1^3 = 1.331`$。长度归一化正是为了把比率稳定在与序列长度无关的尺度上。
2. **如果在回答末尾额外增加 50 个 Padding Token（`mask = 0`），GSPO 的 $`s_i`$ 应不应该改变？**  
   *解析*：绝对不应该改变。因为分子 `(delta * mask).sum(-1)` 和分母 `mask.sum(-1)` 都只统计 `mask == 1` 的有效生成位置，Padding 被严格排除在外。
3. **如果有人把 `[2.0, 0.5]` 先求算术平均得到 `1.25`，再送进序列裁剪，这还是 GSPO 吗？**  
   *解析*：不是。GSPO 是在**对数概率差（log-ratio）空间**先求平均再指数化，等价于几何平均 $`\sqrt{2.0 \times 0.5} = 1.0`$，而不是比率空间的算术平均 `1.25`。
4. **既然同一条回答的所有有效 Token 共享同一个序列比率 $`s_i`$ 和上游权重 $`-\frac{\widehat{A}_i s_i}{B T_i}`$，那它们对模型网络参数的梯度是不是完全一样的？**  
   *解析*：不是。上游标量系数相同，但根据链式法则，每个位置还要乘上各自的对数概率梯度 $`\nabla_\theta \ell_{i,t}`$，不同位置的词与上下文不同，因此对网络参数的梯度贡献各不相同。

---

<!-- NAV:BOTTOM:BEGIN -->
[← 上一章：04 DAPO：动态采样、裁剪与长度处理](../04-dapo/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/01-policy-preference.md) · [下一章：06 DPO：从偏好对直接优化策略 →](../06-dpo/TUTORIAL.md)
<!-- NAV:BOTTOM:END -->
