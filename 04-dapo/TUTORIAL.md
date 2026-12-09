# 04｜DAPO：动态采样、裁剪与长度处理

<!-- NAV:TOP:BEGIN -->
[← 上一章：03 GRPO：同题采样与组内优势](../03-grpo/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/01-policy-preference.md) · [下一章：05 GSPO：序列级比率与裁剪 →](../05-gspo/TUTORIAL.md)
<!-- NAV:TOP:END -->

[学习路线](../docs/BEGINNER_GUIDE.md) · [GRPO 前置知识](../03-grpo/TUTORIAL.md) · [运行说明](README.md)

**本章学习任务：** 理解为什么标准 GRPO 跑通后依然容易遭遇**熵坍塌、退化组稀释、长短回答权重失衡与截断噪声**四大瓶颈，彻底掌握 DAPO（Decoupled Clip and Dynamic sAmpling Policy Optimization）提出的四项系统级改进（Clip-Higher、动态采样、Token 级归约、过长奖励塑形与截断掩码），并能顺着仓库的 `verl` / `native` / `trl` 代码把一条轨迹从采样追到梯度更新。

---

设一个 batch 里每道题都生成 4 份答案，但所有题不是全对就是全错。按照第 03 章的公式，GRPO 的组内优势全部为零。此时优化器并不缺少执行指令，它缺少可以比较的差异。

如果再进一步观察长思维链（Long CoT）推理训练，还会发现另外三个现实问题：模型输出越来越死板（低概率探索词很难涨起来）、长回答里每个 Token 的梯度被序列平均压得很小、以及撞到最大长度被硬截断的半截回答会给梯度注入噪声。[DAPO 论文](https://arxiv.org/abs/2503.14476)把注意力从“改一个 Loss 公式”扩展到了**采样、裁剪、聚合与长度治理**的完整训练系统。

![DAPO 按整组过滤无差异奖励、补采样、按有效 token 聚合并对过长回答施加渐进惩罚](../docs/assets/algorithms/dapo.png)

图里的过滤对象是**整组回答**。混合组中的错误回答仍必须留下，因为它们是构成组内相对比较所必需的负向信号。

---

## 1. 为什么 GRPO 跑通之后，训练仍可能停滞？

在进入公式前，先明确三个日常词汇：**rollout** 是一次生成，**group** 是同一道题的 $`G`$ 次生成，**batch** 是一次参数更新使用的一批 group。标准 GRPO 在大规模推理强化学习中常遇到四个结构性痛点：

### 痛点一：熵坍塌（Entropy Collapse）与低概率探索受阻
在标准 GRPO 中，裁剪区间是对称的 $`[1-\epsilon, 1+\epsilon]`$（通常 $`\epsilon = 0.2`$）。策略更新几轮后，原本高概率的常规词继续巩固，而原本概率很低但有潜力的“转折词 / 反思词”（例如 `"Wait,"`、`"Let's double-check"`）即便拿到了正优势，单步最多也只能涨到原来的 $`1.2`$ 倍就会被上界截断。长此以往，策略熵迅速跌落，模型只会重复几种套路，丧失探索新解法的能力。

### 痛点二：退化组（Degenerate Groups）稀释有效梯度
设原本计划每步更新 8 道题、每题 4 个回答（共 32 条轨迹）。随着模型能力提升，其中 6 道题可能全对或全错，真正有奖励反差的只剩 2 组（8 条轨迹）。程序付出了 32 条生成的推理算力，但 75% 的样本优势严格为 0，不仅浪费算力，还等效地缩小了有效批大小、加大了梯度方差。此时盲目调大学习率并不会补出消失的比较信息。

### 痛点三：序列级平均（Sequence-level Loss）对长思维链的隐性扭曲
在标准 GRPO 中，每条回答先对自己内部的 $`T_i`$ 个 Token 求平均，再对 $`G`$ 条回答求平均。这意味着：
* 一条长达 200 个 Token 的扎实推导，每个 Token 只能分到 $`\frac{1}{200 G}`$ 的权重；
* 一条只有 20 个 Token 的草率回答，每个 Token 却分到 $`\frac{1}{20 G}`$ 的权重——是前者的 **10 倍**！

结果是：长回答中真正高质量的推理模式很难被充分放大，而短回答的偶然波动却主导了梯度；反过来，如果长回答答错了，它受到的逐 Token 惩罚反而比短错回答更轻，容易助长“越写越长却一直在绕圈子”的啰嗦模式。

### 痛点四：撞墙截断（Truncation）引入的奖励噪声
当模型因为达到 `max_new_tokens` 上限而被硬性截断时，它的思路可能原本是对的，只是还没来得及写出最终答案就被判 0 分。如果把这种“没写完”的样本原封不动送进梯度更新，等于错误地惩罚了原本合理的推理前缀。

---

## 2. 架构对比：GRPO vs DAPO

DAPO 延续了 GRPO **无 Critic 网络**的轻量化设计，同时在四个独立环节做出了外科手术式调整：

| 机制维度 | GRPO（第 03 章） | DAPO（本章） | 解决的核心痛点 | 本仓库配置 / 代码位置 |
| :--- | :--- | :--- | :--- | :--- |
| **裁剪区间** | 对称裁剪 $`[1-\epsilon, 1+\epsilon]`$（常见 `[0.8, 1.2]`） | **Clip-Higher 非对称裁剪** $`[1-\epsilon_l, 1+\epsilon_h]`$（默认 `[0.8, 1.28]`） | 放宽上界鼓励低概率探索词增长，缓解熵坍塌 | `clip_low: 0.2`, `clip_high: 0.28` |
| **采样与过滤** | 固定采样一批组，全对/全错组直接保留（优势为 0） | **Dynamic Sampling 动态补采**：剔除无差异整组并重采新题 | 保证进入更新的每个组都具备有效对比信号 | `AlgorithmBatchBuilder.build` / `max_resample_batches: 8` |
| **Loss 归约单位** | **序列级平均**：先每条轨迹内平均，再跨轨迹平均 | **Token 级平均**：所有有效 Token 损失求和，除以全局有效 Token 总数 | 消除不同长度回答间的单 Token 权重失衡 | `reduction="token"`（verl）/ `token_mean`（native） |
| **过长与截断治理** | 仅靠硬截断，通常无软惩罚与截断掩码 | **Overlong Reward Shaping** 线性软惩罚 + `mask_truncated` 清零截断样本掩码 | 抑制无节制拉长回复，隔离截断噪声 | `soft_length: 192`, `max_new_tokens: 256`, `mask_truncated: true` |
| **KL 散度正则** | 通常保留 $`\beta \gt 0`$ 的参考策略约束 | 推理任务常设 **`beta: 0.0`**（关闭参考 KL） | 允许模型自由演化出与 SFT 分布差异很大的长思维链 | `config.yaml -> beta: 0.0` |

> [!IMPORTANT]
> **四项开关相互独立，切勿混为一谈：**  
> 只把损失函数改成 `loss_type="dapo"`，只会启用 Token 级归约与非对称裁剪，**并不会**凭空得到动态补采和长度奖励塑形。本仓库的完整 DAPO 流程默认运行在 `verl` 路径（也可切 `--backend native` 逐行阅读）；`trl` 后端仅提供 Loss 级消融对照，不应称作完整 DAPO 流程。

---

## 3. DAPO 的完整数学目标函数与四大积木

对齐 [DAPO 原论文](https://arxiv.org/abs/2503.14476) §3，DAPO 在关闭参考 KL（$`\beta = 0`$）时的优化目标函数写作：

```math
\mathcal{J}_{DAPO}(\theta) = \mathbb{E}_{\substack{(q,a) \sim \mathcal{D}, \\ \{o_i\}_{i=1}^G \sim \pi_{\theta_{old}}}} \left[ \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \min\left( r_{i,t}\widehat{A}_i,\; \mathrm{clip}(r_{i,t}, 1-\epsilon_l, 1+\epsilon_h)\widehat{A}_i \right) \right]
```

同时满足动态采样过滤条件（原始任务奖励不全相等）：

```math
0 \lt \left|\left\{ o_i \mid \mathrm{is\_equivalent}(a, o_i) \right\}\right| \lt G
```

对应到本仓库带掩码 $`m_{i,t} \in \{0, 1\}`$ 的最小化损失形式（`mask` 仅在有效生成 Token 处为 1，Prompt、Padding 与被清零的截断轨迹为 0）：

```math
L_{DAPO}(\theta) = -\frac{\sum_{i,t} m_{i,t} \min\left( r_{i,t}\widehat{A}_i,\; \mathrm{clip}(r_{i,t}, 1-\epsilon_l, 1+\epsilon_h)\widehat{A}_i \right)}{\sum_{i,t} m_{i,t}}
```

下面把公式拆成四块积木，逐一讲透。

### 积木一：Clip-Higher（非对称裁剪边界）
在配置 [04-dapo/config.yaml](config.yaml) 中，$`\epsilon_l = 0.20, \epsilon_h = 0.28`$，因此概率比率 $`r_{i,t} = \exp(\ell_{i,t} - \ell_{i,t}^{old})`$ 的有效裁剪区间是 **`[0.80, 1.28]`**（注意：不是 `[0.20, 0.28]`）。

为什么只放宽上界 $`\epsilon_h`$，而不放宽下界 $`\epsilon_l`$？看一组极直观的对比：
* **低概率探索词**（例如 $`p^{old} = 0.01`$）：在对称上界 $`1.20`$ 下，单步最高只能涨到 $`0.012`$（绝对增量仅 `+0.002`）；放宽到 $`1.28`$ 后，可涨到 $`0.0128`$，增长空间扩大 **40%**，更利于把罕见但有效的推理转折词拉出泥潭。
* **高频常规词**（例如 $`p^{old} = 0.90`$）：在 $`1.20`$ 下本来就已受限于概率上限 $`1.0`$，放宽上界几乎不会让高频词失控。
* **为什么下界不能随便放宽？** 如果把 $`\epsilon_l`$ 也放宽（例如 $`1 - \epsilon_l = 0.5`$），负优势样本的概率可能被单步腰斩甚至迅速压到接近 0，直接把策略熵打穿，反而加剧坍塌。

> [!TIP]
> **注意区分“比率越界”与“梯度归零”：**  
> 负优势（$`\widehat{A}_i \lt 0`$）且比率越过上界（$`r_{i,t} \gt 1 + \epsilon_h`$）时，`min` 仍会选中未裁剪项 $`r_{i,t}\widehat{A}_i`$，梯度**不会归零**，反而会强力纠偏。因此在代码日志里，`policy/ratio_outside_fraction`（比率越界率）与 `policy/surrogate_clipped_fraction`（真正触发裁剪零梯度的比例）不是同一个数。

### 积木二：Dynamic Sampling（动态采样与严格的先后顺序）
动态采样过滤的是**无任务奖励差异的整组**：只要某一组满足 $`\max_i R_i = \min_i R_i`$（全对或全错），就丢弃该组，从题池中抽取新题继续 rollout，直到凑满有效组或达到补采上限。

这里有一条极其关键的工程铁律——**顺序绝对不能颠倒**：
1. **第一步**：仅依据**原始任务奖励** $`R_i`$ 判断是否退化（$`\max_i R_i = \min_i R_i`$）；
2. **第二步**：只有通过筛选的混合组，才叠加长度惩罚得到塑形奖励 $`R'_i`$，再计算组内优势 $`\widehat{A}_i`$。

**为什么不能先加长度惩罚再判退化？** 假设某道难题 4 条回答全错（$`R = [0, 0, 0, 0]`$），但长度分别是 `[100, 200, 224, 256]`。如果提前加了长度惩罚，奖励会变成 `[0, -0.125, -0.5, -1.0]`，组内立刻出现了方差！算法会被误导，以为这是一组有任务区分度的好样本，于是拼命奖励“答错但写得短”的样本，彻底偏离解题目标。

此外，为了防止弱模型在难题上陷入死循环，仓库设置了 `max_resample_batches: 8`。若 8 轮补采后仍未凑齐，就用已收集到的有效组更新；若一组都没有，则显式跳过本次更新并记录 `update/skipped`。

### 积木三：Token-Level Policy Gradient Loss（Token 级归约与分布式全局分母）
对比 GRPO 与 DAPO 的分母结构：
* **GRPO（序列平均）**：每条回答先除以自己的长度 $`T_i`$，再除以回答数 $`G`$，第 $`i`$ 条回答中每个 Token 的权重是 $`\frac{1}{G \cdot T_i}`$；
* **DAPO（Token 平均）**：所有有效 Token 的损失直接相加，再除以总有效 Token 数 $`\sum_i T_i`$，无论回答长短，每个有效 Token 的权重都是相同的 $`\frac{1}{\sum_i T_i}`$。

在多卡分布式训练（DDP / FSDP）下，这里还有一个经典坑点：**不能让每张卡各自除以本卡 Token 数后再做梯度平均！** 因为不同卡上的回答长度不同，先局部分母平均再跨卡平均，会让短回答所在卡的每个 Token 获得更高权重。正确做法（见本仓库 [verl losses.py](../src/agentic_rl/verl_backend/losses.py)）是：先统计跨卡的全局有效 Token 总数 `global_tokens`，每张卡计算 `local_numerator * world_size / global_tokens`，这样 DDP/FSDP 跨卡求平均（除以 `world_size`）后，得到的精确结果就是全局 Token 平均！

### 积木四：Overlong Reward Shaping 与 Truncation Masking（双轨长度治理）
DAPO 对过长回答采用“软硬双轨”治理：

1. **软轨道：渐进长度惩罚（Overlong Reward Shaping）**  
   设软上限为 $`L_s`$（`soft_length`）、硬上限为 $`L_h`$（`max_new_tokens`），生成长度为 $`T`$：

```math
P(T) = -\mathrm{clip}\left(\frac{T - L_s}{L_h - L_s},\; 0,\; 1\right), \qquad R'_i = R_i + P(T_i)
```

   * 当 $`T \le L_s`$：惩罚为 $`0`$，不干扰正常思考；
   * 当 $`L_s \lt T \lt L_h`$：惩罚从 $`0`$ 线性过渡到 $`-1`$，温和提醒模型收敛；
   * 当 $`T \ge L_h`$：惩罚封顶为 $`-1`$。

2. **硬轨道：截断样本掩码清零（`mask_truncated: true`）**  
   对于触及最大长度且未生成 EOS 的截断回答，将整条轨迹的 `response_mask` 清零。  
   注意区分这两件事：
   * `overlong_penalty` 修改的是**标量奖励 $`R'_i`$**（发生在计算组优势 `group_advantages` 之前）；
   * `mask_truncated` 清零的是**训练掩码 $`m_{i,t}`$**（发生在计算组优势之后、进入 Policy Loss 之前）。

---

## 4. 全链路手算：三组数值追踪

下面用三组具体数字，把 DAPO 的四项机制彻底算透。

### 场景一：Clip-Higher 与 Token 级归约的精确差异
先看**归约权重**：假设同一 batch 里只有 2 条有效回答，长度分别为 $`T_1 = 2`$ 和 $`T_2 = 8`$（总有效 Token 数 = 10）：

| 归约方式 | 短回答（$`T_1 = 2`$）单 Token 权重 | 长回答（$`T_2 = 8`$）单 Token 权重 | 短回答总权重 | 长回答总权重 |
| :--- | :---: | :---: | :---: | :---: |
| **GRPO 序列平均** | $`\frac{1}{2 \times 2} = \mathbf{0.25}`$ | $`\frac{1}{2 \times 8} = \mathbf{0.0625}`$ | $`0.50`$ | $`0.50`$ |
| **DAPO Token 平均** | $`\frac{1}{10} = \mathbf{0.10}`$ | $`\frac{1}{10} = \mathbf{0.10}`$ | $`0.20`$ | $`0.80`$ |

再看 **Clip-Higher**：假设一个低概率反思词拿到正优势 $`\widehat{A}_i = +1.0`$，当前概率比率 $`r_{i,t} = 1.25`$：
* **在 GRPO（$`\epsilon_h = 0.20`$）下**：$`\mathrm{clip}(1.25, 0.80, 1.20) = 1.20 \lt 1.25`$，触发上界截断，该 Token 对 `logp` 的梯度直接变成 **`0`**，正向激励戛然而止；
* **在 DAPO（$`\epsilon_h = 0.28`$）下**：$`1.25 \in [0.80, 1.28]`$，**未触发截断**，选中的收益为 $`+1.25`$，对 `logp` 的导数保持为 **`-1.25`**，继续推高这个有价值的探索词！

### 场景二：动态采样顺序检验（反例 vs 正例）
设配置为 `soft_length = 192`、`max_new_tokens = 256`：
* **反例（全错但长度不同）**：4 条回答原始任务奖励 $`R = [0, 0, 0, 0]`$，长度 $`T = [100, 200, 224, 256]`$。  
  **判定**：在 shaping 之前先检查 $`\max(R) = \min(R) = 0`$，立刻判为退化组，**整组丢弃并补采新题**，绝不会因为长度不同而被错误保留。
* **正例（混合奖励）**：4 条回答原始任务奖励 $`R = [1, 1, 0, 0]`$。  
  **判定**：$`\max(R) = 1 \neq \min(R) = 0`$，保留整组（包括两条错误回答！），随后进入长度 shaping 与优势计算。

### 场景三：完整四步手算（长度惩罚 → 组优势 → 截断清零）
延续本章默认配置 $`L_s = 192, L_h = 256`$（区间宽度 $`L_h - L_s = 64`$），追踪一个通过动态采样的混合组（$`G = 4`$）：

| 回答 $`i`$ | 原始任务分 $`R_i`$ | 长度 $`T_i`$ | 是否截断 | 长度惩罚 $`P(T_i)`$ | 塑形奖励 $`R'_i = R_i + P(T_i)`$ | 组优势 $`\widehat{A}_i`$ | `mask_truncated` 后有效 Token 数 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 1.0（对） | 160 | 否 | `0.00` | **+1.00** | **+1.183** | 160（强正向推力） |
| **1** | 1.0（对） | 224 | 否 | `-0.50` | **+0.50** | **+0.507** | 224（温和正向推力） |
| **2** | 0.0（错） | 120 | 否 | `0.00` | **0.00** | **-0.169** | 120（轻微负向抑制） |
| **3** | 0.0（错） | 256 | **是** | `-1.00` | **-1.00** | **-1.521** | **0（掩码清零，不直接反传）** |

详细验算过程：
1. **长度惩罚**：
   * $`P(160) = -\mathrm{clip}((160 - 192)/64, 0, 1) = 0`$
   * $`P(224) = -\mathrm{clip}((224 - 192)/64, 0, 1) = -32/64 = -0.50`$
   * $`P(256) = -\mathrm{clip}((256 - 192)/64, 0, 1) = -64/64 = -1.00`$
2. **组均值与总体标准差**（基于 $`R' = [1.0, 0.5, 0.0, -1.0]`$）：
   * 均值：$`\bar{R}' = (1.0 + 0.5 + 0.0 - 1.0) / 4 = 0.125`$
   * 总体方差：$`\sigma^2 = \frac{1}{4}\left[(0.875)^2 + (0.375)^2 + (-0.125)^2 + (-1.125)^2\right] = \frac{2.1875}{4} = 0.546875`$
   * 总体标准差：$`\sigma = \sqrt{0.546875} \approx 0.7395`$
3. **标准化组优势**（分母 $`\sigma + 10^{-4} \approx 0.7396`$）：
   * 回答 0（简洁正确）：$`(1.0 - 0.125) / 0.7396 \approx +1.183`$
   * 回答 1（超长正确）：$`(0.5 - 0.125) / 0.7396 \approx +0.507`$（仍受鼓励，但推力不及简洁正确的回答 0！）
   * 回答 2（短错误）：$`(0.0 - 0.125) / 0.7396 \approx -0.169`$
   * 回答 3（截断错误）：$`(-1.0 - 0.125) / 0.7396 \approx -1.521`$
4. **截断掩码清零**：开启 `mask_truncated: true` 后，回答 3 的 `response_mask` 全部置 0。最终送入 Token 级归约分母的有效 Token 总数为 $`160 + 224 + 120 + 0 = 504`$。

> [!NOTE]
> **代码级细节观察：**  
> 在本仓库的实现顺序中，回答 3 的塑形奖励 $`-1.0`$ 先参与了组均值与标准差计算（拉低了组基准），随后 `mask_truncated` 才将其 `response_mask` 清零，从而避免把被硬截断的半截文本直接当作负样本去压低前缀 Token 概率。

---

## 5. 顺着真实代码读一遍

四个机制分散在采样、奖励、掩码与 Loss 四个环节中，不要期待一个单独的 `dapo_loss` 函数包办全部工作。先看三条后端通路的分工：

| 训练后端 | 对应入口命令 | 核心实现位置 | DAPO 机制覆盖范围 |
| :--- | :--- | :--- | :--- |
| **verl（默认主路径）** | `.venv/bin/arl train 04-dapo/verl.yaml --smoke --verl-workers 2` | [algorithms.py](../src/agentic_rl/verl_backend/algorithms.py) · [verl losses.py](../src/agentic_rl/verl_backend/losses.py) | **完整四项机制** + 多 Worker 全局 Token 归约 |
| **Native（原生 PyTorch）** | `python 04-dapo/train.py --smoke --backend native` | [trainers.py](../src/agentic_rl/trainers.py) · [losses.py](../src/agentic_rl/losses.py) | **完整四项机制**，单进程逐行可读 |
| **TRL（Loss 对照）** | `python 04-dapo/train.py --smoke --backend trl` | [trl_backend.py](../src/agentic_rl/trl_backend.py) | 仅提供 `loss_type="dapo"`、非对称裁剪与 `mask_truncated_completions` 对照，**不含动态补采与软长度惩罚** |

### 核心代码片段 1：动态采样循环（[algorithms.py](../src/agentic_rl/verl_backend/algorithms.py)）
```python
active = selected
attempts, degenerate = 0, 0
while active and attempts < cfg.get("max_resample_batches", 8):
    attempts += 1
    expanded = [row for row in active for _ in range(group_size)]
    generated, _ = collect(policy, expanded, cfg, step=step)
    retry = []
    for i, row in enumerate(active):
        group = generated[i * group_size : (i + 1) * group_size]
        if algo == "dapo":
            # 关键：先用原始任务奖励判退化，再施加长度 shaping
            if max(s.reward for s in group) == min(s.reward for s in group):
                degenerate += 1
                retry.append(pool[(step + attempts + degenerate) % len(pool)])
                continue
            penalties = overlong_penalty(
                torch.tensor([sum(s.mask) for s in group]),
                cfg["soft_length"],
                cfg["max_new_tokens"],
            )
            for s, p in zip(group, penalties, strict=True):
                s.metadata["unshaped_reward"] = s.reward
                s.reward += float(p)
        samples.extend(group)
        batch_rows.extend([row] * len(group))
    active = retry if algo == "dapo" else []
```

### 核心代码片段 2：渐进长度惩罚与截断掩码（[losses.py](../src/agentic_rl/losses.py) · [algorithms.py](../src/agentic_rl/verl_backend/algorithms.py)）
```python
# src/agentic_rl/losses.py
def overlong_penalty(lengths, soft_limit, hard_limit):
    if not 0 <= soft_limit < hard_limit:
        raise ValueError("Require 0 <= soft limit < hard limit")
    return -((lengths - soft_limit) / (hard_limit - soft_limit)).clamp(0, 1)

# src/agentic_rl/verl_backend/algorithms.py（位于 group_advantages 之后）
if cfg.get("mask_truncated", False):
    for i, sample in enumerate(samples):
        if sample.metadata.get("truncated"):
            batch["response_mask"][i].zero_()
```

### 核心代码片段 3：分布式全局 Token 级归约（[verl losses.py](../src/agentic_rl/verl_backend/losses.py)）
```python
def reduce_tokens(values, mask, config, *, kind=None):
    kind = kind or config.get("reduction", "sequence")
    if kind == "token":
        numerator = (values * mask).sum()
        denominator = config["global_tokens"]
    elif kind == "fixed":
        numerator = (values * mask).sum()
        denominator = config["global_sequences"] * config["max_new_tokens"]
    else:
        lengths = mask.sum(-1)
        numerator = ((values * mask).sum(-1) / lengths.clamp_min(1)).sum()
        denominator = config["global_sequences"]
    # DDP/FSDP 会对各卡梯度求平均（除以 world_size），此处乘回 world_size 即可精确还原全局均值
    return numerator * config.get("world_size", 1) / max(1.0, float(denominator))
```

---

## 6. 如何阅读训练曲线与实战避坑

DAPO 的训练诊断不能只盯着 `reward/mean` 和 `loss`，必须把**采样成本**和**裁剪统计**放在一起看：

### 核心指标观察表
* **`sampling/attempts`**：单步更新触发了多少轮 rollout 尝试（最小为 1，上限为 `max_resample_batches`）。如果持续接近上限，说明题目难度与当前模型能力不匹配。
* **`sampling/degenerate_groups`**：被动态采样丢弃的全同奖励组数量。配合 `sampling/attempts` 可以直接算出采样有效率。
* **`update/skipped`**：当补采耗尽后依然没有任何有效组时，本次参数更新被跳过。
* **`policy/ratio_outside_fraction` vs `policy/surrogate_clipped_fraction`**：前者统计比率落在 `[1-clip_low, 1+clip_high]` 之外的比例，后者才是真正触发 PPO `min` 截断、梯度归零的比例。
* **`reward/mean`**：注意 DAPO 的 `reward/mean` 记录的是**施加 `overlong_penalty` 之后的塑形奖励**；如需观察纯解题正确率，应结合 `s.metadata["unshaped_reward"]` 或独立评测集结果。

### 实战四大陷阱
1. **陷阱一：不固定生成预算就宣称“动态采样大幅提点”**  
   动态补采在同样多的 optimizer step 里可能消耗了 2 倍甚至 3 倍的 rollout 生成 Token。做公平消融实验时，必须同时记录“消耗的总生成 Token 数”和“真正参与更新的有效 Token 数”。
2. **陷阱二：把 `loss_type="dapo"` 当成完整 DAPO**  
   在 TRL 或其他框架中，只改 `loss_type="dapo"` 并不会自动开启补采循环和软长度惩罚；如果你看到全错组依然频繁进梯度，先检查采样器是否真的接入了动态过滤。
3. **陷阱三：小模型冷启动时连续跳过更新**  
   0.5B 等微型模型在较难数学题上容易连续 8 轮全错，导致 `update/skipped` 飙升。此时应先检查采样温度（建议 `0.7 ~ 1.0`）、Prompt 格式协议以及题目难度分布，而不是盲目把 `max_resample_batches` 调到很大。
4. **陷阱四：把 `mask_truncated: true` 当成解决一切长度问题的银弹**  
   如果当前组里所有回答都因为太长被截断，即使原始任务奖励碰巧非退化，清零 `response_mask` 后有效 Token 总数也会变成 0，导致该步无有效梯度。需要同时配合合理的 `soft_length` 与 `max_new_tokens` 预算。

---

## 7. 动手实验与消融命令

在仓库根目录下，可以分别从默认 `verl` 路径与原生 `native` 路径体验 DAPO 的微型训练示例（`--smoke` 在 CPU 上即可运行）：

```bash
# 激活环境
source .venv/bin/activate

# 1. 默认推荐：运行完整 DAPO 的 verl 路径（2 个实际 CPU worker）
.venv/bin/arl train 04-dapo/verl.yaml --smoke --verl-workers 2

# 2. 原生逐行阅读路径：同样包含动态采样、长度惩罚与 Token 归约
python 04-dapo/train.py --smoke --backend native

# 3. 独立评测检查解题准确率（把 RUN_NAME 替换为终端输出的实际目录名）
RUN_DIR="runs/RUN_NAME"
python 04-dapo/eval.py --checkpoint "$RUN_DIR/checkpoint-final" --limit 32
```

**推荐消融实验思路**：固定题目、随机种子和总生成 Token 预算，每次只拨动一个开关：
1. 对比 `clip_high: 0.20` 与 `clip_high: 0.28`，观察策略熵与探索多样性变化；
2. 对比关闭动态采样与开启 `max_resample_batches: 8`，同时对比“每步有效组数”和“总 rollout 耗时”；
3. 对比序列级归约（GRPO）与 Token 级归约（DAPO），观察平均输出长度与长回答正确率变化。

---

## 8. 复习精要速查卡（Cheat Sheet）

| 核心术语 / 机制 | 数学定义 / 参数 | 核心算法意义 | 代码 / 配置位置 |
| :--- | :--- | :--- | :--- |
| **Clip-Higher** | $`[1-\epsilon_l, 1+\epsilon_h] = [0.80, 1.28]`$ | 放宽正向提升上界以保护低概率探索词，同时守住下界防坍塌 | `config.yaml -> clip_low / clip_high` |
| **Dynamic Sampling** | 保留满足 $`\max_i R_i \neq \min_i R_i`$ 的整组 | 过滤零方差退化组，维持有效梯度与批大小 | `algorithms.py -> while active` |
| **Token 级归约** | 损失和除以全局有效 Token 数 $`\sum_{i,t} m_{i,t}`$ | 让不同长度回答里的每个有效 Token 权重一致 | `verl_backend/losses.py -> reduce_tokens` |
| **Overlong Shaping** | $`P(T) = -\mathrm{clip}((T-L_s)/(L_h-L_s), 0, 1)`$ | 在软硬上限间施加平滑长度惩罚，抑制啰嗦输出 | `losses.py -> overlong_penalty` |
| **Truncation Masking** | 截断轨迹整条 `response_mask` 置 0 | 阻断未写完就被硬截断的噪声样本直接进入梯度 | `config.yaml -> mask_truncated` |
| **补采上限保护** | `max_resample_batches: 8` | 防止弱模型在难题上无限重采，耗尽后显式跳过更新 | `sampling/attempts`, `update/skipped` |

---

## 9. 新手自测：你能讲清楚这些原理吗？

在进入下一章之前，先不看解析，检验一下自己是否真正掌握了 DAPO 的四个齿轮：

1. **原始任务奖励为 `[0, 0, 0, 0]`、长度分别为 `[100, 200, 224, 256]` 的一组回答，会不会因为长度惩罚制造出了奖励差异而被保留？**  
   *解析*：不会。本仓库严格先基于**原始任务奖励**判断退化组（$`\max_i R_i = \min_i R_i`$），发现全错后会整组丢弃并触发补采；只有保留下来的混合组才会继续施加 `overlong_penalty`。
2. **动态采样保留下来的混合组中，有 2 条答对、2 条答错，是否应该把答错的 2 条删掉只留正确的？**  
   *解析*：绝对不应该。组相对优势依赖组内正负反差，答错的回答提供了不可或缺的负向比较信号；如果只留正确的 2 条，组内奖励又会变成全同 `[1, 1]`，优势全部归零。
3. **为什么 DAPO 的 Clip-Higher 只调高了上界 $`\epsilon_h = 0.28`$，却保持下界 $`\epsilon_l = 0.20`$ 不变？**  
   *解析*：提高上界能给低概率但有潜力的探索 Token 留出更大的单步增长空间，有效缓解熵坍塌；而如果把下界也放宽，负优势 Token 的概率会被过激压低甚至趋近于 0，反而加速策略多样性丧失。
4. **两条回答长度分别为 2 和 8，在 GRPO 序列平均与 DAPO Token 平均下，长回答里每个 Token 的权重各是多少？这会带来什么训练现象？**  
   *解析*：GRPO 序列平均下，短回答每个 Token 权重为 $`1/4 = 0.25`$，长回答每个 Token 权重为 $`1/16 = 0.0625`$（差 4 倍）；DAPO Token 平均下，所有有效 Token 权重均为 $`1/10 = 0.10`$。后者避免了对长思维链中高质量步骤的梯度稀释，同时也让冗长错误回答承担与长度成正比的惩罚。

---

<!-- NAV:BOTTOM:BEGIN -->
[← 上一章：03 GRPO：同题采样与组内优势](../03-grpo/TUTORIAL.md) · [全书目录](../docs/CHAPTERS.md) · [本篇目录](../docs/families/01-policy-preference.md) · [下一章：05 GSPO：序列级比率与裁剪 →](../05-gspo/TUTORIAL.md)
<!-- NAV:BOTTOM:END -->
